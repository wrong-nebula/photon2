# Integrating IPC-PHOTON v1 (`libphoton2_ggml`) into `llama.cpp` / GGML

This directory provides a **zero-dependency C11 + C++17** consumer bridge implementing the full IPC-PHOTON v1 native ABI (`include/photon2_cache_abi.h`) together with the `photon2::GgmlKvBridge` wrapper tailored for `llama.cpp` and `ggml_flash_attn_ext`.

## Architecture Overview

```text
llama_context::decode (prompt tokens)
        │
        ▼
photon2::GgmlKvBridge::match_prefix()  ──► p2_radix_match() [O(depth), left-aligned]
        │
        ├─ MISS ──► normal llama.cpp prefill ──► capture_ggml_block() [F16/F32]
        │                                    ──► commit_prefix()
        │                                          ├─ Tier 0 VRAM: Semigroup summaries
        │                                          └─ Tier 2 NVMe: .pk8v4 (INT8 K + INT4 V)
        │
        └─ HIT  ──► fork_and_restore() [Fork-on-Query CoW scratchpad]
                      ├─ p2_scratchpad_fork()           (read-only prefix snapshot)
                      ├─ p2_scratchpad_promote_k8v4()   (NVMe load + k8v4 dequant + Pre-RoPE)
                      └─ Exact inclusion-exclusion subtraction on shadowed superblocks
                           │
                           ▼
                    LayerRestoredKv (per transformer layer)
                      ├─ k_fp16 / v_fp16  ──► write into llama_kv_cache (k_l / v_l)
                      └─ attn_log_mass_bias[slot] ──► add to kq_mask in ggml_flash_attn_ext
```

## 1. Adding `photon2` to `llama.cpp` via CMake

Add `photon2/cpp` as a subdirectory in `llama.cpp`'s root `CMakeLists.txt` (or alongside `src/CMakeLists.txt`):

```cmake
set(PHOTON2_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(PHOTON2_BUILD_SHARED OFF CACHE BOOL "" FORCE)
add_subdirectory(third_party/photon2/cpp photon2_build)

target_link_libraries(llama PRIVATE photon2::ggml)
```

`photon2::ggml` automatically:
1. Compiles `csrc/photon2_core.c` as C11 (providing `p2_k8v4_quantize`, `p2_k8v4_dequantize`, `p2_apply_rope_inplace`, `p2_semigroup_compact_heads`, `p2_semigroup_merge`, `p2_audit_zero_breaker`, and `p2_hash_bytes_64`), isolating its minimal placeholder stubs so there are zero duplicate symbols.
2. Compiles `cpp/photon2_ggml_adapter.cpp` as C++17, exporting the full thread-safe C ABI lifecycle (`p2_cache_open`, `p2_cache_close`, `p2_radix_match`, `p2_scratchpad_fork`, `p2_scratchpad_promote_k8v4`, `p2_scratchpad_release`) and `photon2::GgmlKvBridge`.

### Standalone Build & CTest Verification

```bash
cmake -S cpp -B build-photon2 -DCMAKE_BUILD_TYPE=Release
cmake --build build-photon2 -j
ctest --test-dir build-photon2 --output-on-failure
```

### Direct Compiler Invocation (No CMake)

```bash
# 1. Compile C11 compute kernels (isolating minimal lifecycle stubs)
cc -std=c11 -O3 -Wall -Wextra -Werror -Iinclude \
  -Dp2_cache_open=p2_core_stub_cache_open \
  -Dp2_cache_close=p2_core_stub_cache_close \
  -Dp2_radix_match=p2_core_stub_radix_match \
  -Dp2_scratchpad_fork=p2_core_stub_scratchpad_fork \
  -Dp2_scratchpad_promote_k8v4=p2_core_stub_scratchpad_promote_k8v4 \
  -Dp2_scratchpad_release=p2_core_stub_scratchpad_release \
  -c csrc/photon2_core.c -o photon2_core.o

# 2. Compile C++17 adapter + test binary
c++ -std=c++17 -O3 -Wall -Wextra -Werror -pthread -Iinclude -Icpp \
  cpp/photon2_ggml_adapter.cpp cpp/test_ggml_adapter.cpp photon2_core.o \
  -lm -o test_ggml_adapter
./test_ggml_adapter
```

## 2. Exact `llama.cpp` Hook Points

### Hook A: Bridge Initialization (`src/llama-context.cpp`)

Attach one `std::unique_ptr<photon2::GgmlKvBridge>` to `llama_context` (or share one instance across multiple `llama_context` workers for multi-slot parallel serving):

```cpp
#include "photon2_ggml_adapter.hpp"

p2_cache_config_t cfg = photon2::default_cache_config();
cfg.leaf_block_tokens  = 32;            // Strictly left-aligned block granularity
cfg.super_block_tokens = 512;           // Semigroup Tier 0 parent superblock size
cfg.trailing_window    = 2050;          // Gemini 4 / Strata exact recompute suffix
cfg.min_prefix_tokens  = 4096;          // Prefix activation floor
cfg.rope_layout        = P2_ROPE_POST;  // Or P2_ROPE_PRE if capturing pre-RoPE Kcur
cfg.ssd_cache_dir      = "/var/cache/photon2";

photon2::GgmlModelShape shape{
    /* n_layers   = */ hparams.n_layer,
    /* n_heads_kv = */ hparams.n_head_kv(),
    /* head_dim   = */ hparams.n_embd_head_k,
    /* rope_theta = */ hparams.rope_freq_base_train,
};
auto kv_bridge = std::make_unique<photon2::GgmlKvBridge>(cfg, shape);
```

### Hook B: Prefix Lookup & CoW Restore Before Prefill (`src/llama-context.cpp` -> `llama_context::decode`)

Before evaluating a prompt batch `batch.token[0 .. n_tokens)`:

```cpp
const auto ns = photon2::make_namespace_hash(model.name, "zone1:default");

// Select query-relevant block indices (e.g. from Byte-Engram retrieval or sink pinning)
std::vector<uint32_t> promote_blocks = select_evidence_blocks(batch);

photon2::RestoredAttentionContext restored{};
if (kv_bridge->fork_and_restore(
        ns, batch.token, batch.n_tokens, promote_blocks, &restored,
        photon2::GgmlKvDtype::F16) == P2_OK &&
    restored.match.node != nullptr) {

    // 1. Copy restored Semigroup background + promoted raw KV into llama_kv_cache
    write_restored_layers_to_kv_cache(*kv_self, seq_id, restored.layers);

    // 2. Slice prompt batch to evaluate ONLY the trailing `restored.match.recompute_tokens`
    const uint32_t skip = restored.match.matched_tokens;
    // Submit batch.token[skip .. n_tokens) with positions [skip .. n_tokens)
}
```

### Hook C: Capturing & Materializing GGML `k_l` / `v_l` Buffers (`src/llama-kv-cache.cpp`)

In `llama_kv_cache` / `llama_kv_cache_unified`, each layer `il` holds `ggml_tensor * k_l` and `ggml_tensor * v_l` (typically `GGML_TYPE_F16`, shape `[head_dim * n_head_kv, kv_size]`):

1. **Capture on prefill completion** (transposing `[T, H_kv, D]` -> `[H_kv, T, D]` per `leaf_block_tokens` chunk):

```cpp
// After ggml_backend_tensor_get(k_l, host_k_f16, offset, nbytes) for block `b`:
// Reorder host_k_f16 / host_v_f16 into [n_heads_kv, leaf_block_tokens, head_dim]
kv_bridge->capture_ggml_block(
    il,
    blk_idx,
    block_k_f16.data(),
    block_v_f16.data(),
    cfg.leaf_block_tokens  // GGML_TYPE_F16 overload converts IEEE-754 FP16 <-> FP32
);
// Once all layers for blocks 0..n_blocks-1 are captured:
kv_bridge->commit_prefix(ns, prompt_tokens, n_prompt_tokens);
```

2. **Restore into `k_l` / `v_l` cells** (`write_restored_layers_to_kv_cache`):

```cpp
for (const photon2::LayerRestoredKv &layer : restored.layers) {
    // layer.k_fp16 / layer.v_fp16: [n_heads_kv, layer.total_kv_slots, head_dim]
    //   slots [0 .. n_background_slots - 1]           -> Semigroup residual summaries
    //   slots [n_background_slots .. total_kv_slots-1] -> Promoted raw k8v4 tokens
    // Transpose to llama.cpp's [total_kv_slots, n_heads_kv * head_dim] and upload via
    // ggml_backend_tensor_set(kv.k_l[layer.layer_idx], ...).
}
```

### Hook D: Injecting `log(m)` Mass Bias into `ggml_flash_attn_ext` (`src/llama-graph.cpp` / `src/llama-context.cpp`)

Every compressed Tier 0 Semigroup slot represents `m > 1` folded tokens and carries an additive attention logit offset `log(m)` to preserve exact softmax partition mass (while promoted raw tokens and active tail tokens carry `0.0f`).

In `llama_context::set_inputs` / `llm_graph_input_attn_kv::set_input` (where the `GGML_TYPE_F16` causal mask `kq_mask` is filled before `ggml_flash_attn_ext` or `ggml_soft_max_ext`):

```cpp
// For each query row `q` and cached KV column `s < layer.total_kv_slots`:
//   normal causal entry is 0.0f (visible) or -INFINITY (masked).
//   For visible Semigroup slots, write fp32_to_fp16(layer.attn_log_mass_bias[s])!
for (uint32_t s = 0; s < layer.total_kv_slots; ++s) {
    const float bias = layer.attn_log_mass_bias[s]; // log(mass_s) or 0.0f
    kq_mask_row_f16[s] = photon2::fp32_to_fp16(bias);
}
```

Because `ggml_flash_attn_ext` adds `kq_mask` directly to `Q K^T / sqrt(d)` prior to softmax on CUDA, Metal, Vulkan, and CPU, **zero custom GPU kernels are required** for exact Semigroup mass weighting.

### Hook E: Optional Pre-RoPE Document Reuse (`P2_ROPE_PRE`)

If you capture `Kcur` **immediately before** `ggml_rope_ext` in the model graph builder (`cfg.rope_layout = P2_ROPE_PRE`):
- Identical document chunks cached at offset `32..63` can be reloaded and re-rotated to any new offset `target_pos` via `kv_bridge->reuse_pre_rope_block(il, doc_tokens, leaf_tokens, target_pos, &k_out, &v_out)` (or `p2_scratchpad_promote_k8v4(sp, &blk_idx, 1, target_pos)`).
- Tier 2 `.pk8v4` files remain content-addressed and position-independent (`K cosine > 0.9999` after re-rotation).

### Hook F: Multi-Slot Concurrent Serving (`llama-server --parallel N`)

All C ABI entrypoints (`p2_radix_match`, `p2_scratchpad_fork`, `p2_scratchpad_promote_k8v4`, `p2_scratchpad_release`) are thread-safe under a shared `p2_cache_t*`:
- Every concurrent request slot calls `p2_scratchpad_fork` on the immutable matched `const p2_radix_node_t*`.
- Each thread promotes only its own query-relevant `.pk8v4` evidence blocks and computes its own inclusion-exclusion residual background without mutating the shared prefix tree.
- Call `p2_scratchpad_release` when the request completes to reclaim per-query scratchpad buffers.
