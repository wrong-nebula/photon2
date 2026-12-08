# Integrating IPC-PHOTON v1 (`libphoton2_ggml`) into `llama.cpp` / GGML

This directory provides a **zero-dependency C11 + C++17** upstream integration layer for `ggml-org/llama.cpp` implementing the full IPC-PHOTON v1 native ABI (`include/photon2_cache_abi.h`), strided GGML KV tensor I/O, zero-Python C++17 64-bit Byte-Engram evidence selection, `kq_mask` `log(m)` mass-bias injection, and optional Layer-Selective Retrieval Tiering.

## Files in `cpp/`

| File | Role |
| :--- | :--- |
| `photon2_ggml_adapter.hpp` / `.cpp` | Full thread-safe C ABI lifecycle (`p2_cache_open`, `p2_radix_match`, `p2_scratchpad_fork`, `p2_scratchpad_promote_k8v4`, `p2_scratchpad_release`) + `photon2::GgmlKvBridge` (including `fork_and_restore_tiered` & ABI v1.1 `KvCodec` selection: `K8V4`, `K8V4_FWHT_V`, `K4V4_KVLINC`, `K4V4_FWHT_LUT`) + Tier 2 NVMe `.pk8v4` persistence. |
| `llama_photon2_hook.hpp` / `.cpp` | High-level `photon2::LlamaPhoton2Hook`: stride-aware (`nb[0..3]`) GGML F16/F32 K/V capture & write-back (row-major K/V + transposed V), `apply_kq_mask_log_mass_bias`, zero-Python C++17 4-stage `ByteEngramScorer` over `p2_hash_bytes_64`, Block 0 sink pinning + right-neighbor guard, and `critical_layers` tiering. |
| `patches/llama_cpp_photon2.patch` | Unified diff wiring `LLAMA_PHOTON2` into upstream `llama.cpp` (`CMakeLists.txt`, `src/CMakeLists.txt`, `src/llama-kv-cache.h/.cpp`, `src/llama-context.h/.cpp`). |
| `scripts/apply_to_llama_cpp.sh` | One-command helper to symlink/copy `photon2` into `<llama.cpp>/third_party/photon2` and apply (or `--check` / `--reverse`) the patch. |
| `CMakeLists.txt` | Builds static & shared `libphoton2_ggml` (`photon2::ggml`) + CTest targets `test_ggml_adapter` and `test_llama_hook`. |
| `test_ggml_adapter.cpp` & `test_llama_hook.cpp` | Standalone zero-dependency C++17 verification suites (11 test suites total, verified under ASan/UBSan & TSan). |

## Architecture Overview

```text
llama_context::decode (prompt tokens + active query)
        │
        ▼
photon2::LlamaPhoton2Hook::restore_prefix_for_slot()
        ├─ 1. p2_radix_match() [O(depth), left-aligned, trailing_window]
        ├─ 2. ByteEngramScorer::select_evidence_blocks() [C++17 over p2_hash_bytes_64, zero Python]
        │       ├─ 4-stage scoring (IDF -> 2-hop bridge -> ±3 proximity -> uncovered rescue)
        │       ├─ Block 0 sink pinning + right-neighbor continuation guard
        │       └─ Layer-Selective Retrieval Tiering (`critical_layers` vs sink+top-1 light tier)
        ├─ 3. GgmlKvBridge::fork_and_restore_tiered() [single-pass NVMe .pk8v4 load + exact inclusion-exclusion]
        ├─ 4. ggml_write_kv_slots() [nb[0..3] strided F16/F32 write into llama_kv_cache k/v]
        └─ 5. Register per-seq_id `attn_log_mass_bias` -> llama_kv_cache::set_input_kq_mask()
                └─ apply_kq_mask_log_mass_bias() adds log(m) to Semigroup cells, preserves -INF
```

## 1. Applying to Upstream `llama.cpp`

### Automated Apply Script

```bash
# Dry-run verification against your local ggml-org/llama.cpp checkout
./cpp/scripts/apply_to_llama_cpp.sh --check /path/to/llama.cpp

# Link photon2 into third_party/photon2 and apply the unified diff patch
./cpp/scripts/apply_to_llama_cpp.sh /path/to/llama.cpp

# Build llama.cpp with IPC-PHOTON v1 enabled
cd /path/to/llama.cpp
cmake -B build -DCMAKE_BUILD_TYPE=Release -DLLAMA_PHOTON2=ON
cmake --build build --parallel
```

Pass `--copy` to vendor `include/`, `csrc/`, and `cpp/` instead of symlinking, or `--reverse` to cleanly revert the patch and remove `third_party/photon2`.

### Manual CMake Integration

If your `llama.cpp` fork already carries custom patches in `CMakeLists.txt`, add:

```cmake
set(PHOTON2_BUILD_TESTS  OFF CACHE BOOL "" FORCE)
set(PHOTON2_BUILD_SHARED OFF CACHE BOOL "" FORCE)
add_subdirectory(third_party/photon2/cpp photon2_build)

target_link_libraries(llama PRIVATE photon2::ggml)
target_compile_definitions(llama PRIVATE LLAMA_USE_PHOTON2=1)
```

`photon2::ggml` compiles `csrc/photon2_core.c` as C11 (isolating its minimal placeholder lifecycle stubs via `-Dp2_*=p2_core_stub_*` so there are zero duplicate symbols) alongside `cpp/photon2_ggml_adapter.cpp` and `cpp/llama_photon2_hook.cpp` as C++17.

## 2. Exact `llama.cpp` Hook Points

### Hook A: Initialize `LlamaPhoton2Hook` (`src/llama-context.cpp`)

```cpp
#include "llama_photon2_hook.hpp"

photon2::LlamaHookConfig hcfg{};
hcfg.cache_cfg = photon2::default_cache_config();
hcfg.cache_cfg.leaf_block_tokens  = 32;
hcfg.cache_cfg.super_block_tokens = 512;
hcfg.cache_cfg.trailing_window    = 2050;
hcfg.cache_cfg.min_prefix_tokens  = 4096;
hcfg.cache_cfg.ssd_cache_dir      = "/var/cache/photon2";
hcfg.kv_codec                     = photon2::KvCodec::K8V4_FWHT_V; // Or KvCodec::K4V4_KVLINC (-33.6% SSD)
hcfg.retrieval.top_k              = 4;
hcfg.retrieval.pin_sink_block     = true;
hcfg.retrieval.expand_right_neighbor = true;
// Optional Layer-Selective Retrieval Tiering (e.g. Qwen3-4B critical retrieval layers):
// hcfg.critical_layers = {14, 15, 16, 17, 18, 19, 20, 21};

ctx->init_photon2_cache(hcfg); // Reads hparams + attaches hook to llama_kv_cache
```

### Hook B: Strided GGML KV Capture & Commit (`src/llama-kv-cache.cpp` / `src/llama-context.cpp`)

`ggml_tensor_to_view(const ggml_tensor * t, GgmlTensorView * out, void * host_buf)` preserves GGML's exact `type`, `ne[0..3]`, and byte strides `nb[0..3]`, handling both standard row-major `[n_embd_k_gqa, kv_size, n_stream]` and transposed V `[kv_size, n_embd_v_gqa, n_stream]` layouts in `GGML_TYPE_F16` or `GGML_TYPE_F32`:

```cpp
for (uint32_t il = 0; il < n_layers; ++il) {
    photon2::GgmlTensorView k_view{}, v_view{};
    photon2::ggml_tensor_to_view(kv->get_k_storage(il), &k_view, host_k[il].data());
    photon2::ggml_tensor_to_view(kv->get_v_storage(il), &v_view, host_v[il].data());
    for (uint32_t b = 0; b < n_complete_blocks; ++b) {
        hook->capture_kv_cache_block(il, b, k_view, v_view, b * leaf_tok, leaf_tok, stream_idx);
    }
}
hook->commit_evaluated_prefix(ns_hash, prompt_tokens, n_prompt_tokens, &optional_block_texts);
```

### Hook C: Zero-Python Fork-on-Query Restore & Layer-Selective Tiering

```cpp
photon2::SlotRestoreResult res{};
hook->restore_prefix_for_slot(
    seq_id, ns_hash, prompt_tokens, n_prompt_tokens,
    active_query_text, active_query_tokens, n_query_tokens,
    k_views, v_views, /*dst_cell_offset=*/0, stream_idx, &res);

if (res.hit) {
    // 1. Upload modified host_k[il]/host_v[il] back to device via ggml_backend_tensor_set
    // 2. Evaluate ONLY the trailing `res.match.recompute_tokens` tokens!
}
```

When `critical_layers` is populated:
- Critical retrieval layers restore `sink + top-K + right-neighbor` raw tokens + exact inclusion-exclusion residual Semigroup background.
- Non-critical layers restore ONLY `sink + top-1` raw tokens + matched exact inclusion-exclusion residual Semigroup background, reducing total KV slots across the model while preserving exact token mass on **every** layer (`sum(bg_mass) + raw_tokens == matched_tokens`) with a single pass over Tier 2 NVMe `.pk8v4` files.

### Hook D: `kq_mask` `log(m)` Bias Injection (`src/llama-kv-cache.cpp` -> `llama_kv_cache::set_input_kq_mask`)

Inside `llama_kv_cache::set_input_kq_mask(ggml_tensor * dst, const llama_ubatch * ubatch, bool causal_attn)`:

```cpp
photon2::GgmlTensorView mask_view{};
if (photon2::ggml_tensor_to_view(dst, &mask_view, host_mask.data())) {
    for (uint32_t row = 0; row < ubatch->n_tokens; ++row) {
        const int32_t sid = ubatch->seq_id[row][0];
        photon2_hook->inject_kq_mask_bias(sid, /*layer_idx=*/0u, mask_view, 1u, row);
    }
    ggml_backend_tensor_set(dst, host_mask.data(), 0, host_mask.size());
}
```

`apply_kq_mask_log_mass_bias` adds `log(mass_s)` only to finite visible Semigroup columns (`0.0f` for promoted raw tokens) and leaves `-INFINITY` causal/padding cells untouched, requiring **zero custom CUDA/Metal/Vulkan attention kernels**.

## 3. Standalone Build & Verified Test Outputs

### Via CMake + CTest

```bash
cmake -S cpp -B build-photon2 -DCMAKE_BUILD_TYPE=Release
cmake --build build-photon2 --parallel
ctest --test-dir build-photon2 --output-on-failure
```

### Direct Compiler Invocation (Zero External Build Tools)

```bash
cc -std=c11 -O3 -Wall -Wextra -Werror -Iinclude \
  -Dp2_cache_open=p2_core_stub_cache_open \
  -Dp2_cache_close=p2_core_stub_cache_close \
  -Dp2_radix_match=p2_core_stub_radix_match \
  -Dp2_scratchpad_fork=p2_core_stub_scratchpad_fork \
  -Dp2_scratchpad_promote_k8v4=p2_core_stub_scratchpad_promote_k8v4 \
  -Dp2_scratchpad_release=p2_core_stub_scratchpad_release \
  -c csrc/photon2_core.c -o /tmp/photon2_core.o

c++ -std=c++17 -O3 -Wall -Wextra -Werror -pthread -Iinclude -Icpp \
  cpp/photon2_ggml_adapter.cpp cpp/llama_photon2_hook.cpp cpp/test_ggml_adapter.cpp \
  /tmp/photon2_core.o -lm -o /tmp/test_ggml_adapter

c++ -std=c++17 -O3 -Wall -Wextra -Werror -pthread -Iinclude -Icpp \
  cpp/photon2_ggml_adapter.cpp cpp/llama_photon2_hook.cpp cpp/test_llama_hook.cpp \
  /tmp/photon2_core.o -lm -o /tmp/test_llama_hook

/tmp/test_ggml_adapter && /tmp/test_llama_hook
```

### Verified Output (`-std=c++17 -O3 -Wall -Wextra -Werror`, ASan+UBSan, and TSan clean)

```text
=== IPC-PHOTON v1 C++17 llama.cpp / GGML ABI Adapter Tests ===
[PASS] Test 1: Left-aligned radix match & trailing window (300 tok -> 224 cached / 76 recompute, milestone=128, ns-isolated)
[PASS] Test 2: GGML FP16 -> k8v4 NVMe spill/reload parity (K_cos=0.999986 > 0.9999, V_cos=0.995322 > 0.995, tamper-checked)
[PASS] Test 3: Pre-RoPE order-independent reuse (content-reuse@384 K_cos=0.999987, scratchpad-promote@512 K_cos=0.999986 > 0.9999)
[PASS] Test 4: Semigroup merge, Zero-Breaker audit (0/1024 violations), & inclusion-exclusion (max_diff=5.96e-08)
[PASS] Test 5: Concurrent 4-thread fork/promote/release safety (160 isolated scratchpad cycles, active=0, ssd_reads=320)
ALL 5 C++17 GGML ADAPTER TEST SUITES PASSED (0 warnings, 0 failures).

=== IPC-PHOTON v1 Upstream llama.cpp / GGML Hook Integration Tests ===
[PASS] Test 1: Strided GGML F16 row-major K & transposed V capture/writeback (K_cos=0.999985 > 0.9999, V_cos=0.995153 > 0.995, 0xA5 padding canaries intact)
[PASS] Test 2: Zero-Python C++17 Byte-Engram (needle=#9, right-neighbor=#10, sink=#0, 2-hop #5->#12, token-ID=#13)
[PASS] Test 3: Layer-Selective Tiering & kq_mask log(m) bias (crit=228 slots, non-crit=68 slots, reduction=52.6%, mass=512.0/512.0 on all 8 layers, single-pass ssd_reads=7)
[PASS] Test 4: Concurrent 4-slot x 4-stream llama.cpp hook thread safety (100 isolated cycles, active_scratchpads=0, canaries intact)
ALL 4 LLAMA.CPP HOOK INTEGRATION TEST SUITES PASSED (0 warnings, 0 failures).
```
