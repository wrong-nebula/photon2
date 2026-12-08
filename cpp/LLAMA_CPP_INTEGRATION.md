# Integrating IPC-PHOTON v1 (`libphoton2_ggml`) into `llama.cpp` / GGML

This directory provides a **zero-dependency C11 + C++17** upstream integration layer for `ggml-org/llama.cpp` implementing the full IPC-PHOTON v1 native ABI (`include/photon2_cache_abi.h`), strided GGML KV tensor I/O, zero-Python C++17 64-bit Byte-Engram evidence selection, `kq_mask` `log(m)` mass-bias injection, and optional Layer-Selective Retrieval Tiering.

## Files in `cpp/`

| File | Role |
| :--- | :--- |
| `photon2_ggml_adapter.hpp` / `.cpp` | Full thread-safe C ABI lifecycle (`p2_cache_open`, `p2_radix_match`, `p2_scratchpad_fork`, `p2_scratchpad_promote_k8v4`, `p2_scratchpad_release`) + `photon2::GgmlKvBridge` (including `fork_and_restore_tiered` & ABI v1.1 `KvCodec` selection: `K8V4`, `K8V4_FWHT_V`, `K4V4_KVLINC`, `K4V4_FWHT_LUT`) + Tier 2 NVMe `.pk8v4` persistence. |
| `llama_photon2_hook.hpp` / `.cpp` | High-level `photon2::LlamaPhoton2Hook`: stride-aware (`nb[0..3]`) GGML F16/F32 K/V capture & write-back (row-major K/V + transposed V), `apply_kq_mask_log_mass_bias`, zero-Python C++17 4-stage `ByteEngramScorer` over `p2_hash_bytes_64`, block selection by value similarity (`ValueBlockIndex`), Block 0 sink pinning + right-neighbor guard, and `critical_layers` tiering. |
| `patches/llama_cpp_photon2.patch` | Unified diff wiring `LLAMA_PHOTON2` into upstream `llama.cpp` (`CMakeLists.txt`, `src/CMakeLists.txt`, `src/llama-kv-cells.h`, `src/llama-kv-cache.h/.cpp`, `src/llama-context.h/.cpp`). |
| `scripts/apply_to_llama_cpp.sh` | One-command helper to symlink/copy `photon2` into `<llama.cpp>/third_party/photon2` and apply (or `--check` / `--reverse`) the patch. |
| `CMakeLists.txt` | Builds static & shared `libphoton2_ggml` (`photon2::ggml`) + CTest targets `test_ggml_adapter` and `test_llama_hook`. |
| `test_ggml_adapter.cpp` & `test_llama_hook.cpp` | Standalone zero-dependency C++17 verification suites (13 test suites total, verified under ASan/UBSan & TSan). |
| `llama_e2e/` | `photon2-llama-e2e`: end-to-end check on a tiny GGUF model, run in CI (section 3). `photon2-llama-needle`: needle question answering on a chat model (section 4). Both build only inside a patched `llama.cpp` tree. |

## Architecture Overview

```text
llama_context::photon2_commit_prefix (after the prompt was decoded)
        ├─ 1. find the cell of every position of the sequence (llama_kv_cells)
        ├─ 2. LlamaPhoton2Hook::capture_kv_cache_block() per layer and leaf block [strided F16/F32 read]
        └─ 3. LlamaPhoton2Hook::commit_evaluated_prefix() [radix insert, Tier 2 encode, Byte-Engram index,
                                                           V rows of every value_layer_stride-th layer into a ValueBlockIndex]

llama_context::photon2_restore_prefix (before the prompt is decoded)
        ├─ 0. on a hit, if the namespace has a value index: photon2_query_values()
        │       [decode the question alone in seq_id, read its V in the kept layers, remove it again]
        ├─ 1. LlamaPhoton2Hook::plan_prefix_restore()
        │       ├─ p2_radix_match() [O(depth), left-aligned, trailing_window]
        │       ├─ ByteEngramScorer::select_evidence_blocks() [C++17 over p2_hash_bytes_64, zero Python]
        │       ├─ ValueBlockIndex::score_blocks() [blocks whose values are closest to the question's]
        │       └─ GgmlKvBridge::fork_and_restore_tiered() [single-pass NVMe .pk8v4 load + exact inclusion-exclusion]
        ├─ 2. LlamaPhoton2Hook::restored_cell_layout() [position, token and log(m) bias of every cell]
        ├─ 3. llama_kv_cache::photon2_set_cells() [the cells replace the sequence in llama_kv_cells]
        └─ 4. LlamaPhoton2Hook::write_restored_kv() [nb[0..3] strided F16/F32 write into the K/V tensors]

llama_kv_cache::set_input_attn_mask (every decode)
        └─ a visible cell gets its own bias instead of 0: log(m) for a pooled cell
```

## Status

The patch is a real `git diff` against the upstream commit recorded in [`patches/LLAMA_CPP_COMMIT`](patches/LLAMA_CPP_COMMIT). At that commit it applies and reverses cleanly and the `llama` target compiles with `-DLLAMA_PHOTON2=ON`. Without the option the build is unchanged: every change is behind `LLAMA_USE_PHOTON2`. With the option, the state file format is the one of a stock build.

What works, checked by `photon2-llama-e2e` on a tiny model (section 3) and measured by `photon2-llama-needle` on a chat model (section 4):

- **Commit.** `photon2_commit_prefix()` captures the K/V of a decoded prompt from the KV cache and stores its complete leaf blocks.
- **Restore.** `photon2_restore_prefix()` writes a cached prefix back, registers its cells with their positions, and the next decode attends to them. Only the trailing tokens are decoded.
- **`log(m)` bias.** A pooled cell carries its bias in the cell itself, so it reaches attention with and without flash attention and with the `kv_rows` mask, and it is gone as soon as the cell is removed or reused.
- **Answers from a restored prefix.** On `Qwen2.5-0.5B-Instruct` with a 5,088-token document, a prefix restored in 358 cells answers 8 of 8 needle questions like the exact prefix does, as long as the block that holds the fact is picked.
- **Blocks picked for questions in other words.** Besides the blocks that share terms with the question, a restore picks the blocks whose stored values are closest to the question's own values. On `Qwen2.5-0.5B-Instruct` the block with the fact is picked for 35 of 45 paraphrased questions over two documents, against 14 of 45 by shared terms alone (section 4).

Not done yet:

- **Nothing in `llama.cpp` calls it.** There is no CLI or server flag and no public C API; a frontend has to call the `llama_context` members itself, as the driver does.
- **A fact in a block that was not picked is lost.** Pooled cells do not carry it (section 4). Selection still misses the block for 10 of the 45 paraphrased questions on `Qwen2.5-0.5B-Instruct`, and when it is picked, a paraphrased question is still answered worse than with every block raw: 14 of 45 right, against 20 of 45 with every block raw.
- **Selection by value similarity costs memory and time.** Its index stays in RAM and is not written to the SSD tier: 1,537 bytes per committed token on `Qwen2.5-0.5B-Instruct` (6 of 24 layers), 2,690 on `SmolLM2-135M-Instruct` (7 of 30). A restore first decodes the question on its own, which took 29 to 39 ms on Metal and 83 to 86 ms on CPU for `Qwen2.5-0.5B-Instruct` in section 4, and it restores 64 to 224 more cells there. The question decode overwrites the logits of the last decode, and a question longer than `n_batch` is cut to its first `n_batch` tokens. `retrieval.value_top_k = 0` skips the question decode; `value_layer_stride = 0` also drops the index.
- **The evidence index is per namespace and block number, not per prefix.** Two different documents committed under one namespace share it, so use one namespace per document.
- **Few models and backends were run:** `stories15M-q4_0.gguf` for the checks (CPU on Apple M1 and Linux, Metal), `Qwen2.5-0.5B-Instruct` and `SmolLM2-135M-Instruct` for question answering (Metal and CPU on Apple M1), two invented documents of about 5K tokens with 45 facts. No CUDA or Vulkan, no larger model, no longer context.
- **There are no TTFT, RAM or SSD benchmarks for `llama.cpp`,** only the single-run timings in section 4.
- **A sequence with pooled cells cannot be saved.** `llama_state_*` fails for it (returns 0) instead of writing a state that would lose the bias.
- **Backends that keep the KV cache outside host memory are not optimised.** Their K/V tensors are copied whole: read once per commit, read and written once per restore. This path is checked on Metal only.

## 1. Applying to Upstream `llama.cpp`

Check out the commit in `patches/LLAMA_CPP_COMMIT` first. Upstream changes these files often, so a newer checkout may need the patch rebased; `.github/workflows/llama-cpp-patch.yml` checks the pinned commit on every change and upstream `master` weekly.

### Automated Apply Script

```bash
# Dry-run verification against your local ggml-org/llama.cpp checkout
./cpp/scripts/apply_to_llama_cpp.sh --check /path/to/llama.cpp

# Link photon2 into third_party/photon2 and apply the unified diff patch
./cpp/scripts/apply_to_llama_cpp.sh /path/to/llama.cpp

# Build llama.cpp with IPC-PHOTON v1 enabled
cd /path/to/llama.cpp
cmake -B build -DCMAKE_BUILD_TYPE=Release -DLLAMA_PHOTON2=ON
cmake --build build --parallel 4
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
hcfg.retrieval.top_k              = 4;  // blocks picked by shared terms
hcfg.retrieval.value_top_k        = 4;  // blocks picked by value similarity (0: off)
hcfg.value_layer_stride           = 4;  // layers 2, 6, 10, ... keep their V for that (0: no index)
hcfg.retrieval.pin_sink_block     = true;
hcfg.retrieval.expand_right_neighbor = true;
// Leave hcfg.critical_layers empty here (see below).

if (!ctx->init_photon2_cache(hcfg)) {
    // this context cannot use photon2, see the conditions below
}
```

`init_photon2_cache()` fills in the K/V shape, dtype and layout from the model and the KV cache, and returns `false` unless all of these hold:

- the context memory is a single `llama_kv_cache` (not a hybrid, recurrent or iSWA memory);
- every layer has K and V storage with the same `n_head_kv` and head dimension;
- K and V are both `GGML_TYPE_F16` or both `GGML_TYPE_F32` (no quantized KV cache);
- the cache stores no Hadamard-rotated K or V (`k_rot` / `v_rot` are unset);
- `critical_layers` is empty. `llama.cpp` keeps one set of cells and one attention mask for all layers, so per-layer slot counts cannot be expressed;
- the model has one position per token, no ALiBi and no per-layer token embeddings (`ple_n_heads == 0`): a pooled cell has one position, no distance to the query and no token;
- `cache_cfg.rope_layout` is `P2_ROPE_POST` (the default). The KV cache holds keys after RoPE, and they are stored and restored as they are.

### Hook B: Capture & Commit (`llama_context::photon2_commit_prefix`)

```cpp
// after llama_decode() of prompt_tokens[0, n_prompt_tokens) at positions 0 .. n_prompt_tokens - 1
uint32_t n_committed = 0;
const int32_t st = ctx->photon2_commit_prefix(seq_id, ns_hash, prompt_tokens, n_prompt_tokens, &n_committed);
// st == P2_OK: prompt_tokens[0, n_committed) is in the photon2 cache
```

It waits for pending computations (`synchronize()`), detokenizes each leaf block so that blocks can later be picked by the text of a question as well as by its token ids, reads the sequence's cells from `llama_kv_cells`, and captures a leaf block only if its cells are contiguous, sit at the block's positions, hold exactly `prompt_tokens[pos]`, carry no bias and have no pending position shift. Blocks that are already in the photon2 cache need no capture, so a prefix that was restored with pooled cells can be committed again and stays as long as it was. The committed prefix is made of whole leaf blocks, and nothing is committed for a prompt shorter than `min_prefix_tokens`. `trailing_window` applies at restore: a match never covers the last `trailing_window` tokens of the prompt.

The capture also keeps the V rows of every `value_layer_stride`-th layer, and the commit adds those of the newly committed blocks to the namespace's value index (F16 rows, with a mean and a scale per dimension over all rows). The index only grows: a block keeps the rows it was first committed with, as the cache keeps the first copy of a block, so committing a restored prefix does not replace them with the codec's lossy copy.

`ggml_tensor_to_view()` copies GGML's `type`, `ne[0..3]` and byte strides `nb[0..3]`. That is the right view for the row-major `[n_embd_gqa, kv_size, n_stream]` layout. The transposed V cache (`v_trans == true`, flash attention off) is allocated with the same `ne` but addressed as `[kv_size, n_embd_v_gqa, n_stream]`, so the patch swaps `ne[0]` and `ne[1]` and sets `nb[1] = nb[0] * ne[0]` for it.

### Hook C: Fork-on-Query Restore (`llama_context::photon2_restore_prefix`)

```cpp
photon2::SlotRestoreResult res{};
const int32_t st = ctx->photon2_restore_prefix(
    seq_id, ns_hash, prompt_tokens, n_prompt_tokens,
    active_query_text, active_query_tokens, n_query_tokens, &res);

if (st == P2_OK && res.hit) {
    // seq_id holds positions 0 .. res.match.matched_tokens - 1:
    // decode prompt_tokens[matched_tokens, n_prompt_tokens) at positions matched_tokens ..
} else {
    // miss: seq_id is unchanged. Error after a hit: seq_id is empty. Decode the whole prompt.
}
```

Blocks are picked in two ways. `top_k` blocks share the most terms with `active_query_text` and `active_query_tokens` (Byte-Engram). Another `value_top_k` blocks hold the values closest to the question's: on a hit, and if the namespace has a value index, the question tokens are first decoded on their own in `seq_id` at positions `0 .. n_query_tokens - 1`, their V is read in the kept layers, and they are removed again. Each question token is compared with every token of the prefix (cosine of the centred and scaled V, summed over the kept layers); a block's score for that token is its best match, z-scored over the blocks, and a block's score for the question is the sum of the positive parts. With `expand_right_neighbor` a picked block brings its right neighbour, and with `pin_sink_block` block 0 is always picked. The question decode overwrites the logits of the last decode and is cut to the first `n_batch` tokens. A miss is found before it, so a miss still leaves `seq_id` unchanged.

On a hit the restored prefix **replaces** the sequence, like `llama_state_seq_set_data()` does. Each layer gets the same cells, in this order:

| Cells | Content | Position | Token | Bias |
| :--- | :--- | :--- | :--- | :--- |
| pooled (first) | mean K/V of the leaf blocks that were not picked for the query | last position of the highest block the cell stands for | `LLAMA_TOKEN_NULL` | `log(m)`, `m` = tokens it stands for |
| raw | K/V of the picked leaf blocks, in prompt order | the position the token was decoded at | the prompt token | 0 |

Every matched token is in exactly one cell, so the highest position is always `matched_tokens - 1`, `llama_memory_seq_pos_max()` returns it, and the next token goes to `matched_tokens`: decoding continues as if the prefix had been decoded. A causal mask shows a pooled cell only to tokens that come after everything it summarises. Several cells can share a position range (a pooled cell and the raw blocks inside its span), which `llama_kv_cells` allows.

The cells are taken as one contiguous run (`llama_kv_cache::photon2_set_cells()`); if the cache has no such run the call returns `P2_ERR_OUT_OF_MEMORY` and leaves the sequence empty. Tensors in host buffers are written in place; others go through a `ggml_backend_tensor_get` / `ggml_backend_tensor_set` round trip of the whole tensor.

Layer-Selective Retrieval Tiering (`critical_layers`) restores different slots per layer. That works in the standalone hook (`restore_prefix_for_slot()`, which also keeps a per-sequence bias table for `inject_kq_mask_bias()`), but not through the patch (Hook A).

### Hook D: Attention `log(m)` Bias (`llama_kv_cell_ext::bias`, `llama_kv_cache::set_input_attn_mask`)

The bias is a field of the cell (`llama_kv_cell_ext`), next to the 2D position and the token id that upstream keeps there. Upstream already resets, copies and shares that struct together with the cell (`seq_rm`, `seq_cp`, `seq_keep`, `clear`, cell reuse), so a bias cannot outlive its cell or apply to another sequence's cell. Where upstream writes `0` into the mask for a visible cell, the patch writes the cell's bias if it is not 0:

```cpp
data[idst + c] = mask_keep;
#ifdef LLAMA_USE_PHOTON2
if (const float bias = cells.ext_get(j).bias; bias != 0.0f) {
    data[idst + c] = llama_cast<T>(bias);
}
#endif
```

This one place serves both mask layouts (per cell and `kv_rows`), F16 and F32 masks, and all layers, and needs **no custom CUDA/Metal/Vulkan attention kernel**: the mask is already additive. The bias is not written to state files, which keeps their format; saving a sequence that has pooled cells throws instead.

## 3. End-to-End Check on a GGUF Model

`photon2-llama-e2e` decodes a prompt, commits it, and compares the logits of the trailing tokens after a restore with the logits after the exact prefix. It also checks that a pooled restore differs from the same cells without bias, that state saving is refused for pooled cells, that decoding continues at `matched_tokens`, and that no bias is left once the sequence is removed.

```bash
cmake -S /path/to/llama.cpp -B build -DCMAKE_BUILD_TYPE=Release -DLLAMA_PHOTON2=ON
cmake --build build --target photon2-llama-e2e --parallel 4
./build/bin/photon2-llama-e2e -m stories15M-q4_0.gguf   # ggml-org/models on Hugging Face, 19 MB
```

Measured with `stories15M-q4_0.gguf` on the CPU backend (Apple M1, `--n-gpu-layers 0`, F16 KV cache, flash attention on, codec `k8v4_fwht_v`). The prompt has 472 tokens (456 document + 16 query); with 32-token leaf blocks and a 16-token trailing window, 448 tokens (14 blocks) are committed and 24 are decoded after a restore. KL is against the decode after the exact prefix, mean over those 24 tokens:

| Prefix of the 24 trailing tokens | Cells | Mean KL | Max KL | Top-1 agreement |
| :--- | ---: | ---: | ---: | ---: |
| none | 0 | 3.7775 | 12.0037 | 25.0% |
| restored, all 14 blocks raw | 448 | 0.0144 | 0.0765 | 83.3% |
| restored, 6 blocks raw + 3 pooled cells with `log(m)` bias | 195 | 0.5012 | 1.5155 | 75.0% |
| same 195 cells, bias removed | 195 | 0.6585 | 1.6221 | 79.2% |

The all-raw row is the loss of the Tier 2 codec alone on this model. The pooled rows show that the bias reaches attention; a model this small, run far beyond its 128-token training context, is no measure of how well pooling preserves answers.

The all-raw restore in other configurations, same prompt:

| Configuration | Mean KL | Max KL | Top-1 agreement |
| :--- | ---: | ---: | ---: |
| flash attention off (transposed V) | 0.0134 | 0.0566 | 83.3% |
| unified KV cache (`kv_rows` mask) | 0.0144 | 0.0765 | 83.3% |
| F32 KV cache, unified | 0.0149 | 0.0887 | 91.7% |
| codec `k4v4_kvlinc` | 0.0229 | 0.0831 | 87.5% |
| Tier 2 files on SSD (`--ssd-dir`), unified | 0.0144 | 0.0765 | 83.3% |
| Metal, KV cache on the GPU | 0.0127 | 0.0708 | 91.7% |
| Metal, unified KV cache (`kv_rows` mask) | 0.0127 | 0.0708 | 91.7% |
| Metal, flash attention off | 0.0133 | 0.0797 | 91.7% |

All checks of the driver pass in each of these. The default configuration and the flash-off, unified and `k4v4_kvlinc` rows also pass on Linux aarch64 (GCC 13, CPU). On Metal the pooled restore gives mean KL 0.508 with the bias and 0.669 without. Decoding the whole prompt as one batch instead of two differs from the reference by a mean KL of 0.000017 on the M1 CPU backend with flash attention and by 0 elsewhere, which is the noise floor of the comparison.

## 4. Needle Question Answering on a Chat Model

`photon2-llama-needle` decodes a document with a first question once, commits it, and then answers further questions about the same document from a restored prefix. Each answer is compared with the one after the exact prefix: KL divergence over the answer tokens (the reference answer is fed, so every token has the same history), whether the block that holds the fact was picked and by which selection, and whether the generated answer contains the expected text.

```bash
cmake --build build --target photon2-llama-needle --parallel 4
./build/bin/photon2-llama-needle -m qwen2.5-0.5b-instruct-q4_k_m.gguf \
    --doc-file cpp/llama_e2e/data/needle_doc.txt --qa-file cpp/llama_e2e/data/needle_qa.tsv
```

The documents, written by [`make_needle_doc.py`](llama_e2e/data/make_needle_doc.py), are invented handbooks of 46 sections. Each fact stands in one sentence, and other facts of the same kind (other door codes, other radio channels) stand elsewhere, so that a question cannot be answered from the wrong passage.

| Document | Facts | Asked in the words of the document | Asked in other words |
| :--- | :--- | :--- | :--- |
| `needle_doc.txt`, a station | 8 | `needle_qa.tsv` | `needle_qa_paraphrase.tsv` |
| | the other 17 | `needle_qa_more.tsv` | `needle_qa_more_paraphrase.tsv` |
| `needle2_doc.txt`, a clinic | 20 | `needle2_qa.tsv` | `needle2_qa_paraphrase.tsv` |

Measured with `Qwen2.5-0.5B-Instruct` (`q4_k_m`, 24 layers) on Metal (Apple M1), F16 KV cache, codec `k8v4_fwht_v`, leaf blocks of 32 tokens, 512-token superblocks. The prompt has about 5,140 tokens of which 5,088 are restored (clinic: 4,823 and 4,768). "Defaults" is `top_k 4` and `value_top_k 4`; "terms only" is `value_top_k 0`, the selection before value similarity was added. "Correct" counts answers that contain the expected text.

**The 8 station facts in the words of the document** (the exact prefix answers 8 of 8; the block with the fact is picked for 8 of 8 in every row with `top_k` above 0):

| Prefix | Cells | Mean KL | Correct |
| :--- | ---: | ---: | ---: |
| none (the question alone) | 0 | 1.646 | 0/8 |
| restored, every block raw | 5,088 | 0.0007 | 8/8 |
| restored, defaults: picked blocks raw + pooled cells | 358 | 0.017 | 8/8 |
| same cells, `log(m)` bias removed | 358 | 0.069 | 7/8 |
| same cells, pooled ones hidden | 348 | 0.070 | 7/8 |
| restored, terms only, `top_k 4` | 294 | 0.018 | 8/8 |
| restored, terms only, `top_k 1` | 138 | 0.041 | 8/8 |
| restored, terms only, `top_k 2` | 186 | 0.033 | 8/8 |
| restored, terms only, `top_k 8` | 498 | 0.014 | 8/8 |
| restored, terms only, `top_k 0`: only block 0 raw, everything else pooled | 42 | 1.585 | 0/8 |

**Facts asked in other words.** "Picked" counts the questions whose fact block was restored raw, and how many of them shared terms and value similarity each found:

| Questions | Prefix | Cells | Picked (terms / values) | Mean KL | Correct |
| :--- | :--- | ---: | :--- | ---: | ---: |
| station, 8 facts (exact prefix: 4/8) | every block raw | 5,088 | all | 0.0017 | 5/8 |
| | defaults | 454 | 7/8 (5 / 7) | 0.420 | 5/8 |
| | terms only, `top_k 4` | 290 | 5/8 | 0.688 | 4/8 |
| | terms only, `top_k 8` | 526 | 6/8 | 0.440 | 5/8 |
| | terms only, `top_k 32` | 1,706 | 7/8 | 0.373 | 5/8 |
| station, the other 17 (exact prefix: 7/17) | every block raw | 5,088 | all | 0.0035 | 8/17 |
| | defaults | 479 | 15/17 (6 / 15) | 0.371 | 6/17 |
| | terms only, `top_k 4` | 292 | 6/17 | 0.725 | 3/17 |
| | terms only, `top_k 8` | 526 | 9/17 | 0.567 | 4/17 |
| clinic, 20 facts (exact prefix: 6/20) | every block raw | 4,768 | all | 0.0039 | 7/20 |
| | defaults | 514 | 13/20 (3 / 13) | 0.656 | 3/20 |
| | terms only, `top_k 4` | 290 | 3/20 | 0.937 | 0/20 |
| | terms only, `top_k 8` | 522 | 4/20 | 0.777 | 3/20 |

**The other facts in the words of the document:**

| Questions | Prefix | Cells | Picked | Mean KL | Correct |
| :--- | :--- | ---: | :--- | ---: | ---: |
| station, the other 17 (exact prefix: 17/17) | every block raw | 5,088 | all | 0.0005 | 17/17 |
| | defaults | 377 | 17/17 | 0.028 | 17/17 |
| | terms only | 289 | 17/17 | 0.042 | 17/17 |
| clinic, 20 facts (exact prefix: 17/20) | every block raw | 4,768 | all | 0.0015 | 18/20 |
| | defaults | 391 | 19/20 | 0.020 | 18/20 |
| | terms only | 292 | 19/20 | 0.092 | 19/20 |

What these runs show:

- **When the block with the fact is picked, the answer survives** for questions in the document's words: 138 to 498 cells in place of 5,088 give the same 8 answers as the exact prefix, and with the defaults the other two sets are answered as well as with every block raw.
- **When it is not picked, the fact is gone.** The pooled cells do not carry it: with everything pooled (`top_k 0`) the result is the same as with no prefix.
- **Value similarity finds the block where shared terms miss it.** Over the 45 facts asked in other words it picks the block for 35, against 14 for shared terms at `top_k 4` and 19 at `top_k 8`, which takes about as many cells (522 to 526, against 454 to 514 for the defaults). The answers follow: 14 of 45 right, against 7 and 12. Still missed: 1 of 8, 2 of 17 and 7 of 20.
- **A picked block is not enough for a question in other words.** With the defaults the KL stays at 0.37 to 0.66, against 0.002 to 0.004 with every block raw, and 14 of 45 answers are right, against 20 of 45 with every block raw and 17 of 45 with the exact prefix.
- **Where shared terms already find the block, value similarity costs cells:** 64 to 99 more. The KL goes down (0.018 to 0.017, 0.042 to 0.028, 0.092 to 0.020), and one clinic answer fewer is right.
- **The `log(m)` bias helps on questions in the document's words, not otherwise.** Without it the pooled cells have no effect (the same numbers as hiding them). With it, on the three sets in the document's words, the KL goes from 0.069, 0.050 and 0.035 to 0.017, 0.028 and 0.020, and 43 of 45 answers are right instead of 39. On the paraphrased sets it lowers the KL a little (0.438, 0.387, 0.683 to 0.420, 0.371, 0.656) and 14 answers are right instead of 16. On `SmolLM2-135M` (below) it makes the answers worse.

Other runs, the 8 station facts in the words of the document, terms only at `top_k 4`:

| Run | Restored: mean KL | Correct | Every block raw: mean KL |
| :--- | ---: | ---: | ---: |
| CPU backend (Apple M1) | 0.020 | 8/8 | 0.0024 |
| codec `k4v4_kvlinc` | 0.021 | 8/8 | 0.0020 |
| Tier 2 files on SSD: 25.1 MB for 5,120 tokens | 0.018 | 8/8 | 0.0007 |
| 128-token superblocks (40 pooled cells, 324 cells in all) | 0.017 | 8/8 | 0.0007 |

With the defaults on the CPU backend: 358 cells, mean KL 0.018, 8 of 8.

`SmolLM2-135M-Instruct` (`Q4_K_M`, 30 layers), Metal:

| Questions | Exact prefix | Every block raw | Defaults: picked, KL, correct | Terms only: picked, KL, correct |
| :--- | ---: | ---: | :--- | :--- |
| station 8, document's words | 4/8 | 5/8 | 7/8, 0.856, 3/8 | 7/8, 0.866, 3/8 |
| station 8, other words | 3/8 | 4/8 | 7/8, 1.267, 1/8 | 5/8, 1.295, 1/8 |
| station 17, other words | 3/17 | 3/17 | 11/17, 1.348, 0/17 | 6/17, 1.430, 0/17 |
| clinic 20, document's words | 9/20 | 10/20 | 20/20, 1.211, 4/20 | 20/20, 1.412, 0/20 |
| clinic 20, other words | 2/20 | 2/20 | 10/20, 1.206, 2/20 | 4/20, 1.382, 0/20 |

Value similarity picks more blocks on this model too, but the model is too weak for the test: it answers at most half with the exact prefix, and with a partial prefix it drifts (mean KL above 0.8 in every row; for the 8 station facts, 5 of 8 right with the bias removed and 3 of 8 with it).

Time to the first answer token for the 8 station facts in the document's words, single runs and not a benchmark:

| | Metal, one run | CPU, two runs |
| :--- | ---: | ---: |
| whole prompt decoded (5,140 tokens) | 3.6 s | 13.7 to 21.2 s |
| photon2 restore + rest of the prompt, defaults (358 cells) | 149 ms | 422 to 519 ms |
| of which the question decoded alone | 39 ms | 83 to 86 ms |
| exact prefix kept in the KV cache (5,088 cells), rest of the prompt | 51 ms | 347 to 448 ms |

Terms only (294 cells), the restore took 110 ms on Metal and 443 ms on CPU, one run each. A restore is far faster than decoding the prompt again, and slower than a prefix that is still in the KV cache. What it saves is memory: 358 cells in the KV cache where the exact prefix needs 5,088. The CPU times vary this much between runs on this 16 GB machine.

## 5. Standalone Build & Verified Test Outputs

### Via CMake + CTest

```bash
cmake -S cpp -B build-photon2 -DCMAKE_BUILD_TYPE=Release
cmake --build build-photon2 --parallel 4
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
[PASS] Test 6: C++17 Tier 2 v2 codecs (K8V4_FWHT_V V_MSE 0.1448->0.0307, K4V4_KVLINC K_cos=0.99919, SSD=70720B vs K8V4=106560B, Pre-RoPE + tamper-checked)
ALL 6 C++17 GGML ADAPTER TEST SUITES PASSED (0 warnings, 0 failures).

=== IPC-PHOTON v1 Upstream llama.cpp / GGML Hook Integration Tests ===
[PASS] Test 1: Strided GGML F16 row-major K & transposed V capture/writeback (K_cos=0.999985 > 0.9999, V_cos=0.995463 > 0.995, 0xA5 padding canaries intact)
[PASS] Test 2: Zero-Python C++17 Byte-Engram (needle=#9, right-neighbor=#10, sink=#0, 2-hop #5->#12, token-ID=#13)
[PASS] Test 3: Layer-Selective Tiering & kq_mask log(m) bias (crit=228 slots, non-crit=68 slots, reduction=52.6%, mass=512.0/512.0 on all 8 layers, single-pass ssd_reads=7)
[PASS] Test 4: Concurrent 4-slot x 4-stream llama.cpp hook thread safety + runtime_profile_id isolation (100 isolated cycles, active_scratchpads=0, canaries intact)
[PASS] Test 5: llama.cpp hook K4V4_KVLINC SSD compression & strided F16 fidelity (SSD -33.6%, K_cos=0.99812, V_cos=0.99540, default=K8V4_FWHT_V, canaries intact)
[PASS] Test 6: restored cell layout (256 tokens -> 66 cells: 2 pooled + 64 raw, highest position 255; wide selection -> 256 cells, 0 pooled)
[PASS] Test 7: block selection by value similarity (layers 1 and 3 kept, 33280 index bytes; value hit block 5 score 7.82, blocks restored raw 0 2 3 5 6)
ALL 7 LLAMA.CPP HOOK INTEGRATION TEST SUITES PASSED (0 warnings, 0 failures).
```
