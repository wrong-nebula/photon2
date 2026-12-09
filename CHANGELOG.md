# Changelog

All notable changes to `photon2` (`IPC-PHOTON v1`) are documented in this file.

## [Unreleased]

- **`llama.cpp` patch restores a prefix that decoding uses ([`cpp/`](cpp/LLAMA_CPP_INTEGRATION.md)):**
  - `llama_context::photon2_commit_prefix()` captures a decoded prompt from the KV cache; `photon2_restore_prefix()` writes a cached prefix back and registers its cells in `llama_kv_cells` (`llama_kv_cache::photon2_set_cells()`), so the next decode continues at `matched_tokens`.
  - The `log(m)` bias of a pooled cell is stored in the cell (`llama_kv_cell_ext::bias`) and written into the attention mask where upstream writes 0. This replaces the per-sequence bias table of the earlier patch, which skipped `kv_rows` masks and could apply a stale bias to a reused cell.
  - `LlamaPhoton2Hook` gains `plan_prefix_restore()`, `restored_cell_layout()`, `write_restored_kv()` and `set_retrieval_options()`; `restore_prefix_for_slot()` is unchanged for callers.
  - New `photon2-llama-e2e` driver ([`cpp/llama_e2e/`](cpp/llama_e2e/photon2_llama_e2e.cpp)), run on `stories15M-q4_0.gguf` (CPU and Metal): a restore of all blocks as raw cells gives mean KL 0.014 against the exact prefix, where no prefix gives 3.78. One small model only; no frontend flag and no benchmark yet.
- **Needle question answering on a chat model ([`cpp/LLAMA_CPP_INTEGRATION.md`](cpp/LLAMA_CPP_INTEGRATION.md), section 4):**
  - New `photon2-llama-needle` driver with a document and question files ([`cpp/llama_e2e/data/`](cpp/llama_e2e/data/make_needle_doc.py)); `photon2_commit_prefix()` now passes the text of each leaf block to the evidence index.
  - `Qwen2.5-0.5B-Instruct` (`q4_k_m`, Metal), 5,088-token prefix: restored in 294 cells, with blocks picked by shared terms, it answers 8 of 8 questions asked in the words of the document (mean KL 0.018 against the exact prefix). Asked in other words, the block with the fact is picked for 5 of 8, and a fact in a block that was not picked is lost: pooled cells alone give the same result as no prefix.
- **Block selection by value similarity ([`cpp/LLAMA_CPP_INTEGRATION.md`](cpp/LLAMA_CPP_INTEGRATION.md), Hook C and section 4):**
  - At commit, the V rows of every `value_layer_stride`-th layer (default 4) go into a per-namespace `ValueBlockIndex` (F16, kept in RAM: 1,537 bytes per token on `Qwen2.5-0.5B-Instruct`). At restore the question is first decoded on its own (`llama_context::photon2_query_values()`), and the `value_top_k` blocks (default 4) whose values are closest to the question's are restored raw, besides the `top_k` blocks that share terms with it.
  - `Qwen2.5-0.5B-Instruct` (`q4_k_m`, Metal), 45 facts asked in other words over two invented documents: the block with the fact is picked for 35 instead of 14, and 14 answers are right instead of 7 (20 with every block raw, 17 with the exact prefix). It costs 64 to 224 more cells and 29 to 39 ms of question decode per restore.
  - New question sets: the 17 other facts of the station document, and a clinic document with 20 facts, each asked in the document's words and in other words.
  - `plan_prefix_restore()` and `restore_prefix_for_slot()` take optional `QueryValues`; new `EvidenceSelectionOptions::value_top_k`, `LlamaHookConfig::value_layer_stride`, `SlotRestoreResult::value_hits`.
- **Nefon measured against its model card ([`docs/nefon_comparison.md`](docs/nefon_comparison.md)):** [`scripts/run_colab_nefon_eval.py`](scripts/run_colab_nefon_eval.py) builds Nefon on a Colab GPU and drives its server over HTTP. On an A100 40 GB, its PHOTON adapter reads 16K–512K prompts 2.4× to 5.8× faster than plain Nefon (the card gives 2.5× to 4.2× up to 128K on an RTX 3090) and finds 6 of 6 passkeys up to 512K. Asked for 30 passkeys at once, it gets 7 at 32K and 27 at 128K, where plain Nefon gets 30. With PHOTON on, a repeated prompt is read again in full instead of coming from the prefix cache (21.6 s against 1.05 s at 512K). Raw results in [`docs/data/`](docs/data/nefon_a100_results.jsonl).
- **Verification:** `13/13` C++17 suites (new: restored cell layout, block selection by value similarity), ASan/UBSan and TSan clean.

## [0.2.0] - 2026-12-08

Tier 2 KV Codec ABI v1.1 (Signed-FWHT Lloyd-Max `k8v4_fwht_v` & KVLinC `k4v4_kvlinc` in C11, Python, and C++17 `llama.cpp`), CUDA Tensor Core warm-path acceleration, and systems/precision hardening.

### Highlights

- **C11 ABI v1.1 Tier 2 KV Codecs ([`include/photon2_cache_abi.h`](include/photon2_cache_abi.h), [`csrc/photon2_core.c`](csrc/photon2_core.c), [`src/photon2/k8v4.py`](src/photon2/k8v4.py), [`src/photon2/native.py`](src/photon2/native.py)):**
  - Added zero-dependency C11 + NumPy-parity kernels: `p2_fwht_signed_inplace` (deterministic SplitMix64 Rademacher signs + block-diagonal orthogonal Sylvester butterfly over $B = D \mathbin{\&} -D$), `p2_fwht_lut4_{quantize,dequantize}` (Signed-FWHT + exact 16-level $\mathcal{N}(0,1)$ Lloyd-Max 4-bit LUT, 1 FP16 RMS scale/vector), `p2_k4_per_channel_{quantize,dequantize}` (KVLinC-style per-channel asymmetric 4-bit Keys without Hadamard), and `p2_k8_{quantize,dequantize}`.
  - Added backward-compatible v2 binary framing (`P2K8V4\x02\x00`) alongside legacy v1 (`P2K8V4\x01\x00`) with full Pre-RoPE rotation support after inverse FWHT/decode and AES-256-GCM encryption at rest.
  - Defaulted `ImplicitRadixCache`, `load_hf_photon_engine`, and `LlamaHookConfig` to verified **`k8v4_fwht_v`** (`2.51×–2.54×` vs BF16, smaller and significantly lower KL than uniform `k8v4`); pass `kv_codec="k4v4_kvlinc"` for `3.66×–3.71×` compression (`-33.7%` SSD bytes).
- **C++17 `llama.cpp` / GGML v2 Codec Integration ([`cpp/photon2_ggml_adapter.hpp`](cpp/photon2_ggml_adapter.hpp), [`cpp/photon2_ggml_adapter.cpp`](cpp/photon2_ggml_adapter.cpp), [`cpp/llama_photon2_hook.hpp`](cpp/llama_photon2_hook.hpp)):**
  - Added `photon2::KvCodec::{K8V4, K8V4_FWHT_V, K4V4_FWHT_LUT, K4V4_KVLINC}`, `quantize_layer_block()`, `dequantize_layer_block()`, and `GgmlKvBridge::set_kv_codec()` with backward-compatible `.pk8v4` `flags` encoding (bits `8..15`), ChaCha20/keyed-MAC tamper checking, and Pre-RoPE order-independent reuse (`-33.6%` SSD with `K_cos = 0.99812`, `V_cos = 0.99540`, `11/11` suites ASan/UBSan + TSan clean).
- **CUDA Tensor Core Warm Path & Manifest/Index I/O Speedups ([`src/photon2/torch_engine.py`](src/photon2/torch_engine.py), [`src/photon2/radix_cache.py`](src/photon2/radix_cache.py), [`src/photon2/k8v4.py`](src/photon2/k8v4.py)):**
  - Restored native CUDA `F.scaled_dot_product_attention` Tensor Core execution on warm Fork-on-Query (`t_q >= 8`, FP16/BF16 with internal FP32 softmax accumulation) while retaining exact FP32 decode (`t_q < 8`) and CPU paths.
  - Batched per-layer promoted-block H2D transfers (`10×` fewer PCIe launches), cached unmodified superblocks in `_fold_background` even when `query_probe is None`, switched `save_manifest()` from zlib `np.savez_compressed` to uncompressed `np.savez`, and batched `NVMeK8V4Store.flush_index()` once per `commit_prefix()` (`O(N^2) → O(N)`).
- **Systems Hardening & Zone 1 Runtime Isolation:**
  - Cold-write OS page-cache eviction (`POSIX_FADV_DONTNEED` on Linux / `F_NOCACHE` on macOS) in `NVMeK8V4Store.put()` and `save_pk8v4_file()` while keeping hot promoted reads warm in page cache.
  - Added `cap_omp_threads_to_cgroup()` for Linux cgroup v2 containers, float32 SWA boundary checkpoints (preventing BF16 >65504 overflow), `finish_reason` / `hit_max_tokens` telemetry on `TorchDecodeReport`, and optional Zone 1 `runtime_profile_id` isolation salt in `ModelConfig` and `LlamaHookConfig` for external runtime hooks (LoRA / steering vectors).

### Verified Headline Benchmarks (`v0.2.0`)

- **32K CUDA Scaling & Codec A/B (Google Colab Tesla T4, `Qwen2.5-1.5B-Instruct`, `32,453` tok, `block_size=64`, `5/5` exact needles, `Top1=True`, `0` Zero-Breaker violations, Full-KV = `15,180.6 ms` / `+2,070.5 MB`):**
  - `k8v4`: **`251.5 ms` (`60.4×` faster than Full-KV)**, `+35.7 MB` warm VRAM (`58.0×` less), `13.98 MB` Tier 0 VRAM (`148×` less), `363.32 MB` SSD.
  - `k8v4_fwht_v` *(default)*: **`298.6 ms` (`50.8×` faster)**, `+35.7 MB` warm VRAM, `352.85 MB` SSD.
  - `k4v4_kvlinc`: **`320.8 ms` (`47.3×` faster)**, `+35.7 MB` warm VRAM, **`241.06 MB` SSD (`-33.7%` / `-122.3 MB` vs `k8v4`)**, fastest Cold KVA 75% (`20.1 s`, `+527.5 MB`).
- **4-Way Tier 2 Codec A/B (`Qwen3-1.7B` CUDA T4, `Qwen2.5-0.5B` M1 MPS, `Qwen3-0.6B` & `SmolLM2-135M` CPU):**
  - `k8v4_fwht_v` cuts `V_MSE` **`14.4%–33.7%`** across all models, cuts isolated `AllKL` **`52.2%`** (`Qwen2.5-0.5B`) & **`60.4%`** (`Qwen3-0.6B`), and cuts `Qwen3-1.7B` Tiered `k8` AnsKL **`23.5%`** (`0.00659 → 0.00504`, `3/3` needles, `1.00` Top-1) using fewer bytes than `k8v4`.
  - `k4v4_kvlinc` beats naive Hadamard-on-Keys (`k4v4_fwht_lut`) by **`56.5×–198×` lower `AllKL`** (`0.00034` vs `0.01922` on `Qwen3-1.7B`; `0.0390` vs `7.7383` on `Qwen2.5-0.5B`; `0.1668` vs `17.1890` on `Qwen3-0.6B`) while cutting SSD bytes **`33.7%`**.
- **Verification:** `60/60` Python/PyTorch/HF/C11 tests (`40 passed, 4 skipped` pure-NumPy wheel check) + `11/11` C++17 `llama.cpp`/GGML suites (0 warnings under `-Werror`, ASan/UBSan & TSan clean).

## [0.1.0] - 2026-12-08

First public release of **`photon2`** — a clean-room Apache-2.0 reference implementation of **IPC-PHOTON v1** (Implicit Prefix Caching + Hierarchical Tiered KV Compression + Copy-on-Write Fork-on-Query Exactness).

### Highlights

- **Canonical 4-Zone Prefix Compiler ([`prefix_compiler.py`](src/photon2/prefix_compiler.py)):**
  - Gemini 4–isomorphic 4-zone layout (`canonical` + `chatml`), strict left-aligned rolling block hashing, Cache-Bust Auditor, and append-only evidence ledger.
- **3-Tier Implicit Radix Prefix Cache ([`radix_cache.py`](src/photon2/radix_cache.py), [`k8v4.py`](src/photon2/k8v4.py)):**
  - Tier 0 hot VRAM Semigroup summaries (`~64×–300×` compression), Tier 1 RAM LRU, and Tier 2 content-addressed asymmetric `k8v4` (INT8 keys / packed INT4 values) NVMe SSD cold store with optional AES-256-GCM encryption at rest, 12h TTL, ZDR mode, and manifest restart persistence.
  - Block-0 attention-sink pinning and right-neighbor BPE boundary continuation guard.
- **Zero-Breaker Semigroup Compaction ([`semigroup.py`](src/photon2/semigroup.py)):**
  - Associative mass-conserving Semigroup merge, Causal Welford DC tracker, exact inclusion-exclusion subtraction, and Convex-Hull Zero-Breaker Guard (`0.0000%` breaker spikes).
  - MSA2-inspired **Exact Log-Sum-Exp Entropy-Matched Softmax Pool** ($m_{\text{eff}} = \exp(H(p)) \le T$) and **unbalanced FPS L2 K-Means** with O(1) cached unmodified superblocks.
- **Copy-on-Write Fork-on-Query & Hybrid Block Routing ([`byte_engram.py`](src/photon2/byte_engram.py), [`radix_cache.py`](src/photon2/radix_cache.py)):**
  - O(1)-forkable 64-bit UTF-8 Byte-Engram 2-hop lexical retrieval fused with zero-extra-VRAM in-flight Tier 0 `<q, k_summary>` semantic block routing for paraphrased queries.
  - Training-free single-pass **Layer-Selective Retrieval Tiering** (`profile_retrieval_layers` / `set_layer_tiering`), cutting promoted raw `k8v4` layer-block transfers by `50.8%–58.9%`.
- **Frozen PyTorch / HuggingFace Attention & Recurrent Hooks ([`torch_engine.py`](src/photon2/torch_engine.py), [`recurrent.py`](src/photon2/recurrent.py)):**
  - Reversible non-destructive wrappers (SHA-256 bit-identical base weights) for Llama, Qwen2.5, Qwen3 (QK-Norm + non-square `o_proj`), Gemma 3 (5:1 hybrid SWA + custom scaling), SmolLM3 (per-layer NoPE), and **Qwen3.5 Gated DeltaNet** (3:1 hybrid linear-attention seekable `(conv_state, recurrent_state)` milestone checkpointing + partial-RoPE gated full attention).
  - O(T) Flash/tiled SDPA + `logits_to_keep=1`, streaming **KVA 75% Split Prefill** (`O(chunk_size)` host RAM), and true O(1) incremental KV-cached autoregressive decode.
- **Portable C11 Core & C++17 `llama.cpp` / GGML Integration ([`csrc/`](csrc/photon2_core.c), [`cpp/`](cpp/LLAMA_CPP_INTEGRATION.md)):**
  - Zero-dependency C11 shared library (`2.4×–7.4×` faster than NumPy) + C++17 `libphoton2_ggml` ABI adapter, strided GGML KV tensor hook, C++ 64-bit Byte-Engram block selector, `kq_mask` log-mass bias injection, layer-selective tiering, and upstream `llama.cpp` patch + apply script.
- **Hybrid Router, HTTP/SSE Gateway & Live Telemetry Dashboard ([`router.py`](src/photon2/router.py), [`server.py`](src/photon2/server.py), [`dashboard.py`](src/photon2/dashboard.py)):**
  - Drop-in Gemini 4 Interactions (`/v1beta/interactions`), OpenAI Chat (`/v1/chat/completions`), parallel fan-out (`/v1/fanout`), Cache-Bust Auditor (`/v1/audit`), Prometheus metrics (`/metrics`), and live dashboard (`GET /`).

### Verified Headline Benchmarks (`v0.1.0`)

- **32K CUDA Scaling (Google Colab Tesla T4, `Qwen2.5-1.5B-Instruct`, `32,453` tok):** Streaming KVA 75% cold commit uses **4.0× less VRAM** (`+517.9 MB` vs `+2,062.8 MB`), and **Layer-Selective Warm Fork-on-Query (`25%` critical layers, `KV -52%`)** achieves **`285.1 ms` TTFT** (**`56.4×` faster than Full-KV `16,087 ms`**, **`12.4×` faster than uniform `fork_k8`**), **`80.3×` less dynamic VRAM** (`+25.7 MB` vs `+2,062.8 MB`), **`5/5` exact needles**, and `0` Zero-Breaker violations.
- **Qwen3-1.7B CUDA (28L QK-Norm):** Layer-Selective `k8` cuts promoted raw `k8v4` transfers by **`50.8%`** with **`3/3` needles**, **`1.00` Top-1**, and `AnsKL = 0.0049`; Hybrid Lexical + Semantic routing cuts paraphrased query KL by **`48.9%`** (`0.9488 → 0.4849`).
- **Verification:** `52/52` Python/PyTorch/HF tests + `9/9` C++17 `llama.cpp`/GGML suites (0 warnings under `-Werror`, ASan/UBSan & TSan clean).
