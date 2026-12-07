# Changelog

All notable changes to `photon2` (`IPC-PHOTON v1`) are documented in this file.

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
