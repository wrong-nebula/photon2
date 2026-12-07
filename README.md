# photon2

**Implicit PHOTON Cache Engine (`IPC-PHOTON v1`)** — a clean-room, Apache-2.0 reference implementation that combines Gemini 4–style implicit prefix caching with hierarchical KV compression (`~300×` hot VRAM summaries) and on-demand raw `k8v4` restoration from encrypted NVMe.

## Why this exists

Long-context serving is currently stuck in a three-way trade-off:

- **Standard prefix caching** (vLLM, SGLang, `llama.cpp`, cloud APIs) is fast and exact, but raw KV caches eat 20–100+ GB per million-token session. Consumer GPUs run out of memory, multi-session reuse collapses under eviction, and cached cloud tokens still count 1:1 against TPM quotas.
- **Compressed-only KV** keeps VRAM tiny, but loses reading comprehension when a query needs an exact fact buried in the prefix. You can see this directly in our benchmarks below: compressed-only drops to `0/3` exact needle answers on every model we tested.
- **Research harnesses** (like Lux / PHOTON-R) prove you can restore exact evidence dynamically, but live inside PyTorch/CUDA research scripts with in-RAM turn caches and Noncommercial No-Fee licenses.

`photon2` puts all three pieces under one prefix contract: keep compressed Semigroup summaries hot in VRAM, spill exact asymmetric `k8v4` blocks to encrypted disk, fork a tiny per-query scratchpad to restore only the evidence blocks a question actually needs, and use the exact same 4-zone prompt layout locally and on Gemini 4.

![IPC-PHOTON v1 System Architecture](docs/assets/architecture.svg)

See [`SPEC.md`](SPEC.md) for the full 5-layer specification.

### What ships today vs. roadmap

- **Working & tested today:** Canonical 4-zone prefix compiler (`canonical` + `chatml`), 3-tier radix cache with restart persistence and AES-256-GCM NVMe `k8v4`, Block-0 sink pinning and right-neighbor boundary guard, Copy-on-Write Fork-on-Query with 64-bit Byte-Engram 2-hop retrieval, **Exact Log-Sum-Exp Softmax Pool + unbalanced FPS L2 K-Means** Tier 0 compaction, **training-free Layer-Selective Retrieval Tiering**, **KVA 75% Split Prefill** (bounded-VRAM chunked cold prefill), frozen PyTorch/HuggingFace attention hooks (**Llama, Qwen2.5, Qwen3 QK-norm, Gemma 3 5:1 hybrid SWA, SmolLM3 NoPE** on Apple MPS, CUDA, & CPU), portable C11 shared library + standalone **C++17 `llama.cpp`/GGML ABI bridge** ([`cpp/`](cpp/LLAMA_CPP_INTEGRATION.md)), Hybrid Router, HTTP/SSE gateway, live telemetry dashboard, and a turnkey **Google Colab GPU benchmark notebook** ([`notebooks/photon2_colab_32k_eval.ipynb`](https://colab.research.google.com/github/wrong-nebula/photon2/blob/main/notebooks/photon2_colab_32k_eval.ipynb)).
- **Remaining roadmap:** Wiring [`cpp/photon2_ggml_adapter.cpp`](cpp/photon2_ggml_adapter.cpp) directly into an upstream `llama.cpp` branch, native DeltaNet recurrent state hooks, and cutting the first `v0.1.0` PyPI wheel release.

## Who it's for

- **App & agent developers:** Zero manual cache IDs or lifecycle bookkeeping. One append-only 4-zone prompt gets high prefix cache hits both locally and on Gemini 4 (up to 95% off cached input).
- **Self-hosters & infra teams:** Fit far more concurrent long sessions in VRAM via Semigroup summaries while keeping exact `k8v4` recovery on NVMe—or front an existing `mlx_lm.server`, Ollama, `llama-server`, or vLLM instance with automatic cache-bust auditing.
- **Multi-agent pipelines:** Fan out parallel reader/verifier turns over one shared read-only prefix with zero cloud TPM spend, then escalate only final synthesis to a warm cloud model.
- **Open-source ecosystem:** Clean-room Apache-2.0 code and a portable C11 ABI (`include/photon2_cache_abi.h`) kept cleanly separate from Noncommercial No-Fee codebases—with third-party patent boundaries documented plainly in [`NOTICE`](NOTICE) so teams can review IP scope upfront.

## Quickstart

```bash
# Optional: compile the portable C11 kernels (2.4x–7.4x faster than NumPy)
python3 scripts/build_native.py

# Run the test suite (48 tests: Python, NumPy, PyTorch, Gemma3/SmolLM3/Qwen3, KVA 75%, LSE/FPS, Layer Tiering, C11, HTTP/SSE)
PYTHONPATH=src pytest -q

# Run the 3-suite evaluation harness and microbenchmarks
PYTHONPATH=src python3 -m photon2.cli eval
PYTHONPATH=src python3 -m photon2.cli bench

# Start the drop-in HTTP gateway + Live Telemetry Dashboard at http://127.0.0.1:8088/
PYTHONPATH=src python3 -m photon2.cli serve --host 127.0.0.1 --port 8088 --torch-mini

# Front an existing local server (mlx_lm.server, llama-server, Ollama, vLLM) + optional Gemini 4 escalation
PYTHONPATH=src python3 -m photon2.cli serve \
  --local-url http://127.0.0.1:8080/v1 --local-model qwen2.5-coder-3b --live-gemini

# Or wrap a HuggingFace CausalLM directly with frozen weights + 3-tier Radix Cache
PYTHONPATH=src python3 -m photon2.cli serve --hf-model Qwen/Qwen2.5-0.5B-Instruct --hf-device mps
```

## Real Model Validation

Every run below was measured on an Apple M1 (16 GB unified RAM) against unmodified frozen weights across a ~1,600-token operations log containing three archived needles (`ORION882`, `KESTREL19`, `VEGA940`).

### 1. Frozen PyTorch / HuggingFace Attention Hook (`Photon2TorchEngine`)

All weights stayed 100% frozen and SHA-256 bit-identical after `detach_photon2()`, with **0 Zero-Breaker violations** across every check.

| Model & Device | Arm | Blk Rec | Logit Cos | KL (nats) | Top-1 | Needles | Warm TTFT | Prefix Skipped | Zero-Breaker |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Qwen2.5-0.5B-Instruct`** *(24L, 7:1 GQA, Apple MPS)* | `full_kv_exact` | 1.00 | 1.00000 | 0.0000 | 1.00 | 3/3 | 3,011.6 ms | 0.0% | — |
| | `compressed_only` | 0.00 | 0.26280 | 11.0633 | 0.00 | 0/3 | 802.4 ms | 90.8% | 0 / 12,288 |
| | **`fork_on_query_k4`** | **1.00** | **0.99127** | **0.0357** | **1.00** | **3/3** | **598.4 ms (5.0×)** | **90.8%** | **0 / 12,288** |
| **`Qwen3-0.6B`** *(28L, QK-norm, Apple MPS)* | `full_kv_exact` | 1.00 | 1.00000 | 0.0000 | 1.00 | 1/3 | 3,727.7 ms | 0.0% | — |
| | `compressed_only` | 0.00 | 0.53403 | 4.3765 | 0.00 | 0/3 | 1,193.2 ms | 90.6% | 0 / 57,344 |
| | **`fork_on_query_k8`** | **1.00** | **0.99906** | **0.0000** | **1.00** | **2/3** | **1,379.7 ms (2.7×)** | **90.6%** | **0 / 57,344** |
| | `all_k8v4` restore | 1.00 | 0.99959 | 0.0000 | 1.00 | 1/3 | 2,319.2 ms | 90.6% | 0 / 57,344 |
| **`SmolLM2-135M-Instruct`** *(30L Llama, Apple M1 CPU)* | `full_kv_exact` | 1.00 | 1.00000 | 0.0000 | 1.00 | 3/3 | 14,315.5 ms | 0.0% | — |
| | `compressed_only` | 0.00 | 0.99207 | 1.2259 | 0.00 | 0/3 | 935.2 ms | 91.8% | 0 / 23,040 |
| | **`fork_on_query_k4`** | **1.00** | **0.99831** | **0.4943** | **1.00** | 2/3 | **892.2 ms (16.0×)** | **91.8%** | **0 / 23,040** |
| | **`fork_on_query_k8`** | **1.00** | **0.99920** | **0.0666** | **1.00** | 2/3 | **1,541.7 ms (9.3×)** | **91.8%** | **0 / 23,040** |

On `Qwen2.5-0.5B-Instruct` (MPS), Fork-on-Query (`k=4`) cuts KL divergence **310×** compared to compressed-only (`11.06 → 0.0357`), recovers `3/3` exact needles with `100%` Top-1 and `100%` greedy token agreement, and runs **5.0× faster** than Full-KV. On `Qwen3-0.6B` (MPS), full `k8v4` restore matches unmodified `bfloat16` Full-KV at `cos = 0.99959` and `KL < 5e-5`.

For **cold prefills**, streaming **KVA 75% Split Prefill** (`kva_split_ratio=0.75, kva_chunk_size=512`) on `Qwen2.5-0.5B-Instruct` (`2,807` tokens, Apple MPS) cuts cold TTFT by **27.7%** (`7,688.3 ms → 5,557.0 ms`, `KL = 0.0179`, `0 / 3,072` Zero-Breaker violations) while committing 100% of raw `k8v4` blocks so Turn 2 drops to **`833.3 ms`** (**`9.2×` faster**).

For **higher-fidelity Tier 0 compaction & lower per-layer `k8v4` bandwidth** (inspired by MSA2, `arXiv:2612.07395`, verified on Apple MPS over true post-`</think>` answer tokens with `0` Zero-Breaker violations):
- **Exact Log-Sum-Exp Softmax Pool (`calibrate_query_probe`) + Unbalanced FPS L2 K-Means:** Weighting leaf/superblock slots by $\hat{\mathbf{q}} = \mathbb{E}[\mathbf{q}]$ with entropy-matched effective mass $m_{\text{eff}} = \exp(H(p)) \le T$ conserves $\log Z(\hat{\mathbf{q}})$ associatively without outlier-mass overestimation. On QK-Norm `Qwen3-0.6B` at **zero extra VRAM (`1×1`)**, `k0` compressed-only answer-token KL drops **4.6×** (`18.95 → 4.14`, cosine `0.100 → 0.700`), `k4` KL drops **32.6%** (`0.2121 → 0.1429`, `100%` Top-1), and `k8` KL drops **27.8%** (`0.0930 → 0.0671`); adding FPS (`2×2`) cuts `k0` KL **5.8×** (`18.95 → 3.26`). On non-QK-Norm `Qwen2.5-0.5B`, `v_norm` stays tighter at `k4` (`0.0276` vs `0.0464`, both `3/3` needles), so probing is opt-in.
- **Training-Free Layer-Selective Retrieval Tiering (`profile_retrieval_layers` / `set_layer_tiering`):** One frozen calibration pass ranks layers by exact local compression drift $\Delta_l$ (outperforming bottom-25% controls by **5×** lower KL on `Qwen2.5-0.5B` and **2×** on `Qwen3-0.6B + LSE`). Promoting full `k=8` evidence on only the top `25%` retrieval layers while non-critical layers promote Block 0 sink + top-1 anchor (with right-neighbor guard and exact per-layer inclusion-exclusion) cuts promoted raw `k8v4` layer-block transfers by **50.8%–58.9%** while keeping **`3/3` exact needles** on `Qwen2.5-0.5B` (`cos = 0.965`) and **`100%` Top-1** parity on `Qwen3-0.6B` (`cos = 0.946`).

![Multi-Model Apple M1 Validation, MLX Proxy & KVA 75% Split Prefill](docs/assets/benchmark-multimodel.svg)

![Real Pretrained HF Validation — SmolLM2-135M-Instruct](docs/assets/benchmark-smollm2.svg)

Reproduce locally or run the full **`8K → 128K`** GPU suite (`Gemma 3`, `SmolLM3`, `Qwen3-4B`, `Qwen2.5-7B`) on Google Colab:

- **Google Colab (T4 / L4 / A100):** [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/wrong-nebula/photon2/blob/main/notebooks/photon2_colab_32k_eval.ipynb)

```bash
PYTHONPATH=src python3 scripts/eval_pretrained_hf.py --model Qwen/Qwen2.5-0.5B-Instruct --device mps
PYTHONPATH=src python3 scripts/eval_pretrained_hf.py --model Qwen/Qwen3-0.6B --device mps --no-think
PYTHONPATH=src python3 scripts/eval_pretrained_hf.py --model HuggingFaceTB/SmolLM2-135M-Instruct --device cpu
```

### 2. CUDA GPU Scaling (`4K → 16K`, Google Colab Tesla T4)

Measured on unmodified frozen weights via Google Colab CUDA (`PyTorch 2.14.1+cu130`, `CUDA 13.0`, native C11 kernels enabled, `46/46` tests passing):

- **Multi-architecture parity (`~1.6K` 3-needle log, `fp16`):**
  - **`Qwen/Qwen2.5-1.5B-Instruct`:** `compressed_only` collapsed to `0/3` needles (`KL = 12.23`); `fork_on_query_k4` recovered **`3/3` exact needles**, `1.00` Top-1, **`KL = 0.0023`** (`5,300×` lower KL), `0 / 14,336` Zero-Breaker violations, SHA-256 bit-identical weights.
  - **`Qwen/Qwen3-1.7B`** *(QK-norm + non-square `o_proj`)*: `compressed_only` collapsed to `0/3` (`KL = 2.29`); `fork_on_query_k4` recovered **`3/3` exact needles**, `1.00` Top-1, **`KL = 0.0000`** (`< 5e-5`), `0 / 57,344` Zero-Breaker violations, SHA-256 bit-identical weights.
- **Long-context 5-needle scaling (`Qwen/Qwen2.5-1.5B-Instruct`, `2,944 MB` weights, KVA 75% cold → warm `fork_k8`):**

| Context | Full-KV TTFT | Warm `fork_k8` TTFT | Speedup | Dynamic VRAM (Full vs Warm) | Needles | KL (nats) | Tier 0 VRAM / Tier 2 `k8v4` |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **4K** (`4,093` tok) | 771.8 ms | **356.8 ms** | **2.2×** | +386.9 MB vs **+61.8 MB** | **5/5** | 0.0713 | 1.72 MB (`64.9×`) / 44.8 MB (`2.50×`) |
| **8K** (`8,184` tok) | 1,867.5 ms | **344.6 ms** | **5.4×** | +753.1 MB vs **+115.8 MB** | **5/5** | 0.0670 | 3.47 MB (`64.4×`) / 90.3 MB (`2.48×`) |
| **16K** (`16,365` tok) | 5,638.8 ms | **334.6 ms** | **16.9×** | +1,497.2 MB vs **+61.4 MB (24.4× less)** | **5/5** | 0.0823 | 6.98 MB (`64.1×`) / 181.3 MB (`2.47×`) |

As context quadrupled from `4K` to `16K`, Full-KV latency climbed `7.3×` (`772 → 5,639 ms`) while warm Fork-on-Query stayed flat around **`~340 ms`** (`96.6%` skipped at 16K, `0 / 3,584` Zero-Breaker violations, `1.00` block recall, `~2,807` estimated concurrent 16K sessions per 24 GB GPU vs `43` for Full-KV).

### 3. Local Proxy Path (`mlx_lm.server` → `OpenAICompatLocalBackend`)

Fronting `mlx-community/Qwen2.5-Coder-3B-Instruct-4bit` on Apple M1 Metal via [`scripts/eval_mlx_proxy.py`](scripts/eval_mlx_proxy.py):

- **Warm upstream `LRUPromptCache` hit rate:** **`98.6%`** (`1,569 / 1,595` and `1,569 / 1,588` cached tokens across Turns 2–3)
- **Wall-clock latency:** `5,845.7 ms` cold → **`472.4 ms`** mean warm (**`12.4×` faster**)

## Cloud Arbitrage & Portable C11 Kernels

Using the same append-only 4-zone prefix layout across local and cloud turns (`photon2 eval` + live Gemini 3.5 Flash-Lite and OpenRouter Nemotron verification runs):

![Cloud Arbitrage & Portable C11 Kernel Benchmarks](docs/assets/benchmark-hybrid-c11.svg)

## Gateway & Live Telemetry Dashboard

`photon2 serve` exposes drop-in Gemini 4 Interactions (`/v1beta/interactions`), OpenAI Chat (`/v1/chat/completions`), parallel fan-out (`/v1/fanout`), a live Cache-Bust Auditor (`/v1/audit`), Prometheus metrics (`/metrics`), and a zero-dependency live web dashboard at **`http://127.0.0.1:8088/`**.

![Unified Gateway & Live Telemetry Console](docs/assets/gateway-tui.svg)

## Layout

| Path | Role |
| :--- | :--- |
| [`SPEC.md`](SPEC.md) | Formal IPC-PHOTON v1 open specification |
| [`include/photon2_cache_abi.h`](include/photon2_cache_abi.h) | Portable C11 ABI for `llama.cpp` / GGML / Rust backends |
| [`csrc/photon2_core.c`](csrc/photon2_core.c) | Zero-dependency C11 kernels (`k8v4`, Pre-RoPE, Zero-Breaker Semigroup, 64-bit hash) |
| [`cpp/`](cpp/LLAMA_CPP_INTEGRATION.md) | Zero-dependency C++17 `llama.cpp` / GGML ABI adapter, CMake build, and standalone C++ tests |
| [`notebooks/photon2_colab_32k_eval.ipynb`](notebooks/photon2_colab_32k_eval.ipynb) | Turnkey Google Colab T4/L4/A100 notebook (`Gemma 3`, `SmolLM3`, `Qwen3`, `8K–128K` scaling) |
| [`src/photon2/prefix_compiler.py`](src/photon2/prefix_compiler.py) | 4-Zone Prefix Compiler (`canonical` + `chatml`), Cache-Bust Auditor, Append-Only Ledger |
| [`src/photon2/byte_engram.py`](src/photon2/byte_engram.py) | O(1)-forkable 64-bit UTF-8 Byte-Engram Index (2-hop bridge, proximity synergy, rescue) |
| [`src/photon2/k8v4.py`](src/photon2/k8v4.py) | Asymmetric INT8-Key / Packed-INT4-Value codec, Pre-RoPE rotation, AES-256-GCM NVMe store |
| [`src/photon2/semigroup.py`](src/photon2/semigroup.py) | Mass-conserving & Exact Log-Sum-Exp Semigroup Compactor, Unbalanced FPS L2 K-Means, Causal Welford DC, Zero-Breaker Guard |
| [`src/photon2/radix_cache.py`](src/photon2/radix_cache.py) | 3-Tier Implicit Radix Prefix Cache, Sink Pinning, Boundary Guard, Fork-on-Query & Layer-Tiered Scratchpads |
| [`src/photon2/torch_engine.py`](src/photon2/torch_engine.py) | Frozen PyTorch/HF attention hook (Llama, Qwen2.5, Qwen3 QK-norm, Gemma 3 SWA, SmolLM3 NoPE, layer profiler, O(1) decode) |
| [`src/photon2/backends.py`](src/photon2/backends.py) | `.photon` v2 Manifest, Local PHOTON, Gemini 4 Interactions, OpenAI/MLX-compatible passthrough |
| [`src/photon2/router.py`](src/photon2/router.py) | Hybrid Router (`< 2,050` local deflection, Prime-Then-Parallel fan-out, privacy guard, escalation) |
| [`src/photon2/server.py`](src/photon2/server.py) & [`dashboard.py`](src/photon2/dashboard.py) | Zero-dependency HTTP/SSE Gateway and Live Telemetry Web Dashboard |
| [`scripts/eval_pretrained_hf.py`](scripts/eval_pretrained_hf.py) & [`eval_mlx_proxy.py`](scripts/eval_mlx_proxy.py) | Reproducible pretrained HuggingFace and MLX proxy evaluation scripts |

## License & Intellectual Property Notice

This repository's original source code is licensed under the **Apache License 2.0** ([`LICENSE`](LICENSE)).

> **Important IP Notice for Enterprise / Commercial Users:** See [`NOTICE`](NOTICE). Apache-2.0 applies only to `photon2`'s own code and grants **no license to third-party patents** (including any patent rights associated with Fujitsu's PHOTON research, `arXiv:2512.20687`). Community PHOTON reconstructions (`kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver`, `Altena-Works/Lux`) are published under **Noncommercial No-Fee** licenses. Enterprise users should review applicable IP and patent scope with legal counsel before commercial deployment.
