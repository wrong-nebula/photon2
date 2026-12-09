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

- **Working & tested today:** Canonical 4-zone prefix compiler (`canonical` + `chatml`), 3-tier radix cache with restart persistence and AES-256-GCM NVMe backing (**`k8v4`**, default Signed-FWHT Lloyd-Max **`k8v4_fwht_v`**, and **`k4v4_kvlinc`** `3.7×` 4-bit K+V codecs), Block-0 sink pinning and right-neighbor boundary guard, Copy-on-Write Fork-on-Query with **hybrid 64-bit Byte-Engram + in-flight Tier 0 `<q, k_summary>` semantic block routing**, **Exact Log-Sum-Exp Softmax Pool + unbalanced FPS L2 K-Means**, **training-free Layer-Selective Retrieval Tiering**, **KVA 75% Split Prefill** (`O(chunk_size)` streaming host RAM), frozen PyTorch/HuggingFace attention & recurrent hooks (**Llama, Qwen2.5, Qwen3 QK-norm, Gemma 3 5:1 hybrid SWA, SmolLM3 NoPE, and Qwen3.5 3:1 Gated DeltaNet** with seekable NVMe milestones on Apple MPS, CUDA, & CPU), portable C11 shared library (ABI v1.1 with native Signed-FWHT, 4-bit Lloyd-Max LUT, & per-channel 4-bit K kernels) + **C++17 `llama.cpp`/GGML hook and Zero-Python Byte-Engram scorer**, plus an upstream `llama.cpp` patch at a pinned commit whose commit and restore path is checked end to end on a tiny GGUF model and measured on `Qwen2.5-0.5B-Instruct` (a 5K-token prefix restored in 358 KV cells answers 8 of 8 needle questions when the block with the fact is picked, and loses the fact when it is not; for 45 facts asked in other words, picking blocks by value similarity as well as by shared terms finds the fact's block for 35 instead of 14), with no CLI or server flag yet ([`cpp/`](cpp/LLAMA_CPP_INTEGRATION.md)), Hybrid Router, HTTP/SSE gateway, live telemetry dashboard, and a turnkey **Google Colab GPU benchmark notebook** ([`notebooks/photon2_colab_32k_eval.ipynb`](https://colab.research.google.com/github/wrong-nebula/photon2/blob/main/notebooks/photon2_colab_32k_eval.ipynb)).
- **Next up after `v0.2.0`:** answers to paraphrased questions from a restored `llama.cpp` prefix that match the full prefix (14 of 45 right, against 20 of 45 with every block raw), `llama.cpp` frontend flags and GGUF benchmarks on larger models, 64K–128K A100/L4 multi-turn serving benchmarks, and custom Triton/Metal fused kernels for Tier 0 log-mass bias + in-flight `k4v4_kvlinc` dequant.

## Who it's for

- **App & agent developers:** Zero manual cache IDs or lifecycle bookkeeping. One append-only 4-zone prompt gets high prefix cache hits both locally and on Gemini 4 (up to 95% off cached input).
- **Self-hosters & infra teams:** Fit far more concurrent long sessions in VRAM via Semigroup summaries while keeping exact `k8v4` recovery on NVMe—or front an existing `mlx_lm.server`, Ollama, `llama-server`, or vLLM instance with automatic cache-bust auditing.
- **Multi-agent pipelines:** Fan out parallel reader/verifier turns over one shared read-only prefix with zero cloud TPM spend, then escalate only final synthesis to a warm cloud model.
- **Open-source ecosystem:** Clean-room Apache-2.0 code and a portable C11 ABI (`include/photon2_cache_abi.h`) kept cleanly separate from Noncommercial No-Fee codebases—with third-party patent boundaries documented plainly in [`NOTICE`](NOTICE) so teams can review IP scope upfront.

## Quickstart

```bash
# Optional: compile the portable C11 kernels (2.4x–7.4x faster than NumPy)
python3 scripts/build_native.py

# Run the test suite (60 tests: Python, NumPy, PyTorch, Gemma3/SmolLM3/Qwen3/Qwen3.5-DeltaNet, KVA 75%, LSE/FPS, Layer Tiering, Hybrid Semantic, FWHT/k4v4, C11, HTTP/SSE)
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
- **Tier 2 KV Codec A/B — Signed-FWHT `k8v4_fwht_v` & `k4v4_kvlinc` ([`scripts/eval_kv_codec_ab.py`](scripts/eval_kv_codec_ab.py), native C11 ABI v1.1, `0` Zero-Breaker violations across all arms):**
  - **`k8v4_fwht_v` (default in `ImplicitRadixCache`):** Applies an orthogonal deterministic Signed Walsh-Hadamard pre-rotation (`FWHT`) + 16-level $\mathcal{N}(0,1)$ Lloyd-Max 4-bit LUT with 1 FP16 RMS scale per token to `V`. Uses **fewer bytes than `k8v4`** (`2.51×–2.54×` vs `2.46×`), cuts `V_MSE` by **`14.4%–33.7%`** across `Qwen2.5-0.5B`, `Qwen3-0.6B`, and `SmolLM2-135M`, slashes isolated full-restore logit KL (`AllKL`) by **`52.2%`** on `Qwen2.5-0.5B` (`0.0067 → 0.0032`, `3/3` needles) and **`60.4%`** on `Qwen3-0.6B` (`0.1501 → 0.0595`, `k8` AnsKL `-36.0%`), and transparently reads legacy v1 `.k8v4` files.
  - **`k4v4_kvlinc` vs `k4v4_fwht_lut` (`3.66×–3.71×` vs BF16, `-33%` SSD vs `k8v4`):** Following KVLinC (`arXiv:2510.05373`), quantizing `K` per-channel asymmetrically **without** Hadamard (`Q_C(K)`) + Signed-FWHT Lloyd-Max LUT on `V` (`Q_T(V H)`) beats naive Hadamard-on-Keys (`k4v4_fwht_lut`) by **`198×` lower `AllKL`** on `Qwen2.5-0.5B` (`0.0390` vs `7.7383`, `3/3` vs `1/3` needles) and **`103×` lower `AllKL`** on `Qwen3-0.6B` (`0.1668` vs `17.1890`, within `0.017` nats of 8-bit `k8v4` while cutting SSD bytes `33.7%` and running C11 dequant `31.5%` faster at `7.25 ms/blk`).

![Multi-Model Apple M1 Validation, MLX Proxy & KVA 75% Split Prefill](docs/assets/benchmark-multimodel.svg)

![Real Pretrained HF Validation — SmolLM2-135M-Instruct](docs/assets/benchmark-smollm2.svg)

Reproduce locally or run the full **`8K → 128K`** GPU suite (`Gemma 3`, `SmolLM3`, `Qwen3-4B`, `Qwen2.5-7B`) on Google Colab:

- **Google Colab (T4 / L4 / A100):** [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/wrong-nebula/photon2/blob/main/notebooks/photon2_colab_32k_eval.ipynb)

```bash
PYTHONPATH=src python3 scripts/eval_pretrained_hf.py --model Qwen/Qwen2.5-0.5B-Instruct --device mps
PYTHONPATH=src python3 scripts/eval_pretrained_hf.py --model Qwen/Qwen3-0.6B --device mps --no-think
PYTHONPATH=src python3 scripts/eval_pretrained_hf.py --model HuggingFaceTB/SmolLM2-135M-Instruct --device cpu
```

### 2. CUDA GPU Scaling (`4K → 32K`, Google Colab Tesla T4)

Measured on unmodified frozen weights via Google Colab CUDA (`PyTorch 2.14.1+cu130`, `CUDA 13.0`, `transformers 5.24.1`, native C11 kernels enabled, `52/52` tests passing):

- **Multi-architecture & MSA2-inspired parity (`~1.6K` 3-needle log, `fp16`):**
  - **`Qwen/Qwen2.5-1.5B-Instruct`:** `compressed_only` collapsed to `0/3` needles (`KL = 12.23`); `fork_on_query_k4` recovered **`3/3` exact needles**, `1.00` Top-1, **`KL = 0.0023`** (`5,300×` lower KL), `0 / 14,336` Zero-Breaker violations, SHA-256 bit-identical weights.
  - **`Qwen/Qwen3-1.7B`** *(28L QK-norm, true post-`</think>` answer tokens)*:
    - `k0` compressed-only answer cosine jumped **`-0.258 → +0.514`** (`AnsKL 19.42 → 15.86`) with `lse_probe` at zero extra VRAM.
    - **`k8` Layer-Selective Tiering (`7/28` critical layers, `nc=1`)** cut promoted raw `k8v4` transfers by **`50.8%`** while preserving **`3/3` exact needles**, **`1.00` Top-1**, and **`AnsKL = 0.0049`** (`0.0055` with `+LSE_Probe`, `0` Zero-Breaker violations, SHA-256 bit-identical weights).
    - On paraphrased queries, **Hybrid Lexical + In-Flight Tier 0 Semantic Routing (`lex4 + sem4`)** cut answer-token KL by **`48.9%`** (`0.9488 → 0.4849`, `cos 0.9706 → 0.9746`).
- **Long-context 5-needle scaling (`Qwen/Qwen2.5-1.5B-Instruct`, `KVA 75%` streaming cold commit → Warm Uniform vs Warm Layer-Tiered `25%` `fork_k8`, `0` Zero-Breaker violations, `1.00` block recall):**

| Context | Full-KV TTFT (Dyn VRAM) | KVA 75% Cold VRAM | Warm Uniform `k8` | **Warm Tiered `k8` (`KV -52%`)** | **Speedup vs Full** | **Needles (Tiered)** | Tier 0 VRAM / Tier 2 `k8v4` |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **4K** (`3,772` tok) | 685.2 ms (+240.4 MB) | +63.1 MB | 233.3 ms (KL 1.06) | **161.8 ms** (+25.5 MB, KL **0.44**) | **4.2×** | **5/5** | 3.23 MB / 41.95 MB |
| **8K** (`7,892` tok) | 1,669.9 ms (+502.4 MB) | +128.9 MB | 195.6 ms (KL 0.74) | **161.0 ms** (+25.0 MB, KL **0.33**) | **10.4×** | 4/5 | 6.73 MB / 87.46 MB |
| **16K** (`16,093` tok) | 4,574.3 ms (+1,027.0 MB) | +257.6 MB | 644.4 ms (KL 0.65) | **203.5 ms** (+26.2 MB, KL **0.49**) | **22.5×** | 4/5 | 13.76 MB / 178.84 MB |
| **32K** (`32,453` tok) | 16,087.2 ms (+2,062.8 MB) | **+517.9 MB (4.0×↓)** | 3,533.4 ms (KL 1.76) | **285.1 ms** (**+25.7 MB**, KL **0.62**) | **56.4×** | **5/5** | **27.85 MB** / 361.94 MB |

At **`32K`** on a free 15 GB Tesla T4, streaming KVA 75% commits all `32,453` tokens in `O(chunk_size)` host RAM using **4.0× less cold VRAM** than Full-KV, and **Layer-Selective Warm Fork-on-Query (`25%` critical layers, `KV -52%`)** runs **`56.4×` faster than Full-KV** (`16,087 → 285 ms`), **`12.4×` faster than uniform `fork_k8`** (`3,533 → 285 ms`), uses **`80.3×` less dynamic VRAM** (`+25.7 MB` vs `+2,062.8 MB`), recovers **`5/5` exact needles**, and cuts KL **`2.8×`** vs uniform (`1.76 → 0.62`). Reproduce with [`scripts/run_colab_msa2_32k_eval.py`](scripts/run_colab_msa2_32k_eval.py).

- **CUDA Tier 2 KV Codec A/B on Tesla T4 ([`scripts/run_colab_kv_codec_32k_eval.py`](scripts/run_colab_kv_codec_32k_eval.py), `block_size=64`, native C11 ABI v1.1, `0` Zero-Breaker violations, SHA-256 bit-identical weights):**
  - **`Qwen/Qwen3-1.7B`** *(28L QK-Norm, `D=128`, post-`</think>` answer tokens, Layer-Tiered `fork_k8`)*:
    - **`k8v4_fwht_v`** (`66.28 MB` vs `68.25 MB` `k8v4`) cut `V_MSE` **14.5%** (`0.6894 → 0.5892`) and slashed Tiered `fork_k8` AnsKL **23.5%** (`0.00659 → 0.00504`, `3/3` needles, `1.00` Top-1).
    - **`k4v4_kvlinc`** (`45.28 MB`, **`-33.7%` SSD vs `k8v4`**, `3.71×` vs BF16) beat Hadamard-K `k4v4_fwht_lut` by **`10.8×` lower `K_MSE`** (`0.02284` vs `0.24750`), **`56.5×` lower `AllKL`** (`0.00034` vs `0.01922`, matching 8-bit `k8v4`'s `0.00024`), and **`2.8×` faster C11 decode** (`19.5 ms` vs `53.7 ms`), with `3/3` needles and `1.00` Top-1.
  - **`Qwen/Qwen2.5-1.5B-Instruct` at `32K` (`32,453` tok, 5 needles, KVA 75% → Warm Tiered `fork_k8`, Full-KV = `15,180.6 ms` / `+2,070.5 MB`):**
    - `k8v4`: `363.32 MB` SSD, `13.98 MB` Tier 0 VRAM, **`251.5 ms` warm TTFT (`60.4×` faster than Full-KV, `+35.7 MB` = `58.0×` less VRAM)**, `5/5` needles, `Top1=True`, `KL=0.8069`.
    - `k8v4_fwht_v` *(default)*: `352.85 MB` SSD, `13.98 MB` Tier 0 VRAM, **`298.6 ms` warm TTFT (`50.8×` faster, `+35.7 MB`)**, `5/5` needles, `Top1=True`, `Cos=0.8590`.
    - **`k4v4_kvlinc`**: **`241.06 MB` SSD (`-33.7%` / `-122.3 MB` vs `k8v4`)**, `13.98 MB` Tier 0 VRAM (**`148×` smaller than Full-KV**), **`320.8 ms` warm TTFT (`47.3×` faster, `+35.7 MB`, `KV -52.5%`)**, **`5/5` exact needles**, `0` `hit_max_tokens`, `Top1=True`, `KL=0.9484`, fastest Cold KVA 75% (`20.1 s`, `+527.5 MB`).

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
| [`csrc/photon2_core.c`](csrc/photon2_core.c) | Zero-dependency C11 kernels (`k8v4`, Signed-FWHT + 4-bit Lloyd-Max LUT, per-channel 4-bit K, Pre-RoPE, Zero-Breaker Semigroup, 64-bit hash) |
| [`cpp/`](cpp/LLAMA_CPP_INTEGRATION.md) | Zero-dependency C++17 `llama.cpp` / GGML hook (`KvCodec`: `K8V4`, `K8V4_FWHT_V`, `K4V4_KVLINC`, `K4V4_FWHT_LUT`), Zero-Python Byte-Engram scorer, upstream patch & apply script, 13 test suites, and an end-to-end GGUF check |
| [`src/photon2/recurrent.py`](src/photon2/recurrent.py) | Native Gated DeltaNet / `Qwen3_5GatedDeltaNet` hooks with seekable `(conv_state, recurrent_state)` NVMe milestones |
| [`notebooks/photon2_colab_32k_eval.ipynb`](notebooks/photon2_colab_32k_eval.ipynb) | Turnkey Google Colab T4/L4/A100 notebook (`Gemma 3`, `SmolLM3`, `Qwen3`, `8K–128K` scaling) |
| [`src/photon2/prefix_compiler.py`](src/photon2/prefix_compiler.py) | 4-Zone Prefix Compiler (`canonical` + `chatml`), Cache-Bust Auditor, Append-Only Ledger |
| [`src/photon2/byte_engram.py`](src/photon2/byte_engram.py) | O(1)-forkable 64-bit UTF-8 Byte-Engram Index (2-hop bridge, proximity synergy, rescue) |
| [`src/photon2/k8v4.py`](src/photon2/k8v4.py) | Tier 2 KV codecs (`k8v4`, Signed-FWHT `k8v4_fwht_v`, `k4v4_kvlinc`, `k4v4_fwht_lut`), Pre-RoPE rotation, AES-256-GCM NVMe store |
| [`src/photon2/semigroup.py`](src/photon2/semigroup.py) | Mass-conserving & Exact Log-Sum-Exp Semigroup Compactor, Unbalanced FPS L2 K-Means, Causal Welford DC, Zero-Breaker Guard |
| [`src/photon2/radix_cache.py`](src/photon2/radix_cache.py) | 3-Tier Implicit Radix Prefix Cache, Sink Pinning, Boundary Guard, Fork-on-Query & Layer-Tiered Scratchpads |
| [`src/photon2/torch_engine.py`](src/photon2/torch_engine.py) | Frozen PyTorch/HF attention hook (Llama, Qwen2.5, Qwen3 QK-norm, Gemma 3 SWA, SmolLM3 NoPE, layer profiler, O(1) decode) |
| [`src/photon2/backends.py`](src/photon2/backends.py) | `.photon` v2 Manifest, Local PHOTON, Gemini 4 Interactions, OpenAI/MLX-compatible passthrough |
| [`src/photon2/router.py`](src/photon2/router.py) | Hybrid Router (`< 2,050` local deflection, Prime-Then-Parallel fan-out, privacy guard, escalation) |
| [`src/photon2/server.py`](src/photon2/server.py) & [`dashboard.py`](src/photon2/dashboard.py) | Zero-dependency HTTP/SSE Gateway and Live Telemetry Web Dashboard |
| [`scripts/eval_pretrained_hf.py`](scripts/eval_pretrained_hf.py), [`eval_kv_codec_ab.py`](scripts/eval_kv_codec_ab.py) & [`eval_mlx_proxy.py`](scripts/eval_mlx_proxy.py) | Reproducible pretrained HuggingFace, Tier 2 KV codec A/B, and MLX proxy evaluation scripts |
| [`docs/nefon_comparison.md`](docs/nefon_comparison.md) & [`scripts/run_colab_nefon_eval.py`](scripts/run_colab_nefon_eval.py) | Nefon (an unrelated project with a prefill adapter also called PHOTON) measured on an A100 against its model card |

## License & Intellectual Property Notice

This repository's original source code is licensed under the **Apache License 2.0** ([`LICENSE`](LICENSE)).

> **Important IP Notice for Enterprise / Commercial Users:** See [`NOTICE`](NOTICE). Apache-2.0 applies only to `photon2`'s own code and grants **no license to third-party patents** (including any patent rights associated with Fujitsu's PHOTON research, `arXiv:2512.20687`). Community PHOTON reconstructions (`kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver`, `Altena-Works/Lux`) are published under **Noncommercial No-Fee** licenses. Enterprise users should review applicable IP and patent scope with legal counsel before commercial deployment.
