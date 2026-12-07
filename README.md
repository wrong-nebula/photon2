# photon2 — Implicit PHOTON Cache Engine (IPC-PHOTON v1)

Clean-room, **Apache-2.0** reference specification and engine unifying:

1. **Gemini 4 Implicit Context Caching** — zero-setup prefix reuse, canonical 4-zone static→volatile serialization, `defer_loading` inline tool retrieval, `4,096`-token floor, `2,050`-token trailing recompute window, and `total_cached_tokens` telemetry.
2. **PHOTON Hierarchical KV Compression & Dynamic Raw Restoration** — Zero-Breaker convex-hull Semigroup compaction (`~300×` hot VRAM density), causal Welford DC invariance ($\Delta_{\text{DC}} \equiv 0$), incremental 64-bit Byte-Engram 2-Hop retrieval, asymmetric `k8v4` (`2.46×`) encrypted NVMe cold backing, and Fork-on-Query read-only prefix isolation.
3. **Portable Native C11 ABI & Hybrid Arbitrage Routing** — open C11 hook header ([`include/photon2_cache_abi.h`](include/photon2_cache_abi.h)) for `llama.cpp` / GGML (CUDA, Metal, Vulkan, CPU) plus a Hybrid Router that deflects `< 2,050`-token micro-turns, runs TPM-free local multi-agent fan-out, and escalates frontier synthesis to Gemini 4 at 95% cached input cost.

See [`SPEC.md`](SPEC.md) for the complete 5-layer open specification.

## Quickstart

```bash
# Compile the portable C11 shared library (optional 10x+ acceleration for k8v4/Semigroup)
python3 scripts/build_native.py

# Run the full test suite (pure Python + NumPy + PyTorch + C11 parity + HTTP gateway)
pytest -q

# Run the reproducible 3-suite evaluation harness (Full-KV vs PHOTON2, Naive RAG vs Ledger, C11 speedup)
PYTHONPATH=src python3 -m photon2.cli eval

# Run the end-to-end local + Gemini 4 hybrid implicit caching demo
PYTHONPATH=src python3 -m photon2.cli demo

# Run microbenchmarks (k8v4 2.46x, Zero-Breaker 0% audit, Byte-Engram 128K retrieval)
PYTHONPATH=src python3 -m photon2.cli bench

# Emit a validated .photon v2 open container manifest
PYTHONPATH=src python3 -m photon2.cli manifest --model-id Qwen3.5-4B

# Start the drop-in HTTP gateway + Live Telemetry Dashboard at http://127.0.0.1:8088/
# (Gemini 4 Interactions + OpenAI Chat + SSE + /v1/fanout + /v1/audit + /metrics)
PYTHONPATH=src python3 -m photon2.cli serve --host 127.0.0.1 --port 8088 --torch-mini

# Or front an existing llama-server / Ollama / MLX-LM / vLLM server + live Gemini 4 cloud escalation
PYTHONPATH=src python3 -m photon2.cli serve \
  --local-url http://127.0.0.1:8080/v1 --local-model qwen3.5-4b --live-gemini

# Or wrap any local HuggingFace CausalLM directly with frozen weights + 3-tier Radix Cache
PYTHONPATH=src python3 -m photon2.cli serve --hf-model /path/to/model --hf-device cpu

# Reproduce real pretrained HuggingFace validation on SmolLM2-135M-Instruct (~270 MB, CPU-safe)
PYTHONPATH=src python3 scripts/eval_pretrained_hf.py
```

## Real Pretrained Model Validation (`SmolLM2-135M-Instruct`, CPU)

Measured on unmodified frozen [`HuggingFaceTB/SmolLM2-135M-Instruct`](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct) (`30` layers, `3` KV heads, `head_dim=64`, `bfloat16`, Apple M1 CPU) across a ~1,640-token ChatML operations log with 3 archived needles (`ORION882` straddling BPE blocks `7–8`, `KESTREL19` in block `21`, `VEGA940` in block `33`), AES-256-GCM encrypted Tier 2 `k8v4` SSD backing, Block-0 attention-sink pinning, and right-neighbor continuation guard:

| Arm | Block Recall | Logit Cosine | KL (nats) | Top-1 Match | Greedy Tok Agr. | Needle Answer | Warm TTFT (ms) | Prefix Skipped | Zero-Breaker |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `full_kv_exact` (unmodified HF) | 1.00 | 1.00000 | 0.0000 | 1.00 | 1.00 | 3/3 (100%) | 14,315.5 | 0.0% | — |
| `compressed_only` (`top_k=0`) | 0.00 | 0.99207 | 1.2259 | 0.00 | 0.02 | 0/3 (0%) | 935.2 | 91.8% | 0 / 23,040 |
| `photon2_fork_on_query_k4` | **1.00** | **0.99831** | **0.4943** | **1.00** | **0.92** | 2/3 (67%) | **892.2 (16.0×)** | **91.8%** | **0 / 23,040** |
| `photon2_fork_on_query_k8` | **1.00** | **0.99920** | **0.0666** | **1.00** | **0.92** | 2/3 (67%) | **1,541.7 (9.3×)** | **91.8%** | **0 / 23,040** |

- **Encrypted `k8v4` full-restore parity** (`all_k8v4` vs unmodified `bfloat16` Full-KV): `cos = 0.999976`, `KL = 0.000934 nats`, `Top-1 = 100%`.
- **Weight preservation:** SHA-256 bit-identical before `attach_photon2` and after `detach_photon2` (`0` mutated parameters across all 272 `bfloat16` tensors).

## Live Web Telemetry Dashboard

When running `photon2 serve`, open **`http://127.0.0.1:8088/`** (or `/dashboard`) in a browser for a zero-dependency live operations console polling `/v1/cache/stats` every 2 seconds:
- Real-time KPI cards (Cache Hit Rate, Local Deflections, Cloud Escalations, TPM Saved Locally, Estimated USD Saved)
- 3-Tier Storage Residency table (VRAM Semigroup / RAM Hot / AES-256-GCM NVMe `k8v4` SSD + reloaded nodes)
- Rolling 25-request live audit feed & interactive Cache-Bust Auditor (`POST /v1/audit`)

## Layout

| Path | Role |
| :--- | :--- |
| [`SPEC.md`](SPEC.md) | Formal IPC-PHOTON v1 open specification |
| [`include/photon2_cache_abi.h`](include/photon2_cache_abi.h) | Portable C11 ABI for `llama.cpp` / GGML / Rust backends |
| [`csrc/photon2_core.c`](csrc/photon2_core.c) | Zero-dependency portable C11 kernels (`k8v4`, Pre-RoPE, Zero-Breaker Semigroup, 64-bit hash) |
| [`src/photon2/native.py`](src/photon2/native.py) | Optional Python `ctypes` bridge to `_libphoton2.{dylib,so,dll}` with graceful NumPy fallback |
| [`src/photon2/eval_harness.py`](src/photon2/eval_harness.py) | Reproducible 3-suite evaluation harness (`photon2 eval`) |
| [`scripts/eval_pretrained_hf.py`](scripts/eval_pretrained_hf.py) | Real pretrained HuggingFace CausalLM validation script (`SmolLM2-135M-Instruct` / Qwen / Llama) |
| [`src/photon2/prefix_compiler.py`](src/photon2/prefix_compiler.py) | Canonical 4-Zone Prefix Compiler (`canonical` + `chatml`), Cache-Bust Auditor, Append-Only Evidence Ledger, Left-Aligned Chunker |
| [`src/photon2/byte_engram.py`](src/photon2/byte_engram.py) | O(1)-forkable 64-bit UTF-8 Byte-Engram Index, 2-Hop Bridge, Proximity Synergy, Uncovered-Term Rescue |
| [`src/photon2/k8v4.py`](src/photon2/k8v4.py) | Asymmetric INT8-Key / Packed-INT4-Value codec, Pre-RoPE rotation, AES-256-GCM NVMe Cold Store |
| [`src/photon2/semigroup.py`](src/photon2/semigroup.py) | Mass-conserving Semigroup Compactor, Causal Welford DC, Convex-Hull Zero-Breaker Guard, Inclusion-Exclusion |
| [`src/photon2/radix_cache.py`](src/photon2/radix_cache.py) | 3-Tier Implicit Radix Prefix Cache (VRAM → RAM → NVMe), Attention-Sink Pinning, Seekable Milestones, Fork-on-Query Scratchpad |
| [`src/photon2/torch_engine.py`](src/photon2/torch_engine.py) | Clean-room non-destructive PyTorch Attention & KV Hook (`attach_photon2` / `detach_photon2`, `transformers 5.x` RoPE, real joint SDPA) |
| [`src/photon2/backends.py`](src/photon2/backends.py) | `.photon` v2 Manifest, `LocalPHOTONBackend`, `Gemini4InteractionsBackend` (SDK + stdlib HTTPS REST + simulator), `OpenAICompatLocalBackend` |
| [`src/photon2/router.py`](src/photon2/router.py) | `HybridPHOTONRouter` (`< 2,050` snap-back deflection, Prime-Then-Parallel fan-out, privacy guard, confidence escalation) |
| [`src/photon2/server.py`](src/photon2/server.py) | Zero-dependency HTTP Gateway (`/`, `/v1beta/interactions`, `/v1/chat/completions`, `/v1/fanout`, `/v1/audit`, `/metrics`) |
| [`src/photon2/dashboard.py`](src/photon2/dashboard.py) | Zero-dependency single-page live telemetry web dashboard served at `GET /` |

## License & Intellectual Property Notice

This repository's original source code is licensed under the **Apache License 2.0** ([`LICENSE`](LICENSE)).

> **Important IP Notice for Enterprise / Commercial Users:** See [`NOTICE`](NOTICE). Apache-2.0 applies only to `photon2`'s own code and grants **no license to third-party patents** (including any patent rights associated with Fujitsu's PHOTON research, `arXiv:2512.20687`). Community PHOTON reconstructions (`kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver`, `Altena-Works/Lux`) are published under **Noncommercial No-Fee** licenses. Enterprise users should review applicable IP and patent scope with legal counsel before commercial deployment.
