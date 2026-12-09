# Nefon on an A100, measured against its model card

[Nefon](https://github.com/catonooka/nefon) (MIT) is a C++20/CUDA server for `Qwen4-35B-A3B` EXL3 4bpw on one GPU. It has two optional adapters:

- **PHOTON v3**, a trained adapter that compresses the prompt 8× while it is read (prefill). Despite the name it is unrelated to photon2: no shared code or method.
- **DFly2**, a 130M-parameter drafter for speculative decoding.

We ran it on Google Colab to check the numbers on its [model card](https://huggingface.co/catonooka/Qwen4-35B-A3B-Heretic-EXL3-4bpw-HyperFold) and to see how its PHOTON compares with photon2. The script, [`scripts/run_colab_nefon_eval.py`](../scripts/run_colab_nefon_eval.py), drives Nefon's own server binary over its OpenAI-compatible HTTP API; no Nefon code is copied into this repository. Every number below is in [`docs/data/nefon_a100_results.jsonl`](data/nefon_a100_results.jsonl).

## Setup

- **Nefon** at commit `19af3c8`, built from source for `sm_80`. That is not one of its listed targets (`sm_86`, `sm_89`, `sm_120`), but it compiled with 2 warnings and ran without errors.
- **Model** [`catonooka/Qwen4-35B-A3B-Heretic-Abliterated-EXL3-4.0bpw`](https://huggingface.co/catonooka/Qwen4-35B-A3B-Heretic-Abliterated-EXL3-4.0bpw). The adapters' SHA-256 match the model card.
- **GPU** A100-SXM4 40 GB on Colab, CUDA 13.0, 83 GiB host RAM. Server flags: `--vram-arena-mib 30720` (Nefon's 32 GB setting), prefix ring on.
- **Requests** greedy (`temperature 0`, `seed 1`), thinking off, one request per cell.
- **Runs** run 1 (2026-12-09): 16K–128K, all three configurations. Run 2 (2026-12-09 to 12-10): 256K–1M and the 30-passkey test, plain and PHOTON only.
- **Not the card's GPU.** The model card measures a 24 GB RTX 3090, which Colab does not offer, and Colab never had a G4 (RTX PRO 6000, the 5090's architecture) free. Absolute speeds are therefore not comparable; the speedup ratios are.

## Reading the prompt (prefill)

The test prompt is a synthetic maintenance log with 6 passkeys spread from 5% to 95% of it, then a question asking for all 6. Tokens per second, first read:

| Prompt | Plain | With PHOTON | Speedup | Model card (RTX 3090) |
| ---: | ---: | ---: | ---: | :--- |
| 16K | 6,645 (2.42 s) | 16,186 (0.99 s) | 2.4× | ~8.7K tok/s, 2.5× |
| 32K | 6,566 (4.88 s) | 20,441 (1.57 s) | 3.1× | ~10.8K tok/s, 3.2× |
| 64K | 6,402 (9.97 s) | 25,098 (2.54 s) | 3.9× | – |
| 128K | 6,082 (20.99 s) | 28,387 (4.50 s) | 4.7× | ~14.0K tok/s, 4.2× |
| 256K | 5,408 (47.07 s) | 28,166 (9.04 s) | 5.2× | – |
| 512K | 4,056 (125.56 s) | 23,499 (21.67 s) | 5.8× | – |

- **Speedups:** PHOTON's speedups match the card's within 0.5× and keep growing with prompt length.
- **DFly2** doesn't change prefill speed: 6,626, 6,566, 6,397 and 6,071 tok/s from 16K to 128K.

## Recall

- **6 passkeys:** all 6 found at every size from 16K to 512K, in every configuration tested, matching the card's 6/6 at 128K. Plain Nefon gets 6 of 6 too, so this test does not show what PHOTON's compression loses.
- **30 passkeys asked for at once:** this test does show it. One document per size:

| Prompt | Plain | With PHOTON |
| ---: | :--- | :--- |
| 32K | 30 / 30 | 7 / 30: it listed 7 lockers, all correct, then stopped |
| 128K | 30 / 30 | 27 / 30: it listed 30 lockers, 27 of them right |

KL against the full prompt (the card gives 0.11–0.17 at 16K) was not measured.

## Sending the same prompt again

Without PHOTON, Nefon's prefix cache serves a repeated prompt. With PHOTON on, no tokens are reused (`prefix_cached_tokens` is 0), so a repeat costs a full read again. Time to the first token, second send:

| Prompt | Plain | DFly2 | PHOTON |
| ---: | ---: | ---: | ---: |
| 16K | 290 ms (14,336 cached) | 290 ms | 989 ms |
| 32K | 296 ms (30,720 cached) | 302 ms | 1,570 ms |
| 64K | 165 ms (63,488 cached) | 160 ms | 2,540 ms |
| 128K | 293 ms (126,976 cached) | 274 ms | 4,504 ms |
| 256K | 410 ms (253,952 cached) | – | 9,064 ms |
| 512K | 1,047 ms (507,904 cached) | – | 21,639 ms |

## Generating text

**Short prompts, up to 512 tokens out (tokens per second):**

| Prompt | Plain | DFly2 | PHOTON |
| :--- | ---: | ---: | ---: |
| Code | 161.7 | 260.5 (1.61×, 1.49 accepted per step) | 161.2 |
| Prose | 162.1 | 160.7 (0.99×, 0.39 accepted) | 162.0 |
| Explanation | 161.9 | 198.9 (1.23×, 0.90 accepted) | 161.9 |

All three configurations gave the same token counts (512, 490, 512) and the same first 160 characters. The full texts were not compared.

**After a long prompt** (the ~72-token passkey answer, from the server's request log), in tokens per second:

| Prompt | Plain | DFly2 | PHOTON |
| ---: | ---: | ---: | ---: |
| 16K | 145.3 | 177.9 | 88.9 |
| 128K | 122.7 | 139.6 | 80.0 |
| 256K | 103.9 | – | 71.2 |
| 512K | 79.8 | – | 57.1 |

## Context length

- **What the server reports:** with the 30 GiB arena on the 40 GB A100 (31,230 MiB in use, 17,634 MiB of it weights), the maximum context is 1,134,848 tokens plain, 1,124,352 with DFly2 and 1,121,792 with PHOTON. The card gives 454K on a 24 GB RTX 3090.
- **512K-token prompts** worked in both modes.
- **A 995,011-token prompt** returned no reply within the client's 30-minute limit in either mode. For PHOTON, the server's log shows the request was processed with a 66.8 s prefill and 72 tokens at 40.6 tok/s, so the time went somewhere other than the prefill; we did not find where.

## Not measured

- Throughput on an RTX 3090, 4090 or 5090.
- KL against the full prompt.
- Host-memory spillover (`--tier2-kv`; the card gives 2.3M+ tokens with it).
- Nefon's MTP mode.
- Answers at 1M tokens.

## How this relates to photon2

Nefon's PHOTON makes the *first* read of a long prompt cheaper by compressing it with an adapter trained for one model. On this test it lost detail when many facts had to be recalled at once, and it turns off prefix reuse. photon2 works on the other side: it keeps a prompt's KV cache and makes reusing it cheap in memory. For example, its `llama.cpp` patch restores a 5,088-token prefix as 358 KV cells; see [`cpp/LLAMA_CPP_INTEGRATION.md`](../cpp/LLAMA_CPP_INTEGRATION.md).
