#!/usr/bin/env python3
"""Headless Google Colab CUDA benchmark for Tier 2 KV Codecs (ABI v1.1) at 1.6K & 32K.

Runs two verification suites on unmodified frozen weights (CUDA fp16/bf16 + native C11 v1.1):
  - Suite 1: Qwen/Qwen3-1.7B (28L QK-Norm, D=128, block_size=64, true post-</think> answer tokens)
             4-way codec A/B (`k8v4`, `k8v4_fwht_v`, `k4v4_fwht_lut`, `k4v4_kvlinc`) on
             direct KV fidelity, isolated `all_restore`, and Layer-Tiered `fork_k8` (25% crit, nc=1).
  - Suite 2: Qwen/Qwen2.5-1.5B-Instruct at 32K (~32,453 tokens, 5 planted needles, block_size=64)
             Head-to-head `k8v4` vs `k8v4_fwht_v` vs `k4v4_kvlinc` with streaming KVA 75% cold
             commit and Warm Layer-Selective Tiered `fork_k8`: measures exact 32K SSD bytes,
             cold/warm dynamic VRAM, speedup vs Full-KV, 5/5 needle recovery, q0 KL, & Zero-Breaker.

Usage:
    colab --config /tmp/photon2-colab.json run --gpu T4 --timeout 600 -s photon2-codec32k scripts/run_colab_kv_codec_32k_eval.py
"""

from __future__ import annotations

from dataclasses import replace
import gc
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from typing import Any


def _sync() -> None:
    import torch

    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _reset_vram() -> None:
    import torch

    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def _peak_vram_mb() -> float:
    import torch

    if torch.cuda.is_available():
        torch.cuda.synchronize()
        return round(torch.cuda.max_memory_allocated() / (1024.0**2), 2)
    return 0.0


def _cur_vram_mb() -> float:
    import torch

    if torch.cuda.is_available():
        torch.cuda.synchronize()
        return round(torch.cuda.memory_allocated() / (1024.0**2), 2)
    return 0.0


def _build_scaled_doc(tokenizer: Any, target_tokens: int) -> tuple[Any, list[tuple[str, str]]]:
    from photon2.types import DocumentRef

    needles = [
        (0.12, "CRITICAL RECORD — Geneva vault cipher is ORION882.", "What is the Geneva vault cipher? Reply with only the exact code.", "ORION882"),
        (0.30, "CRITICAL RECORD — Cryo manifold valve code at 14 bar is KESTREL19.", "What is the cryo manifold valve code at 14 bar? Reply with only the exact code.", "KESTREL19"),
        (0.50, "CRITICAL RECORD — Satellite relay frequency designation is VEGA940.", "What is the satellite relay frequency designation? Reply with only the exact code.", "VEGA940"),
        (0.68, "CRITICAL RECORD — Reactor coolant purge token is HELIOS77.", "What is the reactor coolant purge token? Reply with only the exact code.", "HELIOS77"),
        (0.84, "CRITICAL RECORD — Orbital docking override key is LYRA512.", "What is the orbital docking override key? Reply with only the exact code.", "LYRA512"),
    ]
    sample_line = (
        "Log entry 0001: Telemetry cluster node-3 operates under standard SLA profile Tier-2 "
        "with steady thermal margin 42 C and nominal packet pacing 14 ms.\n"
    )
    toks_per_line = max(1, len(tokenizer.encode(sample_line)))
    n_lines = max(40, int((target_tokens - 260) / toks_per_line))
    lines = [
        (
            f"Log entry {i:04d}: Telemetry cluster node-{(i % 7) + 1} operates under "
            f"standard SLA profile Tier-{(i % 3) + 1} with steady thermal margin {38 + (i % 9)} C "
            f"and nominal packet pacing {12 + (i % 5)} ms."
        )
        for i in range(1, n_lines + 1)
    ]
    for frac, text, _, _ in needles:
        idx = max(2, min(n_lines - 3, int(n_lines * frac)))
        lines[idx] = f"Log entry {idx + 1:04d}: {text}"
    doc = DocumentRef(doc_id=f"scaled_ops_{target_tokens}", text="\n".join(lines))
    queries = [(q, code) for _, _, q, code in needles]
    return doc, queries


def _find_needle_blocks(compiled: Any, code: str) -> set[int]:
    concat = ""
    spans: list[tuple[int, int, int]] = []
    for b in compiled.left_aligned_blocks:
        s = len(concat)
        concat += b.text
        spans.append((s, len(concat), b.block_index))
    p = concat.find(code)
    if p < 0:
        return set()
    return {bi for s, e, bi in spans if e > p and s < p + len(code)}


def main() -> None:
    os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)

    repo_dir = Path("/content/photon2")
    if not repo_dir.exists():
        subprocess.run(
            ["git", "clone", "--depth", "1", "https://github.com/wrong-nebula/photon2.git", str(repo_dir)],
            check=True,
        )
    else:
        subprocess.run(["git", "-C", str(repo_dir), "fetch", "--depth", "1", "origin", "main"], check=True)
        subprocess.run(["git", "-C", str(repo_dir), "reset", "--hard", "origin/main"], check=True)

    os.chdir(repo_dir)
    git_sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()

    subprocess.run(
        [
            sys.executable, "-m", "pip", "install", "-q", "-e", ".[crypto]",
            "transformers>=4.53.0", "accelerate>=1.0.0", "safetensors>=0.4.3", "pytest>=8.0",
        ],
        check=True,
    )
    subprocess.run([sys.executable, "scripts/build_native.py"], check=True)
    importlib.invalidate_caches()
    sys.path.insert(0, str(repo_dir / "src"))
    sys.setrecursionlimit(max(sys.getrecursionlimit(), 10000))

    import numpy as np
    import torch
    import torch.nn.functional as F
    import transformers
    from photon2.k8v4 import VALID_KV_CODECS, cap_omp_threads_to_cgroup, dequantize_k8v4, quantize_k8v4
    import photon2.native as p2_native
    from photon2.prefix_compiler import CanonicalPrefixCompiler
    from photon2.radix_cache import ImplicitRadixCache
    from photon2.torch_engine import (
        Photon2TorchEngine,
        _ActiveExecutionContext,
        compute_model_weight_fingerprint,
        load_hf_photon_engine,
    )
    from photon2.types import ModelConfig, RoPELayout
    from scripts.eval_pretrained_hf import _build_handbook_and_needles

    omp_cap = cap_omp_threads_to_cgroup()
    assert p2_native.native_codec_v2_available(), "C11 ABI v1.1 native library failed to load"

    has_cuda = torch.cuda.is_available()
    device = "cuda" if has_cuda else "cpu"
    gpu_name = torch.cuda.get_device_name(0) if has_cuda else "cpu"
    vram_gb = round(torch.cuda.get_device_properties(0).total_memory / (1024.0**3), 2) if has_cuda else 0.0
    cc = torch.cuda.get_device_capability(0) if has_cuda else (0, 0)
    dtype = torch.bfloat16 if (has_cuda and cc[0] >= 8 and torch.cuda.is_bf16_supported()) else (torch.float16 if has_cuda else torch.float32)

    results: dict[str, Any] = {
        "env": {
            "git_sha": git_sha,
            "gpu": gpu_name,
            "vram_gb": vram_gb,
            "dtype": str(dtype),
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "transformers": transformers.__version__,
            "native_c11_v2": p2_native.native_codec_v2_available(),
            "cgroup_omp_cap": omp_cap,
        },
        "suite1_qwen3_1_7b_codecs": {},
        "suite2_qwen2_5_1_5b_32k_codecs": {},
    }
    print(f"[env] {results['env']}", flush=True)

    # =========================================================================
    # SUITE 1: Qwen/Qwen3-1.7B (28L QK-Norm, D=128) — 4-Way Tier 2 Codec A/B
    # =========================================================================
    print("\n================ SUITE 1: Qwen/Qwen3-1.7B (28L, D=128, block_size=64) 4-Way Codec A/B ================", flush=True)
    doc1, queries1 = _build_handbook_and_needles()
    with tempfile.TemporaryDirectory() as td:
        eng, tok = load_hf_photon_engine(
            "Qwen/Qwen3-1.7B", device=device, torch_dtype=dtype,
            ssd_cache_dir=Path(td) / "probe1", min_prefix_tokens=512, trailing_window=128,
        )
        model = eng.model
        L, H, D = eng.handle.n_layers, eng.handle.n_kv_heads, eng.handle.head_dim
        fp_before = eng.handle.weight_fingerprint
        eos_id = getattr(tok._tok, "eos_token_id", None)
        stop_ids = (int(eos_id),) if eos_id is not None else ()

        compiler = CanonicalPrefixCompiler(tokenizer=tok, block_size=64, min_prefix_tokens=512, trailing_window=128, prompt_format="chatml")
        sys_p = "You are a precise engineering log assistant. Reply directly with exact codes."
        compiled_qs = [
            compiler.compile(config=ModelConfig(model="Qwen/Qwen3-1.7B"), system_instruction=sys_p, user_query=f"{q} /no_think", documents=[doc1])
            for q, _ in queries1
        ]
        think_prefix = tuple(tok.encode("<think>\n\n</think>\n\n"))
        eval_qs = [replace(c, all_tokens=tuple(c.all_tokens) + think_prefix) for c in compiled_qs]

        # Direct real-KV fidelity capture on Qwen3-1.7B (D=128, T=64)
        with torch.no_grad():
            ids0 = torch.tensor([list(compiled_qs[0].all_tokens)], dtype=torch.long, device=device)
            ctx_cap = _ActiveExecutionContext(position_offset=0, bg_gate=0.0, rope_layout=RoPELayout.POST_ROPE, capture_kv=True)
            eng.handle.set_context(ctx_cap)
            try:
                eng._call_model(ids0, position_offset=0)
            finally:
                eng.handle.set_context(None)
        k_all = np.concatenate([ctx_cap.capture_kv_by_layer[l][0] for l in range(L)], axis=0)
        v_all = np.concatenate([ctx_cap.capture_kv_by_layer[l][1] for l in range(L)], axis=0)
        n_blks = k_all.shape[1] // 64
        direct_blocks = [
            (np.ascontiguousarray(k_all[:, b * 64 : (b + 1) * 64, :]), np.ascontiguousarray(v_all[:, b * 64 : (b + 1) * 64, :]))
            for b in range(n_blks)
        ]
        del k_all, v_all, ctx_cap
        direct_s1: dict[str, Any] = {}
        for codec in VALID_KV_CODECS:
            q0 = quantize_k8v4(direct_blocks[0][0], direct_blocks[0][1], group_size=32, codec=codec)
            _ = dequantize_k8v4(q0)
            tq = time.perf_counter()
            qbs = [quantize_k8v4(kb, vb, group_size=32, codec=codec) for kb, vb in direct_blocks]
            q_ms = (time.perf_counter() - tq) * 1000.0 / max(1, len(direct_blocks))
            td0 = time.perf_counter()
            rbs = [dequantize_k8v4(qb) for qb in qbs]
            d_ms = (time.perf_counter() - td0) * 1000.0 / max(1, len(direct_blocks))
            km = float(np.mean([np.mean((kb - kr) ** 2) for (kb, _), (kr, _) in zip(direct_blocks, rbs)]))
            vm = float(np.mean([np.mean((vb - vr) ** 2) for (_, vb), (_, vr) in zip(direct_blocks, rbs)]))
            kc = float(np.mean([np.sum(kb * kr) / (np.linalg.norm(kb) * np.linalg.norm(kr) + 1e-12) for (kb, _), (kr, _) in zip(direct_blocks, rbs)]))
            vc = float(np.mean([np.sum(vb * vr) / (np.linalg.norm(vb) * np.linalg.norm(vr) + 1e-12) for (_, vb), (_, vr) in zip(direct_blocks, rbs)]))
            tot_b = sum(qb.nbytes for qb in qbs)
            bf_b = sum(qb.bf16_equiv_bytes for qb in qbs)
            direct_s1[codec] = {
                "ratio": round(bf_b / float(max(1, tot_b)), 3),
                "k_cos": round(kc, 6), "v_cos": round(vc, 6),
                "k_mse": round(km, 6), "v_mse": round(vm, 6),
                "c11_q_ms": round(q_ms, 2), "c11_d_ms": round(d_ms, 2),
            }
            print(f"  [Direct {codec:<13}] {direct_s1[codec]['ratio']:.2f}x | K_cos={kc:.5f} K_MSE={km:.5f} | V_cos={vc:.5f} V_MSE={vm:.5f} | Q={q_ms:.2f}ms D={d_ms:.2f}ms", flush=True)
        del direct_blocks
        eng.detach()

        # Full-KV reference
        refs = []
        full_ttfts = []
        with torch.no_grad():
            _ = model(input_ids=torch.tensor([list(eval_qs[0].all_tokens)], dtype=torch.long, device=device), use_cache=False, logits_to_keep=1)
            for c in eval_qs:
                ids = torch.tensor([list(c.all_tokens)], dtype=torch.long, device=device)
                _sync(); t0 = time.perf_counter()
                out = model(input_ids=ids, use_cache=False, logits_to_keep=1).logits[0, -1].float().cpu()
                _sync(); full_ttfts.append((time.perf_counter() - t0) * 1000.0)
                refs.append(out)
        print(f"Full-KV exact CUDA TTFT: {np.mean(full_ttfts):.1f} ms", flush=True)

        # Profile critical layers once (reused identically across all 4 codecs)
        s1_rows = []
        for codec in VALID_KV_CODECS:
            with tempfile.TemporaryDirectory() as c_td:
                cache = ImplicitRadixCache(
                    n_kv_heads=L * H, head_dim=D, min_prefix_tokens=512, trailing_window=128,
                    ssd_cache_dir=Path(c_td) / "ssd", encrypt_ssd=True, rope_layout=RoPELayout.POST_ROPE,
                    k8v4_group_size=32, kv_codec=codec,
                )
                pe = Photon2TorchEngine(model, cache, device=device, rope_layout=RoPELayout.POST_ROPE, tokenizer=tok)
                prof = pe.profile_retrieval_layers(compiled_qs[0], top_fraction=0.25, non_critical_top_k=1, max_tokens=1600, install=False, also_calibrate_query_probe=True)
                cold_r = pe.forward_compiled(compiled_qs[0], top_k_evidence=0, audit_breakers=True)
                assert cold_r.zero_breaker_violations == 0
                ssd_mb = round(cache.ssd_store.used_bytes / (1024.0**2), 2)

                # Arm A: all_restore (uniform, top_k=256) — isolates pure codec error
                pe.set_layer_tiering(None)
                pe.forward_compiled(eval_qs[0], top_k_evidence=256, audit_breakers=False)
                all_kls, all_coss, all_t1, all_ndls, all_hm = [], [], [], 0, 0
                for (_, code), c_raw, c_ev, ref in zip(queries1, compiled_qs, eval_qs, refs):
                    r = pe.forward_compiled(c_ev, top_k_evidence=256, audit_breakers=False)
                    cand = r.logits[0, -1].float().cpu()
                    all_coss.append(F.cosine_similarity(ref[None], cand[None]).item())
                    all_kls.append(max(0.0, F.kl_div(F.log_softmax(cand, -1), F.softmax(ref, -1), reduction="sum").item()))
                    all_t1.append(1.0 if int(ref.argmax()) == int(cand.argmax()) else 0.0)
                    d = pe.generate_tokens(c_raw, max_new_tokens=20, temperature=0.0, stop_token_ids=stop_ids, top_k_evidence=256, audit_breakers=False)
                    all_ndls += int(code in d.decoded_text)
                    all_hm += int(d.hit_max_tokens)

                # Arm B: fork_k8 Layer-Selective Tiering (25% crit, nc=1)
                pe.set_layer_tiering(prof.critical_layers, non_critical_top_k=1)
                pe.forward_compiled(eval_qs[0], top_k_evidence=8, audit_breakers=False)
                t_kls, t_coss, t_t1, t_ms, t_red, t_ndls, t_hm = [], [], [], [], [], 0, 0
                for (_, code), c_raw, c_ev, ref in zip(queries1, compiled_qs, eval_qs, refs):
                    r = pe.forward_compiled(c_ev, top_k_evidence=8, audit_breakers=False)
                    cand = r.logits[0, -1].float().cpu()
                    t_coss.append(F.cosine_similarity(ref[None], cand[None]).item())
                    t_kls.append(max(0.0, F.kl_div(F.log_softmax(cand, -1), F.softmax(ref, -1), reduction="sum").item()))
                    t_t1.append(1.0 if int(ref.argmax()) == int(cand.argmax()) else 0.0)
                    t_ms.append(r.telemetry.ttft_ms)
                    t_red.append(r.layer_tier_kv_reduction_pct)
                    d = pe.generate_tokens(c_raw, max_new_tokens=20, temperature=0.0, stop_token_ids=stop_ids, top_k_evidence=8, audit_breakers=False)
                    t_ndls += int(code in d.decoded_text)
                    t_hm += int(d.hit_max_tokens)

                row = {
                    "codec": codec,
                    "ssd_mb": ssd_mb,
                    "all_ans_kl": round(float(np.mean(all_kls)), 5),
                    "all_ans_cos": round(float(np.mean(all_coss)), 5),
                    "all_top1": round(float(np.mean(all_t1)), 2),
                    "all_needles": f"{all_ndls}/3",
                    "all_hit_max": all_hm,
                    "tiered_k8_ans_kl": round(float(np.mean(t_kls)), 5),
                    "tiered_k8_ans_cos": round(float(np.mean(t_coss)), 5),
                    "tiered_k8_top1": round(float(np.mean(t_t1)), 2),
                    "tiered_k8_needles": f"{t_ndls}/3",
                    "tiered_k8_hit_max": t_hm,
                    "tiered_k8_kv_red_pct": round(float(np.mean(t_red)), 1),
                    "tiered_k8_warm_ms": round(float(np.mean(t_ms)), 1),
                    "zb_violations": int(cold_r.zero_breaker_violations),
                }
                s1_rows.append(row)
                print(
                    f"  [{codec:<13}] SSD={ssd_mb:5.2f}MB | AllKL={row['all_ans_kl']:.5f} Cos={row['all_ans_cos']:.5f} Ndl={row['all_needles']} | "
                    f"TieredK8 KL={row['tiered_k8_ans_kl']:.5f} Top1={row['tiered_k8_top1']:.2f} Ndl={row['tiered_k8_needles']} Warm={row['tiered_k8_warm_ms']:.1f}ms | ZB=0",
                    flush=True,
                )
                pe.detach()

        assert compute_model_weight_fingerprint(model) == fp_before
        results["suite1_qwen3_1_7b_codecs"] = {
            "full_kv_ms": round(float(np.mean(full_ttfts)), 1),
            "direct_fidelity": direct_s1,
            "e2e_arms": s1_rows,
        }
        del eng, model
        gc.collect()
        if has_cuda:
            torch.cuda.empty_cache()

    # =========================================================================
    # SUITE 2: Qwen/Qwen2.5-1.5B-Instruct at 32K — k8v4 vs k8v4_fwht_v vs k4v4_kvlinc
    # =========================================================================
    print("\n================ SUITE 2: Qwen/Qwen2.5-1.5B-Instruct 32K Tier 2 Codec A/B (block_size=64) ================", flush=True)
    with tempfile.TemporaryDirectory() as td:
        eng, tok = load_hf_photon_engine(
            "Qwen/Qwen2.5-1.5B-Instruct", device=device, torch_dtype=dtype,
            ssd_cache_dir=Path(td) / "probe2", min_prefix_tokens=512, trailing_window=128,
        )
        model = eng.model
        L, H, D = eng.handle.n_layers, eng.handle.n_kv_heads, eng.handle.head_dim
        fp_before2 = eng.handle.weight_fingerprint
        eos_id = getattr(tok._tok, "eos_token_id", None)
        stop_ids = (int(eos_id),) if eos_id is not None else ()
        eng.detach()
        base_vram = _cur_vram_mb()

        compiler = CanonicalPrefixCompiler(tokenizer=tok, block_size=64, min_prefix_tokens=512, trailing_window=128, prompt_format="chatml")
        sys_p = "You are a precise engineering log assistant. Reply directly with exact codes."
        doc_32k, qs_32k = _build_scaled_doc(tok, 32768)
        comp_qs = [
            compiler.compile(config=ModelConfig(model="Qwen/Qwen2.5-1.5B-Instruct"), system_instruction=sys_p, user_query=q, documents=[doc_32k])
            for q, _ in qs_32k
        ]
        actual_len = comp_qs[0].total_tokens
        print(f"Geometry: L={L}, H_kv={H}, D={D}, base_vram={base_vram:.1f} MB | 32K actual={actual_len} tok, blocks={len(comp_qs[0].left_aligned_blocks)}", flush=True)

        # Full-KV 32K reference
        full_ms: float | None = None
        full_dyn_mb: float | None = None
        full_ref_q0 = None
        try:
            _reset_vram()
            with torch.no_grad():
                ids0 = torch.tensor([list(comp_qs[0].all_tokens)], dtype=torch.long, device=device)
                _sync(); t0 = time.perf_counter()
                full_ref_q0 = model(input_ids=ids0, use_cache=False, logits_to_keep=1).logits[0, -1].float().cpu()
                _sync(); full_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            full_dyn_mb = round(max(0.0, _peak_vram_mb() - base_vram), 1)
            del ids0
            if has_cuda:
                torch.cuda.empty_cache()
        except RuntimeError as exc:
            print(f"  Full-KV OOM at {actual_len} tok: {exc}", flush=True)
            if has_cuda:
                torch.cuda.empty_cache()
        print(f"  Full-KV 32K exact: TTFT={full_ms} ms, dyn_vram=+{full_dyn_mb} MB", flush=True)

        s2_rows = []
        for codec in ("k8v4", "k8v4_fwht_v", "k4v4_kvlinc"):
            with tempfile.TemporaryDirectory() as c_td:
                cache_s = ImplicitRadixCache(
                    n_kv_heads=L * H, head_dim=D, min_prefix_tokens=512, trailing_window=128,
                    ssd_cache_dir=Path(c_td) / "ssd", encrypt_ssd=True, rope_layout=RoPELayout.POST_ROPE,
                    k8v4_group_size=32, kv_codec=codec,
                )
                pe = Photon2TorchEngine(model, cache_s, device=device, rope_layout=RoPELayout.POST_ROPE, tokenizer=tok)
                prof = pe.profile_retrieval_layers(comp_qs[0], top_fraction=0.25, non_critical_top_k=1, max_tokens=1024, install=False)

                _reset_vram()
                t_cold0 = time.perf_counter()
                cold = pe.forward_compiled(comp_qs[0], top_k_evidence=0, audit_breakers=True, kva_split_ratio=0.75, kva_chunk_size=512)
                cold_ms = round((time.perf_counter() - t_cold0) * 1000.0, 1)
                kva_dyn_mb = round(max(0.0, _peak_vram_mb() - base_vram), 1)
                assert cold.zero_breaker_violations == 0

                pe.set_layer_tiering(prof.critical_layers, non_critical_top_k=1)
                # Warmup 1 pass
                pe.forward_compiled(comp_qs[0], top_k_evidence=8, audit_breakers=False)
                _reset_vram()
                ms_list, red_list, rec_list = [], [], []
                hits, hit_max_cnt = 0, 0
                kl_q0, cos_q0, top1_q0 = None, None, None
                for idx_q, ((_, code), c_q) in enumerate(zip(qs_32k, comp_qs)):
                    nb = _find_needle_blocks(c_q, code)
                    r = pe.forward_compiled(c_q, top_k_evidence=8, audit_breakers=False)
                    ms_list.append(r.telemetry.ttft_ms)
                    red_list.append(r.layer_tier_kv_reduction_pct)
                    rec_list.append(1.0 if nb.issubset(set(r.promoted_block_indices)) else 0.0)
                    if idx_q == 0 and full_ref_q0 is not None:
                        cand = r.logits[0, -1].float().cpu()
                        kl_q0 = round(max(0.0, F.kl_div(F.log_softmax(cand, -1), F.softmax(full_ref_q0, -1), reduction="sum").item()), 4)
                        cos_q0 = round(F.cosine_similarity(full_ref_q0[None], cand[None]).item(), 5)
                        top1_q0 = int(full_ref_q0.argmax()) == int(cand.argmax())
                    d = pe.generate_tokens(c_q, max_new_tokens=16, temperature=0.0, stop_token_ids=stop_ids, top_k_evidence=8, audit_breakers=False)
                    if code in d.decoded_text:
                        hits += 1
                    if d.hit_max_tokens:
                        hit_max_cnt += 1
                warm_dyn_mb = round(max(0.0, _peak_vram_mb() - base_vram), 1)
                tier0_mb = round(cache_s.vram_used_bytes / (1024.0**2), 2)
                ssd_mb = round(cache_s.ssd_store.used_bytes / (1024.0**2), 2)
                warm_ms = round(float(np.mean(ms_list)), 1)
                speedup = round(full_ms / warm_ms, 1) if (full_ms and warm_ms > 0) else None
                row2 = {
                    "codec": codec,
                    "actual_tokens": actual_len,
                    "ssd_mb": ssd_mb,
                    "tier0_vram_mb": tier0_mb,
                    "kva75_cold_ms": cold_ms,
                    "kva75_cold_dyn_vram_mb": kva_dyn_mb,
                    "warm_tiered_ms": warm_ms,
                    "speedup_vs_full": speedup,
                    "warm_dyn_vram_mb": warm_dyn_mb,
                    "kv_red_pct": round(float(np.mean(red_list)), 1),
                    "blk_recall": round(float(np.mean(rec_list)), 2),
                    "needles": f"{hits}/5",
                    "hit_max_tokens": hit_max_cnt,
                    "kl_q0": kl_q0,
                    "cos_q0": cos_q0,
                    "top1_q0": top1_q0,
                    "zb_violations": int(cold.zero_breaker_violations),
                }
                s2_rows.append(row2)
                print(
                    f"  [32K {codec:<11}] SSD={ssd_mb:6.2f}MB | Tier0={tier0_mb:5.2f}MB | ColdKVA={cold_ms:7.1f}ms (+{kva_dyn_mb:.1f}MB) | "
                    f"WarmTiered={warm_ms:5.1f}ms ({speedup}x, +{warm_dyn_mb:.1f}MB) | Ndl={row2['needles']} | KL={kl_q0} Cos={cos_q0} Top1={top1_q0} | ZB=0",
                    flush=True,
                )
                pe.detach()

        assert compute_model_weight_fingerprint(model) == fp_before2
        results["suite2_qwen2_5_1_5b_32k_codecs"] = {
            "actual_tokens": actual_len,
            "full_kv_ms": full_ms,
            "full_kv_dyn_vram_mb": full_dyn_mb,
            "codecs": s2_rows,
        }

    print("\n================ FINAL JSON RESULTS ================", flush=True)
    print(json.dumps(results, indent=2), flush=True)


if __name__ == "__main__":
    main()
