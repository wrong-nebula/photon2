"""Headless Google Colab CUDA benchmark for IPC-PHOTON v1:
- Suite 1: Qwen/Qwen3-1.7B (28L QK-Norm) — #1 Exact LSE Softmax Pool, #2 Layer-Selective Tiering
           (discrete CUDA PCIe H2D savings), and Hybrid Lexical+Semantic Routing on paraphrased queries.
- Suite 2: Qwen/Qwen2.5-1.5B-Instruct — 4K -> 8K -> 16K -> 32K (64K on >=22GB VRAM) streaming KVA 75%
           + Warm Fork-on-Query Uniform vs Layer-Selective Tiering (proving O(chunk) host-RAM fix at 32K+).

Usage:
    colab --config /tmp/photon2-colab.json run --gpu T4 --timeout 600 -s photon2-32k scripts/run_colab_msa2_32k_eval.py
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
    import photon2.native as p2_native
    from photon2.prefix_compiler import CanonicalPrefixCompiler
    from photon2.radix_cache import ImplicitRadixCache
    from photon2.torch_engine import Photon2TorchEngine, compute_model_weight_fingerprint, load_hf_photon_engine
    from photon2.types import ModelConfig, RoPELayout
    from scripts.eval_pretrained_hf import _build_handbook_and_needles

    assert p2_native.native_available(), "C11 native library failed to load"

    # Quick pytest verification on Colab CUDA Linux
    env_pt = os.environ.copy()
    env_pt["PYTHONPATH"] = str(repo_dir / "src")
    pt_res = subprocess.run([sys.executable, "-m", "pytest", "-q"], env=env_pt, capture_output=True, text=True)
    print(f"[setup] pytest: {pt_res.stdout.strip().splitlines()[-1]}", flush=True)
    if pt_res.returncode != 0:
        print(pt_res.stdout, pt_res.stderr, flush=True)
        raise RuntimeError("pytest failed on Colab")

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
            "native_c11": p2_native.native_available(),
        },
        "suite1_qwen3_1_7b": {},
        "suite2_scaling_qwen2_5_1_5b": [],
    }
    print(f"[env] {results['env']}", flush=True)

    # =========================================================================
    # SUITE 1: Qwen/Qwen3-1.7B — #1 Exact LSE + #2 Layer-Selective + Hybrid Sem
    # =========================================================================
    print("\n================ SUITE 1: Qwen/Qwen3-1.7B (#1 LSE + #2 Tiering + Hybrid Semantic) ================", flush=True)
    doc1, queries1 = _build_handbook_and_needles()
    paraphrased1 = [
        ("What secret passcode unlocks the Swiss bank safe? Reply with only the exact code. /no_think", "ORION882"),
        ("What identifier releases the freezing tank overpressure lock? Reply with only the exact code. /no_think", "KESTREL19"),
        ("What radio spectrum name does the orbital communications transponder use? Reply with only the exact code. /no_think", "VEGA940"),
    ]
    with tempfile.TemporaryDirectory() as td:
        eng, tok = load_hf_photon_engine(
            "Qwen/Qwen3-1.7B", device=device, torch_dtype=dtype,
            ssd_cache_dir=Path(td) / "probe", min_prefix_tokens=512, trailing_window=128,
        )
        model = eng.model
        L, H, D = eng.handle.n_layers, eng.handle.n_kv_heads, eng.handle.head_dim
        fp_before = eng.handle.weight_fingerprint
        eos_id = getattr(tok._tok, "eos_token_id", None)
        stop_ids = (int(eos_id),) if eos_id is not None else ()
        eng.detach()

        compiler = CanonicalPrefixCompiler(tokenizer=tok, block_size=32, min_prefix_tokens=512, trailing_window=128, prompt_format="chatml")
        sys_p = "You are a precise engineering log assistant. Reply directly with exact codes."
        compiled_qs = [
            compiler.compile(config=ModelConfig(model="Qwen/Qwen3-1.7B"), system_instruction=sys_p, user_query=f"{q} /no_think", documents=[doc1])
            for q, _ in queries1
        ]
        think_prefix = tuple(tok.encode("<think>\n\n</think>\n\n"))
        eval_qs = [replace(c, all_tokens=tuple(c.all_tokens) + think_prefix) for c in compiled_qs]

        refs = []
        full_ttfts = []
        with torch.no_grad():
            # Warmup Full-KV
            _ = model(input_ids=torch.tensor([list(eval_qs[0].all_tokens)], dtype=torch.long, device=device), use_cache=False, logits_to_keep=1)
            for c in eval_qs:
                ids = torch.tensor([list(c.all_tokens)], dtype=torch.long, device=device)
                _sync(); t0 = time.perf_counter()
                out = model(input_ids=ids, use_cache=False, logits_to_keep=1).logits[0, -1].float().cpu()
                _sync(); full_ttfts.append((time.perf_counter() - t0) * 1000.0)
                refs.append(out)
        print(f"Full-KV warmed CUDA TTFT: {np.mean(full_ttfts):.1f} ms", flush=True)

        suite1_rows = []
        for mode_name, use_probe, use_tier, top_k in (
            ("k0_vnorm", False, False, 0),
            ("k0_lse_probe", True, False, 0),
            ("k8_uniform_vnorm", False, False, 8),
            ("k8_uniform_lse_probe", True, False, 8),
            ("k8_tiered_25pct_nc1_vnorm", False, True, 8),
            ("k8_tiered_25pct_nc1_lse", True, True, 8),
        ):
            cache = ImplicitRadixCache(
                n_kv_heads=L * H, head_dim=D, min_prefix_tokens=512, trailing_window=128,
                ssd_cache_dir=Path(td) / mode_name, encrypt_ssd=True, rope_layout=RoPELayout.POST_ROPE,
                k8v4_group_size=min(32, D),
            )
            pe = Photon2TorchEngine(model, cache, device=device, rope_layout=RoPELayout.POST_ROPE, tokenizer=tok)
            if use_tier:
                pe.profile_retrieval_layers(compiled_qs[0], top_fraction=0.25, non_critical_top_k=1, max_tokens=1600, install=True, also_calibrate_query_probe=use_probe)
            elif use_probe:
                pe.calibrate_query_probe(compiled_qs[0], max_tokens=512)
            # Cold commit + warmup
            cold_r = pe.forward_compiled(compiled_qs[0], top_k_evidence=0, audit_breakers=True)
            assert cold_r.zero_breaker_violations == 0
            pe.forward_compiled(eval_qs[0], top_k_evidence=top_k, audit_breakers=False)

            cos_l, kl_l, top1_l, red_l, ms_l = [], [], [], [], []
            ndl_hits = 0
            for (_, code), c_raw, c_eval, ref in zip(queries1, compiled_qs, eval_qs, refs):
                r = pe.forward_compiled(c_eval, top_k_evidence=top_k, audit_breakers=False)
                cand = r.logits[0, -1].float().cpu()
                cos_l.append(F.cosine_similarity(ref[None], cand[None]).item())
                kl_l.append(max(0.0, F.kl_div(F.log_softmax(cand, -1), F.softmax(ref, -1), reduction="sum").item()))
                top1_l.append(1.0 if int(ref.argmax()) == int(cand.argmax()) else 0.0)
                red_l.append(r.layer_tier_kv_reduction_pct)
                ms_l.append(r.telemetry.ttft_ms)
                if top_k > 0:
                    d = pe.generate_tokens(c_raw, max_new_tokens=20, temperature=0.0, stop_token_ids=stop_ids, top_k_evidence=top_k, audit_breakers=False)
                    if code in d.decoded_text:
                        ndl_hits += 1
            row = {
                "arm": mode_name,
                "kv_red_pct": round(float(np.mean(red_l)), 1),
                "ans_cos": round(float(np.mean(cos_l)), 4),
                "ans_kl": round(float(np.mean(kl_l)), 4),
                "top1": round(float(np.mean(top1_l)), 2),
                "needles": f"{ndl_hits}/3" if top_k > 0 else "0/3",
                "warm_ms": round(float(np.mean(ms_l)), 1),
                "zb_violations": int(cold_r.zero_breaker_violations),
            }
            suite1_rows.append(row)
            print(f"  {mode_name:<26} | KV_Red={row['kv_red_pct']:5.1f}% | Cos={row['ans_cos']:.4f} | AnsKL={row['ans_kl']:7.4f} | Top1={row['top1']:.2f} | Ndl={row['needles']} | Warm={row['warm_ms']:6.1f} ms", flush=True)
            pe.detach()

        # Paraphrased semantic routing check on Qwen3-1.7B
        p_compiled = [
            compiler.compile(config=ModelConfig(model="Qwen/Qwen3-1.7B"), system_instruction=sys_p, user_query=q, documents=[doc1])
            for q, _ in paraphrased1
        ]
        p_eval = [replace(c, all_tokens=tuple(c.all_tokens) + think_prefix) for c in p_compiled]
        p_refs = []
        with torch.no_grad():
            for c in p_eval:
                p_refs.append(model(input_ids=torch.tensor([list(c.all_tokens)], dtype=torch.long, device=device), use_cache=False, logits_to_keep=1).logits[0, -1].float().cpu())
        cache_s = ImplicitRadixCache(
            n_kv_heads=L * H, head_dim=D, min_prefix_tokens=512, trailing_window=128,
            ssd_cache_dir=Path(td) / "sem", encrypt_ssd=True, rope_layout=RoPELayout.POST_ROPE, k8v4_group_size=min(32, D),
        )
        pe_s = Photon2TorchEngine(model, cache_s, device=device, rope_layout=RoPELayout.POST_ROPE, tokenizer=tok)
        pe_s.calibrate_query_probe(p_compiled[0], max_tokens=512)
        pe_s.forward_compiled(p_compiled[0], top_k_evidence=0, audit_breakers=False)
        sem_rows = []
        for s_name, lex_k, sem_k in (("paraphrase_lex4", 4, 0), ("paraphrase_hybrid_lex4_sem4", 4, 4), ("paraphrase_sem_only_6", 0, 6)):
            kls, coss, hits = [], [], 0
            for (_, code), c_raw, c_ev, ref in zip(paraphrased1, p_compiled, p_eval, p_refs):
                r = pe_s.forward_compiled(c_ev, top_k_evidence=lex_k, semantic_top_k=sem_k, audit_breakers=False)
                cand = r.logits[0, -1].float().cpu()
                coss.append(F.cosine_similarity(ref[None], cand[None]).item())
                kls.append(max(0.0, F.kl_div(F.log_softmax(cand, -1), F.softmax(ref, -1), reduction="sum").item()))
                d = pe_s.generate_tokens(c_raw, max_new_tokens=20, temperature=0.0, stop_token_ids=stop_ids, top_k_evidence=lex_k, semantic_top_k=sem_k, audit_breakers=False)
                if code in d.decoded_text:
                    hits += 1
            srow = {"arm": s_name, "ans_cos": round(float(np.mean(coss)), 4), "ans_kl": round(float(np.mean(kls)), 4), "needles": f"{hits}/3"}
            sem_rows.append(srow)
            print(f"  {s_name:<28} | Cos={srow['ans_cos']:.4f} | AnsKL={srow['ans_kl']:7.4f} | Ndl={srow['needles']}", flush=True)
        pe_s.detach()
        assert compute_model_weight_fingerprint(model) == fp_before
        results["suite1_qwen3_1_7b"] = {"full_kv_ms": round(float(np.mean(full_ttfts)), 1), "arms": suite1_rows, "paraphrase": sem_rows}
        del model
        gc.collect()
        if has_cuda:
            torch.cuda.empty_cache()

    # =========================================================================
    # SUITE 2: Qwen/Qwen2.5-1.5B-Instruct — 4K -> 8K -> 16K -> 32K (+64K if >=22GB)
    # =========================================================================
    ctx_lengths = [4096, 8192, 16384, 32768]
    if vram_gb >= 22.0:
        ctx_lengths.append(65536)
    print(f"\n================ SUITE 2: Qwen/Qwen2.5-1.5B-Instruct Scaling {ctx_lengths} ================", flush=True)
    with tempfile.TemporaryDirectory() as td:
        eng, tok = load_hf_photon_engine(
            "Qwen/Qwen2.5-1.5B-Instruct", device=device, torch_dtype=dtype,
            ssd_cache_dir=Path(td) / "probe2", min_prefix_tokens=512, trailing_window=128,
        )
        model = eng.model
        L, H, D = eng.handle.n_layers, eng.handle.n_kv_heads, eng.handle.head_dim
        eos_id = getattr(tok._tok, "eos_token_id", None)
        stop_ids = (int(eos_id),) if eos_id is not None else ()
        eng.detach()
        base_vram = _cur_vram_mb()
        print(f"Model weights VRAM: {base_vram:.1f} MB", flush=True)

        compiler = CanonicalPrefixCompiler(tokenizer=tok, block_size=32, min_prefix_tokens=512, trailing_window=128, prompt_format="chatml")
        sys_p = "You are a precise engineering log assistant. Reply directly with exact codes."

        for target_len in ctx_lengths:
            doc_s, qs_s = _build_scaled_doc(tok, target_len)
            comp_qs = [
                compiler.compile(config=ModelConfig(model="Qwen/Qwen2.5-1.5B-Instruct"), system_instruction=sys_p, user_query=q, documents=[doc_s])
                for q, _ in qs_s
            ]
            actual_len = comp_qs[0].total_tokens
            print(f"\n--- Context {target_len // 1024}K (actual={actual_len} tok) ---", flush=True)

            # Full-KV baseline (gracefully handles OOM at 32K/64K on 15GB T4!)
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

            cache_s = ImplicitRadixCache(
                n_kv_heads=L * H, head_dim=D, min_prefix_tokens=512, trailing_window=128,
                ssd_cache_dir=Path(td) / f"ctx_{target_len}", encrypt_ssd=True, rope_layout=RoPELayout.POST_ROPE,
                k8v4_group_size=min(32, D),
            )
            pe = Photon2TorchEngine(model, cache_s, device=device, rope_layout=RoPELayout.POST_ROPE, tokenizer=tok)

            # Profile layers once using a short 1024-tok slice (fast O(1))
            prof = pe.profile_retrieval_layers(comp_qs[0], top_fraction=0.25, non_critical_top_k=1, max_tokens=1024, install=False)

            # Cold KVA 75% streaming commit (O(chunk_size) host RAM!)
            _reset_vram()
            cold = pe.forward_compiled(comp_qs[0], top_k_evidence=0, audit_breakers=True, kva_split_ratio=0.75, kva_chunk_size=512)
            kva_dyn_mb = round(max(0.0, _peak_vram_mb() - base_vram), 1)
            assert cold.zero_breaker_violations == 0

            # Measure Warm Uniform k8 vs Warm Layer-Tiered (25%, nc=1) k8!
            arm_metrics: dict[str, Any] = {}
            for a_name, crit_layers in (("warm_uniform_k8", None), ("warm_tiered_25pct_nc1_k8", prof.critical_layers)):
                pe.set_layer_tiering(crit_layers, non_critical_top_k=1)
                # Warmup 1 pass
                pe.forward_compiled(comp_qs[0], top_k_evidence=8, audit_breakers=False)
                _reset_vram()
                ms_list, red_list, rec_list = [], [], []
                hits = 0
                kl_q0 = None
                for idx_q, ((_, code), c_q) in enumerate(zip(qs_s, comp_qs)):
                    nb = _find_needle_blocks(c_q, code)
                    r = pe.forward_compiled(c_q, top_k_evidence=8, audit_breakers=False)
                    ms_list.append(r.telemetry.ttft_ms)
                    red_list.append(r.layer_tier_kv_reduction_pct)
                    rec_list.append(1.0 if nb.issubset(set(r.promoted_block_indices)) else 0.0)
                    if idx_q == 0 and full_ref_q0 is not None:
                        cand = r.logits[0, -1].float().cpu()
                        kl_q0 = round(max(0.0, F.kl_div(F.log_softmax(cand, -1), F.softmax(full_ref_q0, -1), reduction="sum").item()), 4)
                    d = pe.generate_tokens(c_q, max_new_tokens=16, temperature=0.0, stop_token_ids=stop_ids, top_k_evidence=8, audit_breakers=False)
                    if code in d.decoded_text:
                        hits += 1
                dyn_mb = round(max(0.0, _peak_vram_mb() - base_vram), 1)
                arm_metrics[a_name] = {
                    "warm_ms": round(float(np.mean(ms_list)), 1),
                    "dyn_vram_mb": dyn_mb,
                    "kv_red_pct": round(float(np.mean(red_list)), 1),
                    "blk_recall": round(float(np.mean(rec_list)), 2),
                    "needles": f"{hits}/5",
                    "kl_q0": kl_q0,
                }

            tier0_mb = round(cache_s.vram_used_bytes / (1024.0**2), 2)
            ssd_mb = round(cache_s.ssd_store.used_bytes / (1024.0**2), 2)
            row2 = {
                "target_len": target_len,
                "actual_tokens": actual_len,
                "full_kv_ms": full_ms,
                "full_kv_dyn_mb": full_dyn_mb,
                "kva75_cold_ms": round(cold.telemetry.ttft_ms, 1),
                "kva75_dyn_mb": kva_dyn_mb,
                "zb_violations": int(cold.zero_breaker_violations),
                "tier0_vram_mb": tier0_mb,
                "tier2_ssd_mb": ssd_mb,
                **arm_metrics,
            }
            results["suite2_scaling_qwen2_5_1_5b"].append(row2)
            u = arm_metrics["warm_uniform_k8"]
            t = arm_metrics["warm_tiered_25pct_nc1_k8"]
            print(
                f"  Full={full_ms} ms ({full_dyn_mb} MB) | KVA75={row2['kva75_cold_ms']} ms ({kva_dyn_mb} MB) | "
                f"WarmUnif={u['warm_ms']} ms ({u['dyn_vram_mb']} MB, {u['needles']}, KL={u['kl_q0']}) | "
                f"WarmTiered={t['warm_ms']} ms ({t['dyn_vram_mb']} MB, {t['needles']}, KV-{t['kv_red_pct']}%, KL={t['kl_q0']}) | "
                f"Tier0={tier0_mb} MB",
                flush=True,
            )
            pe.detach()
            del cache_s
            gc.collect()
            if has_cuda:
                torch.cuda.empty_cache()

    print("\n=== PHOTON2_MSA2_32K_JSON_START ===", flush=True)
    print(json.dumps(results, indent=2), flush=True)
    print("=== PHOTON2_MSA2_32K_JSON_END ===", flush=True)


if __name__ == "__main__":
    main()
