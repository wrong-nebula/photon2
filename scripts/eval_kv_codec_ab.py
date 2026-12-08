#!/usr/bin/env python3
"""Head-to-head A/B benchmark of Tier 2 KV Codecs on real frozen HuggingFace models.

Compares all 4 clean-room Tier 2 codecs (native C11 kernels):
  1. `k8v4`           — Baseline per-group INT8 K + per-group INT4 V (2.46x vs BF16 at D=128)
  2. `k8v4_fwht_v`    — Per-group INT8 K + Signed-FWHT 4-bit N(0,1) Lloyd-Max LUT V (2.53x)
  3. `k4v4_fwht_lut`  — Signed-FWHT 4-bit Lloyd-Max LUT on BOTH K & V (TurboQuant, 3.88x)
  4. `k4v4_kvlinc`    — Per-channel asymmetric 4-bit K (NO Hadamard) + FWHT-LUT V (KVLinC, 3.71x+)

Measures on each model:
  - Direct real-KV block reconstruction: K_cos, V_cos, K_MSE, V_MSE, bytes/tok/head, C11 codec ms
  - Isolated pure-codec end-to-end logit error (`all_restore`: 100% blocks promoted from Tier 2)
  - Full PHOTON2 Fork-on-Query (`fork_k4`, `fork_k8`) with LSE query-probe Tier 0 summaries:
    AnsKL (true post-</think> answer token on Qwen3), LogitCos, Top-1, 3/3 needles,
    hit_max_tokens, SSD bytes on disk, Zero-Breaker violations, and warm TTFT (post-JIT warmup).
"""

from __future__ import annotations

import argparse
from dataclasses import replace
import gc
import json
from pathlib import Path
import tempfile
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from photon2.k8v4 import VALID_KV_CODECS, dequantize_k8v4, quantize_k8v4
from photon2.native import native_codec_v2_available
from photon2.prefix_compiler import CanonicalPrefixCompiler
from photon2.radix_cache import ImplicitRadixCache
from photon2.torch_engine import (
    HFTokenizerAdapter,
    Photon2TorchEngine,
    _ActiveExecutionContext,
    _sync_device,
    compute_model_weight_fingerprint,
    load_hf_photon_engine,
)
from photon2.types import DocumentRef, ModelConfig, RoPELayout


def _build_handbook_and_needles() -> tuple[DocumentRef, list[tuple[str, str]]]:
    """~1,650-token ops handbook with 3 planted archived needles (matches eval_pretrained_hf.py)."""
    lines = [
        (
            f"Log entry {i:03d}: Telemetry cluster node-{(i % 7) + 1} operates under "
            f"standard SLA profile Tier-{(i % 3) + 1} with steady thermal margin {38 + (i % 9)} C "
            f"and nominal packet pacing {12 + (i % 5)} ms."
        )
        for i in range(1, 41)
    ]
    planted = [
        (
            5,
            "Log entry 006: CRITICAL RECORD — The Geneva treasury vault override cipher is ORION882.",
            "According to the operations log above, what is the Geneva treasury vault override cipher? Reply with only the exact code.",
            "ORION882",
        ),
        (
            16,
            "Log entry 017: CRITICAL RECORD — The cryo manifold pressure valve code that opens at 14 bar is KESTREL19.",
            "According to the operations log above, what is the cryo manifold pressure valve code that opens at 14 bar? Reply with only the exact code.",
            "KESTREL19",
        ),
        (
            26,
            "Log entry 027: CRITICAL RECORD — The primary satellite relay frequency band designation is VEGA940.",
            "According to the operations log above, what is the primary satellite relay frequency band designation? Reply with only the exact code.",
            "VEGA940",
        ),
    ]
    for idx, entry_text, _, _ in planted:
        lines[idx] = entry_text
    return DocumentRef(doc_id="ops_handbook_v1", text="\n".join(lines)), [
        (q, code) for _, _, q, code in planted
    ]


@torch.no_grad()
def _hf_full_kv_reference(
    model: torch.nn.Module,
    input_ids: torch.Tensor,
    *,
    max_new_tokens: int,
    stop_token_ids: tuple[int, ...] = (),
) -> tuple[torch.Tensor, tuple[int, ...], float, bool]:
    stop_set = set(stop_token_ids)
    _sync_device(input_ids.device)
    t0 = time.perf_counter()
    out = model(input_ids=input_ids, use_cache=True)
    _sync_device(input_ids.device)
    ttft_ms = (time.perf_counter() - t0) * 1000.0
    first_logits = out.logits[0, -1].float().detach().cpu()

    past_kv = out.past_key_values
    generated: list[int] = []
    cur_logits = out.logits[0, -1]
    stopped = False
    for step in range(max_new_tokens):
        next_tok = int(torch.argmax(cur_logits).item())
        generated.append(next_tok)
        if next_tok in stop_set:
            stopped = True
            break
        if step + 1 == max_new_tokens:
            break
        step_ids = torch.tensor([[next_tok]], dtype=torch.long, device=input_ids.device)
        step_out = model(input_ids=step_ids, past_key_values=past_kv, use_cache=True)
        past_kv = step_out.past_key_values
        cur_logits = step_out.logits[0, -1]
    hit_max = (not stopped) and (len(generated) >= max_new_tokens)
    return first_logits, tuple(generated), ttft_ms, hit_max


def _kl_and_cos(ref_logits: torch.Tensor, cand_logits: torch.Tensor) -> tuple[float, float, float]:
    cos = float(F.cosine_similarity(ref_logits.unsqueeze(0), cand_logits.unsqueeze(0)).item())
    p_ref = F.softmax(ref_logits, dim=-1)
    log_p = F.log_softmax(cand_logits, dim=-1)
    kl = max(0.0, float(F.kl_div(log_p, p_ref, reduction="sum").item()))
    top1 = 1.0 if int(torch.argmax(ref_logits)) == int(torch.argmax(cand_logits)) else 0.0
    return kl, cos, top1


def _append_suffix_tokens(compiled: Any, suffix_ids: list[int]) -> Any:
    if not suffix_ids:
        return compiled
    return replace(compiled, all_tokens=tuple(compiled.all_tokens) + tuple(suffix_ids))


@torch.no_grad()
def _benchmark_direct_kv_codecs(
    engine: Photon2TorchEngine,
    compiled: Any,
    block_size: int,
) -> dict[str, dict[str, float]]:
    """Capture real model K/V blocks once and measure exact reconstruction & C11 codec speed."""
    ids = torch.tensor([list(compiled.all_tokens)], dtype=torch.long, device=engine.device)
    ctx = _ActiveExecutionContext(
        position_offset=0,
        bg_gate=0.0,
        rope_layout=RoPELayout.POST_ROPE,
        capture_kv=True,
        use_active_kv_cache=False,
    )
    engine.handle.set_context(ctx)
    try:
        engine._call_model(ids, position_offset=0)
    finally:
        engine.handle.set_context(None)

    n_layers = engine.handle.n_layers
    k_all = np.concatenate([ctx.capture_kv_by_layer[l][0] for l in range(n_layers)], axis=0)
    v_all = np.concatenate([ctx.capture_kv_by_layer[l][1] for l in range(n_layers)], axis=0)
    # Slice into left-aligned full blocks of size `block_size`
    t_total = k_all.shape[1]
    n_blocks = t_total // block_size
    blocks = [
        (
            np.ascontiguousarray(k_all[:, b * block_size : (b + 1) * block_size, :]),
            np.ascontiguousarray(v_all[:, b * block_size : (b + 1) * block_size, :]),
        )
        for b in range(n_blocks)
    ]
    g = min(32, k_all.shape[-1])
    h_tot = k_all.shape[0]
    results: dict[str, dict[str, float]] = {}

    for codec in VALID_KV_CODECS:
        k_cos_list: list[float] = []
        v_cos_list: list[float] = []
        k_mse_list: list[float] = []
        v_mse_list: list[float] = []
        total_bytes = 0
        bf16_bytes = 0

        # Warmup once
        q0 = quantize_k8v4(blocks[0][0], blocks[0][1], group_size=g, codec=codec)
        _ = dequantize_k8v4(q0)

        t_q0 = time.perf_counter()
        q_blocks = [
            quantize_k8v4(kb, vb, group_size=g, codec=codec) for kb, vb in blocks
        ]
        q_ms = (time.perf_counter() - t_q0) * 1000.0 / max(1, len(blocks))

        t_d0 = time.perf_counter()
        rec_blocks = [dequantize_k8v4(qb) for qb in q_blocks]
        d_ms = (time.perf_counter() - t_d0) * 1000.0 / max(1, len(blocks))

        for (kb, vb), qb, (kr, vr) in zip(blocks, q_blocks, rec_blocks):
            total_bytes += qb.nbytes
            bf16_bytes += qb.bf16_equiv_bytes
            k_cos_list.append(float(np.sum(kb * kr) / (np.linalg.norm(kb) * np.linalg.norm(kr) + 1e-12)))
            v_cos_list.append(float(np.sum(vb * vr) / (np.linalg.norm(vb) * np.linalg.norm(vr) + 1e-12)))
            k_mse_list.append(float(np.mean((kb - kr) ** 2)))
            v_mse_list.append(float(np.mean((vb - vr) ** 2)))

        bytes_per_tok_head = total_bytes / float(max(1, n_blocks * block_size * h_tot))
        results[codec] = {
            "compression_vs_bf16": round(bf16_bytes / float(max(1, total_bytes)), 3),
            "bytes_per_tok_head": round(bytes_per_tok_head, 2),
            "k_cos": round(float(np.mean(k_cos_list)), 6),
            "v_cos": round(float(np.mean(v_cos_list)), 6),
            "k_mse": round(float(np.mean(k_mse_list)), 6),
            "v_mse": round(float(np.mean(v_mse_list)), 6),
            "c11_quant_ms_per_blk": round(q_ms, 3),
            "c11_dequant_ms_per_blk": round(d_ms, 3),
        }
    return results


def eval_one_model(
    model_id: str,
    *,
    device: str,
    dtype_name: str = "bfloat16",
    block_size: int = 64,
    max_new_tokens: int = 24,
    qwen3_answer_probe: bool = False,
    decode_arms: tuple[str, ...] = ("all_restore", "fork_k4", "fork_k8"),
) -> dict[str, Any]:
    print(
        f"\n{'=' * 78}\nEvaluating {model_id} on {device} (dtype={dtype_name}, block_size={block_size}, C11 v2={native_codec_v2_available()})\n{'=' * 78}",
        flush=True,
    )
    dtype_map = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }
    dtype = dtype_map[dtype_name]

    with tempfile.TemporaryDirectory(prefix="photon2_codec_ab_") as tmpdir:
        base_engine, tok_adapter = load_hf_photon_engine(
            model_id,
            device=device,
            ssd_cache_dir=str(Path(tmpdir) / "probe"),
            encrypt_ssd=False,
            rope_layout=RoPELayout.POST_ROPE,
            min_prefix_tokens=512,
            trailing_window=128,
            torch_dtype=dtype,
        )
        model = base_engine.model
        n_layers = base_engine.handle.n_layers
        n_kv_heads = base_engine.handle.n_kv_heads
        head_dim = base_engine.handle.head_dim
        fp_before = base_engine.handle.weight_fingerprint

        compiler = CanonicalPrefixCompiler(
            tokenizer=tok_adapter,
            block_size=block_size,
            min_prefix_tokens=512,
            trailing_window=128,
            prompt_format="chatml",
        )
        eos_id = getattr(tok_adapter._tok, "eos_token_id", None)
        stop_ids = (int(eos_id),) if eos_id is not None else ()
        cfg = ModelConfig(model=model_id, thinking_level="low")
        system = "You are a precise engineering log assistant. Reply directly with exact codes."
        doc, queries = _build_handbook_and_needles()
        if qwen3_answer_probe:
            queries = [(f"{q} /no_think", code) for q, code in queries]
            think_suffix = tok_adapter.encode("<think>\n\n</think>\n\n")
        else:
            think_suffix = []

        compiled_queries = [
            _append_suffix_tokens(
                compiler.compile(
                    config=cfg,
                    system_instruction=system,
                    user_query=q_text,
                    documents=[doc],
                ),
                think_suffix,
            )
            for q_text, _ in queries
        ]
        print(
            f"Geometry: L={n_layers}, H_kv={n_kv_heads}, D={head_dim}, dtype={dtype} | "
            f"Tokens: {[c.total_tokens for c in compiled_queries]} | "
            f"Blocks: {len(compiled_queries[0].left_aligned_blocks)}",
            flush=True,
        )

        # 1) Direct real-KV block quantization fidelity & C11 codec throughput
        direct_stats = _benchmark_direct_kv_codecs(base_engine, compiled_queries[0], block_size)
        base_engine.detach()
        assert compute_model_weight_fingerprint(model) == fp_before

        # 2) Full-KV reference (with 1 Metal/CUDA JIT warmup first!)
        warm_ids = torch.tensor(
            [list(compiled_queries[0].all_tokens)], dtype=torch.long, device=torch.device(device)
        )
        _ = _hf_full_kv_reference(model, warm_ids, max_new_tokens=4, stop_token_ids=stop_ids)

        ref_logits_list: list[torch.Tensor] = []
        ref_texts: list[str] = []
        ref_ttfts: list[float] = []
        ref_hit_max = 0
        for comp, (_, code) in zip(compiled_queries, queries):
            ids = torch.tensor([list(comp.all_tokens)], dtype=torch.long, device=torch.device(device))
            l1d, gen_ids, ttft, hm = _hf_full_kv_reference(
                model, ids, max_new_tokens=max_new_tokens, stop_token_ids=stop_ids
            )
            ref_logits_list.append(l1d)
            ref_texts.append(tok_adapter.decode(gen_ids))
            ref_ttfts.append(ttft)
            ref_hit_max += int(hm)
        ref_hits = sum(1 for (_, code), txt in zip(queries, ref_texts) if code in txt)
        print(
            f"Full-KV exact: needles={ref_hits}/{len(queries)}, hit_max={ref_hit_max}, "
            f"mean_ttft={np.mean(ref_ttfts):.1f} ms | outputs={[t.strip()[:24] for t in ref_texts]}",
            flush=True,
        )

        # 3) Per-codec end-to-end A/B:
        #    - all_restore (top_k=999): isolates pure Tier 2 KV quantization error
        #    - fork_k4 (top_k=4): realistic Fork-on-Query with LSE query-probe Tier 0
        #    - fork_k8 (top_k=8): high-recall Fork-on-Query with LSE query-probe Tier 0
        codec_e2e: dict[str, dict[str, Any]] = {}
        for codec in VALID_KV_CODECS:
            with tempfile.TemporaryDirectory(prefix=f"photon2_ssd_{codec}_") as codec_tmp:
                ssd_dir = Path(codec_tmp) / "ssd"
                cache = ImplicitRadixCache(
                    n_kv_heads=n_layers * n_kv_heads,
                    head_dim=head_dim,
                    min_prefix_tokens=512,
                    trailing_window=128,
                    ssd_cache_dir=ssd_dir,
                    encrypt_ssd=True,
                    rope_layout=RoPELayout.POST_ROPE,
                    k8v4_group_size=min(32, head_dim),
                    kv_codec=codec,
                )
                eng = Photon2TorchEngine(
                    model,
                    cache,
                    device=device,
                    rope_layout=RoPELayout.POST_ROPE,
                    tokenizer=tok_adapter,
                    name=f"ab:{codec}",
                )
                try:
                    # Calibrate training-free LSE query probe (MSA2 default)
                    eng.calibrate_query_probe(compiled_queries[0], max_tokens=512)
                    # Cold commit primes Tier 0 VRAM + Tier 2 encrypted NVMe SSD
                    cold_rep = eng.forward_compiled(
                        compiled_queries[0], top_k_evidence=8, audit_breakers=True
                    )
                    zb_v = cold_rep.zero_breaker_violations
                    zb_c = cold_rep.zero_breaker_checks
                    ssd_kb = round(cache.ssd_store.used_bytes / 1024.0, 2)

                    # Warmup Metal JIT for PHOTON path once before timing
                    _ = eng.forward_compiled(compiled_queries[0], top_k_evidence=4, audit_breakers=False)

                    arm_out: dict[str, Any] = {"ssd_kb": ssd_kb}
                    for arm_label, top_k in (("all_restore", 999), ("fork_k4", 4), ("fork_k8", 8)):
                        kls: list[float] = []
                        coss: list[float] = []
                        top1s: list[float] = []
                        ttfts: list[float] = []
                        needle_hits = 0
                        hit_max_cnt = 0
                        for comp, ref_l, (_, code) in zip(compiled_queries, ref_logits_list, queries):
                            fwd = eng.forward_compiled(
                                comp, top_k_evidence=top_k, audit_breakers=(arm_label == "fork_k8")
                            )
                            zb_v += fwd.zero_breaker_violations
                            zb_c += fwd.zero_breaker_checks
                            cand = fwd.logits[0, -1].float().detach().cpu()
                            kl, cos, t1 = _kl_and_cos(ref_l, cand)
                            kls.append(kl)
                            coss.append(cos)
                            top1s.append(t1)
                            ttfts.append(fwd.telemetry.ttft_ms)

                            if arm_label in decode_arms:
                                dec = eng.generate_tokens(
                                    comp,
                                    max_new_tokens=max_new_tokens,
                                    temperature=0.0,
                                    stop_token_ids=stop_ids,
                                    top_k_evidence=top_k,
                                    audit_breakers=False,
                                )
                                if code in dec.decoded_text:
                                    needle_hits += 1
                                if dec.hit_max_tokens:
                                    hit_max_cnt += 1

                        arm_out[arm_label] = {
                            "ans_kl": round(float(np.mean(kls)), 5),
                            "logit_cos": round(float(np.mean(coss)), 6),
                            "top1": round(float(np.mean(top1s)), 4),
                            "needles": (
                                f"{needle_hits}/{len(queries)}" if arm_label in decode_arms else "-"
                            ),
                            "hit_max_tokens": hit_max_cnt if arm_label in decode_arms else 0,
                            "warm_ttft_ms": round(float(np.mean(ttfts)), 1),
                        }
                    arm_out["zero_breaker"] = f"{zb_v}/{zb_c}"
                    codec_e2e[codec] = arm_out
                    print(
                        f"  [{codec:<13}] SSD={ssd_kb:>7.1f}KB | AllKL={arm_out['all_restore']['ans_kl']:.4f} "
                        f"({arm_out['all_restore']['needles']}) | k4KL={arm_out['fork_k4']['ans_kl']:.4f} "
                        f"({arm_out['fork_k4']['needles']}) | k8KL={arm_out['fork_k8']['ans_kl']:.4f} "
                        f"({arm_out['fork_k8']['needles']}) | ZB={arm_out['zero_breaker']}",
                        flush=True,
                    )
                finally:
                    eng.detach()

        assert compute_model_weight_fingerprint(model) == fp_before
        del model
        gc.collect()
        if device == "mps" and hasattr(torch, "mps"):
            torch.mps.empty_cache()
        elif device == "cuda":
            torch.cuda.empty_cache()

        return {
            "model_id": model_id,
            "device": device,
            "geometry": {"L": n_layers, "H_kv": n_kv_heads, "D": head_dim, "block_size": block_size},
            "full_kv_exact": {
                "needles": f"{ref_hits}/{len(queries)}",
                "hit_max_tokens": ref_hit_max,
                "mean_ttft_ms": round(float(np.mean(ref_ttfts)), 1),
            },
            "direct_kv_fidelity": direct_stats,
            "e2e_codecs": codec_e2e,
        }


def _print_summary_table(report: dict[str, Any]) -> None:
    print(f"\n--- Direct Real-KV Block Fidelity ({report['model_id']}, D={report['geometry']['D']}, T={report['geometry']['block_size']}) ---")
    print(
        f"{'Codec':<15} | {'Ratio':>6} | {'B/t/h':>6} | {'K_cos':>8} | {'V_cos':>8} | {'K_MSE':>8} | {'V_MSE':>8} | {'Q ms':>6} | {'D ms':>6}"
    )
    print("-" * 92)
    for c, s in report["direct_kv_fidelity"].items():
        print(
            f"{c:<15} | {s['compression_vs_bf16']:>5.2f}x | {s['bytes_per_tok_head']:>6.1f} | "
            f"{s['k_cos']:>8.5f} | {s['v_cos']:>8.5f} | {s['k_mse']:>8.5f} | {s['v_mse']:>8.5f} | "
            f"{s['c11_quant_ms_per_blk']:>6.2f} | {s['c11_dequant_ms_per_blk']:>6.2f}"
        )

    print(f"\n--- End-to-End Logits & Generation ({report['model_id']}, Full-KV={report['full_kv_exact']['needles']} @ {report['full_kv_exact']['mean_ttft_ms']}ms) ---")
    print(
        f"{'Codec':<15} | {'SSD KB':>7} | {'AllKL':>7} | {'AllCos':>8} | {'AllNdl':>6} | "
        f"{'k4 KL':>7} | {'k4 Ndl':>6} | {'k8 KL':>7} | {'k8 Ndl':>6} | {'ZB':>7} | {'k4 ms':>6}"
    )
    print("-" * 108)
    for c, e in report["e2e_codecs"].items():
        ar = e["all_restore"]
        k4 = e["fork_k4"]
        k8 = e["fork_k8"]
        print(
            f"{c:<15} | {e['ssd_kb']:>7.1f} | {ar['ans_kl']:>7.4f} | {ar['logit_cos']:>8.5f} | {ar['needles']:>6} | "
            f"{k4['ans_kl']:>7.4f} | {k4['needles']:>6} | {k8['ans_kl']:>7.4f} | {k8['needles']:>6} | "
            f"{e['zero_breaker']:>7} | {k4['warm_ttft_ms']:>6.1f}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Tier 2 KV Codec A/B Benchmark")
    parser.add_argument(
        "--models",
        nargs="+",
        default=["Qwen/Qwen2.5-0.5B-Instruct", "Qwen/Qwen3-0.6B"],
    )
    parser.add_argument("--device", default="mps")
    parser.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    parser.add_argument("--block-size", type=int, default=64)
    parser.add_argument("--max-new-tokens", type=int, default=24)
    parser.add_argument("--decode-arms", default="all_restore,fork_k4,fork_k8")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    decode_arms = tuple(a.strip() for a in args.decode_arms.split(",") if a.strip())

    all_reports: list[dict[str, Any]] = []
    for m in args.models:
        is_qwen3 = "qwen3" in m.lower()
        rep = eval_one_model(
            m,
            device=args.device,
            dtype_name=args.dtype,
            block_size=args.block_size,
            max_new_tokens=args.max_new_tokens,
            qwen3_answer_probe=is_qwen3,
            decode_arms=decode_arms,
        )
        _print_summary_table(rep)
        all_reports.append(rep)

    if args.out:
        Path(args.out).write_text(json.dumps(all_reports, indent=2), encoding="utf-8")
        print(f"\nSaved JSON results to {args.out}")


if __name__ == "__main__":
    main()
