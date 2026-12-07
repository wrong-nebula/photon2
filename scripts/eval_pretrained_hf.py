"""Real pretrained HuggingFace validation for IPC-PHOTON v1 (`Photon2TorchEngine`).

Runs a tiny, CPU-safe pretrained checkpoint (`HuggingFaceTB/SmolLM2-135M-Instruct`,
~270 MB, 30-layer GQA Llama architecture) and compares four real arms:

  1. `full_kv_exact`             — Unmodified frozen HF model forward + greedy decode
  2. `compressed_only`           — PHOTON2 3-Tier Radix Cache with `top_k_evidence=0`
  3. `photon2_fork_on_query_k4`  — PHOTON2 Fork-on-Query (`top_k_evidence=4`, k8v4 SSD)
  4. `photon2_fork_on_query_k8`  — PHOTON2 Fork-on-Query (`top_k_evidence=8`, k8v4 SSD)

Measures:
  - Multi-needle block recall (Byte-Engram promotion of archived k8v4 blocks)
  - Full-vocabulary logit cosine similarity & ExStrata KL divergence (nats)
  - Exact Top-1 next-token parity with unmodified Full-KV
  - Greedy multi-token decode parity (exact token match + needle recovery)
  - Zero-Breaker Convex-Hull invariant audit across all 30 layers
  - Base model weight SHA-256 bit-identity before attach vs after detach
  - Cold vs Warm TTFT (ms) and skipped prefix tokens (%)
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import tempfile
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from photon2.prefix_compiler import CanonicalPrefixCompiler
from photon2.torch_engine import (
    _sync_device,
    compute_model_weight_fingerprint,
    load_hf_photon_engine,
)
from photon2.types import DocumentRef, ModelConfig, RoPELayout


@dataclass(frozen=True)
class PretrainedArmSummary:
    arm: str
    needle_block_recall: float
    mean_logit_cosine: float
    mean_kl_nats: float
    top1_match_rate: float
    greedy_token_agreement: float
    needle_in_output_rate: float
    cold_ttft_ms: float
    mean_warm_ttft_ms: float
    mean_tokens_skipped_pct: float
    zero_breaker_violations: int
    zero_breaker_checks: int


def _build_handbook_and_needles() -> tuple[DocumentRef, list[tuple[str, str]]]:
    """Build a ~1,650-token realistic operations handbook with 3 planted archived needles."""
    lines = [
        (
            f"Log entry {i:03d}: Telemetry cluster node-{(i % 7) + 1} operates under "
            f"standard SLA profile Tier-{(i % 3) + 1} with steady thermal margin {38 + (i % 9)} C "
            f"and nominal packet pacing {12 + (i % 5)} ms."
        )
        for i in range(1, 41)
    ]

    # Place 3 distinct needles well inside the archived prefix (indices 5, 16, 26 out of 40)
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

    doc = DocumentRef(doc_id="ops_handbook_v1", text="\n".join(lines))
    queries = [(q, code) for _, _, q, code in planted]
    return doc, queries


@torch.no_grad()
def _hf_full_kv_reference(
    model: torch.nn.Module,
    input_ids: torch.Tensor,
    *,
    max_new_tokens: int,
    stop_token_ids: tuple[int, ...] = (),
) -> tuple[torch.Tensor, tuple[int, ...], float]:
    """Run exact unmodified HuggingFace model prefill + greedy decode."""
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
    for step in range(max_new_tokens):
        next_tok = int(torch.argmax(cur_logits).item())
        generated.append(next_tok)
        if next_tok in stop_set or step + 1 == max_new_tokens:
            break
        step_ids = torch.tensor([[next_tok]], dtype=torch.long, device=input_ids.device)
        step_out = model(input_ids=step_ids, past_key_values=past_kv, use_cache=True)
        past_kv = step_out.past_key_values
        cur_logits = step_out.logits[0, -1]

    return first_logits, tuple(generated), ttft_ms


def run_eval(
    model_id: str,
    *,
    device: str = "cpu",
    max_new_tokens: int = 32,
    no_think: bool = False,
    out_path: str | None = None,
) -> dict[str, Any]:
    print(f"Loading pretrained HF model: {model_id} on device={device} ...")
    with tempfile.TemporaryDirectory(prefix="photon2_hf_eval_") as tmpdir:
        engine, tok_adapter = load_hf_photon_engine(
            model_id,
            device=device,
            ssd_cache_dir=Path(tmpdir) / "probe_ssd",
            encrypt_ssd=True,
            rope_layout=RoPELayout.POST_ROPE,
            min_prefix_tokens=512,
            trailing_window=128,
        )
        model = engine.model
        n_layers = engine.handle.n_layers
        n_kv_heads = engine.handle.n_kv_heads
        head_dim = engine.handle.head_dim
        fp_before = engine.handle.weight_fingerprint

        # Detach temporarily to measure pure unmodified HuggingFace Full-KV baseline
        engine.detach()
        fp_after_initial_detach = compute_model_weight_fingerprint(model)
        assert fp_before == fp_after_initial_detach, "Weight fingerprint drifted on detach!"

        compiler = CanonicalPrefixCompiler(
            tokenizer=tok_adapter,
            block_size=32,
            min_prefix_tokens=512,
            trailing_window=128,
            prompt_format="chatml",
        )
        eos_id = getattr(tok_adapter._tok, "eos_token_id", None)
        stop_ids = (int(eos_id),) if eos_id is not None else ()
        cfg = ModelConfig(model=model_id, thinking_level="low")
        system = "You are a precise engineering log assistant. Reply directly with exact codes."
        doc, queries = _build_handbook_and_needles()
        if no_think:
            queries = [(f"{q_text} /no_think", code) for q_text, code in queries]

        compiled_queries = [
            compiler.compile(
                config=cfg,
                system_instruction=system,
                user_query=q_text,
                documents=[doc],
            )
            for q_text, _ in queries
        ]

        total_tokens_list = [c.total_tokens for c in compiled_queries]
        needle_block_sets: list[tuple[int, ...]] = []
        for (_, code), comp in zip(queries, compiled_queries):
            # Real BPE tokenizers can split a multi-token code across a block boundary.
            concat = ""
            spans: list[tuple[int, int, int]] = []
            for b in comp.left_aligned_blocks:
                s = len(concat)
                concat += b.text
                spans.append((s, len(concat), b.block_index))
            pos = concat.find(code)
            if pos < 0:
                raise RuntimeError(f"Needle {code!r} not found in compiled blocks")
            end = pos + len(code)
            overlapping = tuple(
                blk_idx for s, e, blk_idx in spans if e > pos and s < end
            )
            needle_block_sets.append(overlapping)

        print(
            f"Model geometry: L={n_layers}, H_kv={n_kv_heads}, D={head_dim} | "
            f"Prompt tokens: {total_tokens_list} | Needle blocks: {needle_block_sets}"
        )

        # Arm 0: Exact unmodified HuggingFace Full-KV baseline
        ref_logits_list: list[torch.Tensor] = []
        ref_gen_list: list[tuple[int, ...]] = []
        ref_texts: list[str] = []
        ref_ttfts: list[float] = []
        for comp, (_, code) in zip(compiled_queries, queries):
            ids = torch.tensor([list(comp.all_tokens)], dtype=torch.long, device=torch.device(device))
            logits_1d, gen_ids, ttft_ms = _hf_full_kv_reference(
                model, ids, max_new_tokens=max_new_tokens, stop_token_ids=stop_ids
            )
            ref_logits_list.append(logits_1d)
            ref_gen_list.append(gen_ids)
            ref_texts.append(tok_adapter.decode(gen_ids))
            ref_ttfts.append(ttft_ms)

        ref_needle_hits = [
            1.0 if code in txt else 0.0 for (_, code), txt in zip(queries, ref_texts)
        ]

        arms: list[PretrainedArmSummary] = [
            PretrainedArmSummary(
                arm="full_kv_exact",
                needle_block_recall=1.0,
                mean_logit_cosine=1.0,
                mean_kl_nats=0.0,
                top1_match_rate=1.0,
                greedy_token_agreement=1.0,
                needle_in_output_rate=round(float(np.mean(ref_needle_hits)), 4),
                cold_ttft_ms=round(float(ref_ttfts[0]), 2),
                mean_warm_ttft_ms=round(float(np.mean(ref_ttfts)), 2),
                mean_tokens_skipped_pct=0.0,
                zero_breaker_violations=0,
                zero_breaker_checks=0,
            )
        ]
        sample_generations: dict[str, list[dict[str, Any]]] = {
            "full_kv_exact": [
                {"needle": code, "output": txt.strip(), "found": code in txt}
                for (_, code), txt in zip(queries, ref_texts)
            ]
        }

        # Evaluate PHOTON2 arms on the exact same frozen pretrained model
        from photon2.radix_cache import ImplicitRadixCache
        from photon2.torch_engine import Photon2TorchEngine

        for arm_name, top_k in (
            ("compressed_only", 0),
            ("photon2_fork_on_query_k4", 4),
            ("photon2_fork_on_query_k8", 8),
            ("all_k8v4_full_restore", 256),
        ):
            cache = ImplicitRadixCache(
                n_kv_heads=n_layers * n_kv_heads,
                head_dim=head_dim,
                min_prefix_tokens=512,
                trailing_window=128,
                ssd_cache_dir=Path(tmpdir) / arm_name,
                encrypt_ssd=True,
                rope_layout=RoPELayout.POST_ROPE,
                k8v4_group_size=min(32, head_dim),
            )
            arm_engine = Photon2TorchEngine(
                model,
                cache,
                device=device,
                rope_layout=RoPELayout.POST_ROPE,
                tokenizer=tok_adapter,
                name=f"hf:{arm_name}",
            )
            try:
                # Cold turn primes the 3-Tier Radix Cache + encrypted k8v4 SSD store
                cold_rep = arm_engine.forward_compiled(
                    compiled_queries[0], top_k_evidence=top_k, audit_breakers=True
                )
                cold_ttft = cold_rep.telemetry.ttft_ms
                zb_v = cold_rep.zero_breaker_violations
                zb_c = cold_rep.zero_breaker_checks

                recalls: list[float] = []
                cosines: list[float] = []
                kls: list[float] = []
                top1s: list[float] = []
                agreements: list[float] = []
                needle_out_hits: list[float] = []
                warm_ttfts: list[float] = []
                skipped_pcts: list[float] = []
                arm_samples: list[dict[str, Any]] = []

                for comp, ref_logits, ref_gen, target_blks, (_, code) in zip(
                    compiled_queries, ref_logits_list, ref_gen_list, needle_block_sets, queries
                ):
                    fwd = arm_engine.forward_compiled(
                        comp, top_k_evidence=top_k, audit_breakers=True
                    )
                    zb_v += fwd.zero_breaker_violations
                    zb_c += fwd.zero_breaker_checks

                    recalls.append(
                        1.0 if all(b in fwd.promoted_block_indices for b in target_blks) else 0.0
                    )
                    cand = fwd.logits[0, -1].float().detach().cpu()
                    cos = float(F.cosine_similarity(ref_logits.unsqueeze(0), cand.unsqueeze(0)).item())
                    p_ref = F.softmax(ref_logits, dim=-1)
                    log_p = F.log_softmax(cand, dim=-1)
                    kl = max(0.0, float(F.kl_div(log_p, p_ref, reduction="sum").item()))
                    cosines.append(cos)
                    kls.append(kl)
                    top1s.append(1.0 if int(torch.argmax(ref_logits)) == int(torch.argmax(cand)) else 0.0)
                    warm_ttfts.append(fwd.telemetry.ttft_ms)
                    skipped_pcts.append(100.0 * fwd.tokens_skipped_via_cache / max(1, comp.total_tokens))

                    dec = arm_engine.generate_tokens(
                        comp,
                        max_new_tokens=max_new_tokens,
                        temperature=0.0,
                        stop_token_ids=stop_ids,
                        top_k_evidence=top_k,
                        audit_breakers=False,
                    )
                    matches = sum(1 for a, b in zip(ref_gen, dec.generated_token_ids) if a == b)
                    agreements.append(matches / max(1, len(ref_gen)))
                    found_in_out = code in dec.decoded_text
                    needle_out_hits.append(1.0 if found_in_out else 0.0)
                    arm_samples.append(
                        {
                            "needle": code,
                            "target_blocks": list(target_blks),
                            "promoted_blocks": list(dec.promoted_block_indices),
                            "output": dec.decoded_text.strip(),
                            "found": found_in_out,
                            "finish_reason": dec.finish_reason,
                            "hit_max_tokens": dec.hit_max_tokens,
                        }
                    )

                arms.append(
                    PretrainedArmSummary(
                        arm=arm_name,
                        needle_block_recall=round(float(np.mean(recalls)), 4),
                        mean_logit_cosine=round(float(np.mean(cosines)), 6),
                        mean_kl_nats=round(float(np.mean(kls)), 6),
                        top1_match_rate=round(float(np.mean(top1s)), 4),
                        greedy_token_agreement=round(float(np.mean(agreements)), 4),
                        needle_in_output_rate=round(float(np.mean(needle_out_hits)), 4),
                        cold_ttft_ms=round(float(cold_ttft), 2),
                        mean_warm_ttft_ms=round(float(np.mean(warm_ttfts)), 2),
                        mean_tokens_skipped_pct=round(float(np.mean(skipped_pcts)), 2),
                        zero_breaker_violations=zb_v,
                        zero_breaker_checks=zb_c,
                    )
                )
                sample_generations[arm_name] = arm_samples
            finally:
                arm_engine.detach()

        fp_final = compute_model_weight_fingerprint(model)
        weights_bit_identical = fp_before == fp_final

    report = {
        "model": model_id,
        "device": device,
        "geometry": {
            "n_layers": n_layers,
            "n_kv_heads": n_kv_heads,
            "head_dim": head_dim,
            "stacked_kv_heads": n_layers * n_kv_heads,
        },
        "prompt_tokens": total_tokens_list,
        "needle_blocks": [list(bs) for bs in needle_block_sets],
        "weights_bit_identical": weights_bit_identical,
        "weight_sha256_prefix": fp_final[:16],
        "arms": [asdict(a) for a in arms],
        "sample_generations": sample_generations,
    }

    print("\n=== Pretrained HF Validation Summary ===")
    print(f"Weights bit-identical after detach: {weights_bit_identical} (sha256={fp_final[:16]}...)")
    header = (
        f"{'Arm':<26} | {'BlkRec':>6} | {'Cos':>8} | {'KL':>8} | {'Top1':>5} | "
        f"{'GenAgr':>6} | {'AnsHit':>6} | {'Cold ms':>8} | {'Warm ms':>8} | {'Skip%':>6} | {'ZB':>7}"
    )
    print(header)
    print("-" * len(header))
    for a in arms:
        print(
            f"{a.arm:<26} | {a.needle_block_recall:>6.2f} | {a.mean_logit_cosine:>8.5f} | "
            f"{a.mean_kl_nats:>8.4f} | {a.top1_match_rate:>5.2f} | {a.greedy_token_agreement:>6.2f} | "
            f"{a.needle_in_output_rate:>6.2f} | {a.cold_ttft_ms:>8.1f} | "
            f"{a.mean_warm_ttft_ms:>8.1f} | {a.mean_tokens_skipped_pct:>5.1f}% | "
            f"{a.zero_breaker_violations}/{a.zero_breaker_checks}"
        )

    print("\n=== Sample Greedy Outputs ===")
    for arm_name, rows in sample_generations.items():
        print(f"  [{arm_name}]")
        for r in rows:
            print(f"    needle={r['needle']} found={r['found']} -> {r['output']!r}")

    if out_path:
        Path(out_path).write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"\nSaved JSON report to {out_path}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate Photon2TorchEngine on a real pretrained HF model.")
    parser.add_argument("--model", default="HuggingFaceTB/SmolLM2-135M-Instruct")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument(
        "--no-think",
        action="store_true",
        help="Append '/no_think' to user queries (useful for Qwen3 thinking models).",
    )
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    run_eval(
        args.model,
        device=args.device,
        max_new_tokens=args.max_new_tokens,
        no_think=args.no_think,
        out_path=args.out,
    )


if __name__ == "__main__":
    main()
