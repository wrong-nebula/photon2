"""Reproducible 3-Suite Evaluation Harness (`photon2 eval`).

Suite 1 — Local Frozen-Transformer Arms:
    Full-KV vs Compressed-Only vs PHOTON2 Fork-on-Query vs PHOTON2 Full-Restore
    Measures multi-needle recall, logit cosine, ExStrata KL (nats), Top-1 parity,
    Zero-Breaker violations, and cold vs warm TTFT on a real frozen PyTorch GQA model.

Suite 2 — Cloud Implicit Caching & TPM Arbitrage:
    Naive RAG (re-sorting docs each turn + cloud fan-out) vs PHOTON2 Append-Only
    Evidence Ledger + Hybrid Router (local snap-back deflection + TPM-free fan-out).
    Supports both deterministic offline simulation and `--live-gemini`.

Suite 3 — Native C11 Kernel Speedup:
    Benchmarks portable C11 `_libphoton2` vs pure NumPy on k8v4 + Pre-RoPE,
    Semigroup compaction, and Zero-Breaker auditing.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
import tempfile
import time
from typing import Any

import numpy as np

from .backends import Gemini4InteractionsBackend, LocalPHOTONBackend
from .k8v4 import dequantize_k8v4, quantize_k8v4
from .native import (
    native_audit_zero_breaker,
    native_available,
    native_compact_leaf_block,
    native_dequantize_k8v4,
    native_quantize_k8v4,
)
from .prefix_compiler import (
    AppendOnlyEvidenceLedger,
    CanonicalPrefixCompiler,
    EvidenceChunk,
)
from .radix_cache import ImplicitRadixCache
from .router import HybridPHOTONRouter
from .semigroup import audit_zero_breaker, compact_leaf_block
from .types import DocumentRef, ModelConfig, RoPELayout, TurnStep


@dataclass(frozen=True)
class LocalArmMetrics:
    arm: str
    needle_recall_rate: float
    mean_logit_cosine: float
    mean_kl_nats: float
    top1_match_rate: float
    mean_ttft_ms: float
    mean_tokens_skipped_pct: float
    zero_breaker_violations: int
    zero_breaker_checks: int


@dataclass(frozen=True)
class CloudArmMetrics:
    arm: str
    cloud_calls: int
    local_calls: int
    cloud_input_tokens: int
    cloud_cached_tokens: int
    cloud_cache_hit_rate: float
    cloud_tpm_billed: int
    tpm_saved_locally: int
    total_cost_usd: float
    savings_vs_naive_usd: float


def evaluate_local_torch_arms(*, seed: int = 42) -> dict[str, Any]:
    """Compare Full-KV vs Compressed-Only vs PHOTON2 Fork-on-Query on a frozen PyTorch GQA model."""
    import torch
    import torch.nn.functional as F

    from .torch_engine import MiniFrozenTransformer, Photon2TorchEngine

    torch.manual_seed(seed)
    model = MiniFrozenTransformer(
        vocab_size=2048,
        d_model=64,
        n_layers=2,
        n_heads=4,
        n_kv_heads=2,
        rope_layout=RoPELayout.PRE_ROPE,
    )
    model.eval()

    # Build a multi-needle handbook (~750 tokens, needles placed inside archived prefix)
    lines = [
        f"Entry {i}: Telemetry node {i % 7} standard latency budget is {10 + (i % 5)} ms."
        for i in range(1, 95)
    ]
    needles = [
        (10, "Entry 11: Vault override cipher ORION882 issued by Geneva treasury.", "What cipher does Geneva treasury issue for vault override?", "ORION882"),
        (25, "Entry 26: Cryo manifold pressure valve KESTREL19 opens at 14 bar.", "Which cryo manifold pressure valve opens at 14 bar?", "KESTREL19"),
        (40, "Entry 41: Failover consensus runs protocol HELIOS7 across three zones.", "Which failover consensus protocol runs across three zones?", "HELIOS7"),
        (55, "Entry 56: Primary satellite relay uses frequency band VEGA940.", "What frequency band does the primary satellite relay use?", "VEGA940"),
        (68, "Entry 69: Thermal shutdown latch code PYRO303 resets manually.", "What is the thermal shutdown latch reset code?", "PYRO303"),
    ]
    for line_idx, text, _, _ in needles:
        lines[line_idx] = text
    doc = DocumentRef(doc_id="eval_handbook", text="\n".join(lines))

    compiler = CanonicalPrefixCompiler(block_size=32, min_prefix_tokens=192, trailing_window=64)
    cfg = ModelConfig(model="mini-frozen-gqa", thinking_level="high")
    system = "Answer precisely from the handbook."

    compiled_queries = [
        compiler.compile(
            config=cfg,
            system_instruction=system,
            user_query=q_text,
            documents=[doc],
        )
        for _, _, q_text, _ in needles
    ]
    # Locate ground-truth block index for each needle
    needle_blocks: list[int] = []
    for (_, _, _, token_str), comp in zip(needles, compiled_queries):
        found = next(b.block_index for b in comp.left_aligned_blocks if token_str in b.text)
        needle_blocks.append(found)

    # Arm 0: Exact Full-KV reference
    full_logits_list: list[torch.Tensor] = []
    full_times: list[float] = []
    with torch.no_grad():
        for comp in compiled_queries:
            ids = torch.tensor([list(comp.all_tokens)], dtype=torch.long)
            t0 = time.perf_counter()
            out = model(ids)[0, -1].float()
            full_times.append((time.perf_counter() - t0) * 1000.0)
            full_logits_list.append(out)

    arms: list[LocalArmMetrics] = [
        LocalArmMetrics(
            arm="full_kv_exact",
            needle_recall_rate=1.0,
            mean_logit_cosine=1.0,
            mean_kl_nats=0.0,
            top1_match_rate=1.0,
            mean_ttft_ms=round(float(np.mean(full_times)), 3),
            mean_tokens_skipped_pct=0.0,
            zero_breaker_violations=0,
            zero_breaker_checks=0,
        )
    ]

    with tempfile.TemporaryDirectory(prefix="photon2_eval_torch_") as tmpdir:
        for arm_name, top_k in (
            ("compressed_only", 0),
            ("photon2_fork_on_query_k4", 4),
            ("photon2_full_k8v4_restore", 64),
        ):
            cache = ImplicitRadixCache(
                n_kv_heads=2 * 2,
                head_dim=16,
                min_prefix_tokens=192,
                trailing_window=64,
                ssd_cache_dir=Path(tmpdir) / arm_name,
                encrypt_ssd=True,
                rope_layout=RoPELayout.PRE_ROPE,
                k8v4_group_size=16,
            )
            engine = Photon2TorchEngine(model, cache, device="cpu", rope_layout=RoPELayout.PRE_ROPE)
            try:
                # Warm the shared prefix once (simulating persistent workspace)
                cold_rep = engine.forward_compiled(compiled_queries[0], top_k_evidence=top_k)
                zb_v = cold_rep.zero_breaker_violations
                zb_c = cold_rep.zero_breaker_checks

                recalls: list[float] = []
                cosines: list[float] = []
                kls: list[float] = []
                top1s: list[float] = []
                ttfts: list[float] = []
                skipped_pcts: list[float] = []

                for comp, ref_logits, target_blk in zip(
                    compiled_queries, full_logits_list, needle_blocks
                ):
                    rep = engine.forward_compiled(comp, top_k_evidence=top_k, audit_breakers=True)
                    zb_v += rep.zero_breaker_violations
                    zb_c += rep.zero_breaker_checks

                    recalls.append(1.0 if target_blk in rep.promoted_block_indices else 0.0)
                    cand = rep.logits[0, -1].float()
                    cos = float(F.cosine_similarity(ref_logits.unsqueeze(0), cand.unsqueeze(0)).item())
                    p_ref = F.softmax(ref_logits, dim=-1)
                    log_p = F.log_softmax(cand, dim=-1)
                    kl = max(0.0, float(F.kl_div(log_p, p_ref, reduction="sum").item()))
                    cosines.append(cos)
                    kls.append(kl)
                    top1s.append(1.0 if int(torch.argmax(ref_logits)) == int(torch.argmax(cand)) else 0.0)
                    ttfts.append(rep.telemetry.ttft_ms)
                    skipped_pcts.append(100.0 * rep.tokens_skipped_via_cache / max(1, comp.total_tokens))

                arms.append(
                    LocalArmMetrics(
                        arm=arm_name,
                        needle_recall_rate=round(float(np.mean(recalls)), 4),
                        mean_logit_cosine=round(float(np.mean(cosines)), 6),
                        mean_kl_nats=round(float(np.mean(kls)), 6),
                        top1_match_rate=round(float(np.mean(top1s)), 4),
                        mean_ttft_ms=round(float(np.mean(ttfts)), 3),
                        mean_tokens_skipped_pct=round(float(np.mean(skipped_pcts)), 2),
                        zero_breaker_violations=zb_v,
                        zero_breaker_checks=zb_c,
                    )
                )
            finally:
                engine.detach()

    return {"suite": "local_torch_arms", "arms": [asdict(a) for a in arms]}


def evaluate_cloud_caching_arms(*, live_gemini: bool = False) -> dict[str, Any]:
    """Compare Naive RAG vs PHOTON2 Append-Only Ledger + Hybrid Router on Gemini 4 caching & TPM."""
    compiler = CanonicalPrefixCompiler(
        block_size=64, min_prefix_tokens=4096, trailing_window=2050
    )
    cfg = ModelConfig(model="gemini-4-neon", thinking_level="high")
    system = "Answer engineering operations questions accurately from the provided evidence."

    # Build 4 distinct documents totaling > 9,000 tokens
    docs = [
        DocumentRef(
            doc_id=f"doc_{k}",
            text="\n".join(
                f"Doc {k} clause {i}: Cluster {k}-{i % 5} runs SLA tier {i % 3 + 1} with code CODE_{k}_{i}."
                for i in range(1, 120)
            ),
        )
        for k in range(1, 5)
    ]

    # --- Arm A: Naive RAG (reorders top-k docs every turn + sends micro-turns & 5 fan-out calls to cloud) ---
    naive_cloud = Gemini4InteractionsBackend(live=live_gemini)
    naive_cost = 0.0
    naive_cached = 0
    naive_input = 0
    naive_calls = 0

    reordered_turns = [
        ([docs[0], docs[1], docs[2]], "Analyze SLA tier 1 across cluster 1."),
        ([docs[2], docs[0], docs[1]], "Confirm CODE_1_12."),  # Reordered -> busts 100% cache!
        ([docs[1], docs[3], docs[0]], "Compare cluster 2 and cluster 4."),  # Reordered -> busts 100% cache!
        ([docs[3], docs[2], docs[0]], "Check cluster 3 failover."),
        ([docs[0], docs[3], docs[2]], "Check cluster 4 latency."),
        ([docs[2], docs[1], docs[3]], "Check cluster 2 uptime."),
        ([docs[1], docs[0], docs[3]], "Check cluster 1 escalation."),
        ([docs[3], docs[0], docs[1]], "Synthesize all cluster policies."),
    ]
    for doc_list, q in reordered_turns:
        comp = compiler.compile(
            config=cfg, system_instruction=system, user_query=q, documents=doc_list
        )
        res = naive_cloud.generate(comp)
        naive_calls += 1
        naive_input += res.telemetry.total_input_tokens
        naive_cached += res.telemetry.total_cached_tokens
        naive_cost += res.telemetry.estimated_cost_usd

    naive_metrics = CloudArmMetrics(
        arm="naive_rag_cloud_only",
        cloud_calls=naive_calls,
        local_calls=0,
        cloud_input_tokens=naive_input,
        cloud_cached_tokens=naive_cached,
        cloud_cache_hit_rate=round(naive_cached / max(1, naive_input), 4),
        cloud_tpm_billed=naive_cloud.total_tpm_tokens_billed,
        tpm_saved_locally=0,
        total_cost_usd=round(naive_cost, 6),
        savings_vs_naive_usd=0.0,
    )

    # --- Arm B: PHOTON2 Append-Only Evidence Ledger + Hybrid Router ---
    with tempfile.TemporaryDirectory(prefix="photon2_eval_cloud_") as tmpdir:
        cache = ImplicitRadixCache(
            n_kv_heads=4,
            head_dim=64,
            min_prefix_tokens=4096,
            trailing_window=2050,
            ssd_cache_dir=Path(tmpdir) / "ssd",
        )
        local_be = LocalPHOTONBackend(cache)
        photon_cloud = Gemini4InteractionsBackend(live=live_gemini)
        router = HybridPHOTONRouter(compiler, local_be, photon_cloud)

        ledger = AppendOnlyEvidenceLedger()
        ledger.commit_initial(
            [EvidenceChunk(d.doc_id, d.doc_id, i, d.text) for i, d in enumerate(docs[:3])]
        )

        # Turn 1: Frontier cloud call warms Gemini 4 implicit cache with canonical Zone 3 docs[:3]
        router.route(
            config=cfg,
            system_instruction=system,
            user_query="Analyze SLA tier 1 across cluster 1.",
            documents=ledger.initial_documents,
            require_frontier=True,
            session_id="eval_s1",
        )
        # Turn 2: Short follow-up (< 2,050 tokens) deflected locally (avoids snap-back billing!)
        router.route(
            config=cfg,
            system_instruction=system,
            user_query="Confirm CODE_1_12.",
            documents=ledger.initial_documents,
            history=[TurnStep(role="user", content="Analyze SLA"), TurnStep(role="model", content="Done.")],
            require_frontier=False,
            session_id="eval_s1",
        )
        # Turn 3: Newly discovered doc_3 appended INLINE (never mutating Zone 3 docs[:3]!)
        delta = ledger.append_discovered([EvidenceChunk(docs[3].doc_id, docs[3].doc_id, 3, docs[3].text)])
        delta_txt = ledger.format_inline_delta(delta)
        router.route(
            config=cfg,
            system_instruction=system,
            user_query=f"{delta_txt}\n\nCompare cluster 2 and cluster 4.",
            documents=ledger.initial_documents,
            require_frontier=True,
            session_id="eval_s2",
        )
        # Turns 4-8: 4-reader local fan-out (0 cloud TPM) + 1 warm 95%-cached cloud synthesis!
        router.fan_out_local_then_synthesize(
            config=cfg,
            system_instruction=system,
            documents=ledger.initial_documents,
            sub_queries=[
                "Check cluster 3 failover.",
                "Check cluster 4 latency.",
                "Check cluster 2 uptime.",
                "Check cluster 1 escalation.",
            ],
            synthesis_prompt="Synthesize all cluster policies.",
            ledger=ledger,
        )

        st = router.stats
        photon_metrics = CloudArmMetrics(
            arm="photon2_append_only_hybrid",
            cloud_calls=st.cloud_calls,
            local_calls=st.local_calls,
            cloud_input_tokens=st.total_cloud_input_tokens,
            cloud_cached_tokens=st.total_cloud_cached_tokens,
            cloud_cache_hit_rate=round(st.cloud_cache_hit_rate, 4),
            cloud_tpm_billed=photon_cloud.total_tpm_tokens_billed,
            tpm_saved_locally=st.tpm_tokens_saved_locally,
            total_cost_usd=round(st.total_cost_usd, 6),
            savings_vs_naive_usd=round(max(0.0, naive_cost - st.total_cost_usd), 6),
        )

    return {
        "suite": "cloud_implicit_caching_and_tpm",
        "live_gemini": live_gemini,
        "arms": [asdict(naive_metrics), asdict(photon_metrics)],
        "cost_reduction_pct": round(
            100.0 * (naive_cost - photon_metrics.total_cost_usd) / max(1e-9, naive_cost), 2
        ),
        "tpm_reduction_pct": round(
            100.0
            * (naive_metrics.cloud_tpm_billed - photon_metrics.cloud_tpm_billed)
            / max(1, naive_metrics.cloud_tpm_billed),
            2,
        ),
    }


def evaluate_native_c11_speedup(*, iters: int = 5) -> dict[str, Any]:
    """Benchmark native C11 `_libphoton2` kernels against pure NumPy."""
    rng = np.random.default_rng(7)
    k = rng.standard_normal((8, 256, 128), dtype=np.float32)
    v = rng.standard_normal((8, 256, 128), dtype=np.float32)
    q = rng.standard_normal((8, 128, 128), dtype=np.float32)

    def _bench(fn) -> float:
        fn()  # warmup
        t0 = time.perf_counter()
        for _ in range(iters):
            fn()
        return (time.perf_counter() - t0) * 1000.0 / iters

    py_k8v4_ms = _bench(
        lambda: dequantize_k8v4(
            quantize_k8v4(k, v, group_size=32, rope_layout=RoPELayout.PRE_ROPE, use_native=False),
            target_position_offset=4096,
            use_native=False,
        )
    )
    py_sg_ms = _bench(lambda: compact_leaf_block(k, v, 0, use_native=False))
    sg_ref = compact_leaf_block(k, v, 0, use_native=False)
    py_zb_ms = _bench(lambda: audit_zero_breaker(sg_ref, k, q))

    out: dict[str, Any] = {
        "suite": "native_c11_speedup",
        "native_available": native_available(),
        "shape": list(k.shape),
        "numpy_k8v4_pre_rope_ms": round(py_k8v4_ms, 3),
        "numpy_semigroup_compact_ms": round(py_sg_ms, 3),
        "numpy_zero_breaker_audit_ms": round(py_zb_ms, 3),
    }
    if native_available():
        c_k8v4_ms = _bench(
            lambda: native_dequantize_k8v4(
                native_quantize_k8v4(k, v, group_size=32, rope_layout=RoPELayout.PRE_ROPE),
                target_position_offset=4096,
            )
        )
        c_sg_ms = _bench(lambda: native_compact_leaf_block(k, v, 0))
        c_zb_ms = _bench(lambda: native_audit_zero_breaker(sg_ref, k, q))
        out.update(
            {
                "c11_k8v4_pre_rope_ms": round(c_k8v4_ms, 3),
                "c11_semigroup_compact_ms": round(c_sg_ms, 3),
                "c11_zero_breaker_audit_ms": round(c_zb_ms, 3),
                "k8v4_speedup_x": round(py_k8v4_ms / max(1e-6, c_k8v4_ms), 2),
                "semigroup_speedup_x": round(py_sg_ms / max(1e-6, c_sg_ms), 2),
                "zero_breaker_speedup_x": round(py_zb_ms / max(1e-6, c_zb_ms), 2),
            }
        )
    return out


def run_full_eval(*, live_gemini: bool = False) -> dict[str, Any]:
    return {
        "local_torch": evaluate_local_torch_arms(),
        "cloud_caching": evaluate_cloud_caching_arms(live_gemini=live_gemini),
        "native_c11": evaluate_native_c11_speedup(),
    }
