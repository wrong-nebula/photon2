#!/usr/bin/env python3
"""Live end-to-end Hybrid PHOTON2 showcase:
  - Tier 0 (Worker / Fan-Out / Snap-Back): OpenRouter `:free` via OpenAICompatLocalBackend
  - Local Retrieval: 64-bit Byte-Engram 2-Hop Index + Append-Only Evidence Ledger
  - Tier 1 (Coordinator): Live Google Gemini Interactions API with automatic
    `previous_interaction_id` implicit caching.

Usage:
  GEMINI_API_KEY=... OPENROUTER_API_KEY=... PYTHONPATH=src python3 scripts/run_hybrid_live.py
"""

from __future__ import annotations

import os
import time

from photon2 import (
    AppendOnlyEvidenceLedger,
    ByteEngramIndex,
    CanonicalPrefixCompiler,
    DocumentRef,
    EvidenceChunk,
    Gemini4InteractionsBackend,
    HybridPHOTONRouter,
    ModelConfig,
    OpenAICompatLocalBackend,
    TurnStep,
)


def main() -> int:
    gemini_model = os.environ.get("PHOTON2_GEMINI_MODEL", "gemini-3.5-flash-lite")
    or_model = os.environ.get("PHOTON2_OPENROUTER_MODEL", "nvidia/nemotron-3.5-lightning:free")
    or_key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if not or_key:
        raise RuntimeError("Set OPENROUTER_API_KEY in the environment.")

    # 1. Build a ~12K-token operations handbook with 3 planted needles
    lines = [
        f"Policy {i}: Standard SLA window is {(i % 3 + 1) * 2} hours for "
        f"Tier-{i % 3 + 1} accounts in Region-{i % 5 + 1}. Routine renewals auto-approve."
        for i in range(1, 360)
    ]
    lines[35] = (
        "Policy 36 (ESCALATION): Billing disputes above 5000 USD route to "
        "Zurich Regional Treasury under code ZRH-9941."
    )
    lines[175] = (
        "Policy 176 (DR FAILOVER): Cold standby failover for QuantumLedger clusters "
        "triggers after 17 seconds via protocol HELIOS-7."
    )
    lines[290] = (
        "Policy 291 (COMPLIANCE): Audit logs retain encrypted snapshots for "
        "12 hours in SSD tier under policy ARC-404."
    )
    manual = "\n".join(lines)
    doc = DocumentRef(doc_id="ops_handbook_v2", text=manual)

    compiler = CanonicalPrefixCompiler(
        block_size=64, min_prefix_tokens=4096, trailing_window=2050
    )
    cfg = ModelConfig(model=gemini_model, thinking_level="low")
    system = "Answer concisely in 1-2 sentences using strictly the provided handbook and findings."

    # 2. Local Byte-Engram 2-Hop pre-indexing (CPU < 5 ms)
    t_idx0 = time.perf_counter()
    probe = compiler.compile(
        config=cfg, system_instruction=system, user_query="probe", documents=[doc]
    )
    engram = ByteEngramIndex()
    for b in probe.left_aligned_blocks:
        engram.add_block(b.block_index, b.text)
    idx_ms = (time.perf_counter() - t_idx0) * 1000.0

    t_q0 = time.perf_counter()
    needle_hits = [
        engram.retrieve("Zurich Regional Treasury disputes code", top_k=1)[0].block_index,
        engram.retrieve("QuantumLedger failover quorum protocol", top_k=1)[0].block_index,
        engram.retrieve("encrypted snapshots SSD retention policy", top_k=1)[0].block_index,
    ]
    q_ms = (time.perf_counter() - t_q0) * 1000.0
    print(
        f"[0] Local Byte-Engram   | indexed {len(probe.left_aligned_blocks)} blocks in {idx_ms:.1f}ms "
        f"| 3-needle lookup in {q_ms:.2f}ms -> blocks {needle_hits}"
    )

    # 3. Wire HybridPHOTONRouter: Tier-0 OpenRouter (:free) + Tier-1 Live Gemini Interactions
    worker_be = OpenAICompatLocalBackend(
        "https://openrouter.ai/api/v1",
        model=or_model,
        api_key=or_key,
        cache_prompt=False,
        max_tokens=256,
        name=f"openrouter:{or_model}",
    )
    cloud_be = Gemini4InteractionsBackend(live=True)
    router = HybridPHOTONRouter(compiler, worker_be, cloud_be)

    # 4. Step A: 3x Worker Fan-Out on OpenRouter (:free, 0 Gemini TPM) -> 1 Live Gemini Synthesis
    ledger = AppendOnlyEvidenceLedger()
    ledger.commit_initial([EvidenceChunk("ops_handbook_v2", "ops_handbook_v2", 0, manual)])
    readers, synth1 = router.fan_out_local_then_synthesize(
        config=cfg,
        system_instruction=system,
        documents=[doc],
        sub_queries=[
            "What code and desk handle billing disputes above 5000 USD?",
            "What protocol and seconds govern QuantumLedger cold standby failover?",
            "What policy code governs 12-hour encrypted SSD audit log retention?",
        ],
        synthesis_prompt=(
            "Combine the three policy codes (escalation, failover, compliance) "
            "into one concise bullet list."
        ),
        ledger=ledger,
    )
    for i, r in enumerate(readers, 1):
        t = r.telemetry
        print(
            f"[1.{i}] OpenRouter Worker | cached={t.total_cached_tokens:5d}/{t.total_input_tokens} "
            f"({t.cache_hit_rate:5.1%}) | ttft={t.ttft_ms:6.0f}ms | route={t.route_reason}"
        )

    t1 = synth1.telemetry
    print(
        f"[2] Gemini Coord Turn 1 | tier={t1.cache_tier.value:<14} "
        f"| cached={t1.total_cached_tokens:5d}/{t1.total_input_tokens} ({t1.cache_hit_rate:5.1%}) "
        f"| ttft={t1.ttft_ms:6.0f}ms"
    )
    print(f"    Answer: {synth1.text.strip()[:260]}")

    # 5. Step B: Short <2,050-tok follow-up deflected away from Gemini to OpenRouter (:free)
    router._last_compiled_by_session["hybrid_demo"] = probe
    micro = router.route(
        config=cfg,
        system_instruction=system,
        user_query="Confirm the 3 policy codes: ZRH-9941, HELIOS-7, ARC-404.",
        documents=[doc],
        history=[TurnStep(role="user", content="List codes"), TurnStep(role="model", content="Done")],
        require_frontier=False,
        session_id="hybrid_demo",
    )
    tm = micro.telemetry
    print(
        f"[3] Snap-Back Deflect   | backend={tm.backend_name} "
        f"| cached={tm.total_cached_tokens:5d}/{tm.total_input_tokens} ({tm.cache_hit_rate:5.1%}) "
        f"| route={tm.route_reason}"
    )

    # 6. Step C: Turn 2 Frontier Follow-Up on Gemini (chains previous_interaction_id automatically!)
    synth2 = router.route(
        config=cfg,
        system_instruction=system,
        user_query=(
            "Which single policy from the handbook mentions both a dollar amount and a city, "
            "and what are they?"
        ),
        documents=ledger.initial_documents,
        require_frontier=True,
        session_id="fanout_coordinator",
    )
    t2 = synth2.telemetry
    print(
        f"[4] Gemini Coord Turn 2 | tier={t2.cache_tier.value:<14} "
        f"| cached={t2.total_cached_tokens:5d}/{t2.total_input_tokens} ({t2.cache_hit_rate:5.1%}) "
        f"| ttft={t2.ttft_ms:6.0f}ms | saved=${t2.savings_usd:.5f}"
    )
    print(f"    Answer: {synth2.text.strip()[:260]}")

    s = router.stats
    print("\n=== LIVE HYBRID SUMMARY ===")
    print(
        f"Worker calls (OpenRouter :free): {s.local_calls} "
        f"| avg worker cache hit: {s.local_cache_hit_rate:.1%} "
        f"| Gemini TPM saved: {s.tpm_tokens_saved_locally:,} tok"
    )
    print(
        f"Cloud calls  (Gemini live)     : {s.cloud_calls} "
        f"| cloud cache hit:      {s.cloud_cache_hit_rate:.1%} "
        f"| Snap-back deflections: {s.snapback_deflections}"
    )
    print(f"Gemini Turn 2 raw_usage        : {cloud_be.last_raw_usage}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
