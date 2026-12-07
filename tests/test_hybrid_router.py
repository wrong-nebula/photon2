"""Tests for Layer 4 & 5: .photon v2 Manifest, Local/Gemini 4 Backends, and Hybrid Router."""

from __future__ import annotations

from pathlib import Path

import pytest

from photon2.backends import (
    Gemini4InteractionsBackend,
    LocalPHOTONBackend,
    PhotonV2Manifest,
)
from photon2.prefix_compiler import (
    AppendOnlyEvidenceLedger,
    CanonicalPrefixCompiler,
    EvidenceChunk,
)
from photon2.radix_cache import ImplicitRadixCache
from photon2.router import HybridPHOTONRouter
from photon2.types import CacheTier, DocumentRef, ModelConfig, TurnStep


def _long_manual_text() -> str:
    lines = [
        f"Policy {i}: Standard service tier {i % 3 + 1} uptime is 99.95 percent in zone {i % 4 + 1}."
        for i in range(1, 360)
    ]
    lines[30] = "Policy 31: Escalate disputes above 5000 USD to regional finance desk FIN-77."
    lines[280] = "Policy 281: Disaster recovery failover uses protocol ATLAS-4."
    return "\n".join(lines)


def test_photon_v2_manifest_rejects_non_left_alignment(tmp_path: Path) -> None:
    bad = PhotonV2Manifest(model_id="test", chunk_alignment="right")
    with pytest.raises(ValueError, match="chunk_alignment='left'"):
        bad.validate()

    good = PhotonV2Manifest(
        model_id="Qwen3.5-4B",
        base_shards=("model-00001-of-00002.gguf", "model-00002-of-00002.gguf"),
        base_sha256="a" * 64,
    )
    out = good.write(tmp_path / "model.photon.json")
    reloaded = PhotonV2Manifest.from_json(out.read_text(encoding="utf-8"))
    assert reloaded == good


def test_hybrid_router_snapback_deflection_fanout_and_95pct_cloud_cache(tmp_path: Path) -> None:
    compiler = CanonicalPrefixCompiler(
        block_size=64,
        min_prefix_tokens=4096,
        trailing_window=2050,
    )
    cache = ImplicitRadixCache(
        n_kv_heads=2,
        head_dim=32,
        min_prefix_tokens=4096,
        trailing_window=2050,
        ssd_cache_dir=tmp_path / "ssd",
    )
    local_be = LocalPHOTONBackend(cache)
    cloud_be = Gemini4InteractionsBackend(live=False)
    router = HybridPHOTONRouter(compiler, local_be, cloud_be)

    cfg = ModelConfig(model="gemini-4-neon", thinking_level="high")
    system = "Answer policy questions concisely using only the manual."
    manual_text = _long_manual_text()
    doc = DocumentRef(doc_id="handbook", text=manual_text)

    # 1. Initial frontier cloud call populates Gemini 4 implicit cache (> 4,096 tokens)
    c1 = router.route(
        config=cfg,
        system_instruction=system,
        user_query="What is the escalation desk for billing disputes above 5000 USD?",
        documents=[doc],
        require_frontier=True,
        session_id="s1",
    )
    assert c1.telemetry.total_input_tokens >= 4096
    assert c1.telemetry.cache_tier == CacheTier.MISS
    assert c1.telemetry.total_cached_tokens == 0

    # 2. Short follow-up turn (delta < 2,050 tokens) is deflected to Local PHOTON!
    short_followup = router.route(
        config=cfg,
        system_instruction=system,
        user_query="Confirm code FIN-77.",
        documents=[doc],
        history=[TurnStep(role="user", content="Q1"), TurnStep(role="model", content="FIN-77")],
        require_frontier=False,
        session_id="s1",
    )
    assert short_followup.telemetry.backend_name == "local_photon"
    assert "snapback_deflect" in short_followup.telemetry.route_reason
    assert router.stats.snapback_deflections == 1

    # 3. Second frontier call with identical Zone 1-3 prefix hits Gemini 4 95% implicit cache!
    c2 = router.route(
        config=cfg,
        system_instruction=system,
        user_query="Which disaster recovery failover protocol is mandated in Policy 281?",
        documents=[doc],
        require_frontier=True,
        session_id="s2",
    )
    assert c2.telemetry.cache_tier == CacheTier.CLOUD_IMPLICIT
    assert c2.telemetry.cache_hit_rate > 0.60
    assert c2.telemetry.savings_usd > 0.0
    assert c2.telemetry.estimated_cost_usd < c2.telemetry.baseline_cost_usd

    # 4. TPM-free multi-agent local fan-out (5 readers = 0 cloud TPM, 1 cloud synthesis)
    tpm_before = cloud_be.total_tpm_tokens_billed
    ledger = AppendOnlyEvidenceLedger()
    ledger.commit_initial([EvidenceChunk("handbook", "handbook", 0, manual_text)])
    readers, synth = router.fan_out_local_then_synthesize(
        config=cfg,
        system_instruction=system,
        documents=[doc],
        sub_queries=[
            "Find FIN-77 escalation policy.",
            "Find ATLAS-4 failover policy.",
            "Check tier 1 uptime.",
            "Check tier 2 uptime.",
            "Check tier 3 uptime.",
        ],
        synthesis_prompt="Produce a 3-bullet executive summary.",
        ledger=ledger,
    )
    assert len(readers) == 5
    # Subsequent local fan-out readers hit the shared read-only VRAM prefix!
    assert all(r.telemetry.cache_tier != CacheTier.MISS for r in readers[1:])
    assert synth.telemetry.cache_tier == CacheTier.CLOUD_IMPLICIT
    # Cloud TPM increased by ONLY the 1 synthesis call (not 5 + 1 = 6 calls!)
    assert cloud_be.total_tpm_tokens_billed == tpm_before + synth.telemetry.total_input_tokens
    assert router.stats.tpm_tokens_saved_locally >= sum(
        r.telemetry.total_input_tokens for r in readers
    )


def test_private_requests_never_leave_local_backend(tmp_path: Path) -> None:
    compiler = CanonicalPrefixCompiler(block_size=32, min_prefix_tokens=64, trailing_window=32)
    cache = ImplicitRadixCache(
        n_kv_heads=2, head_dim=32, min_prefix_tokens=64, trailing_window=32, zdr=True
    )
    router = HybridPHOTONRouter(compiler, LocalPHOTONBackend(cache), Gemini4InteractionsBackend())
    res = router.route(
        config=ModelConfig(),
        system_instruction="Private workspace.",
        user_query="Analyze confidential payload.",
        private=True,
        require_frontier=True,  # private=True takes precedence!
    )
    assert res.telemetry.backend_name == "local_photon"
    assert router.stats.cloud_calls == 0


def test_live_gemini_strict_api_key_only_guard(monkeypatch: pytest.MonkeyPatch) -> None:
    """Live mode must require explicit GEMINI_API_KEY and reject OAuth bearer tokens."""
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(ValueError, match="explicit GEMINI_API_KEY"):
        Gemini4InteractionsBackend(live=True)

    with pytest.raises(ValueError, match="Refusing OAuth/bearer token"):
        Gemini4InteractionsBackend(live=True, api_key="ya29.fake_oauth_session_token")


def test_cli_live_smoke_dry_run() -> None:
    from photon2.cli import main

    assert main(["live-smoke", "--dry-run"]) == 0
