"""Tests for the reproducible 3-suite evaluation harness (`photon2 eval`)."""

from __future__ import annotations

import pytest

from photon2.eval_harness import (
    evaluate_cloud_caching_arms,
    evaluate_local_torch_arms,
    evaluate_native_c11_speedup,
)
from photon2.native import native_available


def test_eval_local_torch_fork_on_query_beats_compressed_only() -> None:
    pytest.importorskip("torch")
    res = evaluate_local_torch_arms()
    arms = {a["arm"]: a for a in res["arms"]}

    comp = arms["compressed_only"]
    foq = arms["photon2_fork_on_query_k4"]
    full_k8v4 = arms["photon2_full_k8v4_restore"]

    # Compressed-only has 0% needle restoration; Fork-on-Query recovers 100% of planted needles!
    assert comp["needle_recall_rate"] == 0.0
    assert foq["needle_recall_rate"] == 1.0
    assert foq["zero_breaker_violations"] == 0
    assert foq["mean_tokens_skipped_pct"] > 50.0
    assert foq["mean_kl_nats"] <= comp["mean_kl_nats"]

    # Full k8v4 promotion matches Full-KV exact logits closely
    assert full_k8v4["mean_logit_cosine"] > 0.995
    assert full_k8v4["top1_match_rate"] == 1.0


def test_eval_cloud_caching_append_only_beats_naive_rag() -> None:
    res = evaluate_cloud_caching_arms(live_gemini=False)
    arms = {a["arm"]: a for a in res["arms"]}
    naive = arms["naive_rag_cloud_only"]
    photon = arms["photon2_append_only_hybrid"]

    assert naive["cloud_cache_hit_rate"] == 0.0
    assert photon["cloud_cache_hit_rate"] > 0.40
    assert photon["tpm_saved_locally"] > 0
    assert res["cost_reduction_pct"] > 50.0
    assert res["tpm_reduction_pct"] > 50.0


def test_eval_native_c11_speedup_reports_cleanly() -> None:
    res = evaluate_native_c11_speedup(iters=3)
    assert res["numpy_k8v4_pre_rope_ms"] > 0.0
    if native_available():
        assert res["c11_k8v4_pre_rope_ms"] > 0.0
        assert res["k8v4_speedup_x"] > 0.0
