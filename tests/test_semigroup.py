"""Tests for Semigroup KV compaction, Zero-Breaker invariant, causal DC, and inclusion-exclusion."""

from __future__ import annotations

import numpy as np

from photon2.semigroup import (
    CausalWelfordDC,
    audit_zero_breaker,
    compact_leaf_block,
    semigroup_merge,
    semigroup_merge_many,
    subtract_leaf_inclusion_exclusion,
)


def test_semigroup_associativity_mass_conservation_and_zero_breaker() -> None:
    rng = np.random.default_rng(123)
    raw_ks = [rng.standard_normal((4, 32, 64), dtype=np.float32) for _ in range(8)]
    raw_vs = [rng.standard_normal((4, 32, 64), dtype=np.float32) for _ in range(8)]
    leaves = [compact_leaf_block(k, v, block_index=i) for i, (k, v) in enumerate(zip(raw_ks, raw_vs))]

    # Associativity: ((a + b) + c) == (a + (b + c))
    left_assoc = semigroup_merge(semigroup_merge(leaves[0], leaves[1]), leaves[2])
    right_assoc = semigroup_merge(leaves[0], semigroup_merge(leaves[1], leaves[2]))
    assert left_assoc.mass == right_assoc.mass == 96.0
    assert np.allclose(left_assoc.k_summary, right_assoc.k_summary, atol=1e-5)
    assert np.allclose(left_assoc.v_summary, right_assoc.v_summary, atol=1e-5)

    # Full 256-token superblock: 0 Zero-Breaker violations across 4 heads x 512 random queries
    parent = semigroup_merge_many(leaves)
    assert parent.mass == 256.0
    all_raw_k = np.concatenate(raw_ks, axis=1)
    queries = rng.standard_normal((4, 512, 64), dtype=np.float32)
    violations, total = audit_zero_breaker(parent, all_raw_k, queries)
    assert total == 4 * 512
    assert violations == 0


def test_inclusion_exclusion_matches_exact_complement() -> None:
    rng = np.random.default_rng(77)
    leaves = [
        compact_leaf_block(
            rng.standard_normal((4, 32, 32), dtype=np.float32),
            rng.standard_normal((4, 32, 32), dtype=np.float32),
            block_index=i,
        )
        for i in range(4)
    ]
    parent = semigroup_merge_many(leaves)
    residual = subtract_leaf_inclusion_exclusion(parent, leaves[2])
    expected = semigroup_merge_many([leaves[0], leaves[1], leaves[3]])

    assert residual is not None
    assert residual.mass == expected.mass == 96.0
    assert residual.block_indices == (0, 1, 3)
    assert np.allclose(residual.k_summary, expected.k_summary, atol=1e-5)
    assert np.allclose(residual.v_summary, expected.v_summary, atol=1e-5)

    # Removing the sole remaining leaf yields None
    assert subtract_leaf_inclusion_exclusion(leaves[0], leaves[0]) is None


def test_causal_welford_dc_snapshot_prevents_branch_drift() -> None:
    rng = np.random.default_rng(5)
    prefix_k = rng.standard_normal((4, 64, 32), dtype=np.float32) + 1.5
    suffix_a = rng.standard_normal((4, 64, 32), dtype=np.float32) + 10.0
    suffix_b = rng.standard_normal((4, 64, 32), dtype=np.float32) - 10.0

    tracker = CausalWelfordDC((4, 32))
    tracker.update(prefix_k)
    snap = tracker.snapshot()
    assert np.allclose(snap.mean, prefix_k.mean(axis=1), atol=1e-5)

    # Branch A updates from snap without mutating Branch B
    branch_a = CausalWelfordDC.from_snapshot(snap)
    branch_a.update(suffix_a)

    branch_b = CausalWelfordDC.from_snapshot(snap)
    branch_b.update(suffix_b)

    assert np.allclose(branch_a.snapshot().mean, np.concatenate([prefix_k, suffix_a], axis=1).mean(axis=1), atol=1e-5)
    assert np.allclose(branch_b.snapshot().mean, np.concatenate([prefix_k, suffix_b], axis=1).mean(axis=1), atol=1e-5)
    # Original snapshot remains bit-identical
    assert np.allclose(snap.mean, prefix_k.mean(axis=1), atol=1e-6)
