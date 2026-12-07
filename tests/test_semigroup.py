"""Tests for Semigroup KV compaction, Zero-Breaker invariant, causal DC, and inclusion-exclusion."""

from __future__ import annotations

import numpy as np

from photon2.semigroup import (
    CausalWelfordDC,
    audit_zero_breaker,
    compact_leaf_block,
    compact_leaf_block_fps,
    merge_summaries_fps,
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


def test_msa2_query_probe_and_unbalanced_fps_kmeans_preserve_zero_breaker_and_isolate_outliers() -> None:
    rng = np.random.default_rng(2026)
    h_kv, t_len, d = 4, 32, 64
    k_raw = rng.standard_normal((h_kv, t_len, d), dtype=np.float32) * 0.2
    v_raw = rng.standard_normal((h_kv, t_len, d), dtype=np.float32)

    # Plant one sharp outlier needle key at a DIFFERENT token index on each head!
    needle_positions = [3, 11, 22, 29]
    for h, pos in enumerate(needle_positions):
        k_raw[h, pos] = np.ones((d,), dtype=np.float32) * 5.0
        v_raw[h, pos] = np.full((d,), float(h + 10), dtype=np.float32)

    # 1. Exact Log-Sum-Exp Entropy-Matched Softmax Probe (`q_hat = E[q]`):
    #    - 100% Zero-Breaker safe
    #    - Exact partition-function conservation at q_hat: <q_hat, k_hat>/sqrt(d) + log(m_eff) == logsumexp(<q_hat, k_i>/sqrt(d))
    #    - Strict effective-mass cap: 1.0 <= m_eff <= T (never overestimates outlier/sink mass!)
    q_probe = rng.standard_normal((h_kv, d), dtype=np.float32)
    probe_leaf = compact_leaf_block(k_raw, v_raw, block_index=0, query_probe=q_probe)
    queries = rng.standard_normal((h_kv, 256, d), dtype=np.float32)
    v_cnt, total = audit_zero_breaker(probe_leaf, k_raw, queries)
    assert v_cnt == 0 and total == h_kv * 256
    assert probe_leaf.head_masses is not None
    assert np.all(probe_leaf.head_masses >= 1.0 - 1e-5) and np.all(probe_leaf.head_masses <= float(t_len) + 1e-5)

    scale = 1.0 / np.sqrt(float(d))
    raw_s = np.einsum("hd,htd->ht", q_probe.astype(np.float64), k_raw.astype(np.float64)) * scale
    raw_log_z = np.log(np.sum(np.exp(raw_s - raw_s.max(axis=-1, keepdims=True)), axis=-1)) + raw_s.max(axis=-1)
    leaf_log_z = (
        np.einsum("hd,hd->h", q_probe.astype(np.float64), probe_leaf.k_summary.astype(np.float64)) * scale
        + probe_leaf.log_mass_bias_per_head.astype(np.float64)
    )
    assert np.allclose(leaf_log_z, raw_log_z, atol=1e-4)

    # 2. Unbalanced FPS L2 K-Means (K=2, without probe) conserves exact token mass sum_c m_{h,c} == T
    #    and isolates each head's planted outlier needle into a singleton cluster (mass == 1.0!)
    centroids_vnorm = compact_leaf_block_fps(k_raw, v_raw, block_index=0, n_centroids=2)
    assert len(centroids_vnorm) == 2
    mass_sum = np.sum([c.head_masses for c in centroids_vnorm], axis=0)
    assert np.allclose(mass_sum, np.full((h_kv,), float(t_len)), atol=1e-4)

    for h, pos in enumerate(needle_positions):
        head_masses_h = [float(c.head_masses[h]) for c in centroids_vnorm]
        assert min(head_masses_h) == 1.0
        singleton_c = centroids_vnorm[int(np.argmin(head_masses_h))]
        assert np.allclose(singleton_c.k_summary[h], k_raw[h, pos], atol=1e-5)
        assert np.allclose(singleton_c.v_summary[h], v_raw[h, pos], atol=1e-5)

    for c in centroids_vnorm:
        cv, ct = audit_zero_breaker(c, k_raw, queries)
        assert cv == 0 and ct == h_kv * 256

    # 3. Unbalanced FPS + Query Probe conserves exact total Log-Sum-Exp Z(q_hat) across clusters
    #    AND associative Log-Sum-Exp semigroup_merge satisfies ((a + b) + c) == (a + (b + c))!
    centroids_probe = compact_leaf_block_fps(k_raw, v_raw, block_index=0, n_centroids=2, query_probe=q_probe)
    c_terms = np.stack(
        [
            np.einsum("hd,hd->h", q_probe.astype(np.float64), c.k_summary.astype(np.float64)) * scale
            + c.log_mass_bias_per_head.astype(np.float64)
            for c in centroids_probe
        ],
        axis=1,
    )
    fps_log_z = np.log(np.sum(np.exp(c_terms - c_terms.max(axis=-1, keepdims=True)), axis=-1)) + c_terms.max(axis=-1)
    assert np.allclose(fps_log_z, raw_log_z, atol=1e-4)
    for c in centroids_probe:
        cv, _ = audit_zero_breaker(c, k_raw, queries)
        assert cv == 0

    b1_k = rng.standard_normal((h_kv, t_len, d), dtype=np.float32) * 0.2
    b1_v = rng.standard_normal((h_kv, t_len, d), dtype=np.float32)
    b2_k = rng.standard_normal((h_kv, t_len, d), dtype=np.float32) * 0.2
    b2_v = rng.standard_normal((h_kv, t_len, d), dtype=np.float32)
    l0 = probe_leaf
    l1 = compact_leaf_block(b1_k, b1_v, block_index=1, query_probe=q_probe)
    l2 = compact_leaf_block(b2_k, b2_v, block_index=2, query_probe=q_probe)
    left_m = semigroup_merge(semigroup_merge(l0, l1, query_probe=q_probe), l2, query_probe=q_probe)
    right_m = semigroup_merge(l0, semigroup_merge(l1, l2, query_probe=q_probe), query_probe=q_probe)
    assert np.allclose(left_m.k_summary, right_m.k_summary, atol=1e-5)
    assert np.allclose(left_m.v_summary, right_m.v_summary, atol=1e-5)
    assert np.allclose(left_m.head_masses, right_m.head_masses, atol=1e-4)

    # 4. Superblock FPS merge preserves total mass and Zero-Breaker across 4 leaves
    all_leaves = list(centroids_vnorm)
    raw_blocks = [k_raw]
    for blk_idx in range(1, 4):
        kb = rng.standard_normal((h_kv, t_len, d), dtype=np.float32) * 0.2
        vb = rng.standard_normal((h_kv, t_len, d), dtype=np.float32)
        raw_blocks.append(kb)
        all_leaves.extend(compact_leaf_block_fps(kb, vb, block_index=blk_idx, n_centroids=2))

    sb = merge_summaries_fps(all_leaves, n_centroids=3)
    assert len(sb) == 3
    sb_mass = np.sum([s.head_masses for s in sb], axis=0)
    assert np.allclose(sb_mass, np.full((h_kv,), float(4 * t_len)), atol=1e-3)
    all_raw_k = np.concatenate(raw_blocks, axis=1)
    for s in sb:
        sv, _ = audit_zero_breaker(s, all_raw_k, queries)
        assert sv == 0
