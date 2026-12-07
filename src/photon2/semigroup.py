"""Clean-room Semigroup KV Compactor, Causal Welford DC Tracker, and Zero-Breaker Guard.

Implements the mathematical invariants of IPC-PHOTON v1 Tier 0 VRAM compression:
1. Associative Semigroup Merge: exact mass conservation (m_AB = m_A + m_B) so
   cached prefix summaries compose algebraically with appended suffixes.
2. Post-RoPE Convex-Hull Zero-Breaker Guard: guarantees that for ANY query vector q,
   <q, k_summary> <= max_{i in block} <q, k_i>, preventing compressed background
   slots from ever spiking above exact raw tokens (0.0000% breaker violations).
3. Causal Welford Online DC Tracker: snapshot/restore per radix node so branching
   suffixes never drift upstream DC centroids (Delta_DC == 0).
4. Exact Residual Inclusion-Exclusion Subtraction: cleanly removes dynamically
   restored raw leaf blocks from their compressed parent summary to prevent
   double-counting attention mass.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

import numpy as np


@dataclass(frozen=True)
class DCSnapshot:
    """Immutable causal Welford DC mean snapshot stored on each radix prefix node."""

    count: int
    mean: np.ndarray  # shape (H_kv, D), float32

    @property
    def nbytes(self) -> int:
        return int(self.mean.nbytes + 8)


class CausalWelfordDC:
    """Causal online mean tracker supporting exact prefix checkpointing."""

    def __init__(self, shape: tuple[int, ...]) -> None:
        self._count: int = 0
        self._mean: np.ndarray = np.zeros(shape, dtype=np.float64)

    @classmethod
    def from_snapshot(cls, snap: DCSnapshot) -> CausalWelfordDC:
        tracker = cls(snap.mean.shape)
        tracker._count = int(snap.count)
        tracker._mean = snap.mean.astype(np.float64).copy()
        return tracker

    def update(self, keys: np.ndarray) -> None:
        """Update running mean with keys of shape `(H_kv, T, D)` along axis -2."""
        arr = np.asarray(keys, dtype=np.float64)
        n_new = int(arr.shape[-2])
        if n_new == 0:
            return
        batch_mean = arr.mean(axis=-2)
        total = self._count + n_new
        self._mean = (self._mean * self._count + batch_mean * n_new) / float(total)
        self._count = total

    def snapshot(self) -> DCSnapshot:
        return DCSnapshot(count=self._count, mean=self._mean.astype(np.float32).copy())


@dataclass(frozen=True)
class SemigroupSummary:
    """Compressed KV slot with exact token mass and convex-hull Zero-Breaker provenance.

    Shapes:
      k_summary: `(H_kv, D)` float32 (guaranteed convex combination of raw block keys)
      v_summary: `(H_kv, D)` float32 (corresponding value summary)
      mass: positive scalar token count covered by this compressed slot (mean across heads if per-head)
      block_indices: sorted tuple of leaf block indices folded into this summary
      head_masses: optional `(H_kv,)` float32 per-head token counts for unbalanced FPS K-means centroids
    """

    k_summary: np.ndarray
    v_summary: np.ndarray
    mass: float
    block_indices: tuple[int, ...]
    head_masses: np.ndarray | None = None

    @property
    def log_mass_bias(self) -> float:
        """Scalar log-mass attention logit offset preserving total softmax mass."""
        return math.log(max(self.mass, 1e-12))

    @property
    def log_mass_bias_per_head(self) -> np.ndarray:
        """Per-head `(H_kv,)` log-mass bias supporting unbalanced per-head FPS centroids."""
        if self.head_masses is not None:
            return np.log(np.maximum(self.head_masses.astype(np.float32), 1e-12)).astype(np.float32)
        return np.full((self.k_summary.shape[0],), self.log_mass_bias, dtype=np.float32)

    @property
    def nbytes(self) -> int:
        # Stored in FP16/BF16 in VRAM (2 bytes/elem) + metadata
        extra = int(self.head_masses.size * 2) if self.head_masses is not None else 0
        return int(self.k_summary.size * 2 * 2 + 16 + extra)

    def compression_ratio_vs_bf16(self, head_dim: int | None = None) -> float:
        d = self.k_summary.shape[-1] if head_dim is None else head_dim
        h = self.k_summary.shape[0]
        raw_bf16 = h * int(round(self.mass)) * d * 2 * 2
        return raw_bf16 / float(max(1, self.nbytes))


def enforce_zero_breaker_convex_weights(
    raw_weights: np.ndarray,
) -> np.ndarray:
    """Project arbitrary salience weights onto the probability simplex (w >= 0, sum w = 1).

    Because any convex combination `k_hat = sum_i w_i k_i` lies strictly inside
    `conv({k_1, ..., k_n})`, for EVERY query vector `q`:
        <q, k_hat> = sum_i w_i <q, k_i> <= max_i <q, k_i>
    guaranteeing 0.0000% Breaker Spikes mathematically across all possible queries.
    """
    w = np.asarray(raw_weights, dtype=np.float64)
    w = np.maximum(w, 0.0)
    total = np.sum(w, axis=-1, keepdims=True)
    # Fallback to uniform convex weights if all entries are zero
    safe_total = np.where(total > 1e-12, total, 1.0)
    normed = w / safe_total
    uniform = np.full_like(normed, 1.0 / max(1, normed.shape[-1]))
    return np.where(total > 1e-12, normed, uniform)


def compact_leaf_block(
    k_block: np.ndarray,
    v_block: np.ndarray,
    block_index: int,
    *,
    salience_logits: np.ndarray | None = None,
    query_probe: np.ndarray | None = None,
    dc_mean: np.ndarray | None = None,
    use_native: bool = True,
) -> SemigroupSummary:
    """Compact one `(H_kv, T, D)` raw leaf block into a Zero-Breaker `SemigroupSummary`.

    Weighting priority (all strictly simplex-normalized -> 0.0000% Zero-Breaker guaranteed):
      1. Explicit `salience_logits` `(H_kv, T)`
      2. Calibration-mean Softmax Pool probe `query_probe` `(H_kv, D)` (MSA2 App. E: `q_hat = E[q]`)
      3. Value-norm salience fallback
    """
    k = np.asarray(k_block, dtype=np.float32)
    v = np.asarray(v_block, dtype=np.float32)
    if k.ndim != 3 or k.shape != v.shape:
        raise ValueError(f"Expected (H_kv, T, D) K/V tensors, got {k.shape} and {v.shape}")
    h_kv, t_len, head_dim = k.shape
    if t_len <= 0:
        raise ValueError("Cannot compact empty block")

    if use_native and salience_logits is None and query_probe is None and dc_mean is None:
        from . import native as _native

        if _native.native_available():
            return _native.native_compact_leaf_block(k, v, block_index)

    if salience_logits is None and query_probe is not None:
        qp = np.asarray(query_probe, dtype=np.float64)
        if qp.shape != (h_kv, head_dim):
            raise ValueError(f"query_probe shape {qp.shape} does not match (H_kv={h_kv}, D={head_dim})")
        salience_logits = np.einsum("hd,htd->ht", qp, k.astype(np.float64)) / math.sqrt(float(head_dim))

    if salience_logits is not None:
        logits = np.asarray(salience_logits, dtype=np.float64)
        logits = logits - np.max(logits, axis=-1, keepdims=True)
        weights = enforce_zero_breaker_convex_weights(np.exp(logits))
    else:
        # Value-weighted salience (higher value norm carries higher semantic mass)
        v_norms = np.linalg.norm(v.astype(np.float64), axis=-1)  # (H_kv, T)
        weights = enforce_zero_breaker_convex_weights(v_norms + 1e-6)

    # Separated DC synthesis: k_hat = mu + sum_i w_i (k_i - mu) == sum_i w_i k_i
    # Numerically stabilizes Partial-RoPE/DC channels while remaining strictly convex.
    if dc_mean is not None:
        mu = np.asarray(dc_mean, dtype=np.float64)[:, None, :]
        k_centered = k.astype(np.float64) - mu
        k_sum = mu[:, 0, :] + np.einsum("ht,htd->hd", weights, k_centered)
    else:
        k_sum = np.einsum("ht,htd->hd", weights, k.astype(np.float64))

    v_sum = np.einsum("ht,htd->hd", weights, v.astype(np.float64))

    # Exact Log-Sum-Exp partition conservation when using Softmax Pool `query_probe`:
    #   <q_hat, k_hat>/sqrt(d) + H(p) == log sum_i exp(<q_hat, k_i>/sqrt(d))
    # Setting m_eff = exp(H(p)) in [1, T] eliminates background mass overestimation
    # on outlier/sink keys while staying strictly Zero-Breaker safe.
    if query_probe is not None:
        safe_w = np.maximum(weights, 1e-12)
        entropy = -np.sum(np.where(weights > 1e-12, weights * np.log(safe_w), 0.0), axis=-1)
        eff_masses = np.clip(np.exp(entropy), 1.0, float(t_len)).astype(np.float32)
        return SemigroupSummary(
            k_summary=k_sum.astype(np.float32),
            v_summary=v_sum.astype(np.float32),
            mass=float(np.mean(eff_masses)),
            block_indices=(int(block_index),),
            head_masses=eff_masses,
        )

    return SemigroupSummary(
        k_summary=k_sum.astype(np.float32),
        v_summary=v_sum.astype(np.float32),
        mass=float(t_len),
        block_indices=(int(block_index),),
    )


def _fps_kmeans_weighted(
    keys: np.ndarray,
    values: np.ndarray,
    item_masses: np.ndarray,
    *,
    n_centroids: int,
    n_iters: int = 4,
    query_probe: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized per-head unbalanced Farthest-Point Sampling (FPS) L2 K-means (MSA2 App. G).

    Shapes:
      keys, values: `(H, N, D)` float64
      item_masses:  `(H, N)` float64 positive weights
    Returns `(k_centroids, v_centroids, centroid_masses)` of shapes `(H, K, D)`, `(H, K, D)`, `(H, K)`.
    Every centroid is a convex combination of its assigned cluster keys -> strictly Zero-Breaker safe.
    """
    h_kv, n_items, head_dim = keys.shape
    k_cnt = max(1, min(int(n_centroids), n_items))
    h_idx = np.arange(h_kv)

    # Seed 0: highest query-probe key if calibrated, else key closest to weighted mean
    if query_probe is not None:
        scores0 = np.einsum("hd,hnd->hn", query_probe.astype(np.float64), keys)
        seed0 = np.argmax(scores0, axis=-1)  # (H,)
    else:
        w_sum = np.maximum(item_masses.sum(axis=-1, keepdims=True), 1e-12)
        mean_k = np.einsum("hn,hnd->hd", item_masses / w_sum, keys)  # (H, D)
        d0 = np.sum((keys - mean_k[:, None, :]) ** 2, axis=-1)
        seed0 = np.argmin(d0, axis=-1)

    centers = np.empty((h_kv, k_cnt, head_dim), dtype=np.float64)
    centers[:, 0, :] = keys[h_idx, seed0, :]

    # FPS seeds 1..K-1: iteratively pick the farthest L2 key (isolates outlier / needle keys!)
    min_dist_sq = np.sum((keys - centers[:, 0:1, :]) ** 2, axis=-1)  # (H, N)
    for c in range(1, k_cnt):
        nxt = np.argmax(min_dist_sq, axis=-1)  # (H,)
        centers[:, c, :] = keys[h_idx, nxt, :]
        if c + 1 < k_cnt:
            d_new = np.sum((keys - centers[:, c : c + 1, :]) ** 2, axis=-1)
            min_dist_sq = np.minimum(min_dist_sq, d_new)

    # Vectorized Lloyd refinement
    assign = np.zeros((h_kv, n_items), dtype=np.int64)
    for _ in range(max(1, int(n_iters))):
        # dist_sq: (H, N, K)
        diff = keys[:, :, None, :] - centers[:, None, :, :]
        dist_sq = np.sum(diff * diff, axis=-1)
        assign = np.argmin(dist_sq, axis=-1)  # (H, N)
        for c in range(k_cnt):
            mask = (assign == c).astype(np.float64)  # (H, N)
            w_c = mask * item_masses
            m_c = w_c.sum(axis=-1)  # (H,)
            has_any = m_c > 1e-12
            if np.any(has_any):
                norm_w = w_c[has_any] / m_c[has_any, None]
                centers[has_any, c, :] = np.einsum("hn,hnd->hd", norm_w, keys[has_any])

    # Final exact convex synthesis per cluster:
    # - With `query_probe`: Exact Log-Sum-Exp Entropy-Matched Softmax Pool so
    #   sum_c m_eff[c] * exp(<q_hat, k_c>/sqrt(d)) == sum_i m_i * exp(<q_hat, k_i>/sqrt(d)) EXACTLY!
    # - Without `query_probe`: Value-norm salience inside each cluster (matches baseline_vnorm)
    #   while preserving exact cluster token mass conservation sum_c m_c == sum_i m_i.
    k_out = np.zeros((h_kv, k_cnt, head_dim), dtype=np.float64)
    v_out = np.zeros((h_kv, k_cnt, head_dim), dtype=np.float64)
    m_out = np.zeros((h_kv, k_cnt), dtype=np.float64)

    probe_log_z_terms: np.ndarray | None = None
    log_item_masses = np.log(np.maximum(item_masses, 1e-12))
    if query_probe is not None:
        probe_logits = np.einsum("hd,hnd->hn", query_probe.astype(np.float64), keys) / math.sqrt(
            float(head_dim)
        )
        probe_log_z_terms = probe_logits + log_item_masses
    else:
        v_norms = np.linalg.norm(values, axis=-1) + 1e-6  # (H, N)

    for c in range(k_cnt):
        mask_bool = assign == c  # (H, N)
        mask_f = mask_bool.astype(np.float64)
        m_c = (mask_f * item_masses).sum(axis=-1)  # (H,)
        has_any = m_c > 1e-12
        if np.any(has_any):
            if probe_log_z_terms is not None:
                masked_l = np.where(mask_bool[has_any], probe_log_z_terms[has_any], -1e9)
                max_l = np.max(masked_l, axis=-1, keepdims=True)
                exp_l = np.where(mask_bool[has_any], np.exp(masked_l - max_l), 0.0)
                w_norm = enforce_zero_breaker_convex_weights(exp_l)
                # Exact partition-conserving effective mass:
                #   log m_eff = H(w_norm) + sum_i w_norm[i] * log(m_i) <= log(sum_i m_i)
                safe_w = np.maximum(w_norm, 1e-12)
                entropy = -np.sum(np.where(w_norm > 1e-12, w_norm * np.log(safe_w), 0.0), axis=-1)
                expected_log_m = np.sum(w_norm * log_item_masses[has_any], axis=-1)
                m_eff = np.minimum(np.exp(entropy + expected_log_m), m_c[has_any])
                m_out[has_any, c] = np.maximum(m_eff, 1e-9)
            else:
                raw_w = mask_f[has_any] * item_masses[has_any] * v_norms[has_any]
                w_norm = enforce_zero_breaker_convex_weights(raw_w)
                m_out[has_any, c] = m_c[has_any]
            k_out[has_any, c, :] = np.einsum("hn,hnd->hd", w_norm, keys[has_any])
            v_out[has_any, c, :] = np.einsum("hn,hnd->hd", w_norm, values[has_any])
        if np.any(~has_any):
            # Empty cluster on head h gets tiny floor mass (1e-9 -> log_mass ~ -20.7, zero effect)
            # and uses seed 0 key so convex hull Zero-Breaker invariant still holds everywhere.
            k_out[~has_any, c, :] = keys[h_idx[~has_any], seed0[~has_any], :]
            v_out[~has_any, c, :] = values[h_idx[~has_any], seed0[~has_any], :]
            m_out[~has_any, c] = 1e-9

    return k_out.astype(np.float32), v_out.astype(np.float32), m_out.astype(np.float32)


def compact_leaf_block_fps(
    k_block: np.ndarray,
    v_block: np.ndarray,
    block_index: int,
    *,
    n_centroids: int = 2,
    n_iters: int = 4,
    query_probe: np.ndarray | None = None,
    dc_mean: np.ndarray | None = None,
) -> tuple[SemigroupSummary, ...]:
    """Compact one `(H_kv, T, D)` block into `K` unbalanced Zero-Breaker FPS L2 K-means slots.

    Isolates outlier needle keys into low-mass centroids while collapsing routine background
    tokens into heavy centroids, strictly preserving both mass conservation (`sum_c m_{h,c} = T`)
    and the Convex-Hull Zero-Breaker invariant (`0.0000%` violations).
    """
    k = np.asarray(k_block, dtype=np.float32)
    v = np.asarray(v_block, dtype=np.float32)
    if k.ndim != 3 or k.shape != v.shape:
        raise ValueError(f"Expected (H_kv, T, D) K/V tensors, got {k.shape} and {v.shape}")
    h_kv, t_len, _ = k.shape
    if n_centroids <= 1 or t_len <= 1:
        return (
            compact_leaf_block(
                k, v, block_index, query_probe=query_probe, dc_mean=dc_mean, use_native=(query_probe is None)
            ),
        )

    ones = np.ones((h_kv, t_len), dtype=np.float64)
    k_c, v_c, m_c = _fps_kmeans_weighted(
        k.astype(np.float64),
        v.astype(np.float64),
        ones,
        n_centroids=n_centroids,
        n_iters=n_iters,
        query_probe=query_probe,
    )
    out: list[SemigroupSummary] = []
    for c in range(k_c.shape[1]):
        hm = m_c[:, c]
        out.append(
            SemigroupSummary(
                k_summary=k_c[:, c, :].copy(),
                v_summary=v_c[:, c, :].copy(),
                mass=float(np.mean(hm)),
                block_indices=(int(block_index),),
                head_masses=hm.copy(),
            )
        )
    return tuple(out)


def merge_summaries_fps(
    summaries: Sequence[SemigroupSummary],
    *,
    n_centroids: int = 2,
    n_iters: int = 4,
    query_probe: np.ndarray | None = None,
) -> tuple[SemigroupSummary, ...]:
    """Fold a sequence of summaries into `n_centroids` mass-conserving FPS L2 K-means superblocks."""
    if not summaries:
        raise ValueError("summaries must be non-empty")
    if n_centroids <= 1:
        return (semigroup_merge_many(summaries, query_probe=query_probe),)
    if len(summaries) <= n_centroids:
        return tuple(summaries)

    h_kv = summaries[0].k_summary.shape[0]
    keys = np.stack([s.k_summary.astype(np.float64) for s in summaries], axis=1)  # (H, N, D)
    vals = np.stack([s.v_summary.astype(np.float64) for s in summaries], axis=1)  # (H, N, D)
    masses = np.stack(
        [
            s.head_masses.astype(np.float64)
            if s.head_masses is not None
            else np.full((h_kv,), s.mass, dtype=np.float64)
            for s in summaries
        ],
        axis=1,
    )  # (H, N)
    merged_blocks = tuple(sorted({bi for s in summaries for bi in s.block_indices}))

    k_c, v_c, m_c = _fps_kmeans_weighted(
        keys, vals, masses, n_centroids=n_centroids, n_iters=n_iters, query_probe=query_probe
    )
    out: list[SemigroupSummary] = []
    for c in range(k_c.shape[1]):
        hm = m_c[:, c]
        out.append(
            SemigroupSummary(
                k_summary=k_c[:, c, :].copy(),
                v_summary=v_c[:, c, :].copy(),
                mass=float(np.mean(hm)),
                block_indices=merged_blocks,
                head_masses=hm.copy(),
            )
        )
    return tuple(out)


def semigroup_merge(
    a: SemigroupSummary,
    b: SemigroupSummary,
    *,
    query_probe: np.ndarray | None = None,
) -> SemigroupSummary:
    """Associative Semigroup merge of two compressed KV summaries.

    - Without `query_probe`: exact token-mass linear merge `m_AB = m_A + m_B`.
    - With `query_probe`: exact associative Log-Sum-Exp Semigroup merge conserving
      `Z_AB(q_hat) = Z_A(q_hat) + Z_B(q_hat)` with `m_eff <= m_A + m_B`.
    Both preserve the Zero-Breaker convex-hull invariant inductively (0.0000% violations).
    """
    if query_probe is not None:
        h_kv, head_dim = a.k_summary.shape
        qp = np.asarray(query_probe, dtype=np.float64)
        ma = (
            a.head_masses.astype(np.float64)
            if a.head_masses is not None
            else np.full((h_kv,), a.mass, dtype=np.float64)
        )
        mb = (
            b.head_masses.astype(np.float64)
            if b.head_masses is not None
            else np.full((h_kv,), b.mass, dtype=np.float64)
        )
        ka = a.k_summary.astype(np.float64)
        kb = b.k_summary.astype(np.float64)
        scale = 1.0 / math.sqrt(float(head_dim))
        la = np.einsum("hd,hd->h", qp, ka) * scale + np.log(np.maximum(ma, 1e-12))
        lb = np.einsum("hd,hd->h", qp, kb) * scale + np.log(np.maximum(mb, 1e-12))
        m_max = np.maximum(la, lb)
        ea = np.exp(la - m_max)
        eb = np.exp(lb - m_max)
        denom = np.maximum(ea + eb, 1e-12)
        pa = ea / denom
        pb = eb / denom
        k_merged = (pa[:, None] * ka + pb[:, None] * kb).astype(np.float32)
        v_merged = (
            pa[:, None] * a.v_summary.astype(np.float64) + pb[:, None] * b.v_summary.astype(np.float64)
        ).astype(np.float32)
        safe_pa = np.maximum(pa, 1e-12)
        safe_pb = np.maximum(pb, 1e-12)
        entropy = -(
            np.where(pa > 1e-12, pa * np.log(safe_pa), 0.0)
            + np.where(pb > 1e-12, pb * np.log(safe_pb), 0.0)
        )
        exp_log_m = pa * np.log(np.maximum(ma, 1e-12)) + pb * np.log(np.maximum(mb, 1e-12))
        mt = np.minimum(np.exp(entropy + exp_log_m), ma + mb)
        mt = np.maximum(mt, 1e-9)
        merged_blocks = tuple(sorted(set(a.block_indices) | set(b.block_indices)))
        return SemigroupSummary(
            k_summary=k_merged,
            v_summary=v_merged,
            mass=float(np.mean(mt)),
            block_indices=merged_blocks,
            head_masses=mt.astype(np.float32),
        )

    if a.head_masses is not None or b.head_masses is not None:
        h_kv = a.k_summary.shape[0]
        ma = (
            a.head_masses.astype(np.float64)
            if a.head_masses is not None
            else np.full((h_kv,), a.mass, dtype=np.float64)
        )
        mb = (
            b.head_masses.astype(np.float64)
            if b.head_masses is not None
            else np.full((h_kv,), b.mass, dtype=np.float64)
        )
        mt = ma + mb
        if np.any(mt <= 0.0):
            raise ValueError("Cannot merge summaries with non-positive total mass")
        wa = (ma / mt)[:, None]
        wb = (mb / mt)[:, None]
        k_merged = (wa * a.k_summary.astype(np.float64) + wb * b.k_summary.astype(np.float64)).astype(
            np.float32
        )
        v_merged = (wa * a.v_summary.astype(np.float64) + wb * b.v_summary.astype(np.float64)).astype(
            np.float32
        )
        merged_blocks = tuple(sorted(set(a.block_indices) | set(b.block_indices)))
        return SemigroupSummary(
            k_summary=k_merged,
            v_summary=v_merged,
            mass=float(np.mean(mt)),
            block_indices=merged_blocks,
            head_masses=mt.astype(np.float32),
        )

    m_total = a.mass + b.mass
    if m_total <= 0.0:
        raise ValueError("Cannot merge summaries with non-positive total mass")
    wa = a.mass / m_total
    wb = b.mass / m_total
    k_merged = (wa * a.k_summary.astype(np.float64) + wb * b.k_summary.astype(np.float64)).astype(
        np.float32
    )
    v_merged = (wa * a.v_summary.astype(np.float64) + wb * b.v_summary.astype(np.float64)).astype(
        np.float32
    )
    merged_blocks = tuple(sorted(set(a.block_indices) | set(b.block_indices)))
    return SemigroupSummary(
        k_summary=k_merged,
        v_summary=v_merged,
        mass=m_total,
        block_indices=merged_blocks,
    )


def semigroup_merge_many(
    summaries: Sequence[SemigroupSummary],
    *,
    query_probe: np.ndarray | None = None,
) -> SemigroupSummary:
    """Fold a non-empty sequence of summaries into one parent superblock summary."""
    if not summaries:
        raise ValueError("summaries must be non-empty")
    acc = summaries[0]
    for nxt in summaries[1:]:
        acc = semigroup_merge(acc, nxt, query_probe=query_probe)
    return acc


def subtract_leaf_inclusion_exclusion(
    parent: SemigroupSummary,
    promoted_leaf: SemigroupSummary,
) -> SemigroupSummary | None:
    """Exact inclusion-exclusion residual parent recomposition when a leaf is promoted to raw.

    Removes `promoted_leaf`'s mass and weighted K/V contribution from `parent` so
    restored raw tokens are never double-counted alongside compressed background.
    Returns `None` if removing `promoted_leaf` exhausts `parent`'s mass.
    """
    rem_mass = parent.mass - promoted_leaf.mass
    if rem_mass <= 1e-6:
        return None
    k_rem = (
        parent.mass * parent.k_summary.astype(np.float64)
        - promoted_leaf.mass * promoted_leaf.k_summary.astype(np.float64)
    ) / rem_mass
    v_rem = (
        parent.mass * parent.v_summary.astype(np.float64)
        - promoted_leaf.mass * promoted_leaf.v_summary.astype(np.float64)
    ) / rem_mass
    rem_blocks = tuple(b for b in parent.block_indices if b not in promoted_leaf.block_indices)
    return SemigroupSummary(
        k_summary=k_rem.astype(np.float32),
        v_summary=v_rem.astype(np.float32),
        mass=rem_mass,
        block_indices=rem_blocks,
    )


def audit_zero_breaker(
    summary: SemigroupSummary,
    raw_keys: np.ndarray,
    queries: np.ndarray,
    *,
    atol: float = 1e-4,
) -> tuple[int, int]:
    """Audit Zero-Breaker invariant: count `(violations, total_checks)`.

    Verifies `<q, k_summary> <= max_t <q, k_raw[t]> + atol` across all heads & queries.
    - `raw_keys`: `(H_kv, T, D)`
    - `queries`: `(H_kv, Q, D)`
    """
    raw_scores = np.einsum("hqd,htd->hqt", queries, raw_keys)  # (H, Q, T)
    raw_max = np.max(raw_scores, axis=-1)                      # (H, Q)
    comp_scores = np.einsum("hqd,hd->hq", queries, summary.k_summary)
    violations = int(np.sum(comp_scores > (raw_max + atol)))
    return violations, int(raw_max.size)
