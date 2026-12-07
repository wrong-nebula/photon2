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
      mass: positive scalar token count covered by this compressed slot
      block_indices: sorted tuple of leaf block indices folded into this summary
    """

    k_summary: np.ndarray
    v_summary: np.ndarray
    mass: float
    block_indices: tuple[int, ...]

    @property
    def log_mass_bias(self) -> float:
        """Log-mass attention logit offset preserving total softmax mass."""
        return math.log(max(self.mass, 1e-12))

    @property
    def nbytes(self) -> int:
        # Stored in FP16/BF16 in VRAM (2 bytes/elem) + metadata
        return int(self.k_summary.size * 2 * 2 + 16)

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
    dc_mean: np.ndarray | None = None,
    use_native: bool = True,
) -> SemigroupSummary:
    """Compact one `(H_kv, T, D)` raw leaf block into a Zero-Breaker `SemigroupSummary`.

    Uses salience-weighted convex pooling (or value-norm entropy weights when
    `salience_logits` is omitted) and preserves separated DC invariance if `dc_mean`
    is supplied.
    """
    k = np.asarray(k_block, dtype=np.float32)
    v = np.asarray(v_block, dtype=np.float32)
    if k.ndim != 3 or k.shape != v.shape:
        raise ValueError(f"Expected (H_kv, T, D) K/V tensors, got {k.shape} and {v.shape}")
    h_kv, t_len, _ = k.shape
    if t_len <= 0:
        raise ValueError("Cannot compact empty block")

    if use_native and salience_logits is None and dc_mean is None:
        from . import native as _native

        if _native.native_available():
            return _native.native_compact_leaf_block(k, v, block_index)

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
    return SemigroupSummary(
        k_summary=k_sum.astype(np.float32),
        v_summary=v_sum.astype(np.float32),
        mass=float(t_len),
        block_indices=(int(block_index),),
    )


def semigroup_merge(a: SemigroupSummary, b: SemigroupSummary) -> SemigroupSummary:
    """Associative, mass-conserving Semigroup merge of two compressed KV summaries.

    Preserves the Zero-Breaker convex-hull invariant inductively because the merge
    weights `m_a / (m_a + m_b)` and `m_b / (m_a + m_b)` form a convex combination.
    """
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


def semigroup_merge_many(summaries: Sequence[SemigroupSummary]) -> SemigroupSummary:
    """Fold a non-empty sequence of summaries into one parent superblock summary."""
    if not summaries:
        raise ValueError("summaries must be non-empty")
    acc = summaries[0]
    for nxt in summaries[1:]:
        acc = semigroup_merge(acc, nxt)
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
