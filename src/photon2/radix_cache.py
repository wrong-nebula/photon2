"""3-Tier Implicit Radix Prefix Cache & Fork-on-Query Exactness Engine.

Implements Layers 2 & 3 of IPC-PHOTON v1:
- Tier 0 (VRAM): Read-only Semigroup compressed KV slots (~0.5 GB / 1M tokens)
  with bounded LRU eviction to Tier 1 RAM.
- Tier 1 (RAM): Warm compressed summaries + seekable Recurrent Milestone Checkpoints
  (Gated DeltaNet / Short-Conv) + O(1) parent-linked Byte-Engram index + causal DC.
- Tier 2 (NVMe SSD): Content-addressed k8v4 cold raw backing (optional AES-256-GCM
  at rest, 12h TTL, ZDR-compatible RAM-only fallback).
- Fork-on-Query Isolation: Every query forks a lightweight read-only scratchpad over
  the matched radix node, promotes ONLY query-relevant k8v4 raw blocks, computes
  inclusion-exclusion residual parent summaries, and discards the scratchpad on exit—
  leaving shared prefixes 100% uncontaminated across concurrent/sequential requests.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field
import json
from pathlib import Path
import threading
import time
from typing import Mapping, Sequence

import numpy as np

from .byte_engram import ByteEngramIndex, RetrievalHit
from .k8v4 import (
    K8V4Block,
    NVMeK8V4Store,
    VALID_KV_CODECS,
    apply_rope,
    dequantize_k8v4,
    quantize_k8v4,
)
from .semigroup import (
    CausalWelfordDC,
    DCSnapshot,
    SemigroupSummary,
    compact_leaf_block,
    compact_leaf_block_fps,
    merge_summaries_fps,
    semigroup_merge_many,
    subtract_leaf_inclusion_exclusion,
)
from .types import CacheTier, CompiledPrompt, RoPELayout


@dataclass(frozen=True)
class RecurrentMilestone:
    """Seekable forward-only recurrent state checkpoint (e.g., DeltaNet / Short-Conv)."""

    token_offset: int
    state_tensor: np.ndarray  # e.g., (n_recurrent_layers, d_state) float16/float32

    @property
    def nbytes(self) -> int:
        return int(self.state_tensor.nbytes + 16)


@dataclass
class RadixPrefixNode:
    """Immutable committed left-aligned block node in the Implicit Radix Prefix Tree."""

    namespace_hash: str
    block_index: int
    start_token: int
    end_token: int
    zone: int
    rolling_hash: str
    content_hash: str
    parent: RadixPrefixNode | None
    compressed_leaf: SemigroupSummary
    dc_snapshot: DCSnapshot
    engram_index: ByteEngramIndex
    k8v4_key: str
    rope_layout: RoPELayout
    block_text: str = ""
    tier: CacheTier = CacheTier.VRAM
    recurrent_milestone: RecurrentMilestone | None = None
    ram_raw_fallback: K8V4Block | None = None  # Used only when ZDR / no SSD
    created_at: float = field(default_factory=time.time)
    children: dict[str, RadixPrefixNode] = field(default_factory=dict)
    leaf_centroids: tuple[SemigroupSummary, ...] = ()

    @property
    def vram_bytes(self) -> int:
        if self.leaf_centroids:
            return sum(c.nbytes for c in self.leaf_centroids)
        return self.compressed_leaf.nbytes

    @property
    def ram_bytes(self) -> int:
        total = self.vram_bytes + self.dc_snapshot.nbytes
        if self.recurrent_milestone is not None:
            total += self.recurrent_milestone.nbytes
        if self.ram_raw_fallback is not None:
            total += self.ram_raw_fallback.nbytes
        return total


@dataclass(frozen=True)
class RadixMatchResult:
    """Result of matching a compiled prompt against the 3-tier Implicit Radix Cache."""

    node: RadixPrefixNode | None
    matched_blocks: int
    matched_tokens: int
    recompute_tokens: int
    tier: CacheTier
    milestone: RecurrentMilestone | None
    reusable_content_blocks: tuple[tuple[int, str], ...] = ()  # (block_idx, content_hash) for Pre-RoPE


@dataclass
class QueryScratchpad:
    """Ephemeral Copy-on-Write per-query overlay over a shared read-only radix prefix."""

    base_node: RadixPrefixNode | None
    matched_tokens: int
    recompute_tokens: int
    tier: CacheTier
    milestone: RecurrentMilestone | None
    compressed_background: tuple[SemigroupSummary, ...]
    promoted_raw_kv: dict[int, tuple[np.ndarray, np.ndarray]]
    retrieval_hits: tuple[RetrievalHit, ...]
    released: bool = False
    non_critical_background: tuple[SemigroupSummary, ...] = ()
    non_critical_block_indices: tuple[int, ...] = ()
    semantic_promoted_indices: tuple[int, ...] = ()
    _chain_nodes: tuple[RadixPrefixNode, ...] = ()
    _promoted_leaves: dict[int, SemigroupSummary] = field(default_factory=dict)
    _non_critical_leaves: dict[int, SemigroupSummary] = field(default_factory=dict)
    _has_non_critical_tier: bool = False

    @property
    def promoted_block_indices(self) -> tuple[int, ...]:
        """Promoted raw block indices ordered by descending retrieval relevance."""
        ordered = [h.block_index for h in self.retrieval_hits if h.block_index in self.promoted_raw_kv]
        seen = set(ordered)
        for idx in self.semantic_promoted_indices:
            if idx in self.promoted_raw_kv and idx not in seen:
                ordered.append(idx)
                seen.add(idx)
        for idx in sorted(self.promoted_raw_kv.keys()):
            if idx not in seen:
                ordered.append(idx)
        return tuple(ordered)

    def release(self) -> None:
        """Drop ephemeral query-specific raw blocks; shared prefix stays untouched."""
        self.promoted_raw_kv.clear()
        self._promoted_leaves.clear()
        self._non_critical_leaves.clear()
        self._chain_nodes = ()
        self.released = True


class ImplicitRadixCache:
    """3-Tier Content-Addressed Implicit Radix Prefix Cache (VRAM -> RAM -> NVMe k8v4)."""

    def __init__(
        self,
        *,
        n_kv_heads: int = 4,
        head_dim: int = 64,
        min_prefix_tokens: int = 4096,
        trailing_window: int = 2050,
        superblock_fanout: int = 8,
        vram_budget_bytes: int = 512 * (1024**2),
        ram_budget_bytes: int = 4 * (1024**3),
        ssd_cache_dir: str | Path | None = None,
        ssd_budget_bytes: int = 16 * (1024**3),
        ram_ttl_seconds: float = 24 * 3600.0,
        ssd_ttl_seconds: float = 12 * 3600.0,
        encrypt_ssd: bool = False,
        encryption_key: bytes | None = None,
        zdr: bool = False,
        rope_layout: RoPELayout = RoPELayout.POST_ROPE,
        k8v4_group_size: int = 32,
        kv_codec: str = "k8v4_fwht_v",
        pin_sink_blocks: int = 1,
        expand_right_neighbor: bool = True,
        leaf_centroids: int = 1,
        superblock_centroids: int = 1,
        query_probe: np.ndarray | None = None,
    ) -> None:
        if kv_codec not in VALID_KV_CODECS:
            raise ValueError(
                f"Unsupported kv_codec {kv_codec!r}; expected one of {VALID_KV_CODECS}"
            )
        self.n_kv_heads = int(n_kv_heads)
        self.head_dim = int(head_dim)
        self.min_prefix_tokens = int(min_prefix_tokens)
        self.trailing_window = int(trailing_window)
        self.superblock_fanout = max(1, int(superblock_fanout))
        self.vram_budget_bytes = max(1, int(vram_budget_bytes))
        self.ram_budget_bytes = max(1, int(ram_budget_bytes))
        self.ram_ttl_seconds = float(ram_ttl_seconds)
        self.rope_layout = rope_layout
        self.k8v4_group_size = int(k8v4_group_size)
        self.kv_codec = str(kv_codec)
        self.pin_sink_blocks = max(0, int(pin_sink_blocks))
        self.expand_right_neighbor = bool(expand_right_neighbor)
        self.leaf_centroids = max(1, int(leaf_centroids))
        self.superblock_centroids = max(1, int(superblock_centroids))
        self.query_probe: np.ndarray | None = None
        self._probe_version: int = 0
        # Cached FPS-merged superblocks for unmodified superblock groups (O(1) warm fork_query)
        self._fps_superblock_cache: OrderedDict[
            tuple[tuple[str, ...], int, int], tuple[SemigroupSummary, ...]
        ] = OrderedDict()
        if query_probe is not None:
            self.set_query_probe(query_probe)
        self.zdr = bool(zdr)

        self.ssd_store = NVMeK8V4Store(
            ssd_cache_dir,
            max_bytes=ssd_budget_bytes,
            ttl_seconds=ssd_ttl_seconds,
            encrypt=encrypt_ssd,
            encryption_key=encryption_key,
            zdr=zdr,
        )

        # Thread-safe lock for concurrent Fork-on-Query fan-out + commits
        self._lock = threading.RLock()
        # Per-namespace radix roots (keyed by Zone 1 namespace_hash)
        self._roots: dict[str, dict[str, RadixPrefixNode]] = {}
        # Tier 0 VRAM LRU (rolling_hash -> node)
        self._vram_lru: OrderedDict[str, RadixPrefixNode] = OrderedDict()
        self._vram_used_bytes: int = 0
        # Tier 1 RAM LRU (rolling_hash -> node)
        self._ram_lru: OrderedDict[str, RadixPrefixNode] = OrderedDict()
        self._ram_used_bytes: int = 0
        # Content-hash registry for Pre-RoPE / NoPE position-independent doc block reuse
        self._content_k8v4_keys: dict[str, str] = {}

        # Metrics
        self.total_lookups: int = 0
        self.vram_hits: int = 0
        self.ram_hits: int = 0
        self.ssd_hits: int = 0
        self.misses: int = 0
        self.vram_evictions: int = 0
        self.ram_evictions: int = 0
        self.reloaded_nodes_count: int = 0
        self._load_manifest()

    def set_query_probe(self, query_probe: np.ndarray) -> None:
        """Install a `(n_kv_heads, head_dim)` calibration-mean query probe (MSA2 App. E)."""
        arr = np.asarray(query_probe, dtype=np.float32)
        if arr.shape != (self.n_kv_heads, self.head_dim):
            raise ValueError(
                f"query_probe shape {arr.shape} must match ({self.n_kv_heads}, {self.head_dim})"
            )
        self.query_probe = arr.copy()
        self._probe_version += 1
        self._fps_superblock_cache.clear()

    @property
    def vram_used_bytes(self) -> int:
        return self._vram_used_bytes

    @property
    def ram_used_bytes(self) -> int:
        return self._ram_used_bytes

    def _evict_vram_if_needed(self, incoming_bytes: int) -> None:
        while self._vram_used_bytes + incoming_bytes > self.vram_budget_bytes and self._vram_lru:
            evict_hash, evict_node = self._vram_lru.popitem(last=False)
            self._vram_used_bytes -= evict_node.vram_bytes
            self.vram_evictions += 1
            if evict_hash not in self._ram_lru:
                evict_node.tier = CacheTier.RAM
                self._admit_ram(evict_node)
            else:
                evict_node.tier = CacheTier.RAM

    def _admit_vram(self, node: RadixPrefixNode) -> None:
        key = node.rolling_hash
        if key in self._vram_lru:
            self._vram_lru.move_to_end(key)
            node.tier = CacheTier.VRAM
            return
        if node.vram_bytes > self.vram_budget_bytes:
            node.tier = CacheTier.RAM
            self._admit_ram(node)
            return
        self._evict_vram_if_needed(node.vram_bytes)
        self._vram_lru[key] = node
        self._vram_used_bytes += node.vram_bytes
        node.tier = CacheTier.VRAM

    def _admit_ram(self, node: RadixPrefixNode) -> None:
        key = node.rolling_hash
        if key in self._ram_lru:
            self._ram_lru.move_to_end(key)
            return
        while self._ram_used_bytes + node.ram_bytes > self.ram_budget_bytes and self._ram_lru:
            old_hash, old_node = self._ram_lru.popitem(last=False)
            self._ram_used_bytes -= old_node.ram_bytes
            self.ram_evictions += 1
            if old_hash not in self._vram_lru:
                # Demote to cold SSD tier (metadata remains addressable if SSD holds k8v4)
                old_node.tier = CacheTier.SSD
                old_node.ram_raw_fallback = None
        if node.ram_bytes <= self.ram_budget_bytes:
            self._ram_lru[key] = node
            self._ram_used_bytes += node.ram_bytes

    def _node_chain(self, leaf: RadixPrefixNode | None) -> list[RadixPrefixNode]:
        chain: list[RadixPrefixNode] = []
        cur = leaf
        while cur is not None:
            chain.append(cur)
            cur = cur.parent
        chain.reverse()
        return chain

    def _nearest_milestone(self, leaf: RadixPrefixNode | None) -> RecurrentMilestone | None:
        cur = leaf
        while cur is not None:
            if cur.recurrent_milestone is not None:
                return cur.recurrent_milestone
            cur = cur.parent
        return None

    def _manifest_paths(self) -> tuple[Path, Path] | None:
        if self.zdr or self.ssd_store.cache_dir is None:
            return None
        d = self.ssd_store.cache_dir
        return d / "_radix_manifest.json", d / "_radix_tensors.npz"

    def save_manifest(self) -> bool:
        """Persist radix topology, Semigroup summaries, DC snapshots, and milestones to NVMe."""
        paths = self._manifest_paths()
        if paths is None:
            return False
        meta_path, npz_path = paths
        with self._lock:
            ordered_nodes: list[RadixPrefixNode] = []

            def _dfs(node: RadixPrefixNode) -> None:
                ordered_nodes.append(node)
                for child in node.children.values():
                    _dfs(child)

            for ns_map in self._roots.values():
                for root_node in ns_map.values():
                    _dfs(root_node)

            if not ordered_nodes:
                return False

            records: list[dict[str, object]] = []
            k_list: list[np.ndarray] = []
            v_list: list[np.ndarray] = []
            dc_list: list[np.ndarray] = []
            ms_map: dict[str, np.ndarray] = {}

            for idx, node in enumerate(ordered_nodes):
                k_list.append(node.compressed_leaf.k_summary)
                v_list.append(node.compressed_leaf.v_summary)
                dc_list.append(node.dc_snapshot.mean)
                ms_key: str | None = None
                ms_offset: int | None = None
                if node.recurrent_milestone is not None:
                    ms_key = f"ms_{idx}"
                    ms_offset = node.recurrent_milestone.token_offset
                    ms_map[ms_key] = node.recurrent_milestone.state_tensor
                records.append(
                    {
                        "idx": idx,
                        "namespace_hash": node.namespace_hash,
                        "parent_hash": node.parent.rolling_hash if node.parent is not None else None,
                        "block_index": node.block_index,
                        "start_token": node.start_token,
                        "end_token": node.end_token,
                        "zone": node.zone,
                        "rolling_hash": node.rolling_hash,
                        "content_hash": node.content_hash,
                        "block_text": node.block_text,
                        "mass": node.compressed_leaf.mass,
                        "dc_count": node.dc_snapshot.count,
                        "k8v4_key": node.k8v4_key,
                        "rope_layout": node.rope_layout.value,
                        "created_at": node.created_at,
                        "ms_key": ms_key,
                        "ms_offset": ms_offset,
                    }
                )

            tmp_npz = npz_path.with_suffix(".tmp.npz")
            # Use uncompressed .npz: float32 KV summary mantissas are high-entropy and zlib
            # spends ~1.6s at 32K for ~10% reduction, blocking warm TTFT unnecessarily.
            np.savez(
                tmp_npz,
                k_summaries=np.stack(k_list, axis=0),
                v_summaries=np.stack(v_list, axis=0),
                dc_means=np.stack(dc_list, axis=0),
                **ms_map,
            )
            tmp_npz.replace(npz_path)

            tmp_meta = meta_path.with_suffix(".tmp")
            tmp_meta.write_text(
                json.dumps(
                    {
                        "version": 1,
                        "n_kv_heads": self.n_kv_heads,
                        "head_dim": self.head_dim,
                        "nodes": records,
                    }
                ),
                encoding="utf-8",
            )
            tmp_meta.replace(meta_path)
            return True

    def _load_manifest(self) -> None:
        """Warm-start the radix tree from NVMe SSD after process restart (Tier 2 SSD)."""
        paths = self._manifest_paths()
        if paths is None:
            return
        meta_path, npz_path = paths
        if not meta_path.is_file() or not npz_path.is_file():
            return
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if (
                int(meta.get("n_kv_heads", -1)) != self.n_kv_heads
                or int(meta.get("head_dim", -1)) != self.head_dim
            ):
                return
            tensors = np.load(npz_path)
        except Exception:
            return

        try:
            k_arr = tensors["k_summaries"]
            v_arr = tensors["v_summaries"]
            dc_arr = tensors["dc_means"]
            nodes_by_ns_hash: dict[tuple[str, str], RadixPrefixNode] = {}
            now = time.time()

            for rec in meta.get("nodes", []):
                ns = str(rec["namespace_hash"])
                k8v4_key = str(rec["k8v4_key"])
                if not self.ssd_store.contains(k8v4_key, now=now):
                    continue
                parent_hash = rec.get("parent_hash")
                parent_node: RadixPrefixNode | None = None
                if parent_hash is not None:
                    parent_node = nodes_by_ns_hash.get((ns, str(parent_hash)))
                    if parent_node is None:
                        continue  # Ancestor expired -> prune orphaned descendants

                idx = int(rec["idx"])
                blk_idx = int(rec["block_index"])
                blk_text = str(rec.get("block_text", ""))
                engram_idx = parent_node.engram_index.fork() if parent_node else ByteEngramIndex()
                if blk_text:
                    engram_idx.add_block(blk_idx, blk_text)

                ms_key = rec.get("ms_key")
                milestone: RecurrentMilestone | None = None
                if ms_key and ms_key in tensors:
                    milestone = RecurrentMilestone(
                        token_offset=int(rec["ms_offset"]),
                        state_tensor=tensors[ms_key].copy(),
                    )

                layout = RoPELayout(str(rec.get("rope_layout", self.rope_layout.value)))
                summary = SemigroupSummary(
                    k_summary=k_arr[idx].astype(np.float32).copy(),
                    v_summary=v_arr[idx].astype(np.float32).copy(),
                    mass=float(rec["mass"]),
                    block_indices=(blk_idx,),
                )
                dc_snap = DCSnapshot(
                    count=int(rec["dc_count"]),
                    mean=dc_arr[idx].astype(np.float32).copy(),
                )
                node = RadixPrefixNode(
                    namespace_hash=ns,
                    block_index=blk_idx,
                    start_token=int(rec["start_token"]),
                    end_token=int(rec["end_token"]),
                    zone=int(rec["zone"]),
                    rolling_hash=str(rec["rolling_hash"]),
                    content_hash=str(rec["content_hash"]),
                    parent=parent_node,
                    compressed_leaf=summary,
                    dc_snapshot=dc_snap,
                    engram_index=engram_idx,
                    k8v4_key=k8v4_key,
                    rope_layout=layout,
                    block_text=blk_text,
                    tier=CacheTier.SSD,
                    recurrent_milestone=milestone,
                    created_at=float(rec["created_at"]),
                )
                if parent_node is None:
                    self._roots.setdefault(ns, {})[node.rolling_hash] = node
                else:
                    parent_node.children[node.rolling_hash] = node
                nodes_by_ns_hash[(ns, node.rolling_hash)] = node
                if layout in (RoPELayout.PRE_ROPE, RoPELayout.NOPE):
                    self._content_k8v4_keys[node.content_hash] = k8v4_key
                self.reloaded_nodes_count += 1
        finally:
            tensors.close()

    def match_prefix(
        self,
        compiled: CompiledPrompt,
        *,
        now: float | None = None,
    ) -> RadixMatchResult:
        """Find longest left-aligned cached prefix respecting the trailing recompute window."""
        with self._lock:
            self.total_lookups += 1
            ts = time.time() if now is None else float(now)

            total_tokens = compiled.total_tokens
            max_cacheable_tokens = max(0, total_tokens - self.trailing_window)
            max_blocks = max_cacheable_tokens // compiled.block_size

            # Also check content-addressed Pre-RoPE / NoPE blocks for order-independent reuse
            reusable: list[tuple[int, str]] = []
            if self.rope_layout in (RoPELayout.PRE_ROPE, RoPELayout.NOPE):
                for blk in compiled.left_aligned_blocks[:max_blocks]:
                    if blk.content_hash in self._content_k8v4_keys:
                        reusable.append((blk.block_index, blk.content_hash))

            ns_roots = self._roots.get(compiled.namespace_hash)
            if not ns_roots or max_blocks <= 0:
                self.misses += 1
                return RadixMatchResult(
                    node=None,
                    matched_blocks=0,
                    matched_tokens=0,
                    recompute_tokens=total_tokens,
                    tier=CacheTier.MISS,
                    milestone=None,
                    reusable_content_blocks=tuple(reusable),
                )

            cur: RadixPrefixNode | None = None
            worst_tier = CacheTier.VRAM
            tier_rank = {CacheTier.VRAM: 0, CacheTier.RAM: 1, CacheTier.SSD: 2}

            for blk in compiled.left_aligned_blocks[:max_blocks]:
                table = ns_roots if cur is None else cur.children
                nxt = table.get(blk.rolling_hash)
                if nxt is None:
                    break
                # Respect RAM TTL for warm/hot nodes
                if nxt.tier in (CacheTier.VRAM, CacheTier.RAM) and (ts - nxt.created_at) > self.ram_ttl_seconds:
                    nxt.tier = CacheTier.SSD
                if nxt.tier == CacheTier.SSD:
                    # Verify SSD backing is still live in O(1) without decrypting non-promoted blocks
                    if not self.ssd_store.contains(nxt.k8v4_key, now=ts):
                        break
                if tier_rank[nxt.tier] > tier_rank[worst_tier]:
                    worst_tier = nxt.tier
                cur = nxt

            if cur is None:
                self.misses += 1
                return RadixMatchResult(
                    node=None,
                    matched_blocks=0,
                    matched_tokens=0,
                    recompute_tokens=total_tokens,
                    tier=CacheTier.MISS,
                    milestone=None,
                    reusable_content_blocks=tuple(reusable),
                )

            matched_tokens = cur.end_token
            if matched_tokens < self.min_prefix_tokens:
                # Below minimum cache activation floor
                self.misses += 1
                return RadixMatchResult(
                    node=None,
                    matched_blocks=0,
                    matched_tokens=0,
                    recompute_tokens=total_tokens,
                    tier=CacheTier.MISS,
                    milestone=None,
                    reusable_content_blocks=tuple(reusable),
                )

            # Promote matched chain back into hot Tier 0 VRAM
            for node in self._node_chain(cur):
                self._admit_vram(node)

            if worst_tier == CacheTier.VRAM:
                self.vram_hits += 1
            elif worst_tier == CacheTier.RAM:
                self.ram_hits += 1
            else:
                self.ssd_hits += 1

            return RadixMatchResult(
                node=cur,
                matched_blocks=cur.block_index + 1,
                matched_tokens=matched_tokens,
                recompute_tokens=total_tokens - matched_tokens,
                tier=worst_tier,
                milestone=self._nearest_milestone(cur),
                reusable_content_blocks=tuple(reusable),
            )

    def commit_prefix(
        self,
        compiled: CompiledPrompt,
        raw_kv_by_block: Mapping[int, tuple[np.ndarray, np.ndarray]],
        *,
        recurrent_milestones: Mapping[int, np.ndarray] | None = None,
        now: float | None = None,
        save_manifest: bool = True,
    ) -> RadixPrefixNode | None:
        """Commit left-aligned blocks of a prompt into the 3-tier Implicit Radix Cache.

        Respects `min_prefix_tokens`: prompts shorter than the floor are not cached.
        """
        if compiled.total_tokens < self.min_prefix_tokens:
            return None

        with self._lock:
            ts = time.time() if now is None else float(now)
            milestones_map = recurrent_milestones or {}
            milestone_offsets = set(compiled.milestone_offsets)

            ns_roots = self._roots.setdefault(compiled.namespace_hash, {})
            cur: RadixPrefixNode | None = None
            dc_tracker = CausalWelfordDC((self.n_kv_heads, self.head_dim))
            committed_any = False

            for blk in compiled.left_aligned_blocks:
                table = ns_roots if cur is None else cur.children
                existing = table.get(blk.rolling_hash)
                if existing is not None:
                    cur = existing
                    dc_tracker = CausalWelfordDC.from_snapshot(existing.dc_snapshot)
                    self._admit_vram(existing)
                    continue

                kv_pair = raw_kv_by_block.get(blk.block_index)
                if kv_pair is None:
                    break
                k_raw, v_raw = kv_pair

                # Keep Tier 2 k8v4 in its configured layout (Pre-RoPE stays order-independent),
                # while compacting Tier 0 radix-bound Semigroup summaries in Post-RoPE space.
                if self.rope_layout == RoPELayout.PRE_ROPE:
                    k_for_summary = apply_rope(
                        k_raw, np.arange(blk.start_token, blk.end_token, dtype=np.float32)
                    )
                else:
                    k_for_summary = k_raw

                # Update causal Welford DC snapshot deterministically along prefix path
                dc_tracker.update(k_for_summary)
                dc_snap = dc_tracker.snapshot()

                # Zero-Breaker Semigroup compaction for Tier 0 VRAM
                # Supports MSA2 calibration-mean Softmax Pool + unbalanced FPS L2 K-means centroids.
                if self.leaf_centroids > 1:
                    leaf_slots = compact_leaf_block_fps(
                        k_for_summary,
                        v_raw,
                        blk.block_index,
                        n_centroids=self.leaf_centroids,
                        query_probe=self.query_probe,
                        dc_mean=dc_snap.mean,
                    )
                    summary = semigroup_merge_many(leaf_slots, query_probe=self.query_probe)
                else:
                    summary = compact_leaf_block(
                        k_for_summary,
                        v_raw,
                        blk.block_index,
                        query_probe=self.query_probe,
                        dc_mean=dc_snap.mean,
                    )
                    leaf_slots = ()

                # Tier 2 quantized KV cold backing (k8v4, k8v4_fwht_v, k4v4_fwht_lut, or k4v4_kvlinc)
                k8v4_blk = quantize_k8v4(
                    k_raw,
                    v_raw,
                    group_size=self.k8v4_group_size,
                    rope_layout=self.rope_layout,
                    codec=self.kv_codec,
                )
                k8v4_key = (
                    blk.content_hash
                    if self.rope_layout in (RoPELayout.PRE_ROPE, RoPELayout.NOPE)
                    else blk.rolling_hash
                )
                stored_on_ssd = self.ssd_store.put(k8v4_key, k8v4_blk, now=ts, save_index=False)
                if self.rope_layout in (RoPELayout.PRE_ROPE, RoPELayout.NOPE):
                    self._content_k8v4_keys[blk.content_hash] = k8v4_key

                # O(1) parent-linked incremental Byte-Engram overlay
                engram_idx = cur.engram_index.fork() if cur is not None else ByteEngramIndex()
                engram_idx.add_block(blk.block_index, blk.text)

                # Optional seekable recurrent checkpoint at milestone boundaries
                milestone: RecurrentMilestone | None = None
                if blk.end_token in milestones_map:
                    milestone = RecurrentMilestone(
                        token_offset=blk.end_token,
                        state_tensor=np.asarray(milestones_map[blk.end_token]).copy(),
                    )
                elif blk.end_token in milestone_offsets:
                    milestone = RecurrentMilestone(
                        token_offset=blk.end_token,
                        state_tensor=summary.k_summary.mean(axis=0).astype(np.float16),
                    )

                node = RadixPrefixNode(
                    namespace_hash=compiled.namespace_hash,
                    block_index=blk.block_index,
                    start_token=blk.start_token,
                    end_token=blk.end_token,
                    zone=blk.zone,
                    rolling_hash=blk.rolling_hash,
                    content_hash=blk.content_hash,
                    parent=cur,
                    compressed_leaf=summary,
                    dc_snapshot=dc_snap,
                    engram_index=engram_idx,
                    k8v4_key=k8v4_key,
                    rope_layout=self.rope_layout,
                    block_text=blk.text,
                    tier=CacheTier.VRAM,
                    recurrent_milestone=milestone,
                    ram_raw_fallback=None if stored_on_ssd else k8v4_blk,
                    created_at=ts,
                    leaf_centroids=leaf_slots,
                )
                table[blk.rolling_hash] = node
                self._admit_vram(node)
                self._admit_ram(node)
                cur = node
                committed_any = True

            if committed_any:
                self.ssd_store.flush_index()
                if save_manifest:
                    self.save_manifest()
            return cur

    def _load_raw_kv_for_node(
        self,
        node: RadixPrefixNode,
        *,
        target_position_offset: int | None = None,
        now: float | None = None,
    ) -> tuple[np.ndarray, np.ndarray] | None:
        qblk = self.ssd_store.get(node.k8v4_key, now=now)
        if qblk is None:
            qblk = node.ram_raw_fallback
        if qblk is None:
            return None
        offset = target_position_offset if target_position_offset is not None else node.start_token
        return dequantize_k8v4(qblk, target_position_offset=offset)

    def _fold_background(
        self,
        chain: Sequence[RadixPrefixNode],
        promoted_leaves: Mapping[int, SemigroupSummary],
    ) -> tuple[SemigroupSummary, ...]:
        """Fold all non-promoted prefix leaves into superblocks with exact inclusion-exclusion."""
        background: list[SemigroupSummary] = []
        fanout = self.superblock_fanout
        use_fps_merge = (
            self.superblock_centroids > 1
            or self.leaf_centroids > 1
            or self.query_probe is not None
        )
        for start in range(0, len(chain), fanout):
            group = chain[start : start + fanout]
            if not group:
                continue
            if use_fps_merge:
                any_promoted = any(n.block_index in promoted_leaves for n in group)
                if not any_promoted:
                    cache_key = (
                        tuple(n.rolling_hash for n in group),
                        self.superblock_centroids,
                        self._probe_version,
                    )
                    with self._lock:
                        cached_sb = self._fps_superblock_cache.get(cache_key)
                        if cached_sb is not None:
                            self._fps_superblock_cache.move_to_end(cache_key)
                    if cached_sb is not None:
                        background.extend(cached_sb)
                        continue
                unpromoted_slots: list[SemigroupSummary] = []
                for n in group:
                    if n.block_index in promoted_leaves:
                        continue
                    if n.leaf_centroids:
                        unpromoted_slots.extend(n.leaf_centroids)
                    else:
                        unpromoted_slots.append(n.compressed_leaf)
                if unpromoted_slots:
                    merged_sb = merge_summaries_fps(
                        unpromoted_slots,
                        n_centroids=self.superblock_centroids,
                        query_probe=self.query_probe,
                    )
                    if not any_promoted:
                        with self._lock:
                            self._fps_superblock_cache[cache_key] = merged_sb
                            while len(self._fps_superblock_cache) > 4096:
                                self._fps_superblock_cache.popitem(last=False)
                    background.extend(merged_sb)
            else:
                any_promoted = any(n.block_index in promoted_leaves for n in group)
                cache_key = (
                    tuple(n.rolling_hash for n in group),
                    0,
                    0,
                )
                with self._lock:
                    parent_cached = self._fps_superblock_cache.get(cache_key)
                    if parent_cached is not None:
                        self._fps_superblock_cache.move_to_end(cache_key)
                if parent_cached is not None:
                    parent_summary = parent_cached[0]
                else:
                    parent_summary = semigroup_merge_many([n.compressed_leaf for n in group])
                    with self._lock:
                        self._fps_superblock_cache[cache_key] = (parent_summary,)
                        while len(self._fps_superblock_cache) > 4096:
                            self._fps_superblock_cache.popitem(last=False)
                if not any_promoted:
                    background.append(parent_summary)
                    continue
                residual: SemigroupSummary | None = parent_summary
                for n in group:
                    leaf = promoted_leaves.get(n.block_index)
                    if leaf is not None and residual is not None:
                        residual = subtract_leaf_inclusion_exclusion(residual, leaf)
                if residual is not None:
                    background.append(residual)
        return tuple(background)

    def fork_query(
        self,
        match: RadixMatchResult,
        compiled: CompiledPrompt,
        *,
        top_k_evidence: int = 8,
        now: float | None = None,
        build_non_critical_tier: bool = False,
        non_critical_top_k: int = 0,
        force_pin_sink: bool = False,
    ) -> QueryScratchpad:
        """Fork an isolated Copy-on-Write QueryScratchpad over a read-only cached prefix.

        1. Never mutates `match.node` or any ancestor node.
        2. Runs 4-stage Byte-Engram retrieval on the active Zone 4 query.
        3. Streams & dequantizes ONLY the top-K raw evidence blocks from Tier 2 k8v4 store.
        4. Recomputes inclusion-exclusion residual compressed parent summaries so promoted
           raw blocks are never double-counted.
        5. Optionally builds a lightweight `non_critical_background` tier (MSA2 App. F)
           so non-retrieval layers promote only sink + `non_critical_top_k` blocks while
           preserving exact per-layer mass conservation.
        """
        chain = self._node_chain(match.node)
        node_by_block = {n.block_index: n for n in chain}

        # O(1) overlay of prefix Byte-Engram index (never mutates shared prefix index)
        if match.node is not None:
            query_index = match.node.engram_index.fork()
            max_cached_idx = match.node.block_index
        else:
            query_index = ByteEngramIndex()
            max_cached_idx = -1

        hits: list[RetrievalHit] = []
        if max_cached_idx >= 0 and compiled.active_query_text:
            hits = query_index.retrieve(
                compiled.active_query_text,
                top_k=top_k_evidence,
                max_block_index=max_cached_idx,
            )

        promoted_raw: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        promoted_leaves: dict[int, SemigroupSummary] = {}

        def _promote_node(node: RadixPrefixNode) -> None:
            if node.block_index in promoted_raw:
                return
            restored = self._load_raw_kv_for_node(
                node,
                target_position_offset=node.start_token,
                now=now,
            )
            if restored is not None:
                promoted_raw[node.block_index] = restored
                promoted_leaves[node.block_index] = node.compressed_leaf

        for hit in hits:
            node = node_by_block.get(hit.block_index)
            if node is not None:
                _promote_node(node)

        # Boundary continuation guard: real BPE tokenizers can split a target answer
        # across fixed left-aligned block boundaries (block b -> b+1). Promote the
        # immediate right neighbor of the top-2 evidence anchors so split spans stay intact.
        if top_k_evidence > 0 and self.expand_right_neighbor:
            for hit in hits[:2]:
                nxt = node_by_block.get(hit.block_index + 1)
                if nxt is not None:
                    _promote_node(nxt)

        # Pin initial attention-sink / control-plane prefix blocks whenever evidence promotion
        # (lexical or semantic) is active, preventing sink key distortion in real pretrained LLMs.
        sink_indices: list[int] = []
        if (top_k_evidence > 0 or force_pin_sink) and self.pin_sink_blocks > 0:
            for sink_node in chain[: self.pin_sink_blocks]:
                _promote_node(sink_node)
                if sink_node.block_index in promoted_raw:
                    sink_indices.append(sink_node.block_index)

        background = self._fold_background(chain, promoted_leaves)

        non_crit_bg: tuple[SemigroupSummary, ...] = ()
        non_crit_indices: tuple[int, ...] = ()
        nc_leaves: dict[int, SemigroupSummary] = {}
        if build_non_critical_tier:
            nc_ordered: list[int] = []
            nc_k = max(0, int(non_critical_top_k))
            for hit in hits[:nc_k]:
                if hit.block_index in promoted_leaves and hit.block_index not in nc_leaves:
                    nc_ordered.append(hit.block_index)
                    nc_leaves[hit.block_index] = promoted_leaves[hit.block_index]
            if nc_k > 0 and self.expand_right_neighbor and hits:
                nxt_idx = hits[0].block_index + 1
                if nxt_idx in promoted_leaves and nxt_idx not in nc_leaves:
                    nc_ordered.append(nxt_idx)
                    nc_leaves[nxt_idx] = promoted_leaves[nxt_idx]
            for s_idx in sink_indices:
                if s_idx in promoted_leaves and s_idx not in nc_leaves:
                    nc_ordered.append(s_idx)
                    nc_leaves[s_idx] = promoted_leaves[s_idx]
            non_crit_indices = tuple(nc_ordered)
            non_crit_bg = self._fold_background(chain, nc_leaves)

        return QueryScratchpad(
            base_node=match.node,
            matched_tokens=match.matched_tokens,
            recompute_tokens=match.recompute_tokens,
            tier=match.tier,
            milestone=match.milestone,
            compressed_background=background,
            promoted_raw_kv=promoted_raw,
            retrieval_hits=tuple(hits),
            non_critical_background=non_crit_bg,
            non_critical_block_indices=non_crit_indices,
            _chain_nodes=tuple(chain),
            _promoted_leaves=promoted_leaves,
            _non_critical_leaves=nc_leaves,
            _has_non_critical_tier=bool(build_non_critical_tier),
        )

    def get_layer_tier0_keys(
        self,
        scratchpad: QueryScratchpad,
        *,
        layer_idx: int,
        n_kv_heads: int,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return Tier 0 VRAM leaf keys `(H_kv, M_slots, D)`, `slot_block_ids`, and `eligible_mask`.

        Reuses `RadixPrefixNode.compressed_leaf` / `leaf_centroids` already hot in VRAM with zero
        extra memory. Sink & already-promoted blocks stay in the matrix so sink-only attention heads
        can dump softmax mass onto Block 0, while `eligible_mask` marks only unpromoted non-sink
        candidates for semantic promotion.
        """
        chain = scratchpad._chain_nodes
        if not chain:
            empty_k = np.zeros((n_kv_heads, 0, self.head_dim), dtype=np.float32)
            return empty_k, np.zeros((0,), dtype=np.int64), np.zeros((0,), dtype=np.bool_)

        h_start = layer_idx * n_kv_heads
        h_end = h_start + n_kv_heads
        k_slots: list[np.ndarray] = []
        blk_ids: list[int] = []
        eligible: list[bool] = []
        promoted_set = scratchpad.promoted_raw_kv
        sink_cutoff = self.pin_sink_blocks

        for node in chain:
            is_elig = (node.block_index >= sink_cutoff) and (node.block_index not in promoted_set)
            if node.leaf_centroids:
                for c in node.leaf_centroids:
                    k_slots.append(c.k_summary[h_start:h_end])
                    blk_ids.append(node.block_index)
                    eligible.append(is_elig)
            else:
                k_slots.append(node.compressed_leaf.k_summary[h_start:h_end])
                blk_ids.append(node.block_index)
                eligible.append(is_elig)

        k_mat = np.stack(k_slots, axis=1).astype(np.float32)  # (H_kv, M_slots, D)
        return (
            k_mat,
            np.asarray(blk_ids, dtype=np.int64),
            np.asarray(eligible, dtype=np.bool_),
        )

    def promote_semantic_blocks(
        self,
        scratchpad: QueryScratchpad,
        block_indices: Sequence[int],
        *,
        now: float | None = None,
        expand_right_neighbor: bool = True,
        also_promote_sink: bool = True,
    ) -> tuple[int, ...]:
        """Promote semantically routed raw k8v4 blocks onto an ephemeral CoW scratchpad.

        Never mutates shared `RadixPrefixNode`s. Rebuilds exact disjoint inclusion-exclusion
        `compressed_background` (and `non_critical_background` when active) so promoted raw
        blocks are never double-counted.
        """
        chain = scratchpad._chain_nodes
        if not chain or scratchpad.released:
            return ()
        node_by_block = {n.block_index: n for n in chain}
        newly_promoted: list[int] = []
        newly_semantic: list[int] = []

        def _try_promote(blk_idx: int, *, mark_semantic: bool) -> bool:
            if blk_idx in scratchpad.promoted_raw_kv:
                return False
            node = node_by_block.get(blk_idx)
            if node is None:
                return False
            restored = self._load_raw_kv_for_node(
                node, target_position_offset=node.start_token, now=now
            )
            if restored is None:
                return False
            scratchpad.promoted_raw_kv[blk_idx] = restored
            scratchpad._promoted_leaves[blk_idx] = node.compressed_leaf
            newly_promoted.append(blk_idx)
            if mark_semantic:
                newly_semantic.append(blk_idx)
            return True

        ordered_req = [int(b) for b in block_indices]
        for blk_idx in ordered_req:
            _try_promote(blk_idx, mark_semantic=True)

        if expand_right_neighbor and self.expand_right_neighbor and newly_semantic:
            _try_promote(newly_semantic[0] + 1, mark_semantic=False)

        # If lexical Byte-Engram had top_k_evidence=0 (or no sink pinned yet), pin Block 0 sink
        # as soon as semantic routing promotes raw evidence blocks!
        if also_promote_sink and self.pin_sink_blocks > 0 and newly_promoted:
            for sink_node in chain[: self.pin_sink_blocks]:
                _try_promote(sink_node.block_index, mark_semantic=False)

        if not newly_promoted:
            return ()

        existing_sem = list(scratchpad.semantic_promoted_indices)
        seen_sem = set(existing_sem)
        for b in newly_semantic:
            if b not in seen_sem:
                existing_sem.append(b)
                seen_sem.add(b)
        scratchpad.semantic_promoted_indices = tuple(existing_sem)

        # Rebuild exact disjoint inclusion-exclusion compressed background (reuses superblock cache!)
        scratchpad.compressed_background = self._fold_background(chain, scratchpad._promoted_leaves)
        if scratchpad._has_non_critical_tier:
            # Also grant non-critical layers the top semantic anchor when they had no lexical hits
            if not scratchpad.retrieval_hits and newly_semantic:
                top_sem = newly_semantic[0]
                if top_sem in scratchpad._promoted_leaves and top_sem not in scratchpad._non_critical_leaves:
                    scratchpad._non_critical_leaves[top_sem] = scratchpad._promoted_leaves[top_sem]
                    scratchpad.non_critical_block_indices = (
                        *scratchpad.non_critical_block_indices,
                        top_sem,
                    )
                for sink_node in chain[: self.pin_sink_blocks]:
                    s_idx = sink_node.block_index
                    if s_idx in scratchpad._promoted_leaves and s_idx not in scratchpad._non_critical_leaves:
                        scratchpad._non_critical_leaves[s_idx] = scratchpad._promoted_leaves[s_idx]
                        scratchpad.non_critical_block_indices = (
                            *scratchpad.non_critical_block_indices,
                            s_idx,
                        )
            scratchpad.non_critical_background = self._fold_background(
                chain, scratchpad._non_critical_leaves
            )
        return tuple(newly_promoted)
