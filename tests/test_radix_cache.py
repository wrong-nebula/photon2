"""Tests for Layer 2 & 3: 3-Tier Implicit Radix Cache, Recurrent Milestones & Fork-on-Query."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from photon2.backends import default_deterministic_kv_synthesizer
from photon2.prefix_compiler import CanonicalPrefixCompiler
from photon2.radix_cache import ImplicitRadixCache
from photon2.types import CacheTier, DocumentRef, ModelConfig, RoPELayout


def _make_shared_doc() -> DocumentRef:
    lines = [
        f"Clause {i}: Standard operating procedure for warehouse {i % 7} batch {i}."
        for i in range(1, 140)
    ]
    lines[15] = "Clause 16: Alpha vault override requires cipher ORION-882 from Geneva desk."
    lines[105] = "Clause 106: Emergency turbine purge opens valve KESTREL-19 after 9 seconds."
    return DocumentRef(doc_id="sop_manual", text="\n".join(lines))


def test_three_tier_eviction_and_fork_on_query_zero_contamination(tmp_path: Path) -> None:
    compiler = CanonicalPrefixCompiler(
        block_size=32,
        min_prefix_tokens=256,
        trailing_window=64,
        milestone_stride=128,
    )
    cfg = ModelConfig(model="gemini-4-neon", thinking_level="high")
    doc = _make_shared_doc()

    # Tiny VRAM budget forces eviction to RAM/SSD so we exercise all tiers
    cache = ImplicitRadixCache(
        n_kv_heads=2,
        head_dim=32,
        min_prefix_tokens=256,
        trailing_window=64,
        vram_budget_bytes=2048,
        ram_budget_bytes=4096,
        ssd_cache_dir=tmp_path / "ssd_k8v4",
        encrypt_ssd=True,
        rope_layout=RoPELayout.PRE_ROPE,
    )

    p1 = compiler.compile(
        config=cfg,
        system_instruction="Use only the SOP manual.",
        user_query="What cipher unlocks Alpha vault override?",
        documents=[doc],
    )
    # Cold miss initially
    m0 = cache.match_prefix(p1)
    assert m0.tier == CacheTier.MISS
    assert m0.matched_tokens == 0

    raw_kv = {
        blk.block_index: default_deterministic_kv_synthesizer(blk, 2, 32, RoPELayout.PRE_ROPE)
        for blk in p1.left_aligned_blocks
    }
    cache.commit_prefix(p1, raw_kv)
    assert cache.vram_evictions > 0  # Tight VRAM budget forced tier spillover
    assert cache.ssd_store.writes == len(p1.left_aligned_blocks)

    # Query A (ORION-882) and Query B (KESTREL-19) share the SAME read-only prefix!
    p_a = compiler.compile(
        config=cfg,
        system_instruction="Use only the SOP manual.",
        user_query="What cipher unlocks Alpha vault override at Geneva desk?",
        documents=[doc],
    )
    p_b = compiler.compile(
        config=cfg,
        system_instruction="Use only the SOP manual.",
        user_query="Which valve opens during emergency turbine purge?",
        documents=[doc],
    )

    match_a = cache.match_prefix(p_a)
    assert match_a.tier in (CacheTier.VRAM, CacheTier.RAM, CacheTier.SSD)
    assert match_a.matched_tokens >= 256
    assert match_a.milestone is not None  # Seekable recurrent checkpoint preserved!

    pad_a = cache.fork_query(match_a, p_a, top_k_evidence=4)
    match_b = cache.match_prefix(p_b)
    pad_b = cache.fork_query(match_b, p_b, top_k_evidence=4)

    # Each scratchpad must retrieve its own distinct needle block without cross-contamination
    blocks_by_idx = {b.block_index: b.text for b in p_a.left_aligned_blocks}
    text_a = " ".join(blocks_by_idx[i] for i in pad_a.promoted_block_indices if i in blocks_by_idx)
    text_b = " ".join(blocks_by_idx[i] for i in pad_b.promoted_block_indices if i in blocks_by_idx)

    assert "ORION" in text_a
    assert "KESTREL" in text_b
    assert pad_a.promoted_block_indices != pad_b.promoted_block_indices

    # Verify inclusion-exclusion: background compressed blocks do NOT include promoted raw blocks
    bg_blocks_a = {bi for s in pad_a.compressed_background for bi in s.block_indices}
    assert bg_blocks_a.isdisjoint(set(pad_a.promoted_block_indices))

    pad_a.release()
    pad_b.release()
    assert pad_a.released and len(pad_a.promoted_raw_kv) == 0


def test_pre_rope_detects_reusable_blocks_even_when_docs_reordered(tmp_path: Path) -> None:
    compiler = CanonicalPrefixCompiler(block_size=32, min_prefix_tokens=128, trailing_window=32)
    cfg = ModelConfig()
    d1 = DocumentRef(doc_id="d1", text=" ".join(f"alpha_tok_{i}" for i in range(96)))
    d2 = DocumentRef(doc_id="d2", text=" ".join(f"beta_tok_{i}" for i in range(96)))

    cache = ImplicitRadixCache(
        n_kv_heads=2,
        head_dim=32,
        min_prefix_tokens=128,
        trailing_window=32,
        ssd_cache_dir=tmp_path / "pre_rope",
        rope_layout=RoPELayout.PRE_ROPE,
    )

    p1 = compiler.compile(config=cfg, system_instruction="Sys.", user_query="Q1", documents=[d1, d2])
    raw_kv = {
        blk.block_index: default_deterministic_kv_synthesizer(blk, 2, 32, RoPELayout.PRE_ROPE)
        for blk in p1.left_aligned_blocks
    }
    cache.commit_prefix(p1, raw_kv)

    # Reorder d2 before d1 -> standard prefix breaks, but Pre-RoPE content blocks remain reusable!
    p2 = compiler.compile(config=cfg, system_instruction="Sys.", user_query="Q2", documents=[d2, d1])
    match = cache.match_prefix(p2)
    assert len(match.reusable_content_blocks) >= 2


def test_sink_pinning_and_right_neighbor_continuation_preserve_inclusion_exclusion(
    tmp_path: Path,
) -> None:
    compiler = CanonicalPrefixCompiler(block_size=32, min_prefix_tokens=128, trailing_window=32)
    cfg = ModelConfig()
    body = " ".join(f"filler_item_{i}" for i in range(180))
    doc = DocumentRef(doc_id="handbook", text=f"{body} SPECIAL_ANCHOR_TERM continuation_payload {body}")
    p1 = compiler.compile(config=cfg, system_instruction="Sys.", user_query="SPECIAL_ANCHOR_TERM", documents=[doc])
    cache = ImplicitRadixCache(
        n_kv_heads=2,
        head_dim=32,
        min_prefix_tokens=128,
        trailing_window=32,
        ssd_cache_dir=tmp_path / "sink_ssd",
        pin_sink_blocks=1,
        expand_right_neighbor=True,
    )
    raw_kv = {
        blk.block_index: default_deterministic_kv_synthesizer(blk, 2, 32, RoPELayout.POST_ROPE)
        for blk in p1.left_aligned_blocks
    }
    cache.commit_prefix(p1, raw_kv)
    match = cache.match_prefix(p1)

    # top_k_evidence=0 must remain pure compressed-only (0 promoted blocks)
    pad_k0 = cache.fork_query(match, p1, top_k_evidence=0)
    assert pad_k0.promoted_block_indices == ()

    # top_k_evidence=2 must pin Block 0 (attention sink) AND expand top hit's right neighbor
    pad_k2 = cache.fork_query(match, p1, top_k_evidence=2)
    assert 0 in pad_k2.promoted_block_indices
    top_hit = pad_k2.promoted_block_indices[0]
    if top_hit + 1 < match.matched_blocks:
        assert (top_hit + 1) in pad_k2.promoted_block_indices
    bg_blocks = {bi for s in pad_k2.compressed_background for bi in s.block_indices}
    assert bg_blocks.isdisjoint(set(pad_k2.promoted_block_indices))
