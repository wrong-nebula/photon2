"""Tests for incremental 64-bit Byte-Engram Index & 4-stage retrieval."""

from __future__ import annotations

from photon2.byte_engram import ByteEngramIndex


def test_fork_overlay_does_not_mutate_parent_index() -> None:
    base = ByteEngramIndex()
    base.add_block(0, "Alpha policy standard billing rules.")
    base.add_block(1, "Zurich Regional Treasury code ZRH9941 handles disputes.")

    fork_a = base.fork()
    fork_a.add_block(2, "Ephemeral secret token QUASAR_A only in query A.")

    fork_b = base.fork()
    fork_b.add_block(2, "Ephemeral secret token NEBULA_B only in query B.")

    assert base.num_blocks == 2
    assert base.retrieve("QUASAR_A") == []
    assert [h.block_index for h in fork_a.retrieve("QUASAR_A", top_k=2)] == [2]
    assert fork_b.retrieve("QUASAR_A") == []
    assert [h.block_index for h in fork_b.retrieve("NEBULA_B", top_k=2)] == [2]


def test_two_hop_bridge_and_proximity_synergy() -> None:
    idx = ByteEngramIndex()
    # Populate background noise blocks
    for i in range(40):
        idx.add_block(i, f"Routine log entry {i} system healthy nominal traffic.")

    # Block 10 links query entity "Project Aurora" to bridge code "VALKYRIE_42"
    idx.add_block(10, "Project Aurora architecture is governed by codename VALKYRIE_42.")
    # Block 28 shares ZERO query words/shingles; reachable ONLY via 2-hop bridge "VALKYRIE_42"
    idx.add_block(28, "Codename VALKYRIE_42 operates strictly inside eu-central-9 vault.")

    hits = idx.retrieve("Where is Project Aurora hosted?", top_k=5)
    hit_ids = [h.block_index for h in hits]
    assert 10 in hit_ids
    assert 28 in hit_ids
    bridge_hit = next(h for h in hits if h.block_index == 28)
    assert bridge_hit.stage1_score == 0.0
    assert bridge_hit.bridge_score > 0.0


def test_uncovered_term_rescue_is_zero_regression() -> None:
    idx = ByteEngramIndex()
    for i in range(30):
        idx.add_block(i, f"Repeated entity Saturn appears here in context {i}.")

    # Block 12 has Saturn + rare predicate "cryo_manifold"
    idx.add_block(12, "Saturn main engine uses cryo_manifold pressure regulator.")
    # Give blocks 0..5 extra occurrences of Saturn so they dominate stage 1
    for i in range(6):
        idx.add_block(i, "Saturn Saturn Saturn primary overview document.")

    hits = idx.retrieve("Saturn cryo_manifold", top_k=3)
    hit_ids = [h.block_index for h in hits]
    assert 12 in hit_ids

    # When already covered, Stage 4 is a strict no-op (rescued=False for all hits)
    hits_simple = idx.retrieve("cryo_manifold", top_k=3)
    assert all(not h.rescued for h in hits_simple)
