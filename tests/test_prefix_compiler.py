"""Tests for Layer 1: Canonical 4-Zone Prefix Compiler, Left-Aligned Chunking & Ledger."""

from __future__ import annotations

import pytest

from photon2.prefix_compiler import (
    AppendOnlyEvidenceLedger,
    CanonicalPrefixCompiler,
    EvidenceChunk,
)
from photon2.types import DocumentRef, ModelConfig, ToolSpec, TurnStep


def test_left_aligned_chunking_preserves_prefix_hashes_on_append() -> None:
    """Appending tokens must NEVER shift earlier block hashes (fixes offset-0 partial drift)."""
    compiler = CanonicalPrefixCompiler(block_size=32, min_prefix_tokens=64, trailing_window=32)
    cfg = ModelConfig(model="gemini-4-neon", thinking_level="high")
    doc = DocumentRef(doc_id="manual", text=" ".join(f"policy_{i}_value" for i in range(150)))

    p1 = compiler.compile(
        config=cfg,
        system_instruction="Be concise.",
        user_query="Short question?",
        documents=[doc],
    )
    p2 = compiler.compile(
        config=cfg,
        system_instruction="Be concise.",
        user_query="A much longer question with extra tokens appended at the tail for testing!",
        documents=[doc],
    )

    # All blocks inside Zones 1-3 must have bit-identical rolling hashes
    z3_blocks = [b for b in p1.left_aligned_blocks if b.zone <= 3]
    assert len(z3_blocks) >= 4
    for b1, b2 in zip(z3_blocks, p2.left_aligned_blocks):
        assert b1.start_token == b2.start_token
        assert b1.rolling_hash == b2.rolling_hash
        assert b1.content_hash == b2.content_hash


def test_deferred_tools_sorted_alphabetically_prevent_cache_bust() -> None:
    """Reordering `defer_loading=True` tools must not change Zone 2 prefix hashes."""
    compiler = CanonicalPrefixCompiler(block_size=16, min_prefix_tokens=16, trailing_window=8)
    cfg = ModelConfig()
    t_a = ToolSpec(name="alpha_tool", description="Alpha lookup. Extra details.", defer_loading=True)
    t_b = ToolSpec(name="beta_tool", description="Beta query. Extra details.", defer_loading=True)
    fixed = ToolSpec(name="fixed_fn", description="Always loaded.")

    p1 = compiler.compile(
        config=cfg, system_instruction="Sys.", user_query="Hi", tools=[t_b, fixed, t_a]
    )
    p2 = compiler.compile(
        config=cfg, system_instruction="Sys.", user_query="Hi", tools=[t_a, fixed, t_b]
    )

    assert p1.all_tokens == p2.all_tokens
    assert p1.prefix_hash == p2.prefix_hash


def test_cache_bust_auditor_flags_all_anti_patterns() -> None:
    compiler = CanonicalPrefixCompiler(block_size=32, min_prefix_tokens=4096, trailing_window=2050)
    cfg1 = ModelConfig(thinking_level="high", structured_json_mode=False)
    tools1 = [ToolSpec(name="tool_a", description="A"), ToolSpec(name="tool_b", description="B")]
    docs1 = [DocumentRef(doc_id="d1", text="alpha"), DocumentRef(doc_id="d2", text="beta")]

    p1 = compiler.compile(
        config=cfg1,
        system_instruction="Today is 2026-12-07T21:00:00Z request_id=abc123",
        user_query="Q1",
        tools=tools1,
        documents=docs1,
    )
    assert any("ISO timestamp" in w for w in p1.audit_warnings)
    assert any("request/session ID" in w for w in p1.audit_warnings)
    assert any("Below cache floor" in w for w in p1.audit_warnings)

    # Mutate thinking_level, reorder non-deferred tools, reorder docs, strip signature
    cfg2 = ModelConfig(thinking_level="low", structured_json_mode=True)
    p2 = compiler.compile(
        config=cfg2,
        system_instruction="Static prompt.",
        user_query="Q2",
        tools=[tools1[1], tools1[0]],
        documents=[docs1[1], docs1[0]],
        history=[TurnStep(role="model", content="ans", thought="chain", signature=None)],
        previous=p1,
    )
    joined = "\n".join(p2.audit_warnings)
    assert "thinking_level changed" in joined
    assert "structured_json_mode toggled" in joined
    assert "non-deferred tools mutated or reordered" in joined
    assert "prior documents were reordered" in joined
    assert "thought without signature" in joined


def test_append_only_evidence_ledger_preserves_zone3_prefix() -> None:
    ledger = AppendOnlyEvidenceLedger()
    c1 = EvidenceChunk("docB#1", "docB", 1, "Beta detail.")
    c0 = EvidenceChunk("docA#0", "docA", 0, "Alpha detail.")
    initial = ledger.commit_initial([c1, c0, c0])  # unsorted + duplicate
    assert [c.chunk_id for c in initial] == ["docA#0", "docB#1"]

    with pytest.raises(RuntimeError):
        ledger.commit_initial([c0])

    # Turn 2 discovers c0 (already committed) and c2 (new) -> only c2 returned
    c2 = EvidenceChunk("docC#0", "docC", 0, "Gamma newly discovered.")
    delta = ledger.append_discovered([c0, c2])
    assert [c.chunk_id for c in delta] == ["docC#0"]
    assert [d.doc_id for d in ledger.initial_documents] == ["docA#0", "docB#1"]
    assert "Gamma newly discovered." in ledger.format_inline_delta(delta)


def test_chatml_prompt_format_preserves_namespace_isolation_and_prefix_hashes() -> None:
    compiler = CanonicalPrefixCompiler(
        block_size=16, min_prefix_tokens=32, trailing_window=16, prompt_format="chatml"
    )
    doc = DocumentRef(doc_id="ops", text=" ".join(f"entry_{i} nominal" for i in range(60)))
    p1 = compiler.compile(
        config=ModelConfig(model="smollm2-135m", thinking_level="low"),
        system_instruction="Be concise.",
        user_query="What is entry_5?",
        documents=[doc],
    )
    p2 = compiler.compile(
        config=ModelConfig(model="smollm2-135m", thinking_level="low"),
        system_instruction="Be concise.",
        user_query="What is entry_40?",
        documents=[doc],
    )
    p_other_cfg = compiler.compile(
        config=ModelConfig(model="smollm2-135m", thinking_level="high"),
        system_instruction="Be concise.",
        user_query="What is entry_5?",
        documents=[doc],
    )
    assert p1.namespace_hash == p2.namespace_hash
    assert p1.namespace_hash != p_other_cfg.namespace_hash
    assert p1.left_aligned_blocks[0].rolling_hash == p2.left_aligned_blocks[0].rolling_hash
    assert p1.left_aligned_blocks[0].zone == 3
    assert "im_start" in p1.left_aligned_blocks[0].text
    assert "zone1_config" not in p1.left_aligned_blocks[0].text


def test_zone1_runtime_profile_id_isolates_external_runtime_hooks() -> None:
    compiler = CanonicalPrefixCompiler(block_size=16, min_prefix_tokens=32, trailing_window=16)
    doc = DocumentRef(doc_id="ops", text=" ".join(f"entry_{i}" for i in range(60)))
    base = compiler.compile(
        config=ModelConfig(model="qwen3-8b", thinking_level="low"),
        system_instruction="Be exact.",
        user_query="Check entry_5.",
        documents=[doc],
    )
    explicit_none = compiler.compile(
        config=ModelConfig(model="qwen3-8b", thinking_level="low", runtime_profile_id=None),
        system_instruction="Be exact.",
        user_query="Check entry_5.",
        documents=[doc],
    )
    hook_a = compiler.compile(
        config=ModelConfig(model="qwen3-8b", thinking_level="low", runtime_profile_id="ctrl-vec-v1@dose=1.0"),
        system_instruction="Be exact.",
        user_query="Check entry_5.",
        documents=[doc],
    )
    hook_b = compiler.compile(
        config=ModelConfig(model="qwen3-8b", thinking_level="low", runtime_profile_id="lora-sec-v2"),
        system_instruction="Be exact.",
        user_query="Check entry_5.",
        documents=[doc],
    )
    assert base.namespace_hash == explicit_none.namespace_hash
    assert base.namespace_hash != hook_a.namespace_hash
    assert hook_a.namespace_hash != hook_b.namespace_hash
    assert base.left_aligned_blocks[0].rolling_hash != hook_a.left_aligned_blocks[0].rolling_hash
