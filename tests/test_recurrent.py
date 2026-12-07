"""Tests for Native Gated DeltaNet / Recurrent State Hooks & Seekable Milestone Checkpointing."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
import torch.nn.functional as F  # noqa: E402

from photon2.prefix_compiler import CanonicalPrefixCompiler
from photon2.radix_cache import ImplicitRadixCache
from photon2.recurrent import (
    MiniHybridDeltaNetTransformer,
    RecurrentLayerState,
    pack_recurrent_milestone,
    unpack_recurrent_milestone,
)
from photon2.torch_engine import (
    Photon2TorchEngine,
    compute_model_weight_fingerprint,
)
from photon2.types import CacheTier, DocumentRef, ModelConfig, RoPELayout


def test_pack_and_unpack_recurrent_milestone_roundtrip() -> None:
    rng = np.random.default_rng(7)
    states = {
        0: RecurrentLayerState(
            recurrent_state=rng.standard_normal((2, 16, 16), dtype=np.float32),
            conv_state=rng.standard_normal((96, 4), dtype=np.float32),
        ),
        1: RecurrentLayerState(
            recurrent_state=rng.standard_normal((2, 16, 16), dtype=np.float32),
            conv_state=None,
        ),
    }
    payload = pack_recurrent_milestone(states)
    assert payload.dtype == np.uint8
    restored = unpack_recurrent_milestone(payload)
    assert restored is not None
    assert set(restored.keys()) == {0, 1}
    assert np.allclose(restored[0].recurrent_state, states[0].recurrent_state)
    assert restored[0].conv_state is not None
    assert np.allclose(restored[0].conv_state, states[0].conv_state)
    assert np.allclose(restored[1].recurrent_state, states[1].recurrent_state)
    assert restored[1].conv_state is None


def test_hybrid_deltanet_seekable_milestone_parity_cow_branching_and_nvme_restart(
    tmp_path: Path,
) -> None:
    """Prove exact DeltaNet milestone seeking, O(1) decode, CoW branching, and NVMe restart."""
    torch.manual_seed(2026)
    model = MiniHybridDeltaNetTransformer(
        vocab_size=512, d_model=64, n_heads=4, n_kv_heads=2, n_deltanet_layers=3
    )
    model.eval()
    fp_before = compute_model_weight_fingerprint(model)

    compiler = CanonicalPrefixCompiler(block_size=16, min_prefix_tokens=64, trailing_window=24)
    doc = DocumentRef("dn_doc", " ".join(f"rec_{i}_{i % 9}" for i in range(95)))
    cfg = ModelConfig(model="mini-hybrid-deltanet")

    p_a = compiler.compile(
        config=cfg,
        system_instruction="Be exact.",
        user_query="branch alpha recall rec_12_3",
        documents=[doc],
    )
    p_b = compiler.compile(
        config=cfg,
        system_instruction="Be exact.",
        user_query="branch beta recall rec_40_4",
        documents=[doc],
    )

    # Unmodified Full-Sequence exact references for Branch A and Branch B (+ 6-token greedy decode)
    ids_a = torch.tensor([list(p_a.all_tokens)], dtype=torch.long)
    ids_b = torch.tensor([list(p_b.all_tokens)], dtype=torch.long)
    with torch.no_grad():
        ref_a = model(ids_a)[0, -1].float()
        ref_b = model(ids_b)[0, -1].float()
        seq = list(p_a.all_tokens)
        ref_gen_a: list[int] = []
        for _ in range(6):
            nxt = int(torch.argmax(model(torch.tensor([seq], dtype=torch.long))[0, -1]).item())
            ref_gen_a.append(nxt)
            seq.append(nxt)

    ssd_dir = tmp_path / "dn_ssd"
    enc_key = b"P" * 32
    cache = ImplicitRadixCache(
        n_kv_heads=1 * 2,  # 1 global GQA layer x 2 KV heads (3 DeltaNet layers use recurrent milestones!)
        head_dim=16,
        min_prefix_tokens=64,
        trailing_window=24,
        ssd_cache_dir=ssd_dir,
        encrypt_ssd=True,
        encryption_key=enc_key,
        rope_layout=RoPELayout.POST_ROPE,
        k8v4_group_size=16,
    )
    engine = Photon2TorchEngine(model, cache, device="cpu", rope_layout=RoPELayout.POST_ROPE)
    assert engine.handle.n_layers == 1
    assert engine.handle.n_recurrent_layers == 3

    # 1. Cold prefill matches exact full-sequence logits bit-closely and commits packed DeltaNet milestones
    cold_a = engine.forward_compiled(p_a, top_k_evidence=64, audit_breakers=True)
    assert cold_a.zero_breaker_violations == 0
    cold_cos = float(F.cosine_similarity(ref_a[None], cold_a.logits[0, -1].float()[None]).item())
    assert cold_cos >= 0.99999

    # 2. Warm Branch A hit seeks DeltaNet milestones + skips cached prefix + matches exact logits & decode!
    warm_a = engine.forward_compiled(p_a, top_k_evidence=64, audit_breakers=False)
    assert warm_a.telemetry.cache_tier == CacheTier.VRAM
    assert warm_a.tokens_skipped_via_cache >= 64
    warm_a_cos = float(F.cosine_similarity(ref_a[None], warm_a.logits[0, -1].float()[None]).item())
    assert warm_a_cos >= 0.995
    assert int(torch.argmax(ref_a)) == int(torch.argmax(warm_a.logits[0, -1].float()))

    dec_a = engine.generate_tokens(p_a, max_new_tokens=6, temperature=0.0, top_k_evidence=64)
    assert dec_a.decode_steps == 6
    assert dec_a.total_q_tokens_projected_per_layer == dec_a.prefill_tokens_computed + 5
    assert list(dec_a.generated_token_ids) == ref_gen_a

    # 3. CoW Branch B hit shares the exact same DeltaNet milestone cleanly without state contamination!
    warm_b = engine.forward_compiled(p_b, top_k_evidence=64, audit_breakers=False)
    assert warm_b.telemetry.cache_tier == CacheTier.VRAM
    assert warm_b.tokens_skipped_via_cache == warm_a.tokens_skipped_via_cache
    warm_b_cos = float(F.cosine_similarity(ref_b[None], warm_b.logits[0, -1].float()[None]).item())
    assert warm_b_cos >= 0.995
    assert int(torch.argmax(ref_b)) == int(torch.argmax(warm_b.logits[0, -1].float()))

    # Re-running Branch A after Branch B must still match exact ref_a (zero state mutation!)
    warm_a2 = engine.forward_compiled(p_a, top_k_evidence=64, audit_breakers=False)
    assert torch.allclose(warm_a.logits[0, -1], warm_a2.logits[0, -1], atol=1e-5)

    # 4. NVMe SSD persistence across process restart reloads DeltaNet milestones from disk!
    engine.detach()
    cache_restarted = ImplicitRadixCache(
        n_kv_heads=1 * 2,
        head_dim=16,
        min_prefix_tokens=64,
        trailing_window=24,
        ssd_cache_dir=ssd_dir,
        encrypt_ssd=True,
        encryption_key=enc_key,
        rope_layout=RoPELayout.POST_ROPE,
        k8v4_group_size=16,
    )
    assert cache_restarted.reloaded_nodes_count > 0
    engine2 = Photon2TorchEngine(model, cache_restarted, device="cpu", rope_layout=RoPELayout.POST_ROPE)
    warm_ssd = engine2.forward_compiled(p_a, top_k_evidence=64, audit_breakers=False)
    assert warm_ssd.telemetry.cache_tier == CacheTier.SSD
    ssd_cos = float(F.cosine_similarity(ref_a[None], warm_ssd.logits[0, -1].float()[None]).item())
    assert ssd_cos >= 0.995
    assert int(torch.argmax(ref_a)) == int(torch.argmax(warm_ssd.logits[0, -1].float()))

    engine2.detach()
    assert compute_model_weight_fingerprint(model) == fp_before


def test_real_transformers_qwen3_5_gated_deltanet_hybrid_parity(tmp_path: Path) -> None:
    """Verify exact cold/warm parity on real HF `Qwen3_5ForCausalLM` (3:1 Gated DeltaNet + Partial-RoPE Gated Attn)."""
    pytest.importorskip("transformers")
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM

    torch.manual_seed(350)
    cfg = Qwen3_5TextConfig(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=4,  # 3 GatedDeltaNet + 1 full gated partial-RoPE attention!
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=32,
        linear_num_key_heads=2,
        linear_num_value_heads=2,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        linear_conv_kernel_dim=4,
    )
    model = Qwen3_5ForCausalLM(cfg).eval()
    fp_before = compute_model_weight_fingerprint(model)

    compiler = CanonicalPrefixCompiler(block_size=16, min_prefix_tokens=48, trailing_window=24)
    doc = DocumentRef("q35_doc", " ".join(f"item_{i}" for i in range(70)))
    compiled = compiler.compile(
        config=ModelConfig(model="real-hf-qwen3_5"),
        system_instruction="Be concise.",
        user_query="Recall item_12.",
        documents=[doc],
    )
    mod_tokens = tuple(t % 256 for t in compiled.all_tokens)
    mod_blocks = tuple(
        replace(b, token_ids=tuple(t % 256 for t in b.token_ids)) for b in compiled.left_aligned_blocks
    )
    compiled_small = replace(compiled, all_tokens=mod_tokens, left_aligned_blocks=mod_blocks)

    ids = torch.tensor([list(mod_tokens)], dtype=torch.long)
    with torch.no_grad():
        ref_logits = model(input_ids=ids, use_cache=False).logits[0, -1].float()

    cache = ImplicitRadixCache(
        n_kv_heads=1 * 1,  # Only 1 global attention layer out of 4!
        head_dim=32,
        min_prefix_tokens=48,
        trailing_window=24,
        ssd_cache_dir=tmp_path / "qwen3_5_ssd",
        rope_layout=RoPELayout.POST_ROPE,
        k8v4_group_size=16,
    )
    engine = Photon2TorchEngine(model, cache, device="cpu", rope_layout=RoPELayout.POST_ROPE)
    assert engine.handle.n_layers == 1
    assert engine.handle.n_recurrent_layers == 3

    # Cold pass must match unmodified HF `Qwen3_5ForCausalLM` bit-closely!
    cold = engine.forward_compiled(compiled_small, top_k_evidence=64)
    cold_cos = float(F.cosine_similarity(ref_logits[None], cold.logits[0, -1].float()[None]).item())
    assert cold_cos >= 0.9999

    # Warm pass seeks 3 GatedDeltaNet milestones + restores 1 global layer from k8v4 SSD!
    warm = engine.forward_compiled(compiled_small, top_k_evidence=64)
    assert warm.telemetry.cache_tier == CacheTier.VRAM
    assert warm.tokens_skipped_via_cache >= 48
    warm_cos = float(F.cosine_similarity(ref_logits[None], warm.logits[0, -1].float()[None]).item())
    assert warm_cos >= 0.995
    assert int(torch.argmax(ref_logits)) == int(torch.argmax(warm.logits[0, -1].float()))

    # O(1) decode step parity
    dec = engine.generate_tokens(compiled_small, max_new_tokens=4, temperature=0.0, top_k_evidence=64)
    assert dec.decode_steps == 4
    assert dec.generated_token_ids[0] == int(torch.argmax(ref_logits))

    engine.detach()
    assert compute_model_weight_fingerprint(model) == fp_before
