"""CPU-safe tests for the clean-room PyTorch Attention & 3-Tier Implicit Radix KV Engine."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from photon2.backends import Gemini4InteractionsBackend
from photon2.prefix_compiler import CanonicalPrefixCompiler
from photon2.radix_cache import ImplicitRadixCache
from photon2.router import HybridPHOTONRouter
from photon2.torch_engine import (
    HFTokenizerAdapter,
    MiniFrozenTransformer,
    MiniGQAAttention,
    Photon2TorchEngine,
    attach_photon2,
    compute_model_weight_fingerprint,
    detach_photon2,
)
from photon2.types import CacheTier, DocumentRef, ModelConfig, RoPELayout


def _build_tiny_model(rope_layout: RoPELayout = RoPELayout.POST_ROPE) -> MiniFrozenTransformer:
    torch.manual_seed(42)
    return MiniFrozenTransformer(
        vocab_size=2048,
        d_model=64,
        n_layers=2,
        n_heads=4,
        n_kv_heads=2,
        rope_layout=rope_layout,
    )


def _make_manual_doc() -> DocumentRef:
    lines = [
        f"Clause {i}: Standard telemetry channel {i % 5} nominal status report."
        for i in range(1, 90)
    ]
    lines[12] = "Clause 13: Vault override cipher ORION882 issued by Geneva treasury."
    lines[62] = "Clause 63: Turbine emergency purge opens KESTREL19 manifold."
    return DocumentRef(doc_id="ops_manual", text="\n".join(lines))


def test_attach_and_detach_preserve_frozen_weights_bit_identically() -> None:
    model = _build_tiny_model()
    fp_before = compute_model_weight_fingerprint(model)
    x = torch.randint(0, 2048, (1, 32))
    with torch.no_grad():
        ref_logits = model(x).clone()

    handle = attach_photon2(model, freeze_base=True)
    assert handle.n_layers == 2
    assert handle.n_kv_heads == 2
    assert handle.head_dim == 16
    assert all(not p.requires_grad for p in model.parameters())

    # With no active context, proxy delegates cleanly to original module
    with torch.no_grad():
        passthrough_logits = model(x)
    assert torch.allclose(ref_logits, passthrough_logits, atol=1e-6)

    detach_photon2(handle)
    assert compute_model_weight_fingerprint(model) == fp_before
    with torch.no_grad():
        after_logits = model(x)
    assert torch.allclose(ref_logits, after_logits, atol=1e-6)


@pytest.mark.parametrize("rope_layout", [RoPELayout.POST_ROPE, RoPELayout.PRE_ROPE, RoPELayout.NOPE])
def test_full_promotion_k8v4_matches_exact_full_kv_logits(
    tmp_path: Path, rope_layout: RoPELayout
) -> None:
    """When all prefix blocks are restored from k8v4 NVMe, logits match exact Full-KV forward."""
    model = _build_tiny_model(rope_layout=rope_layout)
    compiler = CanonicalPrefixCompiler(block_size=32, min_prefix_tokens=128, trailing_window=64)
    doc = DocumentRef(
        doc_id="d1",
        text=" ".join(f"fact_{i}_token_{i % 13}" for i in range(260)),
    )
    compiled = compiler.compile(
        config=ModelConfig(model="mini-frozen-gqa"),
        system_instruction="Be precise.",
        user_query="Recall fact_12_token_12 and fact_90_token_12.",
        documents=[doc],
    )

    # Exact Full-KV reference forward pass on the unmodified frozen model
    full_ids = torch.tensor([list(compiled.all_tokens)], dtype=torch.long)
    with torch.no_grad():
        exact_last_logits = model(full_ids)[0, -1].float()

    cache = ImplicitRadixCache(
        n_kv_heads=2 * 2,  # n_layers * n_kv_heads
        head_dim=16,
        min_prefix_tokens=128,
        trailing_window=64,
        ssd_cache_dir=tmp_path / f"ssd_{rope_layout.value}",
        encrypt_ssd=True,
        rope_layout=rope_layout,
        k8v4_group_size=16,
    )
    engine = Photon2TorchEngine(model, cache, device="cpu", rope_layout=rope_layout)

    # Pass 1: cold prefill commits encrypted k8v4 prefix to NVMe
    cold = engine.forward_compiled(compiled, top_k_evidence=32)
    assert cold.telemetry.cache_tier == CacheTier.MISS
    assert cold.tokens_computed == compiled.total_tokens

    # Pass 2: warm hit skipping prefix prefill + promoting ALL cached blocks from k8v4 NVMe!
    warm = engine.forward_compiled(compiled, top_k_evidence=64)
    assert warm.telemetry.cache_tier == CacheTier.VRAM
    assert warm.tokens_skipped_via_cache >= 128
    assert warm.tokens_computed == compiled.total_tokens - warm.tokens_skipped_via_cache

    photon_last_logits = warm.logits[0, -1].float()
    cos = float(F.cosine_similarity(exact_last_logits.unsqueeze(0), photon_last_logits.unsqueeze(0)).item())
    p_exact = F.softmax(exact_last_logits, dim=-1)
    p_photon = F.log_softmax(photon_last_logits, dim=-1)
    kl_nats = float(F.kl_div(p_photon, p_exact, reduction="sum").item())

    # Tight ExStrata distribution parity even after k8v4 quantization + AES-256-GCM SSD roundtrip!
    assert cos > 0.995
    assert kl_nats < 0.02
    assert int(torch.argmax(exact_last_logits)) == int(torch.argmax(photon_last_logits))
    engine.detach()


def test_real_torch_fork_on_query_zero_breaker_and_router_integration(tmp_path: Path) -> None:
    model = _build_tiny_model(rope_layout=RoPELayout.PRE_ROPE)
    compiler = CanonicalPrefixCompiler(block_size=32, min_prefix_tokens=192, trailing_window=64)
    cache = ImplicitRadixCache(
        n_kv_heads=2 * 2,
        head_dim=16,
        min_prefix_tokens=192,
        trailing_window=64,
        ssd_cache_dir=tmp_path / "torch_ssd",
        encrypt_ssd=True,
        rope_layout=RoPELayout.PRE_ROPE,
        k8v4_group_size=16,
    )
    engine = Photon2TorchEngine(model, cache, device="cpu", rope_layout=RoPELayout.PRE_ROPE)
    doc = _make_manual_doc()
    cfg = ModelConfig(model="gemini-4-neon", thinking_level="high")

    p_a = compiler.compile(
        config=cfg,
        system_instruction="Use only the ops manual.",
        user_query="What cipher does Geneva treasury issue for vault override?",
        documents=[doc],
    )
    p_b = compiler.compile(
        config=cfg,
        system_instruction="Use only the ops manual.",
        user_query="Which manifold opens during turbine emergency purge?",
        documents=[doc],
    )

    cold = engine.forward_compiled(p_a, top_k_evidence=3, audit_breakers=True)
    assert cold.zero_breaker_checks > 0
    assert cold.zero_breaker_violations == 0

    warm_a = engine.forward_compiled(p_a, top_k_evidence=3)
    warm_b = engine.forward_compiled(p_b, top_k_evidence=3)

    assert warm_a.telemetry.cache_tier == CacheTier.VRAM
    assert warm_b.telemetry.cache_tier == CacheTier.VRAM
    assert warm_a.tokens_skipped_via_cache == warm_b.tokens_skipped_via_cache >= 192
    assert warm_a.promoted_block_indices[0] != warm_b.promoted_block_indices[0]

    # Verify real attention mass flows into both compressed background AND promoted raw blocks
    assert warm_a.mass_stats_by_layer[0]["promoted_mass"] > 0.0
    assert warm_a.mass_stats_by_layer[0]["bg_mass"] > 0.0

    # Verify seamless drop-in as Local Backend inside HybridPHOTONRouter
    router = HybridPHOTONRouter(compiler, engine, Gemini4InteractionsBackend(live=False))  # type: ignore[arg-type]
    routed = router.route(
        config=cfg,
        system_instruction="Use only the ops manual.",
        user_query="Check Geneva vault override cipher.",
        documents=[doc],
        private=True,
    )
    assert routed.telemetry.backend_name == "local_photon_torch"
    assert routed.telemetry.cache_tier == CacheTier.VRAM
    engine.detach()


def test_o1_autoregressive_decode_matches_exact_full_sequence_generation(tmp_path: Path) -> None:
    """Prove O(1) incremental KV decode produces identical tokens to full-sequence recomputation."""
    model = _build_tiny_model(rope_layout=RoPELayout.POST_ROPE)
    compiler = CanonicalPrefixCompiler(block_size=32, min_prefix_tokens=128, trailing_window=64)
    doc = DocumentRef(
        doc_id="d_ar",
        text=" ".join(f"item_{i}_code_{i % 11}" for i in range(220)),
    )
    compiled = compiler.compile(
        config=ModelConfig(model="mini-frozen-gqa"),
        system_instruction="Be precise.",
        user_query="Generate next tokens cleanly.",
        documents=[doc],
    )

    # Exact reference autoregressive decoding (recomputing full sequence every step)
    seq = list(compiled.all_tokens)
    ref_generated: list[int] = []
    with torch.no_grad():
        for _ in range(8):
            logits = model(torch.tensor([seq], dtype=torch.long))[0, -1]
            nxt = int(torch.argmax(logits).item())
            ref_generated.append(nxt)
            seq.append(nxt)

    cache = ImplicitRadixCache(
        n_kv_heads=2 * 2,
        head_dim=16,
        min_prefix_tokens=128,
        trailing_window=64,
        ssd_cache_dir=tmp_path / "ar_ssd",
        encrypt_ssd=True,
        rope_layout=RoPELayout.POST_ROPE,
        k8v4_group_size=16,
    )
    engine = Photon2TorchEngine(model, cache, device="cpu", rope_layout=RoPELayout.POST_ROPE)

    # Cold commit + Warm O(1) autoregressive decode with full k8v4 promotion
    engine.generate_tokens(compiled, max_new_tokens=2, top_k_evidence=64)
    warm = engine.generate_tokens(compiled, max_new_tokens=8, temperature=0.0, top_k_evidence=64)

    assert warm.telemetry.cache_tier == CacheTier.VRAM
    assert warm.decode_steps == 8
    # Strict O(1) proof: each of the 7 subsequent decode steps projects ONLY 1 query token!
    assert warm.total_q_tokens_projected_per_layer == warm.prefill_tokens_computed + 7
    assert list(warm.generated_token_ids) == ref_generated
    engine.detach()


def test_hf_tuple_output_tokenizer_adapter_stop_tokens_and_nucleus_sampling(tmp_path: Path) -> None:
    """Verify HuggingFace-style `(attn_out, attn_weights)` + `CausalLMOutput.logits` contract."""

    class _MockHFAttention(MiniGQAAttention):
        _photon2_returns_tuple = True

        def forward(
            self, hidden_states: torch.Tensor, position_ids: torch.Tensor | None = None
        ) -> tuple[torch.Tensor, None]:
            return super().forward(hidden_states, position_ids=position_ids), None

    class _MockHFCausalLM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed = nn.Embedding(256, 32)
            self.attn = _MockHFAttention(32, n_heads=2, n_kv_heads=2)
            self.lm_head = nn.Linear(32, 256, bias=False)

        def forward(self, input_ids: torch.Tensor, use_cache: bool = False) -> SimpleNamespace:
            x = self.embed(input_ids % 256)
            attn_out, _ = self.attn(x)
            return SimpleNamespace(logits=self.lm_head(x + attn_out))

    class _MockHFTok:
        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            return [(ord(ch) % 250) + 1 for ch in text]

        def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
            return "".join(chr(65 + (i % 26)) for i in ids)

    torch.manual_seed(9)
    model = _MockHFCausalLM()
    tok = HFTokenizerAdapter(_MockHFTok())
    compiler = CanonicalPrefixCompiler(
        tokenizer=tok, block_size=16, min_prefix_tokens=64, trailing_window=16
    )
    compiled = compiler.compile(
        config=ModelConfig(model="mock-hf-qwen"),
        system_instruction="HF test prompt.",
        user_query="Decode something.",
        documents=[DocumentRef("d", "A" * 120)],
    )
    cache = ImplicitRadixCache(
        n_kv_heads=2,
        head_dim=16,
        min_prefix_tokens=64,
        trailing_window=16,
        ssd_cache_dir=tmp_path / "hf_ssd",
        k8v4_group_size=16,
    )
    engine = Photon2TorchEngine(model, cache, device="cpu", tokenizer=tok)

    # Greedy first to grab token 2 as a stop token, then verify early stop!
    full_run = engine.generate_tokens(compiled, max_new_tokens=6, temperature=0.0)
    assert full_run.decode_steps == 6
    assert len(full_run.decoded_text) == 6

    stop_id = full_run.generated_token_ids[1]
    stopped = engine.generate_tokens(
        compiled, max_new_tokens=6, temperature=0.0, stop_token_ids=(stop_id,)
    )
    assert stopped.decode_steps == 2
    assert stopped.generated_token_ids[-1] == stop_id

    # Seeded nucleus sampling is deterministic across identical seeds
    s1 = engine.generate_tokens(compiled, max_new_tokens=5, temperature=0.8, top_p=0.9, seed=1234)
    s2 = engine.generate_tokens(compiled, max_new_tokens=5, temperature=0.8, top_p=0.9, seed=1234)
    assert s1.generated_token_ids == s2.generated_token_ids
    engine.detach()


def test_bfloat16_weight_fingerprint_and_attach_detach() -> None:
    """Ensure bfloat16 HuggingFace models fingerprint and attach/detach without TypeError."""
    torch.manual_seed(11)
    model = MiniFrozenTransformer(vocab_size=256, d_model=32, n_layers=1, n_heads=2, n_kv_heads=1)
    model = model.to(dtype=torch.bfloat16)

    fp_before = compute_model_weight_fingerprint(model)
    handle = attach_photon2(model, freeze_base=True)
    assert handle.weight_fingerprint == fp_before
    detach_photon2(handle)
    assert compute_model_weight_fingerprint(model) == fp_before
