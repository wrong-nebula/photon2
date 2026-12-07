"""CPU-safe tests for the clean-room PyTorch Attention & 3-Tier Implicit Radix KV Engine."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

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


def test_qwen3_style_qk_norm_and_nonsquare_o_proj_parity(tmp_path: Path) -> None:
    """Verify pre-RoPE QK-norm (`q_norm`/`k_norm`) and `n_heads*head_dim != hidden_size` parity."""
    from photon2.torch_engine import _apply_hf_position_embeddings, compute_photon_sdpa

    class _MockQwen3Attention(nn.Module):
        _photon2_returns_tuple = True

        def __init__(self, hidden_size: int = 32, n_heads: int = 4, n_kv_heads: int = 2, head_dim: int = 16) -> None:
            super().__init__()
            self.head_dim = head_dim
            self.n_heads = n_heads
            self.n_kv_heads = n_kv_heads
            self.q_proj = nn.Linear(hidden_size, n_heads * head_dim, bias=False)
            self.k_proj = nn.Linear(hidden_size, n_kv_heads * head_dim, bias=False)
            self.v_proj = nn.Linear(hidden_size, n_kv_heads * head_dim, bias=False)
            self.o_proj = nn.Linear(n_heads * head_dim, hidden_size, bias=False)
            self.q_norm = nn.RMSNorm(head_dim, eps=1e-6)
            self.k_norm = nn.RMSNorm(head_dim, eps=1e-6)

        def forward(
            self,
            hidden_states: torch.Tensor,
            position_embeddings: tuple[torch.Tensor, torch.Tensor],
        ) -> tuple[torch.Tensor, None]:
            bsz, seq_len, _ = hidden_states.shape
            q = self.q_norm(self.q_proj(hidden_states).view(bsz, seq_len, self.n_heads, self.head_dim)).transpose(1, 2)
            k = self.k_norm(self.k_proj(hidden_states).view(bsz, seq_len, self.n_kv_heads, self.head_dim)).transpose(1, 2)
            v = self.v_proj(hidden_states).view(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)
            q, k = _apply_hf_position_embeddings(q, k, position_embeddings)
            out, _ = compute_photon_sdpa(q, k_active=k, v_active=v, n_kv_heads=self.n_kv_heads, causal_active=True)
            merged = out.transpose(1, 2).contiguous().view(bsz, seq_len, self.n_heads * self.head_dim)
            return self.o_proj(merged), None

    class _MockQwen3Model(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.head_dim = 16
            self.embed = nn.Embedding(256, 32)
            self.attn = _MockQwen3Attention(hidden_size=32, n_heads=4, n_kv_heads=2, head_dim=16)
            self.lm_head = nn.Linear(32, 256, bias=False)

        def _rotary(self, position_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            inv_freq = 1.0 / (1000000.0 ** (torch.arange(0, self.head_dim, 2, dtype=torch.float32) / self.head_dim))
            freqs = torch.einsum("bt,d->btd", position_ids.float(), inv_freq)
            emb = torch.cat([freqs, freqs], dim=-1)
            return torch.cos(emb), torch.sin(emb)

        def forward(
            self,
            input_ids: torch.Tensor,
            position_ids: torch.Tensor | None = None,
            use_cache: bool = False,
        ) -> SimpleNamespace:
            if position_ids is None:
                position_ids = torch.arange(input_ids.shape[1], device=input_ids.device).unsqueeze(0)
            pos_emb = self._rotary(position_ids)
            x = self.embed(input_ids % 256)
            attn_out, _ = self.attn(x, position_embeddings=pos_emb)
            return SimpleNamespace(logits=self.lm_head(x + attn_out))

    torch.manual_seed(77)
    model = _MockQwen3Model()
    # Non-unit RMSNorm weights ensure missing q_norm/k_norm would measurably diverge!
    with torch.no_grad():
        model.attn.q_norm.weight.copy_(torch.linspace(0.5, 2.5, 16))
        model.attn.k_norm.weight.copy_(torch.linspace(2.0, 0.4, 16))

    compiler = CanonicalPrefixCompiler(block_size=16, min_prefix_tokens=64, trailing_window=16)
    doc = DocumentRef("q3_doc", " ".join(f"tok_{i}_{i % 9}" for i in range(120)))
    compiled = compiler.compile(
        config=ModelConfig(model="mock-qwen3"),
        system_instruction="Be exact.",
        user_query="Recall tok_5_5.",
        documents=[doc],
    )

    full_ids = torch.tensor([list(compiled.all_tokens)], dtype=torch.long)
    with torch.no_grad():
        ref_logits = model(full_ids).logits[0, -1].float()

    cache = ImplicitRadixCache(
        n_kv_heads=2,
        head_dim=16,
        min_prefix_tokens=64,
        trailing_window=16,
        ssd_cache_dir=tmp_path / "qwen3_ssd",
        encrypt_ssd=True,
        rope_layout=RoPELayout.POST_ROPE,
        k8v4_group_size=16,
    )
    engine = Photon2TorchEngine(model, cache, device="cpu", rope_layout=RoPELayout.POST_ROPE)
    # Cold pass computes exact full sequence through proxy (must match unmodified model bit-closely)
    cold = engine.forward_compiled(compiled, top_k_evidence=64)
    cold_logits = cold.logits[0, -1].float()
    cold_cos = float(F.cosine_similarity(ref_logits.unsqueeze(0), cold_logits.unsqueeze(0)).item())
    cold_kl = float(F.kl_div(F.log_softmax(cold_logits, dim=-1), F.softmax(ref_logits, dim=-1), reduction="sum").item())
    assert cold_cos >= 0.99999
    assert cold_kl < 1e-5

    # Warm pass restores all blocks from encrypted k8v4 SSD (must retain tight ExStrata parity)
    warm = engine.forward_compiled(compiled, top_k_evidence=64)
    warm_logits = warm.logits[0, -1].float()
    warm_cos = float(F.cosine_similarity(ref_logits.unsqueeze(0), warm_logits.unsqueeze(0)).item())
    warm_kl = float(F.kl_div(F.log_softmax(warm_logits, dim=-1), F.softmax(ref_logits, dim=-1), reduction="sum").item())
    assert warm_cos >= 0.995
    assert warm_kl < 0.02
    assert int(torch.argmax(ref_logits)) == int(torch.argmax(warm_logits))
    engine.detach()


def test_hybrid_swa_custom_scaling_and_nope_mock_parity(tmp_path: Path) -> None:
    """Verify hybrid SWA + custom scaling (Gemma3-style) and per-layer NoPE (SmolLM3-style) without HF deps."""
    from photon2.torch_engine import _apply_hf_position_embeddings, compute_photon_sdpa

    class _MockHybridAttn(nn.Module):
        _photon2_returns_tuple = True

        def __init__(
            self,
            *,
            hidden_size: int = 32,
            n_heads: int = 2,
            n_kv_heads: int = 1,
            head_dim: int = 16,
            is_sliding: bool = False,
            sliding_window: int | None = None,
            scaling: float = 0.125,
            use_rope: int = 1,
        ) -> None:
            super().__init__()
            self.head_dim = head_dim
            self.n_heads = n_heads
            self.n_kv_heads = n_kv_heads
            self.is_sliding = is_sliding
            self.sliding_window = sliding_window
            self.scaling = scaling
            self.use_rope = use_rope
            self.q_proj = nn.Linear(hidden_size, n_heads * head_dim, bias=False)
            self.k_proj = nn.Linear(hidden_size, n_kv_heads * head_dim, bias=False)
            self.v_proj = nn.Linear(hidden_size, n_kv_heads * head_dim, bias=False)
            self.o_proj = nn.Linear(n_heads * head_dim, hidden_size, bias=False)
            self.q_norm = nn.RMSNorm(head_dim, eps=1e-6)
            self.k_norm = nn.RMSNorm(head_dim, eps=1e-6)

        def forward(
            self,
            hidden_states: torch.Tensor,
            position_embeddings: tuple[torch.Tensor, torch.Tensor],
        ) -> tuple[torch.Tensor, None]:
            bsz, seq_len, _ = hidden_states.shape
            q = self.q_norm(self.q_proj(hidden_states).view(bsz, seq_len, self.n_heads, self.head_dim)).transpose(1, 2)
            k = self.k_norm(self.k_proj(hidden_states).view(bsz, seq_len, self.n_kv_heads, self.head_dim)).transpose(1, 2)
            v = self.v_proj(hidden_states).view(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)
            if self.use_rope:
                q, k = _apply_hf_position_embeddings(q, k, position_embeddings)
            out, _ = compute_photon_sdpa(
                q,
                k_active=k,
                v_active=v,
                n_kv_heads=self.n_kv_heads,
                causal_active=True,
                attn_scale=self.scaling,
                sliding_window=self.sliding_window,
            )
            merged = out.transpose(1, 2).contiguous().view(bsz, seq_len, self.n_heads * self.head_dim)
            return self.o_proj(merged), None

    class _MockHybridModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed = nn.Embedding(256, 32)
            self.layers = nn.ModuleList(
                [
                    _MockHybridAttn(is_sliding=True, sliding_window=12, scaling=0.125, use_rope=1),
                    _MockHybridAttn(is_sliding=False, sliding_window=None, scaling=0.125, use_rope=1),
                    _MockHybridAttn(is_sliding=False, sliding_window=None, scaling=0.125, use_rope=0),
                ]
            )
            self.lm_head = nn.Linear(32, 256, bias=False)

        def _rotary(self, position_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            inv_freq = 1.0 / (10000.0 ** (torch.arange(0, 16, 2, dtype=torch.float32) / 16))
            freqs = torch.einsum("bt,d->btd", position_ids.float(), inv_freq)
            emb = torch.cat([freqs, freqs], dim=-1)
            return torch.cos(emb), torch.sin(emb)

        def forward(
            self,
            input_ids: torch.Tensor,
            position_ids: torch.Tensor | None = None,
            use_cache: bool = False,
        ) -> SimpleNamespace:
            if position_ids is None:
                position_ids = torch.arange(input_ids.shape[1], device=input_ids.device).unsqueeze(0)
            pos_emb = self._rotary(position_ids)
            x = self.embed(input_ids % 256)
            for layer in self.layers:
                out, _ = layer(x, position_embeddings=pos_emb)
                x = x + out
            return SimpleNamespace(logits=self.lm_head(x))

    torch.manual_seed(123)
    model = _MockHybridModel()
    compiler = CanonicalPrefixCompiler(block_size=16, min_prefix_tokens=64, trailing_window=16)
    doc = DocumentRef("hyb_doc", " ".join(f"item_{i}_{i % 7}" for i in range(90)))
    compiled = compiler.compile(
        config=ModelConfig(model="mock-hybrid"),
        system_instruction="Be exact.",
        user_query="item_10_3",
        documents=[doc],
    )
    full_ids = torch.tensor([list(compiled.all_tokens)], dtype=torch.long)
    with torch.no_grad():
        ref_logits = model(full_ids).logits[0, -1].float()

    # Only 2 global layers consume Radix Cache slots (1 SWA layer uses O(W) ring buffer only!)
    cache = ImplicitRadixCache(
        n_kv_heads=2 * 1,
        head_dim=16,
        min_prefix_tokens=64,
        trailing_window=16,
        ssd_cache_dir=tmp_path / "hyb_ssd",
        rope_layout=RoPELayout.POST_ROPE,
        k8v4_group_size=16,
    )
    engine = Photon2TorchEngine(model, cache, device="cpu", rope_layout=RoPELayout.POST_ROPE)
    assert engine.handle.n_layers == 2
    assert engine.handle.n_sliding_layers == 1
    assert engine.handle.n_nope_layers == 1

    cold = engine.forward_compiled(compiled, top_k_evidence=64)
    cold_cos = float(F.cosine_similarity(ref_logits.unsqueeze(0), cold.logits[0, -1].float().unsqueeze(0)).item())
    assert cold_cos >= 0.99999

    warm = engine.forward_compiled(compiled, top_k_evidence=64)
    warm_cos = float(F.cosine_similarity(ref_logits.unsqueeze(0), warm.logits[0, -1].float().unsqueeze(0)).item())
    assert warm_cos >= 0.995
    assert int(torch.argmax(ref_logits)) == int(torch.argmax(warm.logits[0, -1].float()))
    engine.detach()


def test_kva_75pct_split_prefill_commits_full_k8v4_and_enables_warm_fork(tmp_path: Path) -> None:
    """Verify KVA 75% chunked split prefill bounds active attention, commits 100% k8v4, and decodes cleanly."""
    torch.manual_seed(55)
    model = MiniFrozenTransformer(
        vocab_size=1024, d_model=64, n_layers=2, n_heads=4, n_kv_heads=2, rope_layout=RoPELayout.POST_ROPE
    )
    model.eval()

    compiler = CanonicalPrefixCompiler(block_size=16, min_prefix_tokens=64, trailing_window=32)
    doc = DocumentRef(
        "kva_doc",
        " ".join(f"rec_{i}" for i in range(60))
        + " VAULT_CIPHER_ZETA99 "
        + " ".join(f"tail_{i}" for i in range(120)),
    )
    compiled = compiler.compile(
        config=ModelConfig(model="mini-kva"),
        system_instruction="Recall accurately.",
        user_query="What is VAULT_CIPHER_ZETA99?",
        documents=[doc],
    )
    full_ids = torch.tensor([list(compiled.all_tokens)], dtype=torch.long)
    with torch.no_grad():
        ref_logits = model(full_ids)[0, -1].float()

    cache = ImplicitRadixCache(
        n_kv_heads=2 * 2,
        head_dim=16,
        min_prefix_tokens=64,
        trailing_window=32,
        ssd_cache_dir=tmp_path / "kva_ssd",
        encrypt_ssd=True,
        rope_layout=RoPELayout.POST_ROPE,
        k8v4_group_size=16,
    )
    engine = Photon2TorchEngine(model, cache, device="cpu", rope_layout=RoPELayout.POST_ROPE)

    # Cold pass using KVA 75% Split Prefill (chunks of 64 tokens)
    cold_kva = engine.forward_compiled(
        compiled, top_k_evidence=4, audit_breakers=True, kva_split_ratio=0.75, kva_chunk_size=64
    )
    assert cold_kva.kva_compacted_tokens >= int(compiled.total_tokens * 0.6)
    assert cold_kva.zero_breaker_violations == 0
    assert cold_kva.zero_breaker_checks > 0

    # Turn 2 warm pass must hit the Radix Cache committed during KVA split prefill and recover exact logits!
    warm = engine.forward_compiled(compiled, top_k_evidence=64, audit_breakers=False)
    assert warm.telemetry.cache_tier == CacheTier.VRAM
    assert warm.tokens_skipped_via_cache >= compiled.total_tokens - 64
    warm_cos = float(F.cosine_similarity(ref_logits.unsqueeze(0), warm.logits[0, -1].float().unsqueeze(0)).item())
    assert warm_cos >= 0.999

    # KVA split prefill also works seamlessly inside O(1) autoregressive `generate_tokens()`
    cache2 = ImplicitRadixCache(
        n_kv_heads=2 * 2,
        head_dim=16,
        min_prefix_tokens=64,
        trailing_window=32,
        ssd_cache_dir=tmp_path / "kva_gen_ssd",
        rope_layout=RoPELayout.POST_ROPE,
        k8v4_group_size=16,
    )
    engine.detach()
    engine2 = Photon2TorchEngine(model, cache2, device="cpu", rope_layout=RoPELayout.POST_ROPE)
    dec = engine2.generate_tokens(
        compiled, max_new_tokens=5, temperature=0.0, kva_split_ratio=0.75, kva_chunk_size=64
    )
    assert dec.kva_compacted_tokens >= int(compiled.total_tokens * 0.6)
    assert dec.decode_steps == 5
    assert dec.total_q_tokens_projected_per_layer == dec.prefill_tokens_computed + 4
    engine2.detach()


def test_transformers_gemma3_and_smollm3_real_module_parity(tmp_path: Path) -> None:
    """Verify exact cold/warm parity on real HF `Gemma3ForCausalLM` (5:1 SWA) & `SmolLM3ForCausalLM` (NoPE)."""
    pytest.importorskip("transformers")
    from transformers.models.gemma3.configuration_gemma3 import Gemma3TextConfig
    from transformers.models.gemma3.modeling_gemma3 import Gemma3ForCausalLM
    from transformers.models.smollm3.configuration_smollm3 import SmolLM3Config
    from transformers.models.smollm3.modeling_smollm3 import SmolLM3ForCausalLM

    compiler = CanonicalPrefixCompiler(block_size=16, min_prefix_tokens=48, trailing_window=24)
    doc = DocumentRef("hf_real", " ".join(f"entry_{i}" for i in range(60)))
    compiled = compiler.compile(
        config=ModelConfig(model="real-hf-hybrid"),
        system_instruction="Be brief.",
        user_query="entry_12",
        documents=[doc],
    )
    ids = torch.tensor([[t % 512 for t in compiled.all_tokens]], dtype=torch.long)
    # Build a matching compiled prompt whose tokens stay inside vocab_size=512
    from dataclasses import replace

    mod_tokens = tuple(t % 512 for t in compiled.all_tokens)
    mod_blocks = tuple(
        replace(b, token_ids=tuple(t % 512 for t in b.token_ids)) for b in compiled.left_aligned_blocks
    )
    compiled_small = replace(compiled, all_tokens=mod_tokens, left_aligned_blocks=mod_blocks)

    # 1. Gemma 3: 6 layers (5 SWA sliding_window=16 + 1 global), QK-norm, custom scaling=64**-0.5
    torch.manual_seed(301)
    gcfg = Gemma3TextConfig(
        vocab_size=512,
        hidden_size=64,
        num_hidden_layers=6,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=32,
        intermediate_size=128,
        sliding_window=16,
        query_pre_attn_scalar=64,
    )
    gmodel = Gemma3ForCausalLM(gcfg).eval()
    with torch.no_grad():
        g_ref = gmodel(input_ids=ids, use_cache=False).logits[0, -1].float()

    gcache = ImplicitRadixCache(
        n_kv_heads=1 * 1,  # Only 1 global layer out of 6!
        head_dim=32,
        min_prefix_tokens=48,
        trailing_window=24,  # >= sliding_window=16 -> exact SWA warm parity!
        ssd_cache_dir=tmp_path / "gemma3_ssd",
        rope_layout=RoPELayout.POST_ROPE,
        k8v4_group_size=16,
    )
    geng = Photon2TorchEngine(gmodel, gcache, device="cpu", rope_layout=RoPELayout.POST_ROPE)
    assert geng.handle.n_layers == 1
    assert geng.handle.n_sliding_layers == 5

    g_cold = geng.forward_compiled(compiled_small, top_k_evidence=64)
    g_cold_cos = float(F.cosine_similarity(g_ref.unsqueeze(0), g_cold.logits[0, -1].float().unsqueeze(0)).item())
    assert g_cold_cos >= 0.99999

    g_warm = geng.forward_compiled(compiled_small, top_k_evidence=64)
    g_warm_cos = float(F.cosine_similarity(g_ref.unsqueeze(0), g_warm.logits[0, -1].float().unsqueeze(0)).item())
    assert g_warm_cos >= 0.995
    assert int(torch.argmax(g_ref)) == int(torch.argmax(g_warm.logits[0, -1].float()))
    geng.detach()

    # 2. SmolLM3: 4 layers with layer 3 NoPE (`no_rope_layers=[1, 1, 1, 0]`)
    torch.manual_seed(302)
    scfg = SmolLM3Config(
        vocab_size=512,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
        hidden_size=64,
        num_hidden_layers=4,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=32,
        intermediate_size=128,
        no_rope_layers=[1, 1, 1, 0],
    )
    smodel = SmolLM3ForCausalLM(scfg).eval()
    with torch.no_grad():
        s_ref = smodel(input_ids=ids, use_cache=False).logits[0, -1].float()

    scache = ImplicitRadixCache(
        n_kv_heads=4 * 1,
        head_dim=32,
        min_prefix_tokens=48,
        trailing_window=24,
        ssd_cache_dir=tmp_path / "smollm3_ssd",
        rope_layout=RoPELayout.POST_ROPE,
        k8v4_group_size=16,
    )
    seng = Photon2TorchEngine(smodel, scache, device="cpu", rope_layout=RoPELayout.POST_ROPE)
    assert seng.handle.n_layers == 4
    assert seng.handle.n_nope_layers == 1

    s_cold = seng.forward_compiled(compiled_small, top_k_evidence=64)
    s_cold_cos = float(F.cosine_similarity(s_ref.unsqueeze(0), s_cold.logits[0, -1].float().unsqueeze(0)).item())
    assert s_cold_cos >= 0.99999

    s_warm = seng.forward_compiled(compiled_small, top_k_evidence=64)
    s_warm_cos = float(F.cosine_similarity(s_ref.unsqueeze(0), s_warm.logits[0, -1].float().unsqueeze(0)).item())
    assert s_warm_cos >= 0.995
    assert int(torch.argmax(s_ref)) == int(torch.argmax(s_warm.logits[0, -1].float()))
    seng.detach()


def test_layer_selective_retrieval_tiering_conserves_mass_and_reduces_kv_transfers(tmp_path: Path) -> None:
    """Verify MSA2 App. F Layer-Selective Retrieval Tiering: profiling, exact inclusion-exclusion, and KV savings."""
    torch.manual_seed(909)
    model = MiniFrozenTransformer(
        vocab_size=1024, d_model=64, n_layers=6, n_heads=4, n_kv_heads=2, rope_layout=RoPELayout.POST_ROPE
    )
    model.eval()
    fp_before = compute_model_weight_fingerprint(model)

    compiler = CanonicalPrefixCompiler(block_size=16, min_prefix_tokens=64, trailing_window=32)
    doc = _make_manual_doc()
    compiled = compiler.compile(
        config=ModelConfig(model="mini-tiering-6l"),
        system_instruction="Use only the ops manual.",
        user_query="What cipher does Geneva treasury issue for vault override?",
        documents=[doc],
    )

    cache = ImplicitRadixCache(
        n_kv_heads=6 * 2,
        head_dim=16,
        min_prefix_tokens=64,
        trailing_window=32,
        ssd_cache_dir=tmp_path / "tier_ssd",
        encrypt_ssd=True,
        rope_layout=RoPELayout.POST_ROPE,
        k8v4_group_size=16,
    )
    engine = Photon2TorchEngine(model, cache, device="cpu", rope_layout=RoPELayout.POST_ROPE)

    # 1. Training-free single-pass sensitivity profile (top 1/3 -> 2 of 6 layers) + query probe
    profile = engine.profile_retrieval_layers(
        compiled,
        top_fraction=0.33,
        non_critical_top_k=0,
        install=True,
        also_calibrate_query_probe=True,
    )
    assert profile.n_layers == 6
    assert len(profile.critical_layers) == 2
    assert len(profile.sensitivity_by_layer) == 6
    assert all(v >= 0.0 for v in profile.sensitivity_by_layer.values())
    assert cache.query_probe is not None

    # Cold commit
    cold = engine.forward_compiled(compiled, top_k_evidence=6, audit_breakers=True)
    assert cold.zero_breaker_violations == 0

    # 2. Verify exact per-layer inclusion-exclusion partition (ZERO double-counting, ZERO missing blocks!)
    match = cache.match_prefix(compiled)
    assert match.node is not None
    all_cached_blocks = set(range(match.matched_blocks))
    sp = cache.fork_query(
        match, compiled, top_k_evidence=6, build_non_critical_tier=True, non_critical_top_k=0
    )
    crit_bg_blocks = {b for s in sp.compressed_background for b in s.block_indices}
    crit_prom_blocks = set(sp.promoted_block_indices)
    assert crit_bg_blocks.isdisjoint(crit_prom_blocks)
    assert (crit_bg_blocks | crit_prom_blocks) == all_cached_blocks

    nc_bg_blocks = {b for s in sp.non_critical_background for b in s.block_indices}
    nc_prom_blocks = set(sp.non_critical_block_indices)
    assert nc_bg_blocks.isdisjoint(nc_prom_blocks)
    assert (nc_bg_blocks | nc_prom_blocks) == all_cached_blocks
    assert len(nc_prom_blocks) < len(crit_prom_blocks)
    sp.release()

    # 3. Warm forward & O(1) decode cut promoted KV transfers by >=40% across non-critical layers
    warm_tiered = engine.forward_compiled(compiled, top_k_evidence=6, audit_breakers=False)
    assert warm_tiered.telemetry.cache_tier == CacheTier.VRAM
    assert warm_tiered.layer_tier_kv_reduction_pct >= 40.0

    dec_tiered = engine.generate_tokens(compiled, max_new_tokens=4, temperature=0.0, top_k_evidence=6)
    assert dec_tiered.decode_steps == 4
    assert dec_tiered.layer_tier_kv_reduction_pct >= 40.0

    # 4. Clearing layer tiering restores 0.0% reduction and frozen weights remain SHA-256 bit-identical
    engine.set_layer_tiering(None)
    warm_uniform = engine.forward_compiled(compiled, top_k_evidence=6, audit_breakers=False)
    assert warm_uniform.layer_tier_kv_reduction_pct == 0.0

    engine.detach()
    assert compute_model_weight_fingerprint(model) == fp_before


def test_hybrid_lexical_and_inflight_semantic_tier0_routing_zero_overlap(tmp_path: Path) -> None:
    """Verify in-flight Tier 0 `<q, k_summary>` semantic routing rescues zero-keyword-overlap queries."""
    torch.manual_seed(404)
    model = MiniFrozenTransformer(
        vocab_size=1024, d_model=64, n_layers=4, n_heads=4, n_kv_heads=2, rope_layout=RoPELayout.POST_ROPE
    )
    model.eval()
    fp_before = compute_model_weight_fingerprint(model)

    compiler = CanonicalPrefixCompiler(block_size=16, min_prefix_tokens=64, trailing_window=32)
    doc = _make_manual_doc()
    # Commit prefix using a normal query
    p_cold = compiler.compile(
        config=ModelConfig(model="mini-sem-4l"),
        system_instruction="Use only the ops manual.",
        user_query="What cipher does Geneva treasury issue?",
        documents=[doc],
    )
    # Paraphrased query with ZERO lexical overlap with the handbook!
    p_zero_overlap = compiler.compile(
        config=ModelConfig(model="mini-sem-4l"),
        system_instruction="Use only the ops manual.",
        user_query="xyzzy_paraphrase_alpha_omega_synonym_question",
        documents=[doc],
    )

    cache = ImplicitRadixCache(
        n_kv_heads=4 * 2,
        head_dim=16,
        min_prefix_tokens=64,
        trailing_window=32,
        ssd_cache_dir=tmp_path / "sem_ssd",
        encrypt_ssd=True,
        rope_layout=RoPELayout.POST_ROPE,
        k8v4_group_size=16,
    )
    engine = Photon2TorchEngine(model, cache, device="cpu", rope_layout=RoPELayout.POST_ROPE)

    # Cold commit
    cold = engine.forward_compiled(p_cold, top_k_evidence=0, audit_breakers=True)
    assert cold.zero_breaker_violations == 0

    # Lexical-only on zero-overlap query promotes ZERO evidence blocks (only sink block 0!)
    lex_only = engine.forward_compiled(p_zero_overlap, top_k_evidence=4, semantic_top_k=0, audit_breakers=False)
    assert lex_only.telemetry.cache_tier == CacheTier.VRAM
    assert lex_only.semantic_promoted_block_indices == ()
    assert len(lex_only.promoted_block_indices) <= 1

    # Hybrid Lexical + Semantic Tier 0 Routing discovers & promotes raw blocks with zero extra passes!
    hybrid = engine.forward_compiled(p_zero_overlap, top_k_evidence=4, semantic_top_k=3, audit_breakers=False)
    assert hybrid.telemetry.cache_tier == CacheTier.VRAM
    assert len(hybrid.semantic_promoted_block_indices) == 3
    assert set(hybrid.semantic_promoted_block_indices).issubset(set(hybrid.promoted_block_indices))
    assert 0 in hybrid.promoted_block_indices  # Block 0 sink automatically pinned!

    # Verify exact disjoint inclusion-exclusion after promote_semantic_blocks (zero double-counting!)
    match = cache.match_prefix(p_zero_overlap)
    assert match.node is not None
    sp = cache.fork_query(match, p_zero_overlap, top_k_evidence=0, build_non_critical_tier=True)
    promoted = cache.promote_semantic_blocks(sp, [2, 5])
    assert 2 in promoted and 5 in promoted
    bg_blocks = {b for s in sp.compressed_background for b in s.block_indices}
    prom_blocks = set(sp.promoted_block_indices)
    assert bg_blocks.isdisjoint(prom_blocks)
    assert (bg_blocks | prom_blocks) == set(range(match.matched_blocks))
    sp.release()

    # Also works cleanly inside O(1) autoregressive `generate_tokens()`
    dec = engine.generate_tokens(p_zero_overlap, max_new_tokens=4, top_k_evidence=2, semantic_top_k=2)
    assert dec.decode_steps == 4
    assert len(dec.semantic_promoted_block_indices) == 2

    engine.detach()
    assert compute_model_weight_fingerprint(model) == fp_before


def test_fp32_sdpa_precision_truncation_telemetry_and_swa_bf16_outlier_safety(tmp_path: Path) -> None:
    """Verify FP32 tiled log(m) bias, decode finish_reason/hit_max_tokens, and SWA float32 overflow safety."""
    from photon2.semigroup import SemigroupSummary
    from photon2.torch_engine import compute_photon_sdpa
    import numpy as np

    # 1. Tiled BF16 path (`t_q > 512`) with Semigroup log(m) summaries must stay close to exact FP32
    torch.manual_seed(707)
    q_f32 = torch.randn(1, 4, 544, 32, dtype=torch.float32) * 0.5
    k_f32 = torch.randn(1, 2, 544, 32, dtype=torch.float32) * 0.5
    v_f32 = torch.randn(1, 2, 544, 32, dtype=torch.float32) * 0.5
    bg = [
        SemigroupSummary(
            k_summary=np.random.default_rng(i).standard_normal((2, 32), dtype=np.float32) * 0.5,
            v_summary=np.random.default_rng(i + 100).standard_normal((2, 32), dtype=np.float32) * 0.5,
            mass=512.0,
            block_indices=(i,),
        )
        for i in range(4)
    ]
    out_ref, _ = compute_photon_sdpa(q_f32, k_active=k_f32, v_active=v_f32, bg_summaries=bg, n_kv_heads=2)
    out_bf16, _ = compute_photon_sdpa(
        q_f32.to(torch.bfloat16),
        k_active=k_f32.to(torch.bfloat16),
        v_active=v_f32.to(torch.bfloat16),
        bg_summaries=bg,
        n_kv_heads=2,
    )
    cos = float(F.cosine_similarity(out_ref.reshape(-1)[None], out_bf16.float().reshape(-1)[None]).item())
    assert cos >= 0.9999

    # 2. Decode truncation telemetry (`finish_reason` & `hit_max_tokens`)
    model = _build_tiny_model()
    compiler = CanonicalPrefixCompiler(block_size=16, min_prefix_tokens=64, trailing_window=16)
    doc = DocumentRef("d_trunc", " ".join(f"tok_{i}" for i in range(90)))
    compiled = compiler.compile(
        config=ModelConfig(model="mini-trunc"),
        system_instruction="Be brief.",
        user_query="Answer.",
        documents=[doc],
    )
    cache = ImplicitRadixCache(
        n_kv_heads=4,
        head_dim=16,
        min_prefix_tokens=64,
        trailing_window=16,
        ssd_cache_dir=tmp_path / "trunc_ssd",
        k8v4_group_size=16,
    )
    engine = Photon2TorchEngine(model, cache, device="cpu")
    rep_len = engine.generate_tokens(compiled, max_new_tokens=5, temperature=0.0)
    assert rep_len.finish_reason == "length"
    assert rep_len.hit_max_tokens is True

    stop_tok = rep_len.generated_token_ids[1]
    rep_stop = engine.generate_tokens(
        compiled, max_new_tokens=5, temperature=0.0, stop_token_ids=(stop_tok,)
    )
    assert rep_stop.finish_reason == "stop"
    assert rep_stop.hit_max_tokens is False
    assert rep_stop.decode_steps == 2

    # 3. SWA checkpoint stores float32 (no float16 overflow > 65504 -> no inf/NaN!)
    from photon2.torch_engine import _ActiveExecutionContext

    engine.handle.n_sliding_layers = 1
    engine._swa_windows = {0: 8}
    ctx = _ActiveExecutionContext()
    big = np.full((2, compiled.total_tokens, 16), 100000.0, dtype=np.float32)
    ctx.capture_swa_by_layer[0] = (big, big)
    match = cache.match_prefix(compiled)
    engine._save_swa_checkpoints(compiled, match, ctx, chunk_start_tok=0)
    assert engine._swa_checkpoints
    for ckpt in engine._swa_checkpoints.values():
        k_s, v_s = ckpt[0]
        assert k_s.dtype == np.float32 and v_s.dtype == np.float32
        assert np.all(np.isfinite(k_s)) and float(k_s[0, 0, 0]) == 100000.0
    engine.detach()
