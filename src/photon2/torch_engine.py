"""Clean-room, non-destructive PyTorch Attention & 3-Tier Implicit Radix KV Engine.

Wraps frozen PyTorch / HuggingFace causal attention layers without modifying a single
base weight (`requires_grad=False`, reversible `attach_photon2` / `detach_photon2`).

Key properties:
- Stacks all wrapped global attention layers' KV heads along axis 0 (`L * H_kv, T, D`)
  into a single `ImplicitRadixCache` instance, yielding 1 atomic k8v4 NVMe block per
  token chunk instead of L separate disk writes.
- Executes real scaled dot-product attention jointly over:
    1. Semigroup compressed background summaries with exact log-mass bias `log(m_s)`
       and non-positive background gate `bg_gate <= 0` (Zero-Breaker preserved).
    2. Dynamically promoted raw KV blocks dequantized from Tier 2 `k8v4` SSD/RAM
       (with inclusion-exclusion mass already subtracted from compressed parents).
    3. Exact uncompressed active Zone 4 tail tokens with causal masking.
- Runs safely on CPU, Apple MPS, CUDA, or ROCm without any custom CUDA extensions.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import math
import threading
import time
from typing import Any, Callable, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .k8v4 import apply_rope
from .radix_cache import ImplicitRadixCache, QueryScratchpad, RadixMatchResult
from .recurrent import (
    Photon2RecurrentProxy,
    RecurrentLayerState,
    is_gated_deltanet_module,
    pack_recurrent_milestone,
    unpack_recurrent_milestone,
)
from .semigroup import SemigroupSummary, audit_zero_breaker
from .types import (
    CacheTier,
    CompiledPrompt,
    InferenceResult,
    RoPELayout,
    TurnStep,
    UsageTelemetry,
)


def _sync_device(device: torch.device) -> None:
    """Synchronize asynchronous accelerators (MPS/CUDA) before reading wall-clock timers."""
    if device.type == "mps" and hasattr(torch, "mps"):
        torch.mps.synchronize()
    elif device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(device)


def _torch_apply_rope(x: torch.Tensor, positions: torch.Tensor, theta_base: float = 10000.0) -> torch.Tensor:
    """Apply rotary position embeddings to `(B, H, T, D)` float/bf16 tensor."""
    d = x.shape[-1]
    half = d // 2
    device = x.device
    inv_freq = 1.0 / (
        theta_base ** (torch.arange(0, half, device=device, dtype=torch.float32) * 2.0 / d)
    )
    angles = torch.outer(positions.to(device=device, dtype=torch.float32), inv_freq)  # (T, D/2)
    cos = torch.cos(angles)[None, None, :, :].to(x.dtype)
    sin = torch.sin(angles)[None, None, :, :].to(x.dtype)
    x_even = x[..., 0::2]
    x_odd = x[..., 1::2]
    out = torch.empty_like(x)
    out[..., 0::2] = x_even * cos - x_odd * sin
    out[..., 1::2] = x_even * sin + x_odd * cos
    return out


def compute_photon_sdpa(
    q: torch.Tensor,
    *,
    k_active: torch.Tensor,
    v_active: torch.Tensor,
    bg_summaries: Sequence[SemigroupSummary] = (),
    promoted_raw_kv: Sequence[tuple[torch.Tensor, torch.Tensor]] = (),
    layer_idx: int = 0,
    n_kv_heads: int | None = None,
    bg_gate: float = 0.0,
    causal_active: bool = True,
    attn_scale: float | None = None,
    sliding_window: int | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Exact joint SDPA over compressed Semigroup background + promoted raw blocks + active tail.

    Shapes:
      q: `(B, H_q, T_q, D)`
      k_active, v_active: `(B, H_kv, T_a, D)`
      promoted_raw_kv: sequence of `(k_blk, v_blk)` each `(B, H_kv, T_blk, D)`
    Returns `(attn_out, attention_mass_breakdown)`.
    """
    if bg_gate > 0.0:
        raise ValueError(f"bg_gate must be <= 0.0 to preserve Zero-Breaker invariant, got {bg_gate}")

    bsz, h_q, t_q, head_dim = q.shape
    h_kv = k_active.shape[1] if n_kv_heads is None else int(n_kv_heads)
    if h_q % h_kv != 0:
        raise ValueError(f"H_q ({h_q}) must be divisible by H_kv ({h_kv})")
    gqa_repeat = h_q // h_kv
    device = q.device
    dtype = q.dtype
    scale = float(attn_scale) if attn_scale is not None else (1.0 / math.sqrt(head_dim))

    def _expand_kv(t: torch.Tensor) -> torch.Tensor:
        if gqa_repeat == 1:
            return t
        return t.repeat_interleave(gqa_repeat, dim=1)

    k_parts: list[torch.Tensor] = []
    v_parts: list[torch.Tensor] = []

    h_start = layer_idx * h_kv
    h_end = h_start + h_kv

    # On CUDA FP16/BF16 prefills (`t_q >= 8`), keep Q/K/V in native reduced precision so PyTorch
    # dispatches to fused Tensor Core SDPA (which accumulates QK^T and softmax in FP32 internally)
    # at 2x lower VRAM/PCIe bandwidth. Keep pure FP32 on CPU, FP32 models, and short decode (`t_q < 8`).
    use_fused_cuda_sdpa = (
        device.type == "cuda"
        and dtype in (torch.float16, torch.bfloat16)
        and t_q >= 8
    )
    kv_work_dtype = dtype if (use_fused_cuda_sdpa or t_q > 512) else torch.float32

    # 1. Compressed Semigroup background slots with log-mass attention bias + bg_gate
    n_bg = len(bg_summaries)
    bg_log_m_1d: torch.Tensor | None = None
    bg_log_m_per_head: torch.Tensor | None = None
    if n_bg > 0:
        k_bg_np = np.stack([s.k_summary[h_start:h_end] for s in bg_summaries], axis=1)  # (H_kv, S, D)
        v_bg_np = np.stack([s.v_summary[h_start:h_end] for s in bg_summaries], axis=1)
        has_per_head = any(s.head_masses is not None for s in bg_summaries)

        k_bg = torch.from_numpy(k_bg_np).to(device=device, dtype=kv_work_dtype).unsqueeze(0).expand(bsz, -1, -1, -1)
        v_bg = torch.from_numpy(v_bg_np).to(device=device, dtype=kv_work_dtype).unsqueeze(0).expand(bsz, -1, -1, -1)
        if has_per_head:
            # Shape (H_kv, S) -> expand GQA -> (1, H_q, 1, S)
            log_m_2d = np.stack(
                [s.log_mass_bias_per_head[h_start:h_end] + bg_gate for s in bg_summaries], axis=1
            ).astype(np.float32)
            bg_log_m_kv = torch.from_numpy(log_m_2d).to(device=device, dtype=torch.float32).view(1, h_kv, 1, n_bg)
            bg_log_m_per_head = _expand_kv(bg_log_m_kv)
        else:
            log_m_np = np.array([s.log_mass_bias + bg_gate for s in bg_summaries], dtype=np.float32)
            bg_log_m_1d = torch.from_numpy(log_m_np).to(device=device, dtype=torch.float32)

        k_parts.append(_expand_kv(k_bg))
        v_parts.append(_expand_kv(v_bg))

    # 2. Dynamically promoted raw KV blocks (exact archived evidence restored from k8v4)
    n_promoted_toks = 0
    for k_blk, v_blk in promoted_raw_kv:
        k_p = _expand_kv(k_blk.to(device=device, dtype=kv_work_dtype))
        v_p = _expand_kv(v_blk.to(device=device, dtype=kv_work_dtype))
        n_promoted_toks += k_p.shape[2]
        k_parts.append(k_p)
        v_parts.append(v_p)

    # 3. Active uncompressed tail (causal within the active tail)
    k_act = _expand_kv(k_active.to(device=device, dtype=kv_work_dtype))
    v_act = _expand_kv(v_active.to(device=device, dtype=kv_work_dtype))
    t_a = k_act.shape[2]
    k_parts.append(k_act)
    v_parts.append(v_act)

    sw = int(sliding_window) if (sliding_window is not None and int(sliding_window) > 0) else None

    # Fast Path 1: O(T) Flash / MemEfficient SDPA for long pure-causal active prefills (32K-128K safe!)
    if n_bg == 0 and n_promoted_toks == 0 and sw is None and causal_active and t_q == t_a and t_q > 512:
        out = F.scaled_dot_product_attention(q, k_act, v_act, is_causal=True, scale=scale)
        return out, {
            "bg_mass": 0.0,
            "promoted_mass": 0.0,
            "active_mass": 1.0,
        }

    k_all = k_parts[0] if len(k_parts) == 1 else torch.cat(k_parts, dim=2)
    v_all = v_parts[0] if len(v_parts) == 1 else torch.cat(v_parts, dim=2)
    total_k = k_all.shape[2]

    def _build_tile_bias(q_start_rel: int, q_end_rel: int, *, out_dtype: torch.dtype) -> torch.Tensor:
        tile_q = q_end_rel - q_start_rel
        bias_heads = h_q if bg_log_m_per_head is not None else 1
        bias = torch.zeros((1, bias_heads, tile_q, total_k), device=device, dtype=out_dtype)
        if bg_log_m_per_head is not None:
            bias[..., :n_bg] = bg_log_m_per_head.to(dtype=out_dtype)
        elif bg_log_m_1d is not None:
            bias[..., :n_bg] = bg_log_m_1d.to(dtype=out_dtype).view(1, 1, 1, n_bg)
        if (causal_active and t_q > 1) or (sw is not None and t_a > 0):
            q_pos = torch.arange(t_a - t_q + q_start_rel, t_a - t_q + q_end_rel, device=device)[:, None]
            k_pos = torch.arange(t_a, device=device)[None, :]
            mask = k_pos > q_pos
            if sw is not None:
                mask = mask | ((q_pos - k_pos) >= sw)
            bias[..., n_bg + n_promoted_toks :].masked_fill_(mask[None, None, :, :], float("-inf"))
        return bias

    # Fast Path 2: Tiled O(tile * T_k) SDPA for long joint / SWA / KVA prefills (32K-128K safe!)
    if t_q > 512:
        out_chunks: list[torch.Tensor] = []
        # Only fall back to tiled FP32 matmul when BF16's 7-bit mantissa would quantize Semigroup
        # log(m) biases; FP16 (10-bit mantissa) and pure-causal paths stay on fused Tensor Core SDPA.
        if dtype == torch.bfloat16 and n_bg > 0 and total_k <= 4096:
            tile_size = 128
            k_f32_t = k_all.float().transpose(-2, -1)
            v_f32 = v_all.float()
            for qs in range(0, t_q, tile_size):
                qe = min(qs + tile_size, t_q)
                tile_bias_f32 = _build_tile_bias(qs, qe, out_dtype=torch.float32)
                t_scores = torch.matmul(q[:, :, qs:qe, :].float(), k_f32_t) * scale + tile_bias_f32
                t_probs = F.softmax(t_scores, dim=-1)
                out_chunks.append(torch.matmul(t_probs, v_f32).to(dtype))
        else:
            tile_size = 512
            for qs in range(0, t_q, tile_size):
                qe = min(qs + tile_size, t_q)
                tile_bias = _build_tile_bias(qs, qe, out_dtype=dtype)
                out_chunks.append(
                    F.scaled_dot_product_attention(
                        q[:, :, qs:qe, :],
                        k_all,
                        v_all,
                        attn_mask=tile_bias,
                        scale=scale,
                    )
                )
        out = torch.cat(out_chunks, dim=2)
        last_bias = _build_tile_bias(t_q - 1, t_q, out_dtype=torch.float32)
        last_scores = torch.matmul(q[:, :, -1:, :].float(), k_all.float().transpose(-2, -1)) * scale + last_bias
        last_probs = F.softmax(last_scores, dim=-1)[:, :, 0, :]
    elif use_fused_cuda_sdpa:
        # Fused Tensor Core SDPA for CUDA warm Fork-on-Query (`8 <= t_q <= 512`):
        # avoids materializing FP32 `(B, H_q, t_q, total_k)` scores/probs while retaining
        # internal FP32 softmax accumulation inside CUDA SDPA + exact FP32 last-row telemetry.
        bias_all = _build_tile_bias(0, t_q, out_dtype=dtype)
        out = F.scaled_dot_product_attention(
            q,
            k_all,
            v_all,
            attn_mask=bias_all,
            scale=scale,
        )
        last_bias = _build_tile_bias(t_q - 1, t_q, out_dtype=torch.float32)
        last_scores = torch.matmul(q[:, :, -1:, :].float(), k_all.float().transpose(-2, -1)) * scale + last_bias
        last_probs = F.softmax(last_scores, dim=-1)[:, :, 0, :]
    else:
        bias_all = _build_tile_bias(0, t_q, out_dtype=torch.float32)
        scores = torch.matmul(q.float(), k_all.transpose(-2, -1)) * scale + bias_all
        probs = F.softmax(scores, dim=-1)
        out = torch.matmul(probs, v_all).to(dtype)
        last_probs = probs[:, :, -1, :]

    # Mass distribution telemetry (useful for verifying evidence recall & Zero-Breaker behavior)
    bg_mass = float(last_probs[..., :n_bg].sum(dim=-1).mean().item()) if n_bg > 0 else 0.0
    prom_mass = (
        float(last_probs[..., n_bg : n_bg + n_promoted_toks].sum(dim=-1).mean().item())
        if n_promoted_toks > 0
        else 0.0
    )
    act_mass = float(last_probs[..., n_bg + n_promoted_toks :].sum(dim=-1).mean().item())
    return out, {
        "bg_mass": bg_mass,
        "promoted_mass": prom_mass,
        "active_mass": act_mass,
    }


class MiniGQAAttention(nn.Module):
    """Lightweight standard GQA attention module (same projection schema as Llama/Qwen/Gemma)."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        n_kv_heads: int,
        *,
        rope_layout: RoPELayout = RoPELayout.POST_ROPE,
    ) -> None:
        super().__init__()
        assert d_model % n_heads == 0 and n_heads % n_kv_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = d_model // n_heads
        self.rope_layout = rope_layout

        self.q_proj = nn.Linear(d_model, n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(d_model, n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(d_model, n_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(n_heads * self.head_dim, d_model, bias=False)

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        bsz, seq_len, _ = hidden_states.shape
        q = self.q_proj(hidden_states).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(hidden_states).view(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(hidden_states).view(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)

        if self.rope_layout != RoPELayout.NOPE:
            pos = (
                torch.arange(seq_len, device=hidden_states.device)
                if position_ids is None
                else position_ids
            )
            q = _torch_apply_rope(q, pos)
            k = _torch_apply_rope(k, pos)

        out, _ = compute_photon_sdpa(
            q,
            k_active=k,
            v_active=v,
            n_kv_heads=self.n_kv_heads,
            causal_active=True,
        )
        merged = out.transpose(1, 2).contiguous().view(bsz, seq_len, self.d_model)
        return self.o_proj(merged)


class MiniTransformerBlock(nn.Module):
    def __init__(
        self,
        d_model: int,
        n_heads: int,
        n_kv_heads: int,
        *,
        rope_layout: RoPELayout = RoPELayout.POST_ROPE,
    ) -> None:
        super().__init__()
        self.norm1 = nn.RMSNorm(d_model)
        self.self_attn = MiniGQAAttention(d_model, n_heads, n_kv_heads, rope_layout=rope_layout)
        self.norm2 = nn.RMSNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_model * 2, bias=False),
            nn.SiLU(),
            nn.Linear(d_model * 2, d_model, bias=False),
        )

    def forward(
        self,
        x: torch.Tensor,
        position_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x = x + self.self_attn(self.norm1(x), position_ids=position_ids)
        x = x + self.mlp(self.norm2(x))
        return x


class MiniFrozenTransformer(nn.Module):
    """Tiny CPU-safe frozen GQA Transformer (~1–2 MB RAM) for exactness verification & tests."""

    def __init__(
        self,
        *,
        vocab_size: int = 4096,
        d_model: int = 128,
        n_layers: int = 2,
        n_heads: int = 4,
        n_kv_heads: int = 2,
        rope_layout: RoPELayout = RoPELayout.POST_ROPE,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = d_model // n_heads
        self.rope_layout = rope_layout

        self.embed = nn.Embedding(vocab_size, d_model)
        self.layers = nn.ModuleList(
            [
                MiniTransformerBlock(d_model, n_heads, n_kv_heads, rope_layout=rope_layout)
                for _ in range(n_layers)
            ]
        )
        self.norm = nn.RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(
        self,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        ids = input_ids % self.vocab_size
        x = self.embed(ids)
        for layer in self.layers:
            x = layer(x, position_ids=position_ids)
        return self.lm_head(self.norm(x))


@dataclass
class _ActiveExecutionContext:
    """Per-forward / per-decode-session state driving wrapped attention proxies."""

    scratchpad: QueryScratchpad | None = None
    capture_kv_by_layer: dict[int, tuple[np.ndarray, np.ndarray]] = field(default_factory=dict)
    capture_swa_by_layer: dict[int, tuple[np.ndarray, np.ndarray]] = field(default_factory=dict)
    capture_q_by_layer: dict[int, np.ndarray] = field(default_factory=dict)
    active_kv_by_layer: dict[int, tuple[torch.Tensor, torch.Tensor]] = field(default_factory=dict)
    swa_kv_by_layer: dict[int, tuple[torch.Tensor, torch.Tensor]] = field(default_factory=dict)
    kva_bg_summaries: list[SemigroupSummary] = field(default_factory=list)
    kva_pinned_kv_by_layer: dict[int, list[tuple[torch.Tensor, torch.Tensor]]] = field(
        default_factory=dict
    )
    mass_stats_by_layer: dict[int, dict[str, float]] = field(default_factory=dict)
    position_offset: int = 0
    bg_gate: float = 0.0
    rope_layout: RoPELayout = RoPELayout.POST_ROPE
    capture_kv: bool = False
    capture_q: bool = False
    use_active_kv_cache: bool = False
    use_swa_kv_cache: bool = False
    forward_calls: int = 0
    total_q_tokens_projected: int = 0
    critical_layers: frozenset[int] | None = None
    promoted_blocks_transferred: int = 0
    promoted_blocks_possible: int = 0
    cache: ImplicitRadixCache | None = None
    semantic_top_k: int = 0
    semantic_routing_layers: frozenset[int] = frozenset()
    semantic_step_budget: int = 1
    semantic_query_tokens: int = 16
    recurrent_state_by_layer: dict[int, tuple[torch.Tensor | None, torch.Tensor | None]] = field(
        default_factory=dict
    )
    use_recurrent_state_cache: bool = False
    recurrent_milestone_rel_ends: tuple[int, ...] = ()
    captured_recurrent_milestones: dict[int, dict[int, RecurrentLayerState]] = field(
        default_factory=dict
    )


def _hf_rotate_half(x: torch.Tensor) -> torch.Tensor:
    """HuggingFace half-split rotary helper: `[-x2, x1]`."""
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def _apply_hf_position_embeddings(
    q: torch.Tensor,
    k: torch.Tensor,
    position_embeddings: tuple[torch.Tensor, torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply exact HF `(cos, sin)` position_embeddings (supporting full & partial RoPE)."""
    cos, sin = position_embeddings
    cos = cos.unsqueeze(1).to(dtype=q.dtype, device=q.device)
    sin = sin.unsqueeze(1).to(dtype=q.dtype, device=q.device)
    rot_dim = int(cos.shape[-1])
    if rot_dim < q.shape[-1]:
        q_r, q_pass = q[..., :rot_dim], q[..., rot_dim:]
        k_r, k_pass = k[..., :rot_dim], k[..., rot_dim:]
        q_rot = torch.cat(((q_r * cos) + (_hf_rotate_half(q_r) * sin), q_pass), dim=-1)
        k_rot = torch.cat(((k_r * cos) + (_hf_rotate_half(k_r) * sin), k_pass), dim=-1)
        return q_rot, k_rot
    q_rot = (q * cos) + (_hf_rotate_half(q) * sin)
    k_rot = (k * cos) + (_hf_rotate_half(k) * sin)
    return q_rot, k_rot


class Photon2AttentionProxy(nn.Module):
    """Reversible non-destructive wrapper around any standard 4-projection attention module."""

    def __init__(
        self,
        wrapped: nn.Module,
        *,
        layer_idx: int,
        ctx_provider: Callable[[], _ActiveExecutionContext | None],
        hf_tuple_output: bool = False,
        swa_idx: int = -1,
    ) -> None:
        super().__init__()
        self.wrapped = wrapped
        self.layer_idx = int(layer_idx)
        self.swa_idx = int(swa_idx)
        self._ctx_provider = ctx_provider
        self.hf_tuple_output = bool(hf_tuple_output)

        # Auto-detect hybrid architecture traits (Gemma3 SWA/scaling, SmolLM3 per-layer NoPE)
        raw_sw = getattr(wrapped, "sliding_window", None)
        self.sliding_window: int | None = int(raw_sw) if (raw_sw is not None and int(raw_sw) > 0) else None
        self.is_sliding: bool = bool(getattr(wrapped, "is_sliding", False) or self.sliding_window is not None)
        raw_scale = getattr(wrapped, "scaling", None)
        self.attn_scale: float | None = float(raw_scale) if raw_scale is not None else None
        self.use_rope: bool = bool(getattr(wrapped, "use_rope", True))

        # Infer exact head geometry from weight shapes + optional HF config
        # Detects Qwen3.5 gated Q-projection (`q_out == 2 * o_in`) automatically without hardcoding.
        cfg = getattr(wrapped, "config", None)
        q_out = int(wrapped.q_proj.weight.shape[0])
        k_out = int(wrapped.k_proj.weight.shape[0])
        o_in = int(wrapped.o_proj.weight.shape[1])
        self.gated_q_proj: bool = (q_out == 2 * o_in)
        eff_q_out = o_in if self.gated_q_proj else q_out
        explicit_hd = getattr(wrapped, "head_dim", None)
        if explicit_hd is not None:
            self.head_dim = int(explicit_hd)
            self.n_heads = eff_q_out // self.head_dim
            self.n_kv_heads = k_out // self.head_dim
        else:
            self.n_heads = int(
                getattr(
                    wrapped,
                    "n_heads",
                    getattr(
                        wrapped,
                        "num_heads",
                        getattr(cfg, "num_attention_heads", 4) if cfg is not None else 4,
                    ),
                )
            )
            self.head_dim = eff_q_out // self.n_heads
            self.n_kv_heads = k_out // self.head_dim
        self.d_model = int(wrapped.o_proj.weight.shape[0])

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
        attention_mask: torch.Tensor | None = None,
        past_key_values: Any = None,
        *args: Any,
        position_ids: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> Any:
        ctx = self._ctx_provider()
        if ctx is None:
            if position_embeddings is not None or attention_mask is not None or past_key_values is not None:
                return self.wrapped(
                    hidden_states,
                    position_embeddings=position_embeddings,
                    attention_mask=attention_mask,
                    past_key_values=past_key_values,
                    *args,
                    **kwargs,
                )
            if position_ids is not None:
                return self.wrapped(hidden_states, position_ids=position_ids, *args, **kwargs)
            return self.wrapped(hidden_states, *args, **kwargs)

        ctx.forward_calls += 1
        bsz, seq_len, _ = hidden_states.shape
        ctx.total_q_tokens_projected += seq_len
        device = hidden_states.device

        # Compute exact projections using 100% frozen base weights
        q_gate: torch.Tensor | None = None
        if self.gated_q_proj:
            q, q_gate = torch.chunk(
                self.wrapped.q_proj(hidden_states).view(bsz, seq_len, self.n_heads, self.head_dim * 2),
                2,
                dim=-1,
            )
        else:
            q = self.wrapped.q_proj(hidden_states).view(bsz, seq_len, self.n_heads, self.head_dim)
        k_pre = self.wrapped.k_proj(hidden_states).view(bsz, seq_len, self.n_kv_heads, self.head_dim)
        v = self.wrapped.v_proj(hidden_states).view(bsz, seq_len, self.n_kv_heads, self.head_dim)

        # Apply optional pre-RoPE QK-Norm (e.g. Qwen3 / Gemma3 per-head RMSNorm or flat QK-Norm)
        q_norm = getattr(self.wrapped, "q_norm", None)
        if q_norm is not None:
            q_w = getattr(q_norm, "weight", None)
            if q_w is not None and int(q_w.shape[0]) != self.head_dim:
                q = q_norm(q.reshape(bsz, seq_len, -1)).view(bsz, seq_len, self.n_heads, self.head_dim)
            else:
                q = q_norm(q)
        k_norm = getattr(self.wrapped, "k_norm", None)
        if k_norm is not None:
            k_w = getattr(k_norm, "weight", None)
            if k_w is not None and int(k_w.shape[0]) != self.head_dim:
                k_pre = k_norm(k_pre.reshape(bsz, seq_len, -1)).view(bsz, seq_len, self.n_kv_heads, self.head_dim)
            else:
                k_pre = k_norm(k_pre)

        q = q.transpose(1, 2)
        k_pre = k_pre.transpose(1, 2)
        v = v.transpose(1, 2)

        # Prefer exact HF-supplied `position_embeddings=(cos, sin)` when available (transformers 5.x).
        # Respect per-layer NoPE (e.g. SmolLM3 `use_rope=0`) by leaving Q/K unrotated.
        apply_layer_rope = self.use_rope and ctx.rope_layout != RoPELayout.NOPE
        if apply_layer_rope and position_embeddings is not None:
            q_rot, k_rot = _apply_hf_position_embeddings(q, k_pre, position_embeddings)
        elif apply_layer_rope:
            if ctx.use_active_kv_cache or ctx.use_swa_kv_cache or position_ids is None:
                pos = torch.arange(
                    ctx.position_offset, ctx.position_offset + seq_len, device=device, dtype=torch.long
                )
            else:
                pos = position_ids.view(-1).to(device=device)
            q_rot = _torch_apply_rope(q, pos)
            k_rot = _torch_apply_rope(k_pre, pos)
        else:
            q_rot = q
            k_rot = k_pre

        # Sliding-window attention layers (e.g., Gemma 3 5:1 SWA): exact O(W) ring buffer only,
        # never consuming global Radix Cache / NVMe k8v4 slots.
        if self.is_sliding:
            if ctx.capture_kv:
                ctx.capture_swa_by_layer[self.swa_idx] = (
                    k_rot[0].detach().cpu().float().numpy(),
                    v[0].detach().cpu().float().numpy(),
                )
            if ctx.use_active_kv_cache or ctx.use_swa_kv_cache:
                prev_swa = ctx.swa_kv_by_layer.get(self.swa_idx)
                if prev_swa is None:
                    k_swa, v_swa = k_rot, v
                else:
                    k_swa = torch.cat([prev_swa[0], k_rot], dim=2)
                    v_swa = torch.cat([prev_swa[1], v], dim=2)
                if self.sliding_window is not None and k_swa.shape[2] > self.sliding_window:
                    keep = self.sliding_window
                    # Preserve full current chunk plus up to (W - 1) prior tokens for exact SDPA
                    keep_len = max(keep, seq_len + keep - 1)
                    k_swa_run = k_swa[:, :, -keep_len:, :]
                    v_swa_run = v_swa[:, :, -keep_len:, :]
                    ctx.swa_kv_by_layer[self.swa_idx] = (
                        k_swa[:, :, -keep:, :],
                        v_swa[:, :, -keep:, :],
                    )
                else:
                    k_swa_run, v_swa_run = k_swa, v_swa
                    ctx.swa_kv_by_layer[self.swa_idx] = (k_swa, v_swa)
            else:
                k_swa_run, v_swa_run = k_rot, v

            attn_out, _ = compute_photon_sdpa(
                q_rot,
                k_active=k_swa_run,
                v_active=v_swa_run,
                n_kv_heads=self.n_kv_heads,
                causal_active=True,
                attn_scale=self.attn_scale,
                sliding_window=self.sliding_window,
            )
            merged = attn_out.transpose(1, 2).contiguous().view(bsz, seq_len, self.n_heads * self.head_dim)
            proj = self.wrapped.o_proj(merged)
            if self.hf_tuple_output:
                return proj, None
            return proj

        # Capture KV for committing into the 3-Tier Implicit Radix Cache (Pre-RoPE or Post-RoPE)
        if ctx.capture_kv:
            k_store = k_pre if (ctx.rope_layout == RoPELayout.PRE_ROPE or not self.use_rope) else k_rot
            ctx.capture_kv_by_layer[self.layer_idx] = (
                k_store[0].detach().cpu().float().numpy(),
                v[0].detach().cpu().float().numpy(),
            )
        if ctx.capture_q:
            ctx.capture_q_by_layer[self.layer_idx] = q_rot[0].detach().cpu().float().numpy()

        # O(1) incremental active-tail KV append for multi-step autoregressive decode
        if ctx.use_active_kv_cache:
            prev_kv = ctx.active_kv_by_layer.get(self.layer_idx)
            if prev_kv is None:
                k_active_full, v_active_full = k_rot, v
            else:
                k_active_full = torch.cat([prev_kv[0], k_rot], dim=2)
                v_active_full = torch.cat([prev_kv[1], v], dim=2)
            ctx.active_kv_by_layer[self.layer_idx] = (k_active_full, v_active_full)
        else:
            k_active_full, v_active_full = k_rot, v

        # Optional In-Flight Hybrid Semantic Block Routing (zero extra VRAM, zero extra passes):
        # Scores active query tail against Tier 0 VRAM `k_summary` / `leaf_centroids` with
        # head-specialized softmax (Block 0 absorbs sink heads!) and promotes newly discovered
        # paraphrased / semantic blocks from Tier 2 `k8v4` on the fly with exact inclusion-exclusion.
        if (
            ctx.scratchpad is not None
            and ctx.cache is not None
            and ctx.semantic_top_k > 0
            and seq_len > 1
            and self.layer_idx in ctx.semantic_routing_layers
            and len(ctx.scratchpad.semantic_promoted_indices) < ctx.semantic_top_k
        ):
            k_tier0_np, blk_ids_np, elig_mask_np = ctx.cache.get_layer_tier0_keys(
                ctx.scratchpad, layer_idx=self.layer_idx, n_kv_heads=self.n_kv_heads
            )
            if k_tier0_np.shape[1] > 0 and bool(np.any(elig_mask_np)):
                q_tail_n = min(seq_len, max(1, ctx.semantic_query_tokens))
                q_tail = q_rot[:, :, -q_tail_n:, :].float()  # (1, H_q, Q_t, D)
                k_tier0 = torch.from_numpy(k_tier0_np).to(device=device, dtype=torch.float32).unsqueeze(0)
                gqa_rep = self.n_heads // self.n_kv_heads
                if gqa_rep > 1:
                    k_tier0 = k_tier0.repeat_interleave(gqa_rep, dim=1)
                sem_scale = (
                    self.attn_scale
                    if self.attn_scale is not None
                    else (1.0 / math.sqrt(float(self.head_dim)))
                )
                sem_logits = torch.matmul(q_tail, k_tier0.transpose(-2, -1)) * sem_scale
                sem_probs = F.softmax(sem_logits, dim=-1)[0]  # (H_q, Q_t, M_slots)
                slot_scores = sem_probs.amax(dim=(0, 1)).detach().cpu().numpy()
                best_by_blk: dict[int, float] = {}
                for s_i in range(len(blk_ids_np)):
                    if not elig_mask_np[s_i]:
                        continue
                    b_id = int(blk_ids_np[s_i])
                    sc = float(slot_scores[s_i])
                    if sc > best_by_blk.get(b_id, -1.0):
                        best_by_blk[b_id] = sc
                remaining = ctx.semantic_top_k - len(ctx.scratchpad.semantic_promoted_indices)
                k_pick = min(max(1, ctx.semantic_step_budget), remaining)
                if best_by_blk and k_pick > 0:
                    picked = [
                        b for b, _ in sorted(best_by_blk.items(), key=lambda kv: (-kv[1], kv[0]))[:k_pick]
                    ]
                    ctx.cache.promote_semantic_blocks(
                        ctx.scratchpad,
                        picked,
                        expand_right_neighbor=True,
                        also_promote_sink=True,
                    )

        # Gather background summaries + promoted raw blocks (Fork-on-Query + optional KVA split prefill).
        # Under Layer-Selective Retrieval Tiering (MSA2 App. F), non-critical layers use their own
        # inclusion-exclusion `non_critical_background` and skip non-sink raw `k8v4` H2D transfers.
        bg_list: list[SemigroupSummary] = []
        promoted_tensors: list[tuple[torch.Tensor, torch.Tensor]] = []
        if ctx.scratchpad is not None:
            use_non_critical = (
                ctx.critical_layers is not None
                and self.layer_idx not in ctx.critical_layers
                and bool(
                    ctx.scratchpad.non_critical_background
                    or ctx.scratchpad.non_critical_block_indices
                )
            )
            if use_non_critical:
                bg_list.extend(ctx.scratchpad.non_critical_background)
                selected_blocks = ctx.scratchpad.non_critical_block_indices
            else:
                bg_list.extend(ctx.scratchpad.compressed_background)
                selected_blocks = ctx.scratchpad.promoted_block_indices

            ctx.promoted_blocks_possible += len(ctx.scratchpad.promoted_block_indices)
            ctx.promoted_blocks_transferred += len(selected_blocks)

            use_fused_cuda = (
                device.type == "cuda"
                and q.dtype in (torch.float16, torch.bfloat16)
                and seq_len >= 8
            )
            prom_dtype = q.dtype if (use_fused_cuda or seq_len > 512) else torch.float32
            h_start = self.layer_idx * self.n_kv_heads
            h_end = h_start + self.n_kv_heads
            k_slices: list[np.ndarray] = []
            v_slices: list[np.ndarray] = []
            for blk_idx in selected_blocks:
                pair = ctx.scratchpad.promoted_raw_kv.get(blk_idx)
                if pair is None:
                    continue
                k_np, v_np = pair
                k_slices.append(k_np[h_start:h_end])
                v_slices.append(v_np[h_start:h_end])
            if k_slices:
                k_cat_np = k_slices[0] if len(k_slices) == 1 else np.concatenate(k_slices, axis=1)
                v_cat_np = v_slices[0] if len(v_slices) == 1 else np.concatenate(v_slices, axis=1)
                k_t = torch.from_numpy(k_cat_np).unsqueeze(0).to(device=device, dtype=prom_dtype)
                v_t = torch.from_numpy(v_cat_np).unsqueeze(0).to(device=device, dtype=prom_dtype)
                promoted_tensors.append((k_t, v_t))
        if ctx.kva_bg_summaries:
            bg_list.extend(ctx.kva_bg_summaries)
        pinned_kva = ctx.kva_pinned_kv_by_layer.get(self.layer_idx)
        if pinned_kva:
            promoted_tensors.extend(pinned_kva)

        attn_out, mass_stats = compute_photon_sdpa(
            q_rot,
            k_active=k_active_full,
            v_active=v_active_full,
            bg_summaries=bg_list,
            promoted_raw_kv=promoted_tensors,
            layer_idx=self.layer_idx,
            n_kv_heads=self.n_kv_heads,
            bg_gate=ctx.bg_gate,
            causal_active=(seq_len > 1),
            attn_scale=self.attn_scale,
        )
        ctx.mass_stats_by_layer[self.layer_idx] = mass_stats

        merged = attn_out.transpose(1, 2).contiguous().view(bsz, seq_len, self.n_heads * self.head_dim)
        if q_gate is not None:
            merged = merged * torch.sigmoid(
                q_gate.reshape(bsz, seq_len, self.n_heads * self.head_dim)
            )
        proj = self.wrapped.o_proj(merged)
        if self.hf_tuple_output:
            return proj, None
        return proj


@dataclass
class Photon2AttachHandle:
    """Reversible handle returned by `attach_photon2(model)`; restores original modules on detach."""

    model: nn.Module
    wrapped_paths: list[tuple[nn.Module, str, nn.Module]]
    n_layers: int
    n_kv_heads: int
    head_dim: int
    weight_fingerprint: str
    _ctx_local: threading.local
    n_sliding_layers: int = 0
    n_nope_layers: int = 0
    n_recurrent_layers: int = 0

    def set_context(self, ctx: _ActiveExecutionContext | None) -> None:
        self._ctx_local.ctx = ctx

    def get_context(self) -> _ActiveExecutionContext | None:
        return getattr(self._ctx_local, "ctx", None)


def compute_model_weight_fingerprint(model: nn.Module) -> str:
    """SHA-256 fingerprint over all frozen model weights (including bfloat16/fp16) to guarantee zero mutation."""
    h = hashlib.sha256()
    for name, param in sorted(model.named_parameters()):
        h.update(name.encode("utf-8"))
        h.update(str(param.dtype).encode("utf-8"))
        raw = param.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy()
        h.update(raw.tobytes())
    return h.hexdigest()


def _is_4proj_attention(mod: nn.Module) -> bool:
    """Detect standard 4-projection attention modules (global or hybrid SWA) while skipping DeltaNet/MoE/Conv."""
    if isinstance(mod, Photon2AttentionProxy):
        return False
    cls_name = mod.__class__.__name__.lower()
    if any(skip in cls_name for skip in ("deltanet", "mamba", "moe", "conv")):
        return False
    return all(
        hasattr(mod, attr) and isinstance(getattr(mod, attr), nn.Linear)
        for attr in ("q_proj", "k_proj", "v_proj", "o_proj")
    )


def _is_sliding_window_attention(mod: nn.Module) -> bool:
    """Detect sliding-window layers (e.g. Gemma 3 5:1 SWA layers) by attribute or class name."""
    if getattr(mod, "is_sliding", False):
        return True
    sw = getattr(mod, "sliding_window", None)
    if sw is not None and int(sw) > 0:
        return True
    return "sliding" in mod.__class__.__name__.lower()


def _is_global_4proj_attention(mod: nn.Module) -> bool:
    """Detect global (non-sliding) 4-projection attention modules."""
    return _is_4proj_attention(mod) and not _is_sliding_window_attention(mod)


def _detect_hf_tuple_output(mod: nn.Module) -> bool:
    """Auto-detect HuggingFace transformers attention modules that return `(attn_out, attn_weights)`."""
    if getattr(mod, "_photon2_returns_tuple", False):
        return True
    mod_name = getattr(mod.__class__, "__module__", "")
    return mod_name.startswith("transformers.")


def attach_photon2(
    model: nn.Module,
    *,
    freeze_base: bool = True,
    hf_tuple_output: bool | None = None,
) -> Photon2AttachHandle:
    """Non-destructively wrap all global and hybrid SWA 4-projection attention layers."""
    if freeze_base:
        for p in model.parameters():
            p.requires_grad_(False)

    fingerprint = compute_model_weight_fingerprint(model)
    ctx_local = threading.local()
    wrapped_paths: list[tuple[nn.Module, str, nn.Module]] = []

    global_idx = 0
    swa_idx = 0
    rec_idx = 0
    nope_count = 0
    first_global_proxy: Photon2AttentionProxy | None = None

    for parent in list(model.modules()):
        for child_name, child in list(parent.named_children()):
            if is_gated_deltanet_module(child):
                rec_proxy = Photon2RecurrentProxy(
                    child,
                    rec_idx=rec_idx,
                    ctx_provider=lambda: getattr(ctx_local, "ctx", None),
                )
                setattr(parent, child_name, rec_proxy)
                wrapped_paths.append((parent, child_name, child))
                rec_idx += 1
            elif _is_4proj_attention(child):
                use_tuple = (
                    _detect_hf_tuple_output(child)
                    if hf_tuple_output is None
                    else bool(hf_tuple_output)
                )
                is_swa = _is_sliding_window_attention(child)
                if is_swa:
                    proxy = Photon2AttentionProxy(
                        child,
                        layer_idx=-1,
                        swa_idx=swa_idx,
                        ctx_provider=lambda: getattr(ctx_local, "ctx", None),
                        hf_tuple_output=use_tuple,
                    )
                    swa_idx += 1
                else:
                    proxy = Photon2AttentionProxy(
                        child,
                        layer_idx=global_idx,
                        swa_idx=-1,
                        ctx_provider=lambda: getattr(ctx_local, "ctx", None),
                        hf_tuple_output=use_tuple,
                    )
                    if first_global_proxy is None:
                        first_global_proxy = proxy
                    if not proxy.use_rope:
                        nope_count += 1
                    global_idx += 1
                setattr(parent, child_name, proxy)
                wrapped_paths.append((parent, child_name, child))

    if first_global_proxy is None:
        raise ValueError("No global 4-projection attention modules found to wrap.")

    return Photon2AttachHandle(
        model=model,
        wrapped_paths=wrapped_paths,
        n_layers=global_idx,
        n_kv_heads=first_global_proxy.n_kv_heads,
        head_dim=first_global_proxy.head_dim,
        weight_fingerprint=fingerprint,
        _ctx_local=ctx_local,
        n_sliding_layers=swa_idx,
        n_nope_layers=nope_count,
        n_recurrent_layers=rec_idx,
    )


def detach_photon2(handle: Photon2AttachHandle) -> None:
    """Reversibly restore original attention modules with 100% untouched base weights."""
    handle.set_context(None)
    for parent, child_name, original in handle.wrapped_paths:
        setattr(parent, child_name, original)
    handle.wrapped_paths.clear()


@dataclass(frozen=True)
class LayerTierProfile:
    """Training-free per-layer retrieval sensitivity profile (MSA2 App. F / Table 11)."""

    n_layers: int
    critical_layers: tuple[int, ...]
    sensitivity_by_layer: dict[int, float]
    archived_mass_by_layer: dict[int, float]
    top_fraction: float


@dataclass(frozen=True)
class TorchForwardReport:
    """Detailed output & audit report from one real PyTorch PHOTON forward pass."""

    logits: torch.Tensor
    telemetry: UsageTelemetry
    promoted_block_indices: tuple[int, ...]
    tokens_computed: int
    tokens_skipped_via_cache: int
    mass_stats_by_layer: dict[int, dict[str, float]]
    zero_breaker_violations: int
    zero_breaker_checks: int
    confidence_margin: float
    kva_compacted_tokens: int = 0
    layer_tier_kv_reduction_pct: float = 0.0
    semantic_promoted_block_indices: tuple[int, ...] = ()


def _extract_logits(model_out: Any) -> torch.Tensor:
    """Support both plain Tensor outputs and HuggingFace `CausalLMOutputWithPast` objects."""
    if isinstance(model_out, torch.Tensor):
        return model_out
    if hasattr(model_out, "logits"):
        return model_out.logits
    if isinstance(model_out, tuple) and model_out and isinstance(model_out[0], torch.Tensor):
        return model_out[0]
    raise TypeError(f"Unsupported model output type for logit extraction: {type(model_out)!r}")


def _sample_next_token(
    logits_1d: torch.Tensor,
    *,
    temperature: float = 0.0,
    top_p: float = 1.0,
    generator: torch.Generator | None = None,
) -> int:
    """Greedy (temperature <= 0) or nucleus (top-p) sampling (CPU-generator safe for MPS/CUDA)."""
    if temperature <= 0.0:
        return int(torch.argmax(logits_1d).item())
    # Sample on CPU so a deterministic CPU `torch.Generator` works identically on CPU, MPS, and CUDA.
    scaled = logits_1d.detach().float().cpu() / float(temperature)
    probs = F.softmax(scaled, dim=-1)
    if 0.0 < top_p < 1.0:
        sorted_probs, sorted_idx = torch.sort(probs, descending=True)
        cum_probs = torch.cumsum(sorted_probs, dim=-1)
        remove_mask = cum_probs > top_p
        remove_mask[..., 1:] = remove_mask[..., :-1].clone()
        remove_mask[..., 0] = False
        sorted_probs = sorted_probs.masked_fill(remove_mask, 0.0)
        sorted_probs = sorted_probs / sorted_probs.sum().clamp(min=1e-12)
        choice = int(torch.multinomial(sorted_probs, num_samples=1, generator=generator).item())
        return int(sorted_idx[choice].item())
    return int(torch.multinomial(probs, num_samples=1, generator=generator).item())


@dataclass(frozen=True)
class TorchDecodeReport:
    """Result of an O(1) incremental KV-cached autoregressive decode run."""

    generated_token_ids: tuple[int, ...]
    decoded_text: str
    telemetry: UsageTelemetry
    promoted_block_indices: tuple[int, ...]
    prefill_tokens_computed: int
    decode_steps: int
    total_q_tokens_projected_per_layer: int
    zero_breaker_violations: int
    zero_breaker_checks: int
    confidence_margin: float
    kva_compacted_tokens: int = 0
    layer_tier_kv_reduction_pct: float = 0.0
    semantic_promoted_block_indices: tuple[int, ...] = ()
    finish_reason: str = "stop"
    hit_max_tokens: bool = False


class HFTokenizerAdapter:
    """Thin adapter exposing any HuggingFace `PreTrainedTokenizerBase` as a `photon2` `Tokenizer`."""

    def __init__(self, hf_tokenizer: Any) -> None:
        self._tok = hf_tokenizer

    def encode(self, text: str) -> list[int]:
        return list(self._tok.encode(text, add_special_tokens=False))

    def decode(self, token_ids: Sequence[int]) -> str:
        return str(self._tok.decode(list(token_ids), skip_special_tokens=True))


class Photon2TorchEngine:
    """Real PyTorch execution engine coupling a frozen Transformer with `ImplicitRadixCache`."""

    def __init__(
        self,
        model: nn.Module,
        cache: ImplicitRadixCache,
        *,
        device: str | torch.device = "cpu",
        rope_layout: RoPELayout | None = None,
        bg_gate: float = 0.0,
        name: str = "local_photon_torch",
        tokenizer: Any | None = None,
        hf_tuple_output: bool | None = None,
    ) -> None:
        self.device = torch.device(device)
        self.model = model.to(self.device)
        self.model.eval()
        self.handle = attach_photon2(
            self.model, freeze_base=True, hf_tuple_output=hf_tuple_output
        )
        self.cache = cache
        self.rope_layout = rope_layout or cache.rope_layout
        self.bg_gate = float(bg_gate)
        self.name = name
        self.tokenizer = tokenizer
        # Exact O(W) rolling SWA KV boundary checkpoints keyed by (namespace_hash, rolling_hash)
        # so multi-layer hybrid SWA stacks (e.g. Gemma 3 5:1) preserve exact receptive fields on warm hits.
        self._swa_windows: dict[int, int] = {
            getattr(parent, name_attr).swa_idx: int(getattr(parent, name_attr).sliding_window or 0)
            for parent, name_attr, _ in self.handle.wrapped_paths
            if getattr(getattr(parent, name_attr), "is_sliding", False)
        }
        self._swa_checkpoints: dict[tuple[str, str], dict[int, tuple[np.ndarray, np.ndarray]]] = {}
        self.layer_tier_profile: LayerTierProfile | None = None
        self._critical_layers: frozenset[int] | None = None
        self._non_critical_top_k: int = 0

        expected_heads = self.handle.n_layers * self.handle.n_kv_heads
        if cache.n_kv_heads != expected_heads or cache.head_dim != self.handle.head_dim:
            raise ValueError(
                f"Cache geometry (n_kv_heads={cache.n_kv_heads}, head_dim={cache.head_dim}) "
                f"must match stacked model geometry (L*H_kv={expected_heads}, D={self.handle.head_dim})."
            )

    def detach(self) -> None:
        detach_photon2(self.handle)

    @torch.no_grad()
    def calibrate_query_probe(
        self,
        compiled: CompiledPrompt,
        *,
        max_tokens: int = 512,
    ) -> np.ndarray:
        """Compute training-free calibration-mean query probe `q_hat = E[q]` (MSA2 App. E).

        Runs a single short frozen forward pass capturing post-RoPE queries per global layer,
        averages over the GQA query group and sequence positions, and installs the resulting
        `(L * H_kv, D)` probe on `self.cache` for Zero-Breaker Softmax Pool & FPS compaction.
        """
        toks = compiled.all_tokens[: max(1, int(max_tokens))]
        input_ids = torch.tensor([list(toks)], dtype=torch.long, device=self.device)
        ctx = _ActiveExecutionContext(
            position_offset=0,
            bg_gate=self.bg_gate,
            rope_layout=self.rope_layout,
            capture_kv=False,
            capture_q=True,
            use_active_kv_cache=False,
        )
        self.handle.set_context(ctx)
        try:
            self._call_model(input_ids, position_offset=0)
        finally:
            self.handle.set_context(None)

        h_kv = self.handle.n_kv_heads
        per_layer_means: list[np.ndarray] = []
        for l in range(self.handle.n_layers):
            q_l = ctx.capture_q_by_layer[l]  # (H_q, T, D)
            # Group query heads by their shared KV head and average across (group, tokens)
            q_grouped = q_l.reshape(h_kv, -1, q_l.shape[1], q_l.shape[2])
            per_layer_means.append(q_grouped.mean(axis=(1, 2)).astype(np.float32))
        probe = np.concatenate(per_layer_means, axis=0)
        self.cache.set_query_probe(probe)
        return probe

    def set_layer_tiering(
        self,
        critical_layers: Sequence[int] | None,
        *,
        non_critical_top_k: int = 0,
    ) -> None:
        """Enable or disable Layer-Selective Retrieval Tiering (MSA2 App. F / Table 11).

        When `critical_layers` is provided, only those global layers promote the full
        `top_k_evidence` raw `k8v4` blocks; all remaining layers promote only pinned
        sink blocks plus `non_critical_top_k` blocks and attend to their exact
        inclusion-exclusion Tier 0 Semigroup background. Pass `None` to restore uniform tiering.
        """
        if critical_layers is None:
            self._critical_layers = None
            self._non_critical_top_k = 0
            return
        valid = frozenset(int(l) for l in critical_layers if 0 <= int(l) < self.handle.n_layers)
        if not valid:
            raise ValueError(
                f"critical_layers must contain at least one valid global layer in [0, {self.handle.n_layers - 1}]"
            )
        self._critical_layers = valid
        self._non_critical_top_k = max(0, int(non_critical_top_k))

    @torch.no_grad()
    def profile_retrieval_layers(
        self,
        compiled: CompiledPrompt,
        *,
        top_fraction: float = 0.25,
        min_critical_layers: int = 1,
        max_tokens: int = 1024,
        non_critical_top_k: int = 1,
        install: bool = True,
        also_calibrate_query_probe: bool = False,
    ) -> LayerTierProfile:
        """Profile retrieval-critical global layers training-free in ONE frozen forward pass.

        Inspired by MSA2 App. F / Table 11: measures each global layer's exact relative
        attention output drift `Delta_l = ||Attn_exact - Attn_compressed||_F / ||Attn_exact||_F`
        when archived non-sink blocks `[B .. split)` are compacted to Tier 0 Semigroup
        summaries while keeping Block 0 sink and the active query tail exact. Layers with
        largest `Delta_l` are true long-range retrieval/induction layers and keep full raw
        `k8v4` promotion; low-sensitivity layers safely run on Tier 0 summaries + sink.
        """
        from .semigroup import (
            compact_leaf_block,
            compact_leaf_block_fps,
            merge_summaries_fps,
            semigroup_merge_many,
        )

        # Keep the active query tail intact when truncating very long calibration prompts
        if len(compiled.all_tokens) > max(1, int(max_tokens)):
            cap = int(max_tokens)
            tail_keep = min(max(compiled.block_size * 2, 128), cap // 3)
            head_keep = cap - tail_keep
            toks = tuple(compiled.all_tokens[:head_keep]) + tuple(compiled.all_tokens[-tail_keep:])
        else:
            toks = tuple(compiled.all_tokens)

        t_len = len(toks)
        blk_sz = compiled.block_size
        if t_len < blk_sz * 3:
            raise ValueError(f"Calibration prompt needs at least {blk_sz * 3} tokens, got {t_len}")

        input_ids = torch.tensor([list(toks)], dtype=torch.long, device=self.device)
        ctx = _ActiveExecutionContext(
            position_offset=0,
            bg_gate=self.bg_gate,
            rope_layout=self.rope_layout,
            capture_kv=True,
            capture_q=True,
            use_active_kv_cache=False,
        )
        self.handle.set_context(ctx)
        try:
            self._call_model(input_ids, position_offset=0)
        finally:
            self.handle.set_context(None)

        h_kv = self.handle.n_kv_heads
        n_layers = self.handle.n_layers
        if also_calibrate_query_probe:
            per_layer_means = []
            for l in range(n_layers):
                q_l = ctx.capture_q_by_layer[l]
                q_grouped = q_l.reshape(h_kv, -1, q_l.shape[1], q_l.shape[2])
                per_layer_means.append(q_grouped.mean(axis=(1, 2)).astype(np.float32))
            self.cache.set_query_probe(np.concatenate(per_layer_means, axis=0))

        # Partition tokens into: [0..sink_end) pinned sink, [sink_end..arch_end) archived middle, [arch_end..t_len) tail
        sink_end = min(max(1, self.cache.pin_sink_blocks) * blk_sz, blk_sz)
        tail_len = min(max(blk_sz, min(128, t_len // 4)), t_len - sink_end - blk_sz)
        arch_end = sink_end + ((t_len - sink_end - tail_len) // blk_sz) * blk_sz
        if arch_end <= sink_end:
            arch_end = sink_end + blk_sz

        # Evaluate tail query tokens (up to last 64 queries for fast O(1) CPU sensitivity audit)
        q_eval_count = min(64, t_len - arch_end)
        q_eval_start = t_len - q_eval_count

        # Recover per-layer scaling & RoPE flags from attached proxies
        proxy_by_layer: dict[int, Photon2AttentionProxy] = {}
        for parent, child_name, _ in self.handle.wrapped_paths:
            proxy = getattr(parent, child_name)
            if isinstance(proxy, Photon2AttentionProxy) and not proxy.is_sliding and proxy.layer_idx >= 0:
                proxy_by_layer[proxy.layer_idx] = proxy

        sensitivity: dict[int, float] = {}
        archived_mass: dict[int, float] = {}
        fanout = self.cache.superblock_fanout

        for l in range(n_layers):
            q_np = ctx.capture_q_by_layer[l]  # (H_q, T, D)
            k_np, v_np = ctx.capture_kv_by_layer[l]  # (H_kv, T, D)
            proxy = proxy_by_layer.get(l)
            layer_scale = (
                proxy.attn_scale
                if (proxy is not None and proxy.attn_scale is not None)
                else (1.0 / math.sqrt(float(self.handle.head_dim)))
            )

            # Apply RoPE if cache stored PRE_ROPE keys
            if self.rope_layout == RoPELayout.PRE_ROPE and (proxy is None or proxy.use_rope):
                k_eval_np = apply_rope(k_np, np.arange(t_len, dtype=np.float32))
            else:
                k_eval_np = k_np

            q_probe_l: np.ndarray | None = None
            if self.cache.query_probe is not None:
                q_probe_l = self.cache.query_probe[l * h_kv : (l + 1) * h_kv]

            # Compact archived middle blocks `[sink_end .. arch_end)` into Tier 0 superblocks
            layer_leaves: list[SemigroupSummary] = []
            blk_idx = 1
            for s_pos in range(sink_end, arch_end, blk_sz):
                kb = k_eval_np[:, s_pos : s_pos + blk_sz, :]
                vb = v_np[:, s_pos : s_pos + blk_sz, :]
                if self.cache.leaf_centroids > 1:
                    layer_leaves.extend(
                        compact_leaf_block_fps(
                            kb,
                            vb,
                            blk_idx,
                            n_centroids=self.cache.leaf_centroids,
                            query_probe=q_probe_l,
                        )
                    )
                else:
                    layer_leaves.append(
                        compact_leaf_block(
                            kb,
                            vb,
                            blk_idx,
                            query_probe=q_probe_l,
                        )
                    )
                blk_idx += 1

            bg_summaries: list[SemigroupSummary] = []
            step_leaves = fanout * self.cache.leaf_centroids
            use_fps_or_probe = (
                self.cache.superblock_centroids > 1
                or self.cache.leaf_centroids > 1
                or q_probe_l is not None
            )
            for gs in range(0, len(layer_leaves), step_leaves):
                grp = layer_leaves[gs : gs + step_leaves]
                if not grp:
                    continue
                if use_fps_or_probe:
                    bg_summaries.extend(
                        merge_summaries_fps(
                            grp,
                            n_centroids=self.cache.superblock_centroids,
                            query_probe=q_probe_l,
                        )
                    )
                else:
                    bg_summaries.append(semigroup_merge_many(grp))

            # Exact attention vs compressed-middle attention on CPU float32 for the tail queries
            q_t = torch.from_numpy(q_np[:, q_eval_start:, :]).unsqueeze(0).float()  # (1, H_q, Q, D)
            k_full_t = torch.from_numpy(k_eval_np).unsqueeze(0).float()
            v_full_t = torch.from_numpy(v_np).unsqueeze(0).float()
            h_q = q_t.shape[1]
            gqa_rep = h_q // h_kv
            k_full_exp = k_full_t if gqa_rep == 1 else k_full_t.repeat_interleave(gqa_rep, dim=1)
            v_full_exp = v_full_t if gqa_rep == 1 else v_full_t.repeat_interleave(gqa_rep, dim=1)

            scores_exact = torch.matmul(q_t, k_full_exp.transpose(-2, -1)) * layer_scale
            q_pos = torch.arange(q_eval_start, t_len)[:, None]
            k_pos = torch.arange(t_len)[None, :]
            scores_exact = scores_exact.masked_fill((k_pos > q_pos)[None, None, :, :], float("-inf"))
            probs_exact = F.softmax(scores_exact, dim=-1)
            out_exact = torch.matmul(probs_exact, v_full_exp)
            archived_mass[l] = float(probs_exact[..., sink_end:arch_end].sum(dim=-1).mean().item())

            k_sink_t = torch.from_numpy(k_eval_np[:, :sink_end, :]).unsqueeze(0).float()
            v_sink_t = torch.from_numpy(v_np[:, :sink_end, :]).unsqueeze(0).float()
            k_tail_t = torch.from_numpy(k_eval_np[:, arch_end:, :]).unsqueeze(0).float()
            v_tail_t = torch.from_numpy(v_np[:, arch_end:, :]).unsqueeze(0).float()

            out_comp, _ = compute_photon_sdpa(
                q_t,
                k_active=k_tail_t,
                v_active=v_tail_t,
                bg_summaries=bg_summaries,
                promoted_raw_kv=[(k_sink_t, v_sink_t)],
                layer_idx=0,  # bg_summaries here are already single-layer `(H_kv, D)`!
                n_kv_heads=h_kv,
                bg_gate=self.bg_gate,
                causal_active=True,
                attn_scale=layer_scale,
            )

            diff_norm = float(torch.linalg.vector_norm(out_exact - out_comp).item())
            ref_norm = float(torch.linalg.vector_norm(out_exact).item())
            sensitivity[l] = diff_norm / (ref_norm + 1e-8)

        ranked = sorted(range(n_layers), key=lambda idx: (-sensitivity[idx], idx))
        k_crit = max(int(min_critical_layers), min(n_layers, math.ceil(n_layers * float(top_fraction))))
        crit_tuple = tuple(sorted(ranked[:k_crit]))
        profile = LayerTierProfile(
            n_layers=n_layers,
            critical_layers=crit_tuple,
            sensitivity_by_layer=sensitivity,
            archived_mass_by_layer=archived_mass,
            top_fraction=float(top_fraction),
        )
        self.layer_tier_profile = profile
        if install:
            self.set_layer_tiering(crit_tuple, non_critical_top_k=non_critical_top_k)
        return profile

    def _call_model(self, input_ids: torch.Tensor, position_offset: int = 0) -> torch.Tensor:
        """Invoke model cleanly with exact `position_ids` and `logits_to_keep=1` (saves 10GB+ lm_head VRAM at 32K+)."""
        seq_len = input_ids.shape[1]
        pos_ids = torch.arange(
            position_offset, position_offset + seq_len, device=input_ids.device, dtype=torch.long
        ).unsqueeze(0)
        try:
            out = self.model(
                input_ids=input_ids,
                position_ids=pos_ids,
                use_cache=False,
                logits_to_keep=1,
            )
        except TypeError:
            try:
                out = self.model(input_ids=input_ids, position_ids=pos_ids, use_cache=False)
            except TypeError:
                try:
                    out = self.model(input_ids=input_ids, use_cache=False)
                except TypeError:
                    out = self.model(input_ids)
        return _extract_logits(out)

    def _extract_captured_blocks(
        self,
        compiled: CompiledPrompt,
        match: RadixMatchResult,
        ctx: _ActiveExecutionContext,
        *,
        chunk_start_tok: int,
    ) -> dict[int, tuple[np.ndarray, np.ndarray]]:
        """Slice complete left-aligned blocks out of `ctx.capture_kv_by_layer`."""
        extracted: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        if len(ctx.capture_kv_by_layer) != self.handle.n_layers:
            return extracted
        k_stacked = np.concatenate(
            [ctx.capture_kv_by_layer[l][0] for l in range(self.handle.n_layers)], axis=0
        )
        v_stacked = np.concatenate(
            [ctx.capture_kv_by_layer[l][1] for l in range(self.handle.n_layers)], axis=0
        )
        for blk in compiled.left_aligned_blocks[match.matched_blocks :]:
            rel_s = blk.start_token - chunk_start_tok
            rel_e = blk.end_token - chunk_start_tok
            if rel_s >= 0 and rel_e <= k_stacked.shape[1]:
                extracted[blk.block_index] = (
                    k_stacked[:, rel_s:rel_e, :].copy(),
                    v_stacked[:, rel_s:rel_e, :].copy(),
                )
        return extracted

    def _collect_recurrent_milestones(self, ctx: _ActiveExecutionContext) -> dict[int, np.ndarray]:
        """Pack captured block-boundary DeltaNet states into NVMe-persistable milestone payloads."""
        if self.handle.n_recurrent_layers <= 0 or not ctx.captured_recurrent_milestones:
            return {}
        packed: dict[int, np.ndarray] = {}
        for abs_end_tok, states_by_rec in ctx.captured_recurrent_milestones.items():
            if len(states_by_rec) == self.handle.n_recurrent_layers:
                packed[int(abs_end_tok)] = pack_recurrent_milestone(states_by_rec)
        return packed

    def _seed_recurrent_from_match(
        self,
        match: RadixMatchResult,
        ctx: _ActiveExecutionContext,
    ) -> bool:
        """Restore exact seekable DeltaNet `(conv_state, recurrent_state)` at `match.node`."""
        if self.handle.n_recurrent_layers <= 0 or match.node is None:
            return False
        ms = match.node.recurrent_milestone or match.milestone
        if ms is None or ms.token_offset != match.matched_tokens:
            return False
        unpacked = unpack_recurrent_milestone(ms.state_tensor)
        if not unpacked or len(unpacked) != self.handle.n_recurrent_layers:
            return False
        model_dtype = next(self.model.parameters()).dtype
        for rec_idx, st in unpacked.items():
            rec_t = (
                torch.from_numpy(st.recurrent_state)
                .unsqueeze(0)
                .to(device=self.device, dtype=torch.float32)
            )
            conv_t = (
                torch.from_numpy(st.conv_state)
                .unsqueeze(0)
                .to(device=self.device, dtype=model_dtype)
                if st.conv_state is not None
                else None
            )
            ctx.recurrent_state_by_layer[rec_idx] = (conv_t, rec_t)
        ctx.use_recurrent_state_cache = True
        return True

    def _milestone_rel_ends_for_slice(
        self,
        compiled: CompiledPrompt,
        match: RadixMatchResult,
        *,
        chunk_start_tok: int,
        chunk_len: int,
    ) -> tuple[int, ...]:
        """Return relative block-end offsets inside `[chunk_start_tok, chunk_start_tok + chunk_len]`."""
        if self.handle.n_recurrent_layers <= 0:
            return ()
        cuts: list[int] = []
        for blk in compiled.left_aligned_blocks[match.matched_blocks :]:
            rel_end = blk.end_token - chunk_start_tok
            if 0 < rel_end <= chunk_len:
                cuts.append(rel_end)
        return tuple(cuts)

    def _commit_raw_blocks_and_audit(
        self,
        compiled: CompiledPrompt,
        new_raw_kv: dict[int, tuple[np.ndarray, np.ndarray]],
        ctx: _ActiveExecutionContext,
        *,
        audit_breakers: bool,
    ) -> tuple[int, int]:
        if new_raw_kv and compiled.total_tokens >= self.cache.min_prefix_tokens:
            rec_milestones = self._collect_recurrent_milestones(ctx)
            self.cache.commit_prefix(
                compiled,
                new_raw_kv,
                recurrent_milestones=rec_milestones or None,
            )

        zb_violations = 0
        zb_checks = 0
        if audit_breakers and new_raw_kv and len(ctx.capture_q_by_layer) == self.handle.n_layers:
            q_per_kv_list: list[np.ndarray] = []
            for l in range(self.handle.n_layers):
                q_l = ctx.capture_q_by_layer[l]
                h_kv = self.handle.n_kv_heads
                q_per_kv_list.append(q_l.reshape(h_kv, -1, q_l.shape[-1]))
            q_stacked = np.concatenate(q_per_kv_list, axis=0)
            from .semigroup import compact_leaf_block

            for blk_idx, (kb, vb) in list(new_raw_kv.items())[:4]:
                if self.rope_layout == RoPELayout.PRE_ROPE:
                    blk = compiled.left_aligned_blocks[blk_idx]
                    kb_rot = apply_rope(
                        kb, np.arange(blk.start_token, blk.end_token, dtype=np.float32)
                    )
                else:
                    kb_rot = kb
                leaf_sum = compact_leaf_block(kb_rot, vb, block_index=blk_idx)
                v_cnt, c_cnt = audit_zero_breaker(leaf_sum, kb_rot, q_stacked[:, -16:, :])
                zb_violations += v_cnt
                zb_checks += c_cnt
        return zb_violations, zb_checks

    def _commit_and_audit(
        self,
        compiled: CompiledPrompt,
        match: RadixMatchResult,
        ctx: _ActiveExecutionContext,
        *,
        start_tok: int,
        audit_breakers: bool,
    ) -> tuple[int, int]:
        new_raw_kv = self._extract_captured_blocks(
            compiled, match, ctx, chunk_start_tok=start_tok
        )
        return self._commit_raw_blocks_and_audit(
            compiled, new_raw_kv, ctx, audit_breakers=audit_breakers
        )

    def _save_swa_checkpoints(
        self,
        compiled: CompiledPrompt,
        match: RadixMatchResult,
        ctx: _ActiveExecutionContext,
        *,
        chunk_start_tok: int,
        prior_swa: dict[int, tuple[np.ndarray, np.ndarray]] | None = None,
    ) -> dict[int, tuple[np.ndarray, np.ndarray]]:
        """Persist exact `[end - (W-1) .. end)` SWA ring snapshots per committed block boundary."""
        if self.handle.n_sliding_layers == 0 or not ctx.capture_swa_by_layer:
            return prior_swa or {}
        updated_tail: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        for swa_idx, (k_new, v_new) in ctx.capture_swa_by_layer.items():
            w = max(1, self._swa_windows.get(swa_idx, 0))
            if prior_swa and swa_idx in prior_swa:
                pk, pv = prior_swa[swa_idx]
                k_cat = np.concatenate([pk, k_new], axis=1)
                v_cat = np.concatenate([pv, v_new], axis=1)
                prior_len = pk.shape[1]
            else:
                k_cat, v_cat = k_new, v_new
                prior_len = 0
            chunk_len = k_new.shape[1]
            for blk in compiled.left_aligned_blocks[match.matched_blocks :]:
                rel_end = blk.end_token - chunk_start_tok
                if 0 < rel_end <= chunk_len:
                    cat_end = prior_len + rel_end
                    cat_start = max(0, cat_end - max(1, w - 1))
                    key = (compiled.namespace_hash, blk.rolling_hash)
                    entry = self._swa_checkpoints.setdefault(key, {})
                    # Store SWA boundary rings in float32 (bounded to 256 checkpoints) so BF16
                    # outlier activations (> 65504) never overflow float16 to inf/NaN.
                    entry[swa_idx] = (
                        k_cat[:, cat_start:cat_end, :].astype(np.float32).copy(),
                        v_cat[:, cat_start:cat_end, :].astype(np.float32).copy(),
                    )
            keep_start = max(0, k_cat.shape[1] - max(1, w - 1))
            updated_tail[swa_idx] = (
                k_cat[:, keep_start:, :].copy(),
                v_cat[:, keep_start:, :].copy(),
            )
        # Bound checkpoint map size cleanly
        while len(self._swa_checkpoints) > 256:
            self._swa_checkpoints.pop(next(iter(self._swa_checkpoints)))
        return updated_tail

    def _seed_swa_from_match(
        self,
        compiled: CompiledPrompt,
        match: RadixMatchResult,
        ctx: _ActiveExecutionContext,
    ) -> dict[int, tuple[np.ndarray, np.ndarray]]:
        """Restore exact SWA boundary KV state at `match.node` before warm suffix execution."""
        if self.handle.n_sliding_layers == 0 or match.node is None:
            return {}
        ckpt = self._swa_checkpoints.get((compiled.namespace_hash, match.node.rolling_hash))
        if not ckpt:
            return {}
        model_dtype = next(self.model.parameters()).dtype
        prior_np: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        for swa_idx, (k_fp16, v_fp16) in ckpt.items():
            k_f32 = k_fp16.astype(np.float32)
            v_f32 = v_fp16.astype(np.float32)
            prior_np[swa_idx] = (k_f32, v_f32)
            ctx.swa_kv_by_layer[swa_idx] = (
                torch.from_numpy(k_f32).unsqueeze(0).to(device=self.device, dtype=model_dtype),
                torch.from_numpy(v_f32).unsqueeze(0).to(device=self.device, dtype=model_dtype),
            )
        ctx.use_swa_kv_cache = True
        return prior_np

    def _select_semantic_routing_layers(self, semantic_top_k: int) -> tuple[frozenset[int], int]:
        """Select up to 4 progressive depth checkpoints for zero-extra-pass semantic routing."""
        k_sem = max(0, int(semantic_top_k))
        if k_sem <= 0 or self.handle.n_layers <= 0:
            return frozenset(), 0
        n_l = self.handle.n_layers
        if self._critical_layers:
            ordered = sorted(self._critical_layers)
            if len(ordered) <= 4:
                chosen = ordered
            else:
                idxs = np.linspace(0, len(ordered) - 1, 4).round().astype(int)
                chosen = sorted({ordered[int(i)] for i in idxs})
        elif n_l <= 4:
            chosen = list(range(n_l))
        else:
            lo = max(1, n_l // 4)
            hi = min(n_l - 1, (3 * n_l) // 4)
            idxs = np.linspace(lo, hi, 4).round().astype(int)
            chosen = sorted({int(i) for i in idxs})
        step_budget = max(1, math.ceil(k_sem / max(1, len(chosen))))
        return frozenset(chosen), step_budget

    def _run_prefill(
        self,
        compiled: CompiledPrompt,
        match: RadixMatchResult,
        scratchpad: QueryScratchpad | None,
        uncached_tokens: Sequence[int],
        *,
        kva_split_ratio: float | None,
        kva_chunk_size: int,
        use_active_kv_cache: bool,
        audit_breakers: bool,
        semantic_top_k: int = 0,
    ) -> tuple[torch.Tensor, _ActiveExecutionContext, int, int, int]:
        """Run either standard single-shot prefill or chunked KVA Split Prefill (bounded VRAM)."""
        start_tok = match.matched_tokens
        total_uncached = len(uncached_tokens)
        sem_layers, sem_budget = self._select_semantic_routing_layers(semantic_top_k)

        split_rel = 0
        if (
            kva_split_ratio is not None
            and 0.0 < float(kva_split_ratio) < 1.0
            and total_uncached >= compiled.block_size * 2
        ):
            raw_split = int(total_uncached * float(kva_split_ratio))
            aligned_split = (raw_split // compiled.block_size) * compiled.block_size
            if compiled.block_size <= aligned_split < total_uncached:
                split_rel = aligned_split

        if split_rel == 0:
            input_ids = torch.tensor([list(uncached_tokens)], dtype=torch.long, device=self.device)
            ctx = _ActiveExecutionContext(
                scratchpad=scratchpad,
                position_offset=start_tok,
                bg_gate=self.bg_gate,
                rope_layout=self.rope_layout,
                capture_kv=True,
                capture_q=audit_breakers,
                use_active_kv_cache=use_active_kv_cache,
                use_swa_kv_cache=use_active_kv_cache,
                critical_layers=self._critical_layers,
                cache=self.cache,
                semantic_top_k=max(0, int(semantic_top_k)),
                semantic_routing_layers=sem_layers,
                semantic_step_budget=sem_budget,
                use_recurrent_state_cache=use_active_kv_cache,
                recurrent_milestone_rel_ends=self._milestone_rel_ends_for_slice(
                    compiled, match, chunk_start_tok=start_tok, chunk_len=len(uncached_tokens)
                ),
            )
            prior_swa = self._seed_swa_from_match(compiled, match, ctx)
            self._seed_recurrent_from_match(match, ctx)
            self.handle.set_context(ctx)
            logits = self._call_model(input_ids, position_offset=start_tok)
            self._save_swa_checkpoints(
                compiled, match, ctx, chunk_start_tok=start_tok, prior_swa=prior_swa
            )
            zb_v, zb_c = self._commit_and_audit(
                compiled, match, ctx, start_tok=start_tok, audit_breakers=audit_breakers
            )
            return logits, ctx, zb_v, zb_c, 0

        # Chunked KVA Split Prefill: stream first `split_rel` tokens in bounded chunks,
        # compacting completed non-sink blocks into Zero-Breaker Semigroup summaries on the fly
        # while retaining exact raw k8v4 blocks for full Radix Cache commit.
        from .semigroup import (
            compact_leaf_block,
            compact_leaf_block_fps,
            merge_summaries_fps,
            semigroup_merge_many,
        )

        chunk_step = max(
            compiled.block_size,
            (max(compiled.block_size, int(kva_chunk_size)) // compiled.block_size) * compiled.block_size,
        )
        ctx = _ActiveExecutionContext(
            scratchpad=scratchpad,
            position_offset=start_tok,
            bg_gate=self.bg_gate,
            rope_layout=self.rope_layout,
            capture_kv=True,
            capture_q=False,
            use_active_kv_cache=False,
            use_swa_kv_cache=True,
            critical_layers=self._critical_layers,
            use_recurrent_state_cache=True,
        )
        self.handle.set_context(ctx)
        prior_swa = self._seed_swa_from_match(compiled, match, ctx)
        self._seed_recurrent_from_match(match, ctx)

        # Keep only a tiny 4-block sample in host RAM for Zero-Breaker auditing while
        # streaming every chunk's raw blocks directly to k8v4 NVMe (O(chunk_size) host RAM!).
        audit_sample_kv: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        committed_any_chunk = False
        pending_leaves: list[SemigroupSummary] = []
        fanout = self.cache.superblock_fanout
        model_dtype = next(self.model.parameters()).dtype
        h_kv = self.handle.n_kv_heads

        for c_rel in range(0, split_rel, chunk_step):
            c_end = min(c_rel + chunk_step, split_rel)
            chunk_ids = torch.tensor(
                [list(uncached_tokens[c_rel:c_end])], dtype=torch.long, device=self.device
            )
            chunk_abs = start_tok + c_rel
            ctx.position_offset = chunk_abs
            ctx.capture_kv_by_layer.clear()
            ctx.capture_swa_by_layer.clear()
            ctx.captured_recurrent_milestones.clear()
            ctx.recurrent_milestone_rel_ends = self._milestone_rel_ends_for_slice(
                compiled, match, chunk_start_tok=chunk_abs, chunk_len=(c_end - c_rel)
            )
            self._call_model(chunk_ids, position_offset=chunk_abs)
            prior_swa = self._save_swa_checkpoints(
                compiled, match, ctx, chunk_start_tok=chunk_abs, prior_swa=prior_swa
            )

            chunk_blocks = self._extract_captured_blocks(
                compiled, match, ctx, chunk_start_tok=chunk_abs
            )
            ctx.capture_kv_by_layer.clear()
            for blk_idx in sorted(chunk_blocks.keys()):
                kb, vb = chunk_blocks[blk_idx]
                if len(audit_sample_kv) < 4:
                    audit_sample_kv[blk_idx] = (kb, vb)
                if self.rope_layout == RoPELayout.PRE_ROPE:
                    blk = compiled.left_aligned_blocks[blk_idx]
                    kb_rot = apply_rope(
                        kb, np.arange(blk.start_token, blk.end_token, dtype=np.float32)
                    )
                else:
                    kb_rot = kb

                if blk_idx < self.cache.pin_sink_blocks:
                    # Pin initial attention-sink block uncompressed on device across all chunks
                    for l in range(self.handle.n_layers):
                        hs, he = l * h_kv, (l + 1) * h_kv
                        k_pin = (
                            torch.from_numpy(kb_rot[hs:he])
                            .unsqueeze(0)
                            .to(device=self.device, dtype=model_dtype)
                        )
                        v_pin = (
                            torch.from_numpy(vb[hs:he])
                            .unsqueeze(0)
                            .to(device=self.device, dtype=model_dtype)
                        )
                        ctx.kva_pinned_kv_by_layer.setdefault(l, []).append((k_pin, v_pin))
                else:
                    if self.cache.leaf_centroids > 1:
                        leaves = compact_leaf_block_fps(
                            kb_rot,
                            vb,
                            block_index=blk_idx,
                            n_centroids=self.cache.leaf_centroids,
                            query_probe=self.cache.query_probe,
                        )
                        pending_leaves.extend(leaves)
                    else:
                        leaf = compact_leaf_block(
                            kb_rot,
                            vb,
                            block_index=blk_idx,
                            query_probe=self.cache.query_probe,
                        )
                        pending_leaves.append(leaf)
                    if len(pending_leaves) >= fanout * self.cache.leaf_centroids:
                        if (
                            self.cache.superblock_centroids > 1
                            or self.cache.leaf_centroids > 1
                            or self.cache.query_probe is not None
                        ):
                            ctx.kva_bg_summaries.extend(
                                merge_summaries_fps(
                                    pending_leaves,
                                    n_centroids=self.cache.superblock_centroids,
                                    query_probe=self.cache.query_probe,
                                )
                            )
                        else:
                            ctx.kva_bg_summaries.append(semigroup_merge_many(pending_leaves))
                        pending_leaves.clear()

            # Stream this chunk straight to Tier 2 k8v4 NVMe and drop host float32 buffers immediately
            if chunk_blocks and compiled.total_tokens >= self.cache.min_prefix_tokens:
                rec_ms = self._collect_recurrent_milestones(ctx)
                self.cache.commit_prefix(
                    compiled,
                    chunk_blocks,
                    recurrent_milestones=rec_ms or None,
                    save_manifest=False,
                )
                committed_any_chunk = True
            ctx.captured_recurrent_milestones.clear()
            chunk_blocks.clear()

        if pending_leaves:
            if (
                self.cache.superblock_centroids > 1
                or self.cache.leaf_centroids > 1
                or self.cache.query_probe is not None
            ):
                ctx.kva_bg_summaries.extend(
                    merge_summaries_fps(
                        pending_leaves,
                        n_centroids=self.cache.superblock_centroids,
                        query_probe=self.cache.query_probe,
                    )
                )
            else:
                ctx.kva_bg_summaries.append(semigroup_merge_many(pending_leaves))
            pending_leaves.clear()

        # Final exact tail (e.g. remaining 25% + active query) attends over compacted 75% + pinned sink
        tail_abs = start_tok + split_rel
        tail_ids = torch.tensor(
            [list(uncached_tokens[split_rel:])], dtype=torch.long, device=self.device
        )
        ctx.position_offset = tail_abs
        ctx.capture_kv_by_layer.clear()
        ctx.capture_swa_by_layer.clear()
        ctx.captured_recurrent_milestones.clear()
        ctx.recurrent_milestone_rel_ends = self._milestone_rel_ends_for_slice(
            compiled, match, chunk_start_tok=tail_abs, chunk_len=len(uncached_tokens) - split_rel
        )
        ctx.capture_q = audit_breakers
        ctx.use_active_kv_cache = use_active_kv_cache
        logits = self._call_model(tail_ids, position_offset=tail_abs)
        self._save_swa_checkpoints(
            compiled, match, ctx, chunk_start_tok=tail_abs, prior_swa=prior_swa
        )

        tail_blocks = self._extract_captured_blocks(
            compiled, match, ctx, chunk_start_tok=tail_abs
        )
        ctx.capture_kv_by_layer.clear()
        if tail_blocks and compiled.total_tokens >= self.cache.min_prefix_tokens:
            tail_rec_ms = self._collect_recurrent_milestones(ctx)
            self.cache.commit_prefix(
                compiled,
                tail_blocks,
                recurrent_milestones=tail_rec_ms or None,
                save_manifest=True,
            )
        elif committed_any_chunk:
            self.cache.save_manifest()

        for blk_idx, pair in tail_blocks.items():
            if len(audit_sample_kv) < 4:
                audit_sample_kv[blk_idx] = pair

        zb_v = 0
        zb_c = 0
        if audit_breakers and audit_sample_kv and len(ctx.capture_q_by_layer) == self.handle.n_layers:
            q_per_kv_list: list[np.ndarray] = []
            for l in range(self.handle.n_layers):
                q_l = ctx.capture_q_by_layer[l]
                q_per_kv_list.append(q_l.reshape(h_kv, -1, q_l.shape[-1]))
            q_stacked = np.concatenate(q_per_kv_list, axis=0)
            for blk_idx, (kb, vb) in list(audit_sample_kv.items())[:4]:
                if self.rope_layout == RoPELayout.PRE_ROPE:
                    blk = compiled.left_aligned_blocks[blk_idx]
                    kb_rot = apply_rope(
                        kb, np.arange(blk.start_token, blk.end_token, dtype=np.float32)
                    )
                else:
                    kb_rot = kb
                leaf_sum = compact_leaf_block(kb_rot, vb, block_index=blk_idx)
                v_cnt, c_cnt = audit_zero_breaker(leaf_sum, kb_rot, q_stacked[:, -16:, :])
                zb_v += v_cnt
                zb_c += c_cnt
        return logits, ctx, zb_v, zb_c, split_rel

    @torch.no_grad()
    def forward_compiled(
        self,
        compiled: CompiledPrompt,
        *,
        top_k_evidence: int = 6,
        semantic_top_k: int = 0,
        audit_breakers: bool = True,
        kva_split_ratio: float | None = None,
        kva_chunk_size: int = 256,
    ) -> TorchForwardReport:
        """Run one real frozen-model prefill/forward pass backed by the 3-Tier Radix Cache."""
        _sync_device(self.device)
        t0 = time.perf_counter()
        match: RadixMatchResult = self.cache.match_prefix(compiled)
        start_tok = match.matched_tokens
        uncached_tokens = compiled.all_tokens[start_tok:]

        scratchpad: QueryScratchpad | None = None
        if match.node is not None:
            scratchpad = self.cache.fork_query(
                match,
                compiled,
                top_k_evidence=top_k_evidence,
                build_non_critical_tier=(self._critical_layers is not None),
                non_critical_top_k=self._non_critical_top_k,
                force_pin_sink=(semantic_top_k > 0),
            )

        try:
            logits, ctx, zb_violations, zb_checks, kva_compacted = self._run_prefill(
                compiled,
                match,
                scratchpad,
                uncached_tokens,
                kva_split_ratio=kva_split_ratio,
                kva_chunk_size=kva_chunk_size,
                use_active_kv_cache=False,
                audit_breakers=audit_breakers,
                semantic_top_k=semantic_top_k,
            )
        finally:
            self.handle.set_context(None)

        last_probs = F.softmax(logits[0, -1].float(), dim=-1)
        top2 = torch.topk(last_probs, k=min(2, last_probs.shape[-1])).values
        margin = float((top2[0] - (top2[1] if len(top2) > 1 else 0.0)).item())
        confidence = min(0.99, 0.50 + 0.50 * margin)

        promoted = scratchpad.promoted_block_indices if scratchpad is not None else ()
        sem_promoted = scratchpad.semantic_promoted_indices if scratchpad is not None else ()
        if scratchpad is not None:
            scratchpad.release()
        ctx.swa_kv_by_layer.clear()
        ctx.kva_pinned_kv_by_layer.clear()
        ctx.recurrent_state_by_layer.clear()

        _sync_device(self.device)
        ttft_ms = (time.perf_counter() - t0) * 1000.0
        telemetry = UsageTelemetry(
            total_input_tokens=compiled.total_tokens,
            total_cached_tokens=match.matched_tokens,
            output_tokens=1,
            thought_tokens=0,
            cache_tier=match.tier,
            promoted_raw_blocks=len(promoted),
            ttft_ms=ttft_ms,
            estimated_cost_usd=0.0,
            baseline_cost_usd=0.0,
            backend_name=self.name,
        )
        kv_red_pct = (
            100.0 * (1.0 - (ctx.promoted_blocks_transferred / float(ctx.promoted_blocks_possible)))
            if ctx.promoted_blocks_possible > 0
            else 0.0
        )
        return TorchForwardReport(
            logits=logits,
            telemetry=telemetry,
            promoted_block_indices=promoted,
            tokens_computed=len(uncached_tokens),
            tokens_skipped_via_cache=match.matched_tokens,
            mass_stats_by_layer=dict(ctx.mass_stats_by_layer),
            zero_breaker_violations=zb_violations,
            zero_breaker_checks=zb_checks,
            confidence_margin=confidence,
            kva_compacted_tokens=kva_compacted,
            layer_tier_kv_reduction_pct=kv_red_pct,
            semantic_promoted_block_indices=sem_promoted,
        )

    @torch.no_grad()
    def generate_tokens(
        self,
        compiled: CompiledPrompt,
        *,
        max_new_tokens: int = 16,
        temperature: float = 0.0,
        top_p: float = 1.0,
        stop_token_ids: Sequence[int] = (),
        top_k_evidence: int = 6,
        semantic_top_k: int = 0,
        audit_breakers: bool = True,
        seed: int | None = None,
        kva_split_ratio: float | None = None,
        kva_chunk_size: int = 256,
    ) -> TorchDecodeReport:
        """True O(1)-per-step autoregressive KV decode over a Fork-on-Query scratchpad.

        Step 0 prefills ONLY the uncached suffix `[match.matched_tokens .. L)` (optionally
        via bounded-VRAM KVA Split Prefill when `kva_split_ratio` is set) and populates
        `active_kv_by_layer`. Each subsequent step `1 .. max_new_tokens - 1` projects ONLY
        1 token (`shape=(1, 1)`), appends its K/V to `active_kv_by_layer`, and attends jointly
        to compressed Semigroup background + promoted `k8v4` raw blocks + active tail.
        """
        if max_new_tokens <= 0:
            raise ValueError("max_new_tokens must be positive")
        stop_set = set(int(s) for s in stop_token_ids)
        gen = torch.Generator(device="cpu")
        if seed is not None:
            gen.manual_seed(int(seed))

        _sync_device(self.device)
        t0 = time.perf_counter()
        match: RadixMatchResult = self.cache.match_prefix(compiled)
        start_tok = match.matched_tokens
        uncached_tokens = compiled.all_tokens[start_tok:]

        scratchpad: QueryScratchpad | None = None
        if match.node is not None:
            scratchpad = self.cache.fork_query(
                match,
                compiled,
                top_k_evidence=top_k_evidence,
                build_non_critical_tier=(self._critical_layers is not None),
                non_critical_top_k=self._non_critical_top_k,
                force_pin_sink=(semantic_top_k > 0),
            )

        generated: list[int] = []
        zb_violations = 0
        zb_checks = 0
        confidence = 0.5
        ttft_ms = 0.0
        kva_compacted = 0
        ctx: _ActiveExecutionContext | None = None

        try:
            # Step 0: prefill uncached suffix (standard or KVA Split) and seed active_kv_by_layer
            logits, ctx, zb_violations, zb_checks, kva_compacted = self._run_prefill(
                compiled,
                match,
                scratchpad,
                uncached_tokens,
                kva_split_ratio=kva_split_ratio,
                kva_chunk_size=kva_chunk_size,
                use_active_kv_cache=True,
                audit_breakers=audit_breakers,
                semantic_top_k=semantic_top_k,
            )
            _sync_device(self.device)
            ttft_ms = (time.perf_counter() - t0) * 1000.0

            last_logits = logits[0, -1]
            first_probs = F.softmax(last_logits.float(), dim=-1)
            top2 = torch.topk(first_probs, k=min(2, first_probs.shape[-1])).values
            margin = float((top2[0] - (top2[1] if len(top2) > 1 else 0.0)).item())
            confidence = min(0.99, 0.50 + 0.50 * margin)

            # Stop capturing prefill buffers during O(1) decode steps
            ctx.capture_kv = False
            ctx.capture_q = False
            ctx.recurrent_milestone_rel_ends = ()
            next_pos = compiled.total_tokens

            stopped_by_eos = False
            for step_idx in range(max_new_tokens):
                next_tok = _sample_next_token(
                    last_logits, temperature=temperature, top_p=top_p, generator=gen
                )
                generated.append(next_tok)
                if next_tok in stop_set:
                    stopped_by_eos = True
                    break
                if step_idx + 1 == max_new_tokens:
                    break
                ctx.position_offset = next_pos
                step_ids = torch.tensor([[next_tok]], dtype=torch.long, device=self.device)
                step_logits = self._call_model(step_ids, position_offset=next_pos)
                last_logits = step_logits[0, -1]
                next_pos += 1
        finally:
            self.handle.set_context(None)
            if ctx is not None:
                ctx.active_kv_by_layer.clear()
                ctx.swa_kv_by_layer.clear()
                ctx.kva_pinned_kv_by_layer.clear()
                ctx.recurrent_state_by_layer.clear()
            promoted = scratchpad.promoted_block_indices if scratchpad is not None else ()
            sem_promoted = scratchpad.semantic_promoted_indices if scratchpad is not None else ()
            if scratchpad is not None:
                scratchpad.release()

        decoded_text = (
            self.tokenizer.decode(generated)
            if self.tokenizer is not None
            else " ".join(f"<id:{t}>" for t in generated)
        )
        telemetry = UsageTelemetry(
            total_input_tokens=compiled.total_tokens,
            total_cached_tokens=match.matched_tokens,
            output_tokens=len(generated),
            thought_tokens=0,
            cache_tier=match.tier,
            promoted_raw_blocks=len(promoted),
            ttft_ms=ttft_ms,
            estimated_cost_usd=0.0,
            baseline_cost_usd=0.0,
            backend_name=self.name,
        )
        total_wrapped = max(
            1,
            self.handle.n_layers + self.handle.n_sliding_layers + self.handle.n_recurrent_layers,
        )
        q_per_layer = (ctx.total_q_tokens_projected if ctx is not None else 0) // total_wrapped
        kv_red_pct = (
            100.0 * (1.0 - (ctx.promoted_blocks_transferred / float(ctx.promoted_blocks_possible)))
            if (ctx is not None and ctx.promoted_blocks_possible > 0)
            else 0.0
        )
        finish_reason = "stop" if stopped_by_eos else "length"
        hit_max_tokens = (not stopped_by_eos) and (len(generated) >= max_new_tokens)
        return TorchDecodeReport(
            generated_token_ids=tuple(generated),
            decoded_text=decoded_text,
            telemetry=telemetry,
            promoted_block_indices=promoted,
            prefill_tokens_computed=len(uncached_tokens),
            decode_steps=len(generated),
            total_q_tokens_projected_per_layer=q_per_layer,
            zero_breaker_violations=zb_violations,
            zero_breaker_checks=zb_checks,
            confidence_margin=confidence,
            kva_compacted_tokens=kva_compacted,
            layer_tier_kv_reduction_pct=kv_red_pct,
            semantic_promoted_block_indices=sem_promoted,
            finish_reason=finish_reason,
            hit_max_tokens=hit_max_tokens,
        )

    def generate(
        self,
        compiled: CompiledPrompt,
        *,
        top_k_evidence: int = 6,
        previous_interaction_id: str | None = None,
        store: bool = False,
        max_new_tokens: int = 8,
    ) -> InferenceResult:
        """`InferenceBackend`-compatible entry point driving O(1) autoregressive decode."""
        report = self.generate_tokens(
            compiled,
            max_new_tokens=max_new_tokens,
            top_k_evidence=top_k_evidence,
            audit_breakers=True,
        )
        blocks_by_idx = {b.block_index: b for b in compiled.left_aligned_blocks}
        snippets = [
            f"[block {idx}] {blocks_by_idx[idx].text[:100]}"
            for idx in report.promoted_block_indices[:2]
            if idx in blocks_by_idx
        ]
        summary = (
            report.decoded_text
            if self.tokenizer is not None
            else (" | ".join(snippets) if snippets else report.decoded_text)
        )
        text = (
            f"[{self.name} tier={report.telemetry.cache_tier.value} "
            f"prefill={report.prefill_tokens_computed}/{compiled.total_tokens} "
            f"decoded={report.decode_steps}tok "
            f"zb={report.zero_breaker_violations}/{report.zero_breaker_checks}] {summary}"
        )
        return InferenceResult(
            text=text,
            telemetry=report.telemetry,
            promoted_block_indices=report.promoted_block_indices,
            confidence_margin=report.confidence_margin,
            steps=(TurnStep(role="model", content=text),),
        )


def load_hf_photon_engine(
    model_name_or_path: str,
    *,
    device: str = "cpu",
    ssd_cache_dir: str | None = None,
    encrypt_ssd: bool = True,
    rope_layout: RoPELayout = RoPELayout.POST_ROPE,
    kv_codec: str = "k8v4_fwht_v",
    min_prefix_tokens: int = 4096,
    trailing_window: int = 2050,
    torch_dtype: torch.dtype | None = None,
    trust_remote_code: bool = False,
) -> tuple[Photon2TorchEngine, HFTokenizerAdapter]:
    """Load any local/HF `AutoModelForCausalLM` (Qwen/Llama/Gemma) into `Photon2TorchEngine`.

    Base weights remain 100% frozen; only invoked explicitly when the caller provides a model.
    """
    from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore[import-untyped]

    hf_tok = AutoTokenizer.from_pretrained(model_name_or_path, trust_remote_code=trust_remote_code)
    load_kwargs: dict[str, Any] = {"trust_remote_code": trust_remote_code}
    if torch_dtype is not None:
        load_kwargs["torch_dtype"] = torch_dtype
    model = AutoModelForCausalLM.from_pretrained(model_name_or_path, **load_kwargs)

    # Probe dimensions cleanly without running a forward pass
    probe_handle = attach_photon2(model, freeze_base=True)
    n_layers = probe_handle.n_layers
    n_kv_heads = probe_handle.n_kv_heads
    head_dim = probe_handle.head_dim
    detach_photon2(probe_handle)

    cache = ImplicitRadixCache(
        n_kv_heads=n_layers * n_kv_heads,
        head_dim=head_dim,
        min_prefix_tokens=min_prefix_tokens,
        trailing_window=trailing_window,
        ssd_cache_dir=ssd_cache_dir,
        encrypt_ssd=encrypt_ssd,
        rope_layout=rope_layout,
        k8v4_group_size=min(32, head_dim),
        kv_codec=kv_codec,
    )
    tok_adapter = HFTokenizerAdapter(hf_tok)
    engine = Photon2TorchEngine(
        model,
        cache,
        device=device,
        rope_layout=rope_layout,
        tokenizer=tok_adapter,
        name=f"hf_photon:{model_name_or_path}",
    )
    return engine, tok_adapter
