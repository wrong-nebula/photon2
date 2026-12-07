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
    scale = 1.0 / math.sqrt(head_dim)

    def _expand_kv(t: torch.Tensor) -> torch.Tensor:
        if gqa_repeat == 1:
            return t
        return t.repeat_interleave(gqa_repeat, dim=1)

    k_parts: list[torch.Tensor] = []
    v_parts: list[torch.Tensor] = []
    bias_parts: list[torch.Tensor] = []

    h_start = layer_idx * h_kv
    h_end = h_start + h_kv

    # 1. Compressed Semigroup background slots with log-mass attention bias + bg_gate
    n_bg = len(bg_summaries)
    if n_bg > 0:
        k_bg_np = np.stack([s.k_summary[h_start:h_end] for s in bg_summaries], axis=1)  # (H_kv, S, D)
        v_bg_np = np.stack([s.v_summary[h_start:h_end] for s in bg_summaries], axis=1)
        log_m_np = np.array([s.log_mass_bias + bg_gate for s in bg_summaries], dtype=np.float32)

        k_bg = torch.from_numpy(k_bg_np).to(device=device, dtype=dtype).unsqueeze(0).expand(bsz, -1, -1, -1)
        v_bg = torch.from_numpy(v_bg_np).to(device=device, dtype=dtype).unsqueeze(0).expand(bsz, -1, -1, -1)
        b_bg = torch.from_numpy(log_m_np).to(device=device, dtype=torch.float32).view(1, 1, 1, n_bg)
        b_bg = b_bg.expand(bsz, h_q, t_q, n_bg)

        k_parts.append(_expand_kv(k_bg))
        v_parts.append(_expand_kv(v_bg))
        bias_parts.append(b_bg)

    # 2. Dynamically promoted raw KV blocks (exact archived evidence restored from k8v4)
    n_promoted_toks = 0
    for k_blk, v_blk in promoted_raw_kv:
        k_p = _expand_kv(k_blk.to(device=device, dtype=dtype))
        v_p = _expand_kv(v_blk.to(device=device, dtype=dtype))
        t_p = k_p.shape[2]
        n_promoted_toks += t_p
        k_parts.append(k_p)
        v_parts.append(v_p)
        bias_parts.append(torch.zeros((bsz, h_q, t_q, t_p), device=device, dtype=torch.float32))

    # 3. Active uncompressed tail (causal within the active tail)
    k_act = _expand_kv(k_active.to(device=device, dtype=dtype))
    v_act = _expand_kv(v_active.to(device=device, dtype=dtype))
    t_a = k_act.shape[2]
    k_parts.append(k_act)
    v_parts.append(v_act)

    act_bias = torch.zeros((bsz, h_q, t_q, t_a), device=device, dtype=torch.float32)
    if causal_active and t_q > 1:
        # Assume queries align to the last t_q positions of k_active
        q_pos = torch.arange(t_a - t_q, t_a, device=device)[:, None]
        k_pos = torch.arange(t_a, device=device)[None, :]
        mask = k_pos > q_pos
        act_bias = act_bias.masked_fill(mask[None, None, :, :], float("-inf"))
    bias_parts.append(act_bias)

    k_all = torch.cat(k_parts, dim=2)
    v_all = torch.cat(v_parts, dim=2)
    bias_all = torch.cat(bias_parts, dim=3)

    scores = torch.matmul(q.float(), k_all.float().transpose(-2, -1)) * scale + bias_all
    probs = F.softmax(scores, dim=-1)
    out = torch.matmul(probs, v_all.float()).to(dtype)

    # Mass distribution telemetry (useful for verifying evidence recall & Zero-Breaker behavior)
    last_probs = probs[:, :, -1, :]  # (B, H_q, total_keys)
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
    capture_q_by_layer: dict[int, np.ndarray] = field(default_factory=dict)
    active_kv_by_layer: dict[int, tuple[torch.Tensor, torch.Tensor]] = field(default_factory=dict)
    mass_stats_by_layer: dict[int, dict[str, float]] = field(default_factory=dict)
    position_offset: int = 0
    bg_gate: float = 0.0
    rope_layout: RoPELayout = RoPELayout.POST_ROPE
    capture_kv: bool = False
    capture_q: bool = False
    use_active_kv_cache: bool = False
    forward_calls: int = 0
    total_q_tokens_projected: int = 0


def _hf_rotate_half(x: torch.Tensor) -> torch.Tensor:
    """HuggingFace half-split rotary helper: `[-x2, x1]`."""
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def _apply_hf_position_embeddings(
    q: torch.Tensor,
    k: torch.Tensor,
    position_embeddings: tuple[torch.Tensor, torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply exact HF `(cos, sin)` position_embeddings to `(B, H, T, D)` tensors."""
    cos, sin = position_embeddings
    cos = cos.unsqueeze(1).to(dtype=q.dtype, device=q.device)
    sin = sin.unsqueeze(1).to(dtype=q.dtype, device=q.device)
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
    ) -> None:
        super().__init__()
        self.wrapped = wrapped
        self.layer_idx = int(layer_idx)
        self._ctx_provider = ctx_provider
        self.hf_tuple_output = bool(hf_tuple_output)

        # Infer exact head geometry from weight shapes + optional HF config
        cfg = getattr(wrapped, "config", None)
        q_out = int(wrapped.q_proj.weight.shape[0])
        k_out = int(wrapped.k_proj.weight.shape[0])
        explicit_hd = getattr(wrapped, "head_dim", None)
        if explicit_hd is not None:
            self.head_dim = int(explicit_hd)
            self.n_heads = q_out // self.head_dim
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
            self.head_dim = q_out // self.n_heads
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

        # Prefer exact HF-supplied `position_embeddings=(cos, sin)` when available (transformers 5.x)
        if position_embeddings is not None and ctx.rope_layout != RoPELayout.NOPE:
            q_rot, k_rot = _apply_hf_position_embeddings(q, k_pre, position_embeddings)
        elif ctx.rope_layout != RoPELayout.NOPE:
            if ctx.use_active_kv_cache or position_ids is None:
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

        # Capture KV for committing into the 3-Tier Implicit Radix Cache (Pre-RoPE or Post-RoPE)
        if ctx.capture_kv:
            k_store = k_pre if ctx.rope_layout == RoPELayout.PRE_ROPE else k_rot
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

        # Gather background summaries + promoted raw blocks from Fork-on-Query scratchpad
        bg_summaries: Sequence[SemigroupSummary] = ()
        promoted_tensors: list[tuple[torch.Tensor, torch.Tensor]] = []
        if ctx.scratchpad is not None:
            bg_summaries = ctx.scratchpad.compressed_background
            h_start = self.layer_idx * self.n_kv_heads
            h_end = h_start + self.n_kv_heads
            for blk_idx in ctx.scratchpad.promoted_block_indices:
                pair = ctx.scratchpad.promoted_raw_kv.get(blk_idx)
                if pair is None:
                    continue
                k_np, v_np = pair
                k_t = torch.from_numpy(k_np[h_start:h_end]).unsqueeze(0).to(device=device, dtype=q.dtype)
                v_t = torch.from_numpy(v_np[h_start:h_end]).unsqueeze(0).to(device=device, dtype=q.dtype)
                promoted_tensors.append((k_t, v_t))

        attn_out, mass_stats = compute_photon_sdpa(
            q_rot,
            k_active=k_active_full,
            v_active=v_active_full,
            bg_summaries=bg_summaries,
            promoted_raw_kv=promoted_tensors,
            layer_idx=self.layer_idx,
            n_kv_heads=self.n_kv_heads,
            bg_gate=ctx.bg_gate,
            causal_active=(seq_len > 1),
        )
        ctx.mass_stats_by_layer[self.layer_idx] = mass_stats

        merged = attn_out.transpose(1, 2).contiguous().view(bsz, seq_len, self.n_heads * self.head_dim)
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


def _is_global_4proj_attention(mod: nn.Module) -> bool:
    """Detect standard global attention modules while skipping SWA / DeltaNet / MoE."""
    if isinstance(mod, Photon2AttentionProxy):
        return False
    cls_name = mod.__class__.__name__.lower()
    if any(skip in cls_name for skip in ("sliding", "deltanet", "mamba", "moe", "conv")):
        return False
    return all(
        hasattr(mod, attr) and isinstance(getattr(mod, attr), nn.Linear)
        for attr in ("q_proj", "k_proj", "v_proj", "o_proj")
    )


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
    """Non-destructively wrap all global 4-projection attention layers of a PyTorch model."""
    if freeze_base:
        for p in model.parameters():
            p.requires_grad_(False)

    fingerprint = compute_model_weight_fingerprint(model)
    ctx_local = threading.local()
    wrapped_paths: list[tuple[nn.Module, str, nn.Module]] = []

    layer_idx = 0
    for parent in list(model.modules()):
        for child_name, child in list(parent.named_children()):
            if _is_global_4proj_attention(child):
                use_tuple = (
                    _detect_hf_tuple_output(child)
                    if hf_tuple_output is None
                    else bool(hf_tuple_output)
                )
                proxy = Photon2AttentionProxy(
                    child,
                    layer_idx=layer_idx,
                    ctx_provider=lambda: getattr(ctx_local, "ctx", None),
                    hf_tuple_output=use_tuple,
                )
                setattr(parent, child_name, proxy)
                wrapped_paths.append((parent, child_name, child))
                layer_idx += 1

    if not wrapped_paths:
        raise ValueError("No global 4-projection attention modules found to wrap.")

    first_proxy: Photon2AttentionProxy = getattr(wrapped_paths[0][0], wrapped_paths[0][1])
    return Photon2AttachHandle(
        model=model,
        wrapped_paths=wrapped_paths,
        n_layers=len(wrapped_paths),
        n_kv_heads=first_proxy.n_kv_heads,
        head_dim=first_proxy.head_dim,
        weight_fingerprint=fingerprint,
        _ctx_local=ctx_local,
    )


def detach_photon2(handle: Photon2AttachHandle) -> None:
    """Reversibly restore original attention modules with 100% untouched base weights."""
    handle.set_context(None)
    for parent, child_name, original in handle.wrapped_paths:
        setattr(parent, child_name, original)
    handle.wrapped_paths.clear()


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

        expected_heads = self.handle.n_layers * self.handle.n_kv_heads
        if cache.n_kv_heads != expected_heads or cache.head_dim != self.handle.head_dim:
            raise ValueError(
                f"Cache geometry (n_kv_heads={cache.n_kv_heads}, head_dim={cache.head_dim}) "
                f"must match stacked model geometry (L*H_kv={expected_heads}, D={self.handle.head_dim})."
            )

    def detach(self) -> None:
        detach_photon2(self.handle)

    def _call_model(self, input_ids: torch.Tensor, position_offset: int = 0) -> torch.Tensor:
        """Invoke model cleanly with exact `position_ids` for both plain nn.Module and HF CausalLM."""
        seq_len = input_ids.shape[1]
        pos_ids = torch.arange(
            position_offset, position_offset + seq_len, device=input_ids.device, dtype=torch.long
        ).unsqueeze(0)
        try:
            out = self.model(input_ids=input_ids, position_ids=pos_ids, use_cache=False)
        except TypeError:
            try:
                out = self.model(input_ids=input_ids, use_cache=False)
            except TypeError:
                out = self.model(input_ids)
        return _extract_logits(out)

    def _commit_and_audit(
        self,
        compiled: CompiledPrompt,
        match: RadixMatchResult,
        ctx: _ActiveExecutionContext,
        *,
        start_tok: int,
        audit_breakers: bool,
    ) -> tuple[int, int]:
        new_raw_kv: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        if len(ctx.capture_kv_by_layer) == self.handle.n_layers:
            k_stacked = np.concatenate(
                [ctx.capture_kv_by_layer[l][0] for l in range(self.handle.n_layers)], axis=0
            )
            v_stacked = np.concatenate(
                [ctx.capture_kv_by_layer[l][1] for l in range(self.handle.n_layers)], axis=0
            )
            for blk in compiled.left_aligned_blocks[match.matched_blocks :]:
                rel_s = blk.start_token - start_tok
                rel_e = blk.end_token - start_tok
                if rel_s >= 0 and rel_e <= k_stacked.shape[1]:
                    new_raw_kv[blk.block_index] = (
                        k_stacked[:, rel_s:rel_e, :].copy(),
                        v_stacked[:, rel_s:rel_e, :].copy(),
                    )

        if new_raw_kv and compiled.total_tokens >= self.cache.min_prefix_tokens:
            self.cache.commit_prefix(compiled, new_raw_kv)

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

    @torch.no_grad()
    def forward_compiled(
        self,
        compiled: CompiledPrompt,
        *,
        top_k_evidence: int = 6,
        audit_breakers: bool = True,
    ) -> TorchForwardReport:
        """Run one real frozen-model prefill/forward pass backed by the 3-Tier Radix Cache."""
        _sync_device(self.device)
        t0 = time.perf_counter()
        match: RadixMatchResult = self.cache.match_prefix(compiled)
        start_tok = match.matched_tokens
        uncached_tokens = compiled.all_tokens[start_tok:]
        input_ids = torch.tensor([list(uncached_tokens)], dtype=torch.long, device=self.device)

        scratchpad: QueryScratchpad | None = None
        if match.node is not None:
            scratchpad = self.cache.fork_query(match, compiled, top_k_evidence=top_k_evidence)

        ctx = _ActiveExecutionContext(
            scratchpad=scratchpad,
            position_offset=start_tok,
            bg_gate=self.bg_gate,
            rope_layout=self.rope_layout,
            capture_kv=True,
            capture_q=audit_breakers,
            use_active_kv_cache=False,
        )
        self.handle.set_context(ctx)
        try:
            logits = self._call_model(input_ids, position_offset=start_tok)
        finally:
            self.handle.set_context(None)

        zb_violations, zb_checks = self._commit_and_audit(
            compiled, match, ctx, start_tok=start_tok, audit_breakers=audit_breakers
        )

        last_probs = F.softmax(logits[0, -1].float(), dim=-1)
        top2 = torch.topk(last_probs, k=min(2, last_probs.shape[-1])).values
        margin = float((top2[0] - (top2[1] if len(top2) > 1 else 0.0)).item())
        confidence = min(0.99, 0.50 + 0.50 * margin)

        promoted = scratchpad.promoted_block_indices if scratchpad is not None else ()
        if scratchpad is not None:
            scratchpad.release()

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
        audit_breakers: bool = True,
        seed: int | None = None,
    ) -> TorchDecodeReport:
        """True O(1)-per-step autoregressive KV decode over a Fork-on-Query scratchpad.

        Step 0 prefills ONLY the uncached suffix `[match.matched_tokens .. L)` and populates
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
        prefill_ids = torch.tensor([list(uncached_tokens)], dtype=torch.long, device=self.device)

        scratchpad: QueryScratchpad | None = None
        if match.node is not None:
            scratchpad = self.cache.fork_query(match, compiled, top_k_evidence=top_k_evidence)

        ctx = _ActiveExecutionContext(
            scratchpad=scratchpad,
            position_offset=start_tok,
            bg_gate=self.bg_gate,
            rope_layout=self.rope_layout,
            capture_kv=True,
            capture_q=audit_breakers,
            use_active_kv_cache=True,
        )

        generated: list[int] = []
        zb_violations = 0
        zb_checks = 0
        confidence = 0.5
        ttft_ms = 0.0

        self.handle.set_context(ctx)
        try:
            # Step 0: prefill uncached suffix and seed active_kv_by_layer
            logits = self._call_model(prefill_ids, position_offset=start_tok)
            _sync_device(self.device)
            ttft_ms = (time.perf_counter() - t0) * 1000.0
            zb_violations, zb_checks = self._commit_and_audit(
                compiled, match, ctx, start_tok=start_tok, audit_breakers=audit_breakers
            )

            last_logits = logits[0, -1]
            first_probs = F.softmax(last_logits.float(), dim=-1)
            top2 = torch.topk(first_probs, k=min(2, first_probs.shape[-1])).values
            margin = float((top2[0] - (top2[1] if len(top2) > 1 else 0.0)).item())
            confidence = min(0.99, 0.50 + 0.50 * margin)

            # Stop capturing prefill buffers during O(1) decode steps
            ctx.capture_kv = False
            ctx.capture_q = False
            next_pos = compiled.total_tokens

            for step_idx in range(max_new_tokens):
                next_tok = _sample_next_token(
                    last_logits, temperature=temperature, top_p=top_p, generator=gen
                )
                generated.append(next_tok)
                if next_tok in stop_set or step_idx + 1 == max_new_tokens:
                    break
                ctx.position_offset = next_pos
                step_ids = torch.tensor([[next_tok]], dtype=torch.long, device=self.device)
                step_logits = self._call_model(step_ids, position_offset=next_pos)
                last_logits = step_logits[0, -1]
                next_pos += 1
        finally:
            self.handle.set_context(None)
            ctx.active_kv_by_layer.clear()
            promoted = scratchpad.promoted_block_indices if scratchpad is not None else ()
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
        q_per_layer = ctx.total_q_tokens_projected // max(1, self.handle.n_layers)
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
