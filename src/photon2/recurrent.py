"""Native Gated DeltaNet / Recurrent State Hooks & Seekable Milestone Checkpointing.

Implements Layer 2/3 hybrid recurrent state support for IPC-PHOTON v1:
- Exact `(conv_state, recurrent_state)` milestone checkpointing at left-aligned
  block boundaries, packed into `RadixPrefixNode.recurrent_milestone` so states
  persist transparently across restarts via NVMe `_radix_tensors.npz`.
- Seekable Copy-on-Write restoration on warm prefix hits: skips 100% of cached
  prefix tokens on DeltaNet / linear-attention layers too, with bit-close parity
  to unmodified full-sequence execution across branching suffixes and O(1) decode.
- Supports both real HuggingFace `Qwen3_5GatedDeltaNet` / `Qwen3NextGatedDeltaNet`
  modules (pure PyTorch & FLA paths) and clean-room `MiniGatedDeltaNetLayer`.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Callable, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


_MILESTONE_MAGIC = 0x50325245  # "P2RE" packed as float32 bits via uint32 view


@dataclass(frozen=True)
class RecurrentLayerState:
    """Immutable Copy-on-Write snapshot of one recurrent / Gated DeltaNet layer."""

    recurrent_state: np.ndarray  # e.g., (H_v, d_k, d_v) float32
    conv_state: np.ndarray | None = None  # e.g., (conv_dim, K) float32


def pack_recurrent_milestone(
    states_by_layer: dict[int, RecurrentLayerState],
) -> np.ndarray:
    """Pack per-layer `(recurrent_state, conv_state)` snapshots into one flat `uint8` payload.

    Stored directly inside `RadixPrefixNode.recurrent_milestone.state_tensor` so NVMe
    `_radix_tensors.npz` persistence works out of the box across process restarts.
    """
    ordered_ids = sorted(states_by_layer.keys())
    chunks: list[np.ndarray] = [
        np.array([_MILESTONE_MAGIC, len(ordered_ids)], dtype=np.uint32).view(np.uint8)
    ]
    for rec_idx in ordered_ids:
        st = states_by_layer[rec_idx]
        rec_arr = np.ascontiguousarray(st.recurrent_state, dtype=np.float32)
        conv_arr = (
            np.ascontiguousarray(st.conv_state, dtype=np.float32)
            if st.conv_state is not None
            else None
        )
        rec_shape = rec_arr.shape
        conv_shape = conv_arr.shape if conv_arr is not None else ()
        header = np.array(
            [rec_idx, len(rec_shape), *rec_shape, len(conv_shape), *conv_shape],
            dtype=np.uint32,
        ).view(np.uint8)
        chunks.append(header)
        chunks.append(rec_arr.view(np.uint8).reshape(-1))
        if conv_arr is not None:
            chunks.append(conv_arr.view(np.uint8).reshape(-1))
    return np.concatenate(chunks, axis=0)


def unpack_recurrent_milestone(
    payload: np.ndarray,
) -> dict[int, RecurrentLayerState] | None:
    """Unpack a `pack_recurrent_milestone()` buffer back into per-layer states.

    Returns `None` if `payload` is a legacy non-packed milestone placeholder tensor.
    """
    arr = np.asarray(payload)
    if arr.dtype != np.uint8 or arr.ndim != 1 or arr.size < 8:
        return None
    magic, n_layers = np.frombuffer(arr[:8].tobytes(), dtype=np.uint32)
    if int(magic) != _MILESTONE_MAGIC:
        return None
    pos = 8
    out: dict[int, RecurrentLayerState] = {}
    raw_bytes = arr.tobytes()
    for _ in range(int(n_layers)):
        rec_idx, rec_ndim = np.frombuffer(raw_bytes[pos : pos + 8], dtype=np.uint32)
        pos += 8
        rec_shape = tuple(
            int(x) for x in np.frombuffer(raw_bytes[pos : pos + 4 * int(rec_ndim)], dtype=np.uint32)
        )
        pos += 4 * int(rec_ndim)
        (conv_ndim,) = np.frombuffer(raw_bytes[pos : pos + 4], dtype=np.uint32)
        pos += 4
        conv_shape = tuple(
            int(x) for x in np.frombuffer(raw_bytes[pos : pos + 4 * int(conv_ndim)], dtype=np.uint32)
        )
        pos += 4 * int(conv_ndim)

        rec_nbytes = int(math.prod(rec_shape)) * 4
        rec_arr = np.frombuffer(raw_bytes[pos : pos + rec_nbytes], dtype=np.float32).reshape(rec_shape).copy()
        pos += rec_nbytes

        conv_arr: np.ndarray | None = None
        if int(conv_ndim) > 0:
            conv_nbytes = int(math.prod(conv_shape)) * 4
            conv_arr = (
                np.frombuffer(raw_bytes[pos : pos + conv_nbytes], dtype=np.float32)
                .reshape(conv_shape)
                .copy()
            )
            pos += conv_nbytes

        out[int(rec_idx)] = RecurrentLayerState(recurrent_state=rec_arr, conv_state=conv_arr)
    return out


class _SingleLayerSlot:
    """Minimal HF `LinearAttentionLayer`-compatible state holder for one wrapped DeltaNet layer."""

    def __init__(
        self,
        *,
        conv_states: torch.Tensor | None = None,
        recurrent_states: torch.Tensor | None = None,
    ) -> None:
        self.conv_states = conv_states
        self.recurrent_states = recurrent_states
        self.has_prev = conv_states is not None or recurrent_states is not None


class _SingleLayerDeltaCache:
    """Lightweight single-layer `cache_params` shim compatible with HF `Qwen3_5GatedDeltaNet`."""

    def __init__(
        self,
        hf_layer_idx: int,
        *,
        conv_state: torch.Tensor | None = None,
        recurrent_state: torch.Tensor | None = None,
    ) -> None:
        self._hf_layer_idx = int(hf_layer_idx)
        slot = _SingleLayerSlot(
            conv_states=conv_state.clone() if conv_state is not None else None,
            recurrent_states=recurrent_state.clone() if recurrent_state is not None else None,
        )
        self._slot = slot
        self.layers: dict[int, _SingleLayerSlot] = {self._hf_layer_idx: slot}

    def has_previous_state(self, layer_idx: int) -> bool:
        return int(layer_idx) == self._hf_layer_idx and self._slot.has_prev

    def update_conv_state(self, conv_states: torch.Tensor, layer_idx: int) -> torch.Tensor:
        if self._slot.conv_states is None or not self._slot.has_prev:
            self._slot.conv_states = conv_states.clone()
            self._slot.has_prev = True
        else:
            k_sz = self._slot.conv_states.shape[-1]
            n_new = conv_states.shape[-1]
            if n_new >= k_sz:
                self._slot.conv_states = conv_states[..., -k_sz:].clone()
            else:
                rolled = self._slot.conv_states.roll(shifts=-n_new, dims=-1)
                rolled[..., -n_new:] = conv_states
                self._slot.conv_states = rolled
        return self._slot.conv_states

    def update_recurrent_state(self, recurrent_states: torch.Tensor, layer_idx: int) -> torch.Tensor:
        self._slot.recurrent_states = recurrent_states.clone()
        self._slot.has_prev = True
        return self._slot.recurrent_states


def is_gated_deltanet_module(mod: nn.Module) -> bool:
    """Detect both clean-room `MiniGatedDeltaNetLayer` and HF `Qwen3_5GatedDeltaNet` modules."""
    if isinstance(mod, Photon2RecurrentProxy):
        return False
    if hasattr(mod, "forward_chunk_with_state") and callable(getattr(mod, "forward_chunk_with_state")):
        return True
    cls_name = mod.__class__.__name__.lower()
    if "deltanet" in cls_name and hasattr(mod, "in_proj_qkv") and hasattr(mod, "conv1d"):
        return True
    return False


class MiniGatedDeltaNetLayer(nn.Module):
    """Clean-room frozen Gated DeltaNet layer with causal short-conv + exact seekable state.

    Recurrence per token t:
      x_conv_t = SiLU(CausalConv1d_K(W_qkv h_t)) -> (q_t, k_t, v_t) with L2-normed q_t, k_t
      alpha_t  = exp(-exp(A_log) * softplus(a_t + dt_bias)) in (0, 1)
      beta_t   = sigmoid(b_t) in (0, 1)
      S_t      = alpha_t * S_{t-1} * (I - beta_t k_t k_t^T) + beta_t k_t v_t^T
      o_t      = out_proj(RMSNorm(S_t^T q_t) * SiLU(z_t))
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int = 4,
        head_dim: int = 16,
        conv_kernel_size: int = 4,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.head_dim = int(head_dim)
        self.conv_kernel_size = int(conv_kernel_size)
        self.key_dim = self.n_heads * self.head_dim
        self.conv_dim = self.key_dim * 3

        self.in_proj_qkv = nn.Linear(self.d_model, self.conv_dim, bias=False)
        self.in_proj_z = nn.Linear(self.d_model, self.key_dim, bias=False)
        self.in_proj_a = nn.Linear(self.d_model, self.n_heads, bias=False)
        self.in_proj_b = nn.Linear(self.d_model, self.n_heads, bias=False)
        self.conv1d = nn.Conv1d(
            in_channels=self.conv_dim,
            out_channels=self.conv_dim,
            kernel_size=self.conv_kernel_size,
            groups=self.conv_dim,
            padding=self.conv_kernel_size - 1,
            bias=False,
        )
        self.A_log = nn.Parameter(torch.zeros(self.n_heads))
        self.dt_bias = nn.Parameter(torch.ones(self.n_heads) * 0.5)
        self.head_norm = nn.RMSNorm(self.head_dim, eps=1e-6)
        self.out_proj = nn.Linear(self.key_dim, self.d_model, bias=False)

    def forward_chunk_with_state(
        self,
        hidden_states: torch.Tensor,
        *,
        initial_conv_state: torch.Tensor | None = None,
        initial_recurrent_state: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Exact stateful Gated DeltaNet forward returning `(output, final_conv_state, final_S)`."""
        bsz, seq_len, _ = hidden_states.shape
        device = hidden_states.device
        dtype = hidden_states.dtype

        qkv_raw = self.in_proj_qkv(hidden_states).transpose(1, 2)  # (B, conv_dim, T)
        if initial_conv_state is not None:
            conv_in = torch.cat([initial_conv_state.to(device=device, dtype=dtype), qkv_raw], dim=-1)
        else:
            conv_in = qkv_raw

        # Save exact last `K` pre-conv inputs as the new conv ring buffer
        if conv_in.shape[-1] >= self.conv_kernel_size:
            next_conv_state = conv_in[..., -self.conv_kernel_size :].detach().clone()
        else:
            next_conv_state = F.pad(conv_in, (self.conv_kernel_size - conv_in.shape[-1], 0)).detach().clone()

        conv_out = F.silu(self.conv1d(conv_in)[..., : conv_in.shape[-1]])
        if initial_conv_state is not None:
            conv_out = conv_out[..., -seq_len:]
        conv_out = conv_out.transpose(1, 2)  # (B, T, 3 * key_dim)

        q, k, v = torch.split(conv_out, [self.key_dim, self.key_dim, self.key_dim], dim=-1)
        q = F.normalize(q.view(bsz, seq_len, self.n_heads, self.head_dim).float(), dim=-1, eps=1e-6)
        k = F.normalize(k.view(bsz, seq_len, self.n_heads, self.head_dim).float(), dim=-1, eps=1e-6)
        v = v.view(bsz, seq_len, self.n_heads, self.head_dim).float()

        z = self.in_proj_z(hidden_states).view(bsz, seq_len, self.n_heads, self.head_dim).float()
        beta = torch.sigmoid(self.in_proj_b(hidden_states).float())  # (B, T, H)
        decay = torch.exp(
            -torch.exp(self.A_log.float()) * F.softplus(self.in_proj_a(hidden_states).float() + self.dt_bias.float())
        )  # (B, T, H)

        if initial_recurrent_state is not None:
            state = initial_recurrent_state.to(device=device, dtype=torch.float32).clone()
        else:
            state = torch.zeros(
                (bsz, self.n_heads, self.head_dim, self.head_dim),
                device=device,
                dtype=torch.float32,
            )

        scale = 1.0 / math.sqrt(float(self.head_dim))
        outs: list[torch.Tensor] = []
        for t in range(seq_len):
            qt = q[:, t] * scale  # (B, H, D)
            kt = k[:, t]  # (B, H, D)
            vt = v[:, t]  # (B, H, D)
            bt = beta[:, t].unsqueeze(-1)  # (B, H, 1)
            at = decay[:, t].unsqueeze(-1).unsqueeze(-1)  # (B, H, 1, 1)

            state = state * at
            pred_v = torch.einsum("bhkd,bhk->bhd", state, kt)
            delta = (vt - pred_v) * bt
            state = state + torch.einsum("bhk,bhd->bhkd", kt, delta)
            ot = torch.einsum("bhkd,bhk->bhd", state, qt)
            outs.append(ot)

        core = torch.stack(outs, dim=1)  # (B, T, H, D)
        normed = self.head_norm(core.to(dtype)) * F.silu(z.to(dtype))
        merged = normed.reshape(bsz, seq_len, self.key_dim)
        return self.out_proj(merged), next_conv_state, state.detach().clone()

    def forward(self, hidden_states: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        out, _, _ = self.forward_chunk_with_state(hidden_states)
        return out


class MiniHybridDeltaNetTransformer(nn.Module):
    """Clean-room 3:1 Gated DeltaNet + Global GQA hybrid Transformer (Qwen3.5 topology)."""

    def __init__(
        self,
        *,
        vocab_size: int = 1024,
        d_model: int = 64,
        n_heads: int = 4,
        n_kv_heads: int = 2,
        n_deltanet_layers: int = 3,
    ) -> None:
        super().__init__()
        from .torch_engine import MiniGQAAttention

        self.vocab_size = int(vocab_size)
        self.d_model = int(d_model)
        self.head_dim = d_model // n_heads
        self.embed = nn.Embedding(vocab_size, d_model)
        self.blocks = nn.ModuleList()
        for _ in range(n_deltanet_layers):
            self.blocks.append(
                nn.ModuleDict(
                    {
                        "norm1": nn.RMSNorm(d_model),
                        "mixer": MiniGatedDeltaNetLayer(d_model, n_heads=n_heads, head_dim=self.head_dim),
                        "norm2": nn.RMSNorm(d_model),
                        "mlp": nn.Sequential(
                            nn.Linear(d_model, d_model * 2, bias=False),
                            nn.SiLU(),
                            nn.Linear(d_model * 2, d_model, bias=False),
                        ),
                    }
                )
            )
        self.blocks.append(
            nn.ModuleDict(
                {
                    "norm1": nn.RMSNorm(d_model),
                    "mixer": MiniGQAAttention(d_model, n_heads, n_kv_heads),
                    "norm2": nn.RMSNorm(d_model),
                    "mlp": nn.Sequential(
                        nn.Linear(d_model, d_model * 2, bias=False),
                        nn.SiLU(),
                        nn.Linear(d_model * 2, d_model, bias=False),
                    ),
                }
            )
        )
        self.norm = nn.RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(
        self,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x = self.embed(input_ids % self.vocab_size)
        for blk in self.blocks:
            h = blk["norm1"](x)
            mixer = blk["mixer"]
            if isinstance(mixer, (MiniGatedDeltaNetLayer, Photon2RecurrentProxy)):
                x = x + mixer(h)
            else:
                x = x + mixer(h, position_ids=position_ids)
            x = x + blk["mlp"](blk["norm2"](x))
        return self.lm_head(self.norm(x))


class Photon2RecurrentProxy(nn.Module):
    """Non-destructive wrapper capturing & restoring exact DeltaNet `(conv, recurrent)` states."""

    def __init__(
        self,
        wrapped: nn.Module,
        *,
        rec_idx: int,
        ctx_provider: Callable[[], Any],
    ) -> None:
        super().__init__()
        self.wrapped = wrapped
        self.rec_idx = int(rec_idx)
        self._ctx_provider = ctx_provider
        self._hf_layer_idx = int(getattr(wrapped, "layer_idx", rec_idx))
        self._is_custom_deltanet = hasattr(wrapped, "forward_chunk_with_state")

    def _run_segment(
        self,
        seg_hidden: torch.Tensor,
        conv_state: torch.Tensor | None,
        rec_state: torch.Tensor | None,
        kwargs: dict[str, Any],
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        if self._is_custom_deltanet:
            return self.wrapped.forward_chunk_with_state(
                seg_hidden,
                initial_conv_state=conv_state,
                initial_recurrent_state=rec_state,
            )
        # Real HuggingFace `Qwen3_5GatedDeltaNet` / `Qwen3NextGatedDeltaNet` path
        mini_cache = _SingleLayerDeltaCache(
            self._hf_layer_idx,
            conv_state=conv_state,
            recurrent_state=rec_state,
        )
        fwd_kwargs = dict(kwargs)
        fwd_kwargs.pop("cache_params", None)
        fwd_kwargs.pop("attention_mask", None)
        out = self.wrapped(seg_hidden, cache_params=mini_cache, attention_mask=None, **fwd_kwargs)
        slot = mini_cache.layers[self._hf_layer_idx]
        return out, slot.conv_states, slot.recurrent_states

    def forward(
        self,
        hidden_states: torch.Tensor,
        cache_params: Any = None,
        attention_mask: torch.Tensor | None = None,
        *args: Any,
        **kwargs: Any,
    ) -> torch.Tensor:
        ctx = self._ctx_provider()
        if ctx is None:
            if cache_params is not None or attention_mask is not None:
                return self.wrapped(
                    hidden_states,
                    cache_params=cache_params,
                    attention_mask=attention_mask,
                    *args,
                    **kwargs,
                )
            return self.wrapped(hidden_states, *args, **kwargs)

        bsz, seq_len, _ = hidden_states.shape
        ctx.forward_calls += 1
        ctx.total_q_tokens_projected += seq_len

        cur_pair = ctx.recurrent_state_by_layer.get(self.rec_idx)
        cur_conv: torch.Tensor | None = cur_pair[0] if cur_pair is not None else None
        cur_rec: torch.Tensor | None = cur_pair[1] if cur_pair is not None else None

        # Step through block-aligned segments when capturing seekable milestones so every
        # committed block boundary receives an EXACT `(conv_state, recurrent_state)` snapshot!
        boundaries: Sequence[int] = getattr(ctx, "recurrent_milestone_rel_ends", ())
        valid_cuts = sorted({int(b) for b in boundaries if 0 < int(b) <= seq_len})

        if ctx.capture_kv and valid_cuts:
            seg_outs: list[torch.Tensor] = []
            prev = 0
            for cut in valid_cuts:
                seg_out, cur_conv, cur_rec = self._run_segment(
                    hidden_states[:, prev:cut, :], cur_conv, cur_rec, kwargs
                )
                seg_outs.append(seg_out)
                if cur_rec is not None:
                    abs_tok = int(ctx.position_offset) + cut
                    ctx.captured_recurrent_milestones.setdefault(abs_tok, {})[self.rec_idx] = (
                        RecurrentLayerState(
                            recurrent_state=cur_rec[0].detach().cpu().float().numpy().copy(),
                            conv_state=(
                                cur_conv[0].detach().cpu().float().numpy().copy()
                                if cur_conv is not None
                                else None
                            ),
                        )
                    )
                prev = cut
            if prev < seq_len:
                seg_out, cur_conv, cur_rec = self._run_segment(
                    hidden_states[:, prev:seq_len, :], cur_conv, cur_rec, kwargs
                )
                seg_outs.append(seg_out)
            out = seg_outs[0] if len(seg_outs) == 1 else torch.cat(seg_outs, dim=1)
        else:
            out, cur_conv, cur_rec = self._run_segment(hidden_states, cur_conv, cur_rec, kwargs)

        if ctx.use_active_kv_cache or ctx.use_recurrent_state_cache:
            ctx.recurrent_state_by_layer[self.rec_idx] = (cur_conv, cur_rec)
        return out
