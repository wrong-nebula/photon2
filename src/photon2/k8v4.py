"""Asymmetric k8v4 KV Quantization, Pre-RoPE Rotary Transforms, and NVMe SSD Cold Store.

Implements Tier 2 of IPC-PHOTON v1:
- Keys quantized in per-group symmetric INT8 (preserving attention dot-product & RoPE phase).
- Values quantized in per-group symmetric packed INT4 (2 values/byte, ~2.46x compression vs BF16).
- Optional Pre-RoPE storage so cached document blocks can be re-rotated to any target offset.
- Content-addressed NVMe SSD Cold Store with bounded byte LRU, TTL expiration (default 12h),
  optional AES-256-GCM authenticated encryption at rest, and strict ZDR (RAM-only) mode.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from functools import lru_cache
import hashlib
import json
import math
import os
from pathlib import Path
import struct
import threading
import time
from typing import Sequence

try:
    import fcntl as _fcntl
except Exception:  # pragma: no cover (Windows)
    _fcntl = None  # type: ignore[assignment]

import numpy as np

from .types import RoPELayout

try:
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM

    _HAS_CRYPTO = True
except Exception:  # pragma: no cover
    AESGCM = None  # type: ignore[assignment]
    _HAS_CRYPTO = False

_MAGIC = b"P2K8V4\x01\x00"
_MAGIC_V2 = b"P2K8V4\x02\x00"

FWHT_DEFAULT_SEED: int = 0x5032465748540001
VALID_KV_CODECS: tuple[str, ...] = (
    "k8v4",
    "k8v4_fwht_v",
    "k4v4_fwht_lut",
    "k4v4_kvlinc",
)
_CODEC_TO_ID: dict[str, int] = {name: idx for idx, name in enumerate(VALID_KV_CODECS)}
_ID_TO_CODEC: dict[int, str] = {idx: name for idx, name in enumerate(VALID_KV_CODECS)}

# Exact analytical 16-level N(0, 1) Lloyd-Max quantizer (SNR = 20.222 dB, MSE = 0.009501).
_LUT4_CENTROIDS = np.array(
    [
        -2.7325896,
        -2.0690172,
        -1.6180464,
        -1.2562312,
        -0.9423405,
        -0.6567591,
        -0.3880483,
        -0.1283950,
        0.1283950,
        0.3880483,
        0.6567591,
        0.9423405,
        1.2562312,
        1.6180464,
        2.0690172,
        2.7325896,
    ],
    dtype=np.float32,
)
_LUT4_THRESHOLDS = np.array(
    [
        -2.4008034,
        -1.8435318,
        -1.4371388,
        -1.0992858,
        -0.7995498,
        -0.5224037,
        -0.2582217,
        0.0000000,
        0.2582217,
        0.5224037,
        0.7995498,
        1.0992858,
        1.4371388,
        1.8435318,
        2.4008034,
    ],
    dtype=np.float32,
)


def _splitmix64_py(z: int) -> int:
    mask = 0xFFFFFFFFFFFFFFFF
    z = (z + 0x9E3779B97F4A7C15) & mask
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & mask
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & mask
    return (z ^ (z >> 31)) & mask


@lru_cache(maxsize=64)
def _fwht_signs(dim: int, seed: int = FWHT_DEFAULT_SEED) -> np.ndarray:
    """Cached deterministic +-1 Rademacher sign vector matching C11 `p2_fill_fwht_signs`."""
    mask = 0xFFFFFFFFFFFFFFFF
    signs = np.empty(dim, dtype=np.float32)
    for j in range(dim):
        r = _splitmix64_py((seed + j) & mask)
        signs[j] = 1.0 if (r & 1) == 0 else -1.0
    signs.setflags(write=False)
    return signs


def _fwht_butterfly_numpy(arr: np.ndarray, block_size: int) -> np.ndarray:
    """Orthogonal normalized Sylvester Walsh-Hadamard transform along the last dim."""
    orig_shape = arr.shape
    dim = orig_shape[-1]
    n_blocks = dim // block_size
    u = arr.reshape(-1, n_blocks, block_size).astype(np.float32, copy=True)
    h = 1
    while h < block_size:
        u = u.reshape(-1, n_blocks, block_size // (2 * h), 2, h)
        a = u[..., 0, :]
        c = u[..., 1, :]
        u = np.concatenate([a + c, a - c], axis=-1).reshape(-1, n_blocks, block_size)
        h *= 2
    u *= np.float32(1.0 / math.sqrt(block_size))
    return u.reshape(orig_shape)


def fwht_signed_forward(
    x: np.ndarray,
    *,
    seed: int = FWHT_DEFAULT_SEED,
    use_native: bool = True,
) -> np.ndarray:
    """Orthogonal Signed Walsh-Hadamard pre-rotation `y = H_B (s * x)` along the last axis.

    For power-of-2 `D` (32, 64, 128, 256), `B = D`. For non-power-of-2 even `D` (e.g. 96),
    applies block-diagonal orthogonal FWHT on the largest power-of-2 divisor `B = D & -D`.
    """
    arr = np.asarray(x, dtype=np.float32)
    if arr.ndim == 0:
        raise ValueError("fwht_signed_forward requires at least 1D input")
    dim = int(arr.shape[-1])
    if dim == 0:
        return arr.copy()
    if use_native:
        from . import native as _native

        if _native.native_codec_v2_available():
            return _native.native_fwht_signed(arr, seed=seed, inverse=False)
    block_size = dim & -dim
    if block_size < 2:
        return arr.copy()
    signs = _fwht_signs(dim, int(seed))
    return _fwht_butterfly_numpy(arr * signs, block_size)


def fwht_signed_inverse(
    y: np.ndarray,
    *,
    seed: int = FWHT_DEFAULT_SEED,
    use_native: bool = True,
) -> np.ndarray:
    """Exact inverse of `fwht_signed_forward`: `x = s * (H_B y)`."""
    arr = np.asarray(y, dtype=np.float32)
    if arr.ndim == 0:
        raise ValueError("fwht_signed_inverse requires at least 1D input")
    dim = int(arr.shape[-1])
    if dim == 0:
        return arr.copy()
    if use_native:
        from . import native as _native

        if _native.native_codec_v2_available():
            return _native.native_fwht_signed(arr, seed=seed, inverse=True)
    block_size = dim & -dim
    if block_size < 2:
        return arr.copy()
    signs = _fwht_signs(dim, int(seed))
    return _fwht_butterfly_numpy(arr, block_size) * signs


def _quantize_fwht_lut4_numpy(
    x: np.ndarray, *, seed: int = FWHT_DEFAULT_SEED
) -> tuple[np.ndarray, np.ndarray]:
    """Signed-FWHT + 4-bit N(0,1) Lloyd-Max LUT quantization in pure NumPy."""
    d = x.shape[-1]
    prefix = x.shape[:-1]
    rot = fwht_signed_forward(x, seed=seed, use_native=False)
    rms = np.sqrt(np.mean(rot.astype(np.float64) ** 2, axis=-1, keepdims=True)).astype(np.float32)
    zero_mask = rms < 1e-7
    rms_clamped = np.where(zero_mask, 0.0, np.clip(rms, 0.0, 65504.0))
    rms_f16 = rms_clamped.astype(np.float16)
    rms_q = rms_f16.astype(np.float32)
    inv_rms = np.where(rms_q > 0.0, 1.0 / np.where(rms_q > 0.0, rms_q, 1.0), 0.0)

    y_norm = rot * inv_rms
    idx = np.searchsorted(_LUT4_THRESHOLDS, y_norm, side="right").astype(np.uint8)
    idx = np.where(zero_mask, np.uint8(0), idx)
    flat = idx.reshape(*prefix, d // 2, 2)
    packed = (flat[..., 0] & 0x0F) | ((flat[..., 1] & 0x0F) << 4)
    return np.ascontiguousarray(packed), np.ascontiguousarray(rms_f16[..., None])


def _dequantize_fwht_lut4_numpy(
    packed: np.ndarray,
    rms_scale: np.ndarray,
    orig_shape: tuple[int, ...],
    *,
    seed: int = FWHT_DEFAULT_SEED,
) -> np.ndarray:
    """Dequantize 4-bit N(0,1) Lloyd-Max LUT + inverse Signed-FWHT in pure NumPy."""
    lo = (packed & 0x0F).astype(np.intp)
    hi = ((packed >> 4) & 0x0F).astype(np.intp)
    unpacked = np.stack([_LUT4_CENTROIDS[lo], _LUT4_CENTROIDS[hi]], axis=-1).reshape(orig_shape)
    rms = rms_scale.astype(np.float32).reshape(*orig_shape[:-1], 1)
    y_hat = unpacked * rms
    # Preserve exact zeros when rms == 0
    return np.where(rms == 0.0, 0.0, fwht_signed_inverse(y_hat, seed=seed, use_native=False))


def _quantize_k4_per_channel_numpy(k: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """KVLinC-style per-channel asymmetric 4-bit Key quantization along sequence axis (no Hadamard)."""
    if k.ndim < 2:
        raise ValueError(f"k4v4_kvlinc requires at least 2D (..., T, D) tensors, got {k.shape}")
    d = k.shape[-1]
    prefix = k.shape[:-1]
    batch = k.shape[:-2]

    k_min_raw = np.min(k, axis=-2, keepdims=True)
    k_max_raw = np.max(k, axis=-2, keepdims=True)
    min_f16 = np.clip(k_min_raw, -65504.0, 65504.0).astype(np.float16)
    min_f32 = min_f16.astype(np.float32)

    span = np.maximum(k_max_raw - min_f32, 0.0)
    tiny_span = span < 1e-7
    sc_f32 = np.where(tiny_span, 0.0, np.clip(span / 15.0, 1e-6, 65504.0))
    sc_f16 = sc_f32.astype(np.float16)
    sc_q = sc_f16.astype(np.float32)
    inv_sc = np.where(sc_q > 0.0, 1.0 / np.where(sc_q > 0.0, sc_q, 1.0), 0.0)

    q_u4 = np.clip(np.rint((k - min_f32) * inv_sc), 0, 15).astype(np.uint8)
    flat = q_u4.reshape(*prefix, d // 2, 2)
    packed = (flat[..., 0] & 0x0F) | ((flat[..., 1] & 0x0F) << 4)
    params = np.concatenate([sc_f16, min_f16], axis=-2).reshape(*batch, 2, d)
    return np.ascontiguousarray(packed), np.ascontiguousarray(params)


def _dequantize_k4_per_channel_numpy(
    packed: np.ndarray, params: np.ndarray, orig_shape: tuple[int, ...]
) -> np.ndarray:
    """Dequantize KVLinC-style per-channel asymmetric 4-bit Keys in pure NumPy."""
    lo = (packed & 0x0F).astype(np.float32)
    hi = ((packed >> 4) & 0x0F).astype(np.float32)
    unpacked = np.stack([lo, hi], axis=-1).reshape(orig_shape)
    sc = params[..., 0:1, :].astype(np.float32)
    mn = params[..., 1:2, :].astype(np.float32)
    return mn + unpacked * sc


@dataclass(frozen=True)
class K8V4Block:
    """Compact quantized Tier 2 KV block (`k8v4`, `k8v4_fwht_v`, `k4v4_fwht_lut`, `k4v4_kvlinc`)."""

    k_q: np.ndarray            # int8 (..., T, D) for k8v4*; uint8 (..., T, D // 2) for k4v4*
    k_scale: np.ndarray        # float16: (..., T, n_groups, 1) | (..., T, 1, 1) | (..., 2, D)
    v_q: np.ndarray            # uint8 packed int4/LUT, shape (..., T, D // 2)
    v_scale: np.ndarray        # float16: (..., T, n_groups, 1) | (..., T, 1, 1)
    group_size: int
    orig_shape: tuple[int, ...]
    rope_layout: RoPELayout = RoPELayout.POST_ROPE
    codec: str = "k8v4"

    @property
    def nbytes(self) -> int:
        return int(
            self.k_q.nbytes + self.k_scale.nbytes + self.v_q.nbytes + self.v_scale.nbytes
        )

    @property
    def bf16_equiv_bytes(self) -> int:
        elems = 1
        for dim in self.orig_shape:
            elems *= int(dim)
        return elems * 2 * 2  # K + V at 2 bytes each

    @property
    def compression_ratio(self) -> float:
        return self.bf16_equiv_bytes / float(max(1, self.nbytes))

    def to_bytes(self) -> bytes:
        """Serialize to compact deterministic binary format (v1 for `k8v4`, v2 for extended codecs)."""
        if self.codec not in _CODEC_TO_ID:
            raise ValueError(f"Unsupported KV codec: {self.codec!r}")
        ndim = len(self.orig_shape)
        rope_id = {
            RoPELayout.POST_ROPE: 0,
            RoPELayout.PRE_ROPE: 1,
            RoPELayout.NOPE: 2,
        }[self.rope_layout]
        if self.codec == "k8v4":
            header = bytearray(_MAGIC)
            header.extend(struct.pack("<HBB", self.group_size, rope_id, ndim))
        else:
            header = bytearray(_MAGIC_V2)
            header.extend(
                struct.pack("<HBBB", self.group_size, rope_id, _CODEC_TO_ID[self.codec], ndim)
            )
        for dim in self.orig_shape:
            header.extend(struct.pack("<I", int(dim)))
        parts = [
            np.ascontiguousarray(self.k_q).tobytes(),
            np.ascontiguousarray(self.k_scale).tobytes(),
            np.ascontiguousarray(self.v_q).tobytes(),
            np.ascontiguousarray(self.v_scale).tobytes(),
        ]
        for p in parts:
            header.extend(struct.pack("<I", len(p)))
        for p in parts:
            header.extend(p)
        return bytes(header)

    @classmethod
    def from_bytes(cls, data: bytes) -> K8V4Block:
        """Deserialize from compact v1 or v2 binary format with structural integrity checks."""
        if len(data) < len(_MAGIC) + 4:
            raise ValueError("Invalid K8V4Block magic header")
        magic = data[: len(_MAGIC)]
        pos = len(_MAGIC)
        if magic == _MAGIC:
            group_size, rope_id, ndim = struct.unpack_from("<HBB", data, pos)
            pos += 4
            codec = "k8v4"
        elif magic == _MAGIC_V2:
            if len(data) < len(_MAGIC_V2) + 5:
                raise ValueError("Invalid K8V4Block v2 header length")
            group_size, rope_id, codec_id, ndim = struct.unpack_from("<HBBB", data, pos)
            pos += 5
            if codec_id not in _ID_TO_CODEC:
                raise ValueError(f"Unknown K8V4Block codec id: {codec_id}")
            codec = _ID_TO_CODEC[codec_id]
        else:
            raise ValueError("Invalid K8V4Block magic header")

        orig_shape = struct.unpack_from(f"<{ndim}I", data, pos)
        pos += 4 * ndim
        lengths = struct.unpack_from("<4I", data, pos)
        pos += 16
        blobs: list[bytes] = []
        for length in lengths:
            blobs.append(data[pos : pos + length])
            pos += length
        if pos != len(data):
            raise ValueError("Corrupted K8V4Block payload length")

        d = orig_shape[-1]
        prefix_shape = orig_shape[:-1]
        batch_shape = orig_shape[:-2]

        if codec == "k8v4":
            n_groups = d // group_size
            k_q = np.frombuffer(blobs[0], dtype=np.int8).reshape(orig_shape).copy()
            k_scale = (
                np.frombuffer(blobs[1], dtype=np.float16)
                .reshape((*prefix_shape, n_groups, 1))
                .copy()
            )
            v_q = (
                np.frombuffer(blobs[2], dtype=np.uint8)
                .reshape((*prefix_shape, d // 2))
                .copy()
            )
            v_scale = (
                np.frombuffer(blobs[3], dtype=np.float16)
                .reshape((*prefix_shape, n_groups, 1))
                .copy()
            )
        elif codec == "k8v4_fwht_v":
            n_groups = d // group_size
            k_q = np.frombuffer(blobs[0], dtype=np.int8).reshape(orig_shape).copy()
            k_scale = (
                np.frombuffer(blobs[1], dtype=np.float16)
                .reshape((*prefix_shape, n_groups, 1))
                .copy()
            )
            v_q = (
                np.frombuffer(blobs[2], dtype=np.uint8)
                .reshape((*prefix_shape, d // 2))
                .copy()
            )
            v_scale = (
                np.frombuffer(blobs[3], dtype=np.float16)
                .reshape((*prefix_shape, 1, 1))
                .copy()
            )
        elif codec == "k4v4_fwht_lut":
            k_q = (
                np.frombuffer(blobs[0], dtype=np.uint8)
                .reshape((*prefix_shape, d // 2))
                .copy()
            )
            k_scale = (
                np.frombuffer(blobs[1], dtype=np.float16)
                .reshape((*prefix_shape, 1, 1))
                .copy()
            )
            v_q = (
                np.frombuffer(blobs[2], dtype=np.uint8)
                .reshape((*prefix_shape, d // 2))
                .copy()
            )
            v_scale = (
                np.frombuffer(blobs[3], dtype=np.float16)
                .reshape((*prefix_shape, 1, 1))
                .copy()
            )
        else:  # codec == "k4v4_kvlinc"
            k_q = (
                np.frombuffer(blobs[0], dtype=np.uint8)
                .reshape((*prefix_shape, d // 2))
                .copy()
            )
            k_scale = (
                np.frombuffer(blobs[1], dtype=np.float16)
                .reshape((*batch_shape, 2, d))
                .copy()
            )
            v_q = (
                np.frombuffer(blobs[2], dtype=np.uint8)
                .reshape((*prefix_shape, d // 2))
                .copy()
            )
            v_scale = (
                np.frombuffer(blobs[3], dtype=np.float16)
                .reshape((*prefix_shape, 1, 1))
                .copy()
            )

        rope_layout = {
            0: RoPELayout.POST_ROPE,
            1: RoPELayout.PRE_ROPE,
            2: RoPELayout.NOPE,
        }[rope_id]
        return cls(
            k_q=k_q,
            k_scale=k_scale,
            v_q=v_q,
            v_scale=v_scale,
            group_size=group_size,
            orig_shape=orig_shape,
            rope_layout=rope_layout,
            codec=codec,
        )


def apply_rope(
    x: np.ndarray,
    positions: np.ndarray | Sequence[int],
    *,
    theta_base: float = 10000.0,
) -> np.ndarray:
    """Apply standard rotary position embeddings along the last dimension of `(..., T, D)`.

    Supports negative positions to invert RoPE cleanly.
    """
    arr = np.asarray(x, dtype=np.float32)
    d = arr.shape[-1]
    if d % 2 != 0:
        raise ValueError(f"RoPE requires even head_dim, got {d}")
    pos = np.asarray(positions, dtype=np.float32)
    if pos.ndim != 1 or pos.shape[0] != arr.shape[-2]:
        raise ValueError(f"positions length {pos.shape} must match seq dim {arr.shape[-2]}")

    half = d // 2
    inv_freq = 1.0 / (theta_base ** (np.arange(0, half, dtype=np.float64) * 2.0 / d))
    angles = np.outer(pos.astype(np.float64), inv_freq)  # (T, D/2) in float64 for 1M phase accuracy
    cos = np.cos(angles).astype(np.float32)
    sin = np.sin(angles).astype(np.float32)

    x_even = arr[..., 0::2]
    x_odd = arr[..., 1::2]
    out = np.empty_like(arr)
    out[..., 0::2] = x_even * cos - x_odd * sin
    out[..., 1::2] = x_even * sin + x_odd * cos
    return out


def _effective_group_size(head_dim: int, group_size: int) -> int:
    g = min(int(group_size), int(head_dim))
    while head_dim % g != 0 and g > 2:
        g //= 2
    if head_dim % g != 0:
        return head_dim
    return g


def quantize_k8v4(
    k: np.ndarray,
    v: np.ndarray,
    *,
    group_size: int = 32,
    rope_layout: RoPELayout = RoPELayout.POST_ROPE,
    codec: str = "k8v4",
    use_native: bool = True,
) -> K8V4Block:
    """Quantize `(..., T, D)` KV arrays using one of the supported Tier 2 codecs:

    - `"k8v4"`          : Per-group symmetric INT8 K + per-group packed INT4 V (2.46x vs BF16).
    - `"k8v4_fwht_v"`   : Per-group symmetric INT8 K + Signed-FWHT 4-bit Lloyd-Max LUT V (2.53x).
    - `"k4v4_fwht_lut"` : Signed-FWHT 4-bit Lloyd-Max LUT K & V (TurboQuant-style, 3.88x).
    - `"k4v4_kvlinc"`   : Per-channel asymmetric 4-bit K (no Hadamard) + FWHT-LUT V (~3.7x-3.8x).
    """
    if codec not in _CODEC_TO_ID:
        raise ValueError(f"Unsupported kv codec {codec!r}; expected one of {VALID_KV_CODECS}")
    k_f = np.asarray(k, dtype=np.float32)
    v_f = np.asarray(v, dtype=np.float32)
    if k_f.shape != v_f.shape:
        raise ValueError(f"K/V shape mismatch: {k_f.shape} vs {v_f.shape}")
    if use_native and k_f.ndim == 3:
        from . import native as _native

        can_native = (
            _native.native_available()
            if codec == "k8v4"
            else _native.native_codec_v2_available()
        )
        if can_native:
            return _native.native_quantize_k8v4(
                k_f, v_f, group_size=group_size, rope_layout=rope_layout, codec=codec
            )
    d = k_f.shape[-1]
    if d % 2 != 0:
        raise ValueError(f"head_dim must be even for packed INT4, got {d}")

    g = _effective_group_size(d, group_size)
    n_groups = d // g
    prefix = k_f.shape[:-1]

    if codec in ("k8v4", "k8v4_fwht_v"):
        # Symmetric INT8 keys
        kg = k_f.reshape(*prefix, n_groups, g)
        k_amax = np.max(np.abs(kg), axis=-1, keepdims=True)
        k_scale = np.clip(k_amax / 127.0, 1e-6, 65504.0).astype(np.float16)
        k_q = np.clip(np.rint(kg / k_scale.astype(np.float32)), -127, 127).astype(np.int8)
        k_q = k_q.reshape(k_f.shape)

        if codec == "k8v4":
            # Symmetric INT4 values in [-7, +7] -> offset +8 into [1, 15], packed 2 per byte
            vg = v_f.reshape(*prefix, n_groups, g)
            v_amax = np.max(np.abs(vg), axis=-1, keepdims=True)
            v_scale = np.clip(v_amax / 7.0, 1e-6, 65504.0).astype(np.float16)
            v_u4 = (
                np.clip(np.rint(vg / v_scale.astype(np.float32)), -7, 7).astype(np.int16) + 8
            ).astype(np.uint8)
            v_flat = v_u4.reshape(*prefix, d // 2, 2)
            v_packed = (v_flat[..., 0] & 0x0F) | ((v_flat[..., 1] & 0x0F) << 4)
        else:
            v_packed, v_scale = _quantize_fwht_lut4_numpy(v_f)
    elif codec == "k4v4_fwht_lut":
        k_q, k_scale = _quantize_fwht_lut4_numpy(k_f)
        v_packed, v_scale = _quantize_fwht_lut4_numpy(v_f)
    else:  # codec == "k4v4_kvlinc"
        k_q, k_scale = _quantize_k4_per_channel_numpy(k_f)
        v_packed, v_scale = _quantize_fwht_lut4_numpy(v_f)

    return K8V4Block(
        k_q=np.ascontiguousarray(k_q),
        k_scale=np.ascontiguousarray(k_scale),
        v_q=np.ascontiguousarray(v_packed),
        v_scale=np.ascontiguousarray(v_scale),
        group_size=g,
        orig_shape=tuple(int(x) for x in k_f.shape),
        rope_layout=rope_layout,
        codec=codec,
    )


def dequantize_k8v4(
    block: K8V4Block,
    *,
    target_position_offset: int | None = None,
    theta_base: float = 10000.0,
    use_native: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Dequantize a `K8V4Block` back to float32 K/V.

    If the block was stored `PRE_ROPE` and `target_position_offset` is provided,
    rotates the restored Keys to `[offset, ..., offset + T - 1]` on the fly—enabling
    position-independent document cache reuse across all codecs (for FWHT codecs,
    inverse FWHT is applied BEFORE RoPE restoration).
    """
    codec = block.codec
    if codec not in _CODEC_TO_ID:
        raise ValueError(f"Unsupported kv codec {codec!r}")
    if use_native and len(block.orig_shape) == 3:
        from . import native as _native

        can_native = (
            _native.native_available()
            if codec == "k8v4"
            else _native.native_codec_v2_available()
        )
        if can_native:
            return _native.native_dequantize_k8v4(
                block,
                target_position_offset=target_position_offset,
                theta_base=theta_base,
            )
    prefix = block.orig_shape[:-1]
    d = block.orig_shape[-1]

    if codec in ("k8v4", "k8v4_fwht_v"):
        n_groups = d // block.group_size
        kg = block.k_q.astype(np.float32).reshape(*prefix, n_groups, block.group_size)
        k = (kg * block.k_scale.astype(np.float32)).reshape(block.orig_shape)
        if codec == "k8v4":
            lo = (block.v_q & 0x0F).astype(np.int16) - 8
            hi = ((block.v_q >> 4) & 0x0F).astype(np.int16) - 8
            unpacked = np.stack([lo, hi], axis=-1).reshape(block.orig_shape)
            vg = unpacked.astype(np.float32).reshape(*prefix, n_groups, block.group_size)
            v = (vg * block.v_scale.astype(np.float32)).reshape(block.orig_shape)
        else:
            v = _dequantize_fwht_lut4_numpy(block.v_q, block.v_scale, block.orig_shape)
    elif codec == "k4v4_fwht_lut":
        k = _dequantize_fwht_lut4_numpy(block.k_q, block.k_scale, block.orig_shape)
        v = _dequantize_fwht_lut4_numpy(block.v_q, block.v_scale, block.orig_shape)
    else:  # codec == "k4v4_kvlinc"
        k = _dequantize_k4_per_channel_numpy(block.k_q, block.k_scale, block.orig_shape)
        v = _dequantize_fwht_lut4_numpy(block.v_q, block.v_scale, block.orig_shape)

    if block.rope_layout == RoPELayout.PRE_ROPE and target_position_offset is not None:
        seq_len = block.orig_shape[-2]
        positions = np.arange(
            target_position_offset, target_position_offset + seq_len, dtype=np.float32
        )
        k = apply_rope(k, positions, theta_base=theta_base)

    return k, v


def _advise_dontneed(fd: int) -> bool:
    """Hint the OS kernel not to retain cold `.k8v4` pages in host RAM page cache.

    Prevents large 32K-1M cold NVMe spills from bloating Linux page cache and causing
    cgroup OOM / PSI stalls: uses `POSIX_FADV_DONTNEED` on Linux and `F_NOCACHE` on macOS.
    """
    applied = False
    if hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED"):
        try:
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            applied = True
        except OSError:
            pass
    if _fcntl is not None and hasattr(_fcntl, "F_NOCACHE"):
        try:
            _fcntl.fcntl(fd, _fcntl.F_NOCACHE, 1)
            applied = True
        except OSError:
            pass
    return applied


def cap_omp_threads_to_cgroup(
    *,
    cgroup_cpu_max_path: str | Path = "/sys/fs/cgroup/cpu.max",
    apply_env: bool = True,
) -> int | None:
    """Read Linux cgroup v2 `cpu.max` quota and cap OpenMP / PyTorch CPU threads cleanly.

    Prevents severe OpenMP spin-barrier slowdowns when host core count exceeds the container
    CPU quota (e.g., Docker / Kubernetes / Colab VMs). Returns the detected integer quota or
    `None` if unlimited / not running under cgroup v2.
    """
    p = Path(cgroup_cpu_max_path)
    if not p.is_file():
        return None
    try:
        raw = p.read_text(encoding="utf-8").strip().split()
        if len(raw) < 2 or raw[0] == "max":
            return None
        quota = int(raw[0])
        period = int(raw[1])
        if quota <= 0 or period <= 0:
            return None
        cap = max(1, math.floor(quota / period))
    except (OSError, ValueError):
        return None

    if apply_env:
        cap_str = str(cap)
        for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
            os.environ[key] = cap_str
        import sys

        if "torch" in sys.modules:
            try:
                sys.modules["torch"].set_num_threads(cap)
            except Exception:
                pass
    return cap


@dataclass
class _DiskEntry:
    key: str
    path: Path
    size_bytes: int
    created_at: float
    last_access: float


class NVMeK8V4Store:
    """Content-addressed Tier 2 cold SSD cache for `K8V4Block` payloads.

    Mirrors Gemini 4's encrypted durable SSD tier:
    - Best-effort 12h TTL (configurable) with LRU byte budget enforcement.
    - Optional AES-256-GCM authenticated encryption bound to tenant/namespace AAD.
    - Respects Zero Data Retention (`zdr=True` disables all disk writes cleanly).
    """

    def __init__(
        self,
        cache_dir: str | Path | None,
        *,
        max_bytes: int = 8 * (1024**3),
        ttl_seconds: float = 12 * 3600.0,
        encrypt: bool = False,
        encryption_key: bytes | None = None,
        namespace: str = "default",
        zdr: bool = False,
        bypass_os_page_cache: bool = True,
    ) -> None:
        self.zdr = bool(zdr) or (cache_dir is None)
        self.cache_dir = Path(cache_dir) if (cache_dir is not None and not self.zdr) else None
        self.max_bytes = max(1, int(max_bytes))
        self.ttl_seconds = float(ttl_seconds)
        self.namespace = namespace
        self.encrypt = bool(encrypt) and not self.zdr
        self.bypass_os_page_cache = bool(bypass_os_page_cache)

        if self.encrypt:
            if not _HAS_CRYPTO:
                raise RuntimeError("cryptography package is required when encrypt=True")
            key = encryption_key if encryption_key is not None else os.urandom(32)
            if len(key) != 32:
                raise ValueError("AES-256-GCM encryption_key must be exactly 32 bytes")
            self._aesgcm = AESGCM(key)
        else:
            self._aesgcm = None

        if self.cache_dir is not None:
            self.cache_dir.mkdir(parents=True, exist_ok=True)

        self._lock = threading.RLock()
        self._entries: OrderedDict[str, _DiskEntry] = OrderedDict()
        self._used_bytes: int = 0
        self.hits: int = 0
        self.misses: int = 0
        self.writes: int = 0
        self.evictions: int = 0
        self._load_index()

    @property
    def used_bytes(self) -> int:
        return self._used_bytes

    def _index_path(self) -> Path | None:
        if self.cache_dir is None:
            return None
        return self.cache_dir / f"_ssd_index_{self.namespace}.json"

    def _save_index(self) -> None:
        idx_path = self._index_path()
        if idx_path is None or self.zdr:
            return
        payload = [
            {
                "key": e.key,
                "rel_path": str(e.path.relative_to(self.cache_dir)),
                "size_bytes": e.size_bytes,
                "created_at": e.created_at,
                "last_access": e.last_access,
            }
            for e in self._entries.values()
        ]
        tmp = idx_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload), encoding="utf-8")
        tmp.replace(idx_path)

    def _load_index(self) -> None:
        idx_path = self._index_path()
        if idx_path is None or self.zdr or not idx_path.is_file() or self.cache_dir is None:
            return
        try:
            items = json.loads(idx_path.read_text(encoding="utf-8"))
        except Exception:
            return
        now = time.time()
        for item in items:
            try:
                p = self.cache_dir / item["rel_path"]
                created_at = float(item["created_at"])
                if not p.is_file() or (now - created_at) > self.ttl_seconds:
                    continue
                sz = int(item["size_bytes"])
                if self._used_bytes + sz > self.max_bytes:
                    continue
                entry = _DiskEntry(
                    key=str(item["key"]),
                    path=p,
                    size_bytes=sz,
                    created_at=created_at,
                    last_access=float(item.get("last_access", created_at)),
                )
                self._entries[entry.key] = entry
                self._used_bytes += sz
            except Exception:
                continue

    def _entry_path(self, key: str) -> Path:
        assert self.cache_dir is not None
        safe_key = hashlib.blake2b(
            f"{self.namespace}:{key}".encode("utf-8"), digest_size=16
        ).hexdigest()
        shard = self.cache_dir / safe_key[:2]
        shard.mkdir(parents=True, exist_ok=True)
        return shard / f"{safe_key}.k8v4"

    def _aad(self, key: str) -> bytes:
        return f"photon2:{self.namespace}:{key}".encode("utf-8")

    def _evict_expired(self, now: float) -> None:
        expired = [
            k for k, entry in self._entries.items() if (now - entry.created_at) > self.ttl_seconds
        ]
        for k in expired:
            self._remove_key(k)
        if expired:
            self._save_index()

    def _remove_key(self, key: str) -> None:
        entry = self._entries.pop(key, None)
        if entry is None:
            return
        self._used_bytes -= entry.size_bytes
        self.evictions += 1
        try:
            entry.path.unlink(missing_ok=True)
        except OSError:
            pass

    def flush_index(self) -> None:
        """Persist the SSD LRU metadata index atomically to disk."""
        with self._lock:
            self._save_index()

    def put(
        self,
        key: str,
        block: K8V4Block,
        *,
        now: float | None = None,
        save_index: bool = True,
    ) -> bool:
        """Persist a `K8V4Block` to SSD (no-op returning False under ZDR mode)."""
        if self.zdr or self.cache_dir is None:
            return False
        with self._lock:
            ts = time.time() if now is None else float(now)
            self._evict_expired(ts)

            raw = block.to_bytes()
            if self._aesgcm is not None:
                nonce = os.urandom(12)
                payload = b"ENC1" + nonce + self._aesgcm.encrypt(nonce, raw, self._aad(key))
            else:
                payload = b"RAW1" + raw

            sz = len(payload)
            if sz > self.max_bytes:
                return False

            if key in self._entries:
                self._remove_key(key)
            while self._used_bytes + sz > self.max_bytes and self._entries:
                oldest_key = next(iter(self._entries))
                self._remove_key(oldest_key)

            path = self._entry_path(key)
            tmp = path.with_suffix(".tmp")
            with open(tmp, "wb") as f:
                if self.bypass_os_page_cache:
                    _advise_dontneed(f.fileno())
                f.write(payload)
                f.flush()
                if self.bypass_os_page_cache:
                    _advise_dontneed(f.fileno())
            tmp.replace(path)

            self._entries[key] = _DiskEntry(
                key=key, path=path, size_bytes=sz, created_at=ts, last_access=ts
            )
            self._used_bytes += sz
            self.writes += 1
            if save_index:
                self._save_index()
            return True

    def contains(self, key: str, *, now: float | None = None) -> bool:
        """O(1) liveness check without reading or decrypting payload bytes from disk."""
        if self.zdr or self.cache_dir is None:
            return False
        with self._lock:
            ts = time.time() if now is None else float(now)
            self._evict_expired(ts)
            entry = self._entries.get(key)
            if entry is None:
                return False
            if not entry.path.exists():
                self._remove_key(key)
                self._save_index()
                return False
            return True

    def get(self, key: str, *, now: float | None = None) -> K8V4Block | None:
        """Load and verify a `K8V4Block` from SSD, or return None on miss/expiry."""
        if self.zdr or self.cache_dir is None:
            self.misses += 1
            return None
        with self._lock:
            ts = time.time() if now is None else float(now)
            self._evict_expired(ts)

            entry = self._entries.get(key)
            if entry is None or not entry.path.exists():
                if entry is not None:
                    self._remove_key(key)
                    self._save_index()
                self.misses += 1
                return None

            # Keep hot promoted evidence blocks warm in OS page cache on read (unlike bulk cold
            # `put()` writes, which call `_advise_dontneed` to avoid page-cache bloat on 32K-1M spills).
            with open(entry.path, "rb") as f:
                payload = f.read()
            tag = payload[:4]
            if tag == b"ENC1":
                if self._aesgcm is None:
                    raise RuntimeError("Encrypted SSD entry cannot be read without encryption key")
                nonce = payload[4:16]
                raw = self._aesgcm.decrypt(nonce, payload[16:], self._aad(key))
            elif tag == b"RAW1":
                raw = payload[4:]
            else:
                raise ValueError("Corrupted NVMeK8V4Store entry framing")

            entry.last_access = ts
            self._entries.move_to_end(key)
            self.hits += 1
            return K8V4Block.from_bytes(raw)

    def clear(self) -> None:
        with self._lock:
            for k in list(self._entries.keys()):
                self._remove_key(k)
            self._save_index()
