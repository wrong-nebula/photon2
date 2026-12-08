"""Python ctypes bridge to the portable C11 `libphoton2` kernel library.

Automatically loads `_libphoton2.{dylib,so,dll}` when built via `scripts/build_native.py`
and degrades gracefully (`native_available() == False`) if not compiled.
"""

from __future__ import annotations

import ctypes
from pathlib import Path
import platform

import numpy as np

from .k8v4 import FWHT_DEFAULT_SEED, K8V4Block, VALID_KV_CODECS, _effective_group_size
from .semigroup import SemigroupSummary
from .types import RoPELayout

_P2_OK = 0


class _P2K8V4BlockC(ctypes.Structure):
    _fields_ = [
        ("n_heads_kv", ctypes.c_uint32),
        ("n_tokens", ctypes.c_uint32),
        ("head_dim", ctypes.c_uint32),
        ("group_size", ctypes.c_uint32),
        ("rope_layout", ctypes.c_int),
        ("k_int8", ctypes.POINTER(ctypes.c_int8)),
        ("k_scales_fp16", ctypes.POINTER(ctypes.c_uint16)),
        ("v_packed_int4", ctypes.POINTER(ctypes.c_uint8)),
        ("v_scales_fp16", ctypes.POINTER(ctypes.c_uint16)),
    ]


def _default_lib_path() -> Path:
    here = Path(__file__).resolve().parent
    sys_name = platform.system()
    ext = ".dylib" if sys_name == "Darwin" else (".dll" if sys_name == "Windows" else ".so")
    return here / f"_libphoton2{ext}"


def _load_library() -> ctypes.CDLL | None:
    path = _default_lib_path()
    if not path.is_file():
        return None
    lib = ctypes.CDLL(str(path))

    c_f32_p = ctypes.POINTER(ctypes.c_float)
    c_u64_p = ctypes.POINTER(ctypes.c_uint64)

    lib.p2_k8v4_quantize.argtypes = [c_f32_p, c_f32_p, ctypes.POINTER(_P2K8V4BlockC)]
    lib.p2_k8v4_quantize.restype = ctypes.c_int

    lib.p2_k8v4_dequantize.argtypes = [ctypes.POINTER(_P2K8V4BlockC), c_f32_p, c_f32_p]
    lib.p2_k8v4_dequantize.restype = ctypes.c_int

    lib.p2_apply_rope_inplace.argtypes = [
        c_f32_p,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_int32,
        ctypes.c_float,
    ]
    lib.p2_apply_rope_inplace.restype = ctypes.c_int

    lib.p2_semigroup_compact_heads.argtypes = [
        c_f32_p,
        c_f32_p,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        c_f32_p,
        c_f32_p,
        c_f32_p,
    ]
    lib.p2_semigroup_compact_heads.restype = ctypes.c_int

    lib.p2_semigroup_merge.argtypes = [
        c_f32_p,
        c_f32_p,
        ctypes.c_float,
        c_f32_p,
        c_f32_p,
        ctypes.c_float,
        ctypes.c_uint32,
        ctypes.c_uint32,
        c_f32_p,
        c_f32_p,
        c_f32_p,
    ]
    lib.p2_semigroup_merge.restype = ctypes.c_int

    lib.p2_audit_zero_breaker.argtypes = [
        c_f32_p,
        c_f32_p,
        c_f32_p,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_float,
        c_u64_p,
        c_u64_p,
    ]
    lib.p2_audit_zero_breaker.restype = ctypes.c_int

    lib.p2_hash_bytes_64.argtypes = [ctypes.POINTER(ctypes.c_uint8), ctypes.c_size_t]
    lib.p2_hash_bytes_64.restype = ctypes.c_uint64

    # ABI v1.1 additive Signed-FWHT + 4-bit Lloyd-Max LUT / Per-Channel K kernels
    if hasattr(lib, "p2_fwht_signed_inplace"):
        c_i8_p = ctypes.POINTER(ctypes.c_int8)
        c_u8_p = ctypes.POINTER(ctypes.c_uint8)
        c_u16_p = ctypes.POINTER(ctypes.c_uint16)

        lib.p2_fwht_signed_inplace.argtypes = [
            c_f32_p,
            ctypes.c_size_t,
            ctypes.c_uint32,
            ctypes.c_uint64,
            ctypes.c_int,
        ]
        lib.p2_fwht_signed_inplace.restype = ctypes.c_int

        lib.p2_k8_quantize.argtypes = [
            c_f32_p,
            ctypes.c_size_t,
            ctypes.c_uint32,
            ctypes.c_uint32,
            c_i8_p,
            c_u16_p,
        ]
        lib.p2_k8_quantize.restype = ctypes.c_int

        lib.p2_k8_dequantize.argtypes = [
            c_i8_p,
            c_u16_p,
            ctypes.c_size_t,
            ctypes.c_uint32,
            ctypes.c_uint32,
            c_f32_p,
        ]
        lib.p2_k8_dequantize.restype = ctypes.c_int

        lib.p2_fwht_lut4_quantize.argtypes = [
            c_f32_p,
            ctypes.c_size_t,
            ctypes.c_uint32,
            ctypes.c_uint64,
            c_u8_p,
            c_u16_p,
        ]
        lib.p2_fwht_lut4_quantize.restype = ctypes.c_int

        lib.p2_fwht_lut4_dequantize.argtypes = [
            c_u8_p,
            c_u16_p,
            ctypes.c_size_t,
            ctypes.c_uint32,
            ctypes.c_uint64,
            c_f32_p,
        ]
        lib.p2_fwht_lut4_dequantize.restype = ctypes.c_int

        lib.p2_k4_per_channel_quantize.argtypes = [
            c_f32_p,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            c_u8_p,
            c_u16_p,
        ]
        lib.p2_k4_per_channel_quantize.restype = ctypes.c_int

        lib.p2_k4_per_channel_dequantize.argtypes = [
            c_u8_p,
            c_u16_p,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            c_f32_p,
        ]
        lib.p2_k4_per_channel_dequantize.restype = ctypes.c_int

    return lib


_LIB: ctypes.CDLL | None = _load_library()
_HAS_CODEC_V2: bool = _LIB is not None and hasattr(_LIB, "p2_fwht_signed_inplace")


def native_available() -> bool:
    return _LIB is not None


def native_codec_v2_available() -> bool:
    return _HAS_CODEC_V2


def _require_lib() -> ctypes.CDLL:
    if _LIB is None:
        raise RuntimeError(
            "Native C11 library _libphoton2 is not built. Run `python3 scripts/build_native.py`."
        )
    return _LIB


def _require_codec_v2_lib() -> ctypes.CDLL:
    lib = _require_lib()
    if not _HAS_CODEC_V2:
        raise RuntimeError(
            "Native C11 library _libphoton2 is outdated (missing ABI v1.1 FWHT/k4v4 symbols). "
            "Rebuild with `python3 scripts/build_native.py`."
        )
    return lib


def native_fwht_signed(
    x: np.ndarray,
    *,
    seed: int = FWHT_DEFAULT_SEED,
    inverse: bool = False,
) -> np.ndarray:
    """Apply Signed Walsh-Hadamard pre-rotation along the last axis via native C11 kernel."""
    lib = _require_codec_v2_lib()
    out = np.ascontiguousarray(x, dtype=np.float32).copy()
    if out.ndim == 0:
        raise ValueError("native_fwht_signed requires at least 1D input")
    dim = int(out.shape[-1])
    n_vecs = int(out.size // dim) if dim > 0 else 0
    if n_vecs == 0 or dim == 0:
        return out
    rc = lib.p2_fwht_signed_inplace(
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        n_vecs,
        dim,
        ctypes.c_uint64(int(seed) & 0xFFFFFFFFFFFFFFFF),
        1 if inverse else 0,
    )
    if rc != _P2_OK:
        raise RuntimeError(f"p2_fwht_signed_inplace failed with status {rc}")
    return out


def _rope_to_c(layout: RoPELayout) -> int:
    return {RoPELayout.POST_ROPE: 0, RoPELayout.PRE_ROPE: 1, RoPELayout.NOPE: 2}[layout]


def native_quantize_k8v4(
    k: np.ndarray,
    v: np.ndarray,
    *,
    group_size: int = 32,
    rope_layout: RoPELayout = RoPELayout.POST_ROPE,
    codec: str = "k8v4",
) -> K8V4Block:
    """Quantize `(H_kv, T, D)` float32 K/V arrays using native C11 Tier 2 codec kernels."""
    if codec not in VALID_KV_CODECS:
        raise ValueError(f"Unsupported kv codec {codec!r}; expected one of {VALID_KV_CODECS}")
    lib = _require_lib() if codec == "k8v4" else _require_codec_v2_lib()
    k_c = np.ascontiguousarray(k, dtype=np.float32)
    v_c = np.ascontiguousarray(v, dtype=np.float32)
    if k_c.ndim != 3 or k_c.shape != v_c.shape:
        raise ValueError(f"Expected 3D (H_kv, T, D) K/V arrays, got {k_c.shape} and {v_c.shape}")

    h_kv, t_len, d = k_c.shape
    g = _effective_group_size(d, group_size)
    n_groups = d // g
    n_vecs = h_kv * t_len
    seed_u64 = ctypes.c_uint64(FWHT_DEFAULT_SEED)

    if codec == "k8v4":
        k_q = np.empty((h_kv, t_len, d), dtype=np.int8)
        k_scale_u16 = np.empty((h_kv, t_len, n_groups, 1), dtype=np.uint16)
        v_q = np.empty((h_kv, t_len, d // 2), dtype=np.uint8)
        v_scale_u16 = np.empty((h_kv, t_len, n_groups, 1), dtype=np.uint16)

        blk_c = _P2K8V4BlockC(
            n_heads_kv=h_kv,
            n_tokens=t_len,
            head_dim=d,
            group_size=g,
            rope_layout=_rope_to_c(rope_layout),
            k_int8=k_q.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
            k_scales_fp16=k_scale_u16.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            v_packed_int4=v_q.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            v_scales_fp16=v_scale_u16.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
        )
        rc = lib.p2_k8v4_quantize(
            k_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            v_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            ctypes.byref(blk_c),
        )
        if rc != _P2_OK:
            raise RuntimeError(f"p2_k8v4_quantize failed with status {rc}")
    elif codec == "k8v4_fwht_v":
        k_q = np.empty((h_kv, t_len, d), dtype=np.int8)
        k_scale_u16 = np.empty((h_kv, t_len, n_groups, 1), dtype=np.uint16)
        v_q = np.empty((h_kv, t_len, d // 2), dtype=np.uint8)
        v_scale_u16 = np.empty((h_kv, t_len, 1, 1), dtype=np.uint16)

        rc = lib.p2_k8_quantize(
            k_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            n_vecs,
            d,
            g,
            k_q.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
            k_scale_u16.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
        )
        if rc != _P2_OK:
            raise RuntimeError(f"p2_k8_quantize failed with status {rc}")
        rc = lib.p2_fwht_lut4_quantize(
            v_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            n_vecs,
            d,
            seed_u64,
            v_q.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            v_scale_u16.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
        )
        if rc != _P2_OK:
            raise RuntimeError(f"p2_fwht_lut4_quantize(V) failed with status {rc}")
    elif codec == "k4v4_fwht_lut":
        k_q = np.empty((h_kv, t_len, d // 2), dtype=np.uint8)
        k_scale_u16 = np.empty((h_kv, t_len, 1, 1), dtype=np.uint16)
        v_q = np.empty((h_kv, t_len, d // 2), dtype=np.uint8)
        v_scale_u16 = np.empty((h_kv, t_len, 1, 1), dtype=np.uint16)

        rc = lib.p2_fwht_lut4_quantize(
            k_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            n_vecs,
            d,
            seed_u64,
            k_q.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            k_scale_u16.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
        )
        if rc != _P2_OK:
            raise RuntimeError(f"p2_fwht_lut4_quantize(K) failed with status {rc}")
        rc = lib.p2_fwht_lut4_quantize(
            v_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            n_vecs,
            d,
            seed_u64,
            v_q.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            v_scale_u16.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
        )
        if rc != _P2_OK:
            raise RuntimeError(f"p2_fwht_lut4_quantize(V) failed with status {rc}")
    else:  # codec == "k4v4_kvlinc"
        k_q = np.empty((h_kv, t_len, d // 2), dtype=np.uint8)
        k_scale_u16 = np.empty((h_kv, 2, d), dtype=np.uint16)
        v_q = np.empty((h_kv, t_len, d // 2), dtype=np.uint8)
        v_scale_u16 = np.empty((h_kv, t_len, 1, 1), dtype=np.uint16)

        rc = lib.p2_k4_per_channel_quantize(
            k_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            h_kv,
            t_len,
            d,
            k_q.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            k_scale_u16.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
        )
        if rc != _P2_OK:
            raise RuntimeError(f"p2_k4_per_channel_quantize failed with status {rc}")
        rc = lib.p2_fwht_lut4_quantize(
            v_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            n_vecs,
            d,
            seed_u64,
            v_q.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            v_scale_u16.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
        )
        if rc != _P2_OK:
            raise RuntimeError(f"p2_fwht_lut4_quantize(V) failed with status {rc}")

    return K8V4Block(
        k_q=k_q,
        k_scale=k_scale_u16.view(np.float16),
        v_q=v_q,
        v_scale=v_scale_u16.view(np.float16),
        group_size=g,
        orig_shape=(h_kv, t_len, d),
        rope_layout=rope_layout,
        codec=codec,
    )


def native_dequantize_k8v4(
    block: K8V4Block,
    *,
    target_position_offset: int | None = None,
    theta_base: float = 10000.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Dequantize a 3D `K8V4Block` using native C11 kernels (plus C11 Pre-RoPE rotation)."""
    codec = block.codec
    if codec not in VALID_KV_CODECS:
        raise ValueError(f"Unsupported kv codec {codec!r}")
    lib = _require_lib() if codec == "k8v4" else _require_codec_v2_lib()
    if len(block.orig_shape) != 3:
        raise ValueError(f"Expected 3D K8V4Block, got shape {block.orig_shape}")
    h_kv, t_len, d = block.orig_shape
    n_vecs = h_kv * t_len
    seed_u64 = ctypes.c_uint64(FWHT_DEFAULT_SEED)

    k_sc = np.ascontiguousarray(block.k_scale, dtype=np.float16).view(np.uint16)
    v_q = np.ascontiguousarray(block.v_q, dtype=np.uint8)
    v_sc = np.ascontiguousarray(block.v_scale, dtype=np.float16).view(np.uint16)

    k_out = np.empty((h_kv, t_len, d), dtype=np.float32)
    v_out = np.empty((h_kv, t_len, d), dtype=np.float32)

    if codec == "k8v4":
        k_q = np.ascontiguousarray(block.k_q, dtype=np.int8)
        blk_c = _P2K8V4BlockC(
            n_heads_kv=h_kv,
            n_tokens=t_len,
            head_dim=d,
            group_size=block.group_size,
            rope_layout=_rope_to_c(block.rope_layout),
            k_int8=k_q.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
            k_scales_fp16=k_sc.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            v_packed_int4=v_q.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            v_scales_fp16=v_sc.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
        )
        rc = lib.p2_k8v4_dequantize(
            ctypes.byref(blk_c),
            k_out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            v_out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        if rc != _P2_OK:
            raise RuntimeError(f"p2_k8v4_dequantize failed with status {rc}")
    elif codec == "k8v4_fwht_v":
        k_q = np.ascontiguousarray(block.k_q, dtype=np.int8)
        rc = lib.p2_k8_dequantize(
            k_q.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
            k_sc.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            n_vecs,
            d,
            block.group_size,
            k_out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        if rc != _P2_OK:
            raise RuntimeError(f"p2_k8_dequantize failed with status {rc}")
        rc = lib.p2_fwht_lut4_dequantize(
            v_q.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            v_sc.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            n_vecs,
            d,
            seed_u64,
            v_out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        if rc != _P2_OK:
            raise RuntimeError(f"p2_fwht_lut4_dequantize(V) failed with status {rc}")
    elif codec == "k4v4_fwht_lut":
        k_q = np.ascontiguousarray(block.k_q, dtype=np.uint8)
        rc = lib.p2_fwht_lut4_dequantize(
            k_q.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            k_sc.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            n_vecs,
            d,
            seed_u64,
            k_out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        if rc != _P2_OK:
            raise RuntimeError(f"p2_fwht_lut4_dequantize(K) failed with status {rc}")
        rc = lib.p2_fwht_lut4_dequantize(
            v_q.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            v_sc.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            n_vecs,
            d,
            seed_u64,
            v_out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        if rc != _P2_OK:
            raise RuntimeError(f"p2_fwht_lut4_dequantize(V) failed with status {rc}")
    else:  # codec == "k4v4_kvlinc"
        k_q = np.ascontiguousarray(block.k_q, dtype=np.uint8)
        rc = lib.p2_k4_per_channel_dequantize(
            k_q.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            k_sc.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            h_kv,
            t_len,
            d,
            k_out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        if rc != _P2_OK:
            raise RuntimeError(f"p2_k4_per_channel_dequantize failed with status {rc}")
        rc = lib.p2_fwht_lut4_dequantize(
            v_q.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            v_sc.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            n_vecs,
            d,
            seed_u64,
            v_out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        if rc != _P2_OK:
            raise RuntimeError(f"p2_fwht_lut4_dequantize(V) failed with status {rc}")

    if block.rope_layout == RoPELayout.PRE_ROPE and target_position_offset is not None:
        rc = lib.p2_apply_rope_inplace(
            k_out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            h_kv,
            t_len,
            d,
            int(target_position_offset),
            float(theta_base),
        )
        if rc != _P2_OK:
            raise RuntimeError(f"p2_apply_rope_inplace failed with status {rc}")

    return k_out, v_out


def native_apply_rope(
    x: np.ndarray,
    *,
    position_offset: int = 0,
    theta_base: float = 10000.0,
) -> np.ndarray:
    """Apply rotary position embeddings via native C11 kernel on `(H, T, D)` array."""
    lib = _require_lib()
    out = np.ascontiguousarray(x, dtype=np.float32).copy()
    if out.ndim != 3:
        raise ValueError(f"Expected 3D (H, T, D) array, got {out.shape}")
    h, t_len, d = out.shape
    rc = lib.p2_apply_rope_inplace(
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        h,
        t_len,
        d,
        int(position_offset),
        float(theta_base),
    )
    if rc != _P2_OK:
        raise RuntimeError(f"p2_apply_rope_inplace failed with status {rc}")
    return out


def native_compact_leaf_block(
    k_block: np.ndarray,
    v_block: np.ndarray,
    block_index: int,
) -> SemigroupSummary:
    """Compact one `(H_kv, T, D)` block via the native C11 Zero-Breaker Semigroup kernel."""
    lib = _require_lib()
    k_c = np.ascontiguousarray(k_block, dtype=np.float32)
    v_c = np.ascontiguousarray(v_block, dtype=np.float32)
    if k_c.ndim != 3 or k_c.shape != v_c.shape:
        raise ValueError(f"Expected (H_kv, T, D) K/V arrays, got {k_c.shape} and {v_c.shape}")
    h_kv, t_len, d = k_c.shape
    k_out = np.empty((h_kv, d), dtype=np.float32)
    v_out = np.empty((h_kv, d), dtype=np.float32)
    mass_c = ctypes.c_float(0.0)

    rc = lib.p2_semigroup_compact_heads(
        k_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        v_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        h_kv,
        t_len,
        d,
        k_out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        v_out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        ctypes.byref(mass_c),
    )
    if rc != _P2_OK:
        raise RuntimeError(f"p2_semigroup_compact_heads failed with status {rc}")
    return SemigroupSummary(
        k_summary=k_out,
        v_summary=v_out,
        mass=float(mass_c.value),
        block_indices=(int(block_index),),
    )


def native_semigroup_merge(a: SemigroupSummary, b: SemigroupSummary) -> SemigroupSummary:
    """Associative mass-conserving Semigroup merge via native C11 kernel."""
    lib = _require_lib()
    ka = np.ascontiguousarray(a.k_summary, dtype=np.float32)
    va = np.ascontiguousarray(a.v_summary, dtype=np.float32)
    kb = np.ascontiguousarray(b.k_summary, dtype=np.float32)
    vb = np.ascontiguousarray(b.v_summary, dtype=np.float32)
    h_kv, d = ka.shape
    ko = np.empty((h_kv, d), dtype=np.float32)
    vo = np.empty((h_kv, d), dtype=np.float32)
    mass_c = ctypes.c_float(0.0)
    rc = lib.p2_semigroup_merge(
        ka.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        va.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        ctypes.c_float(a.mass),
        kb.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        vb.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        ctypes.c_float(b.mass),
        h_kv,
        d,
        ko.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        vo.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        ctypes.byref(mass_c),
    )
    if rc != _P2_OK:
        raise RuntimeError(f"p2_semigroup_merge failed with status {rc}")
    return SemigroupSummary(
        k_summary=ko,
        v_summary=vo,
        mass=float(mass_c.value),
        block_indices=tuple(sorted(set(a.block_indices) | set(b.block_indices))),
    )


def native_audit_zero_breaker(
    summary: SemigroupSummary,
    raw_keys: np.ndarray,
    queries: np.ndarray,
    *,
    atol: float = 1e-4,
) -> tuple[int, int]:
    """Audit Zero-Breaker invariant via native C11 kernel."""
    lib = _require_lib()
    ks = np.ascontiguousarray(summary.k_summary, dtype=np.float32)
    kr = np.ascontiguousarray(raw_keys, dtype=np.float32)
    q = np.ascontiguousarray(queries, dtype=np.float32)
    h_kv, t_len, d = kr.shape
    n_q = q.shape[1]
    viol = ctypes.c_uint64(0)
    total = ctypes.c_uint64(0)
    rc = lib.p2_audit_zero_breaker(
        ks.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        kr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        q.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        h_kv,
        t_len,
        n_q,
        d,
        ctypes.c_float(atol),
        ctypes.byref(viol),
        ctypes.byref(total),
    )
    if rc != _P2_OK:
        raise RuntimeError(f"p2_audit_zero_breaker failed with status {rc}")
    return int(viol.value), int(total.value)


def native_hash_bytes_64(data: bytes) -> int:
    """Fast 64-bit UTF-8 byte-engram avalanche hash via native C11 kernel."""
    lib = _require_lib()
    buf = (ctypes.c_uint8 * len(data)).from_buffer_copy(data)
    return int(lib.p2_hash_bytes_64(buf, len(data)))
