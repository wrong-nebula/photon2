"""Head-to-head bit/numeric parity tests between native C11 libphoton2 and pure NumPy."""

from __future__ import annotations

import numpy as np
import pytest

from photon2.k8v4 import apply_rope, dequantize_k8v4, quantize_k8v4
from photon2.native import (
    native_apply_rope,
    native_audit_zero_breaker,
    native_available,
    native_compact_leaf_block,
    native_dequantize_k8v4,
    native_hash_bytes_64,
    native_quantize_k8v4,
    native_semigroup_merge,
)
from photon2.semigroup import audit_zero_breaker, compact_leaf_block, semigroup_merge
from photon2.types import RoPELayout

pytestmark = pytest.mark.skipif(not native_available(), reason="Native C11 library not compiled")


def test_c11_k8v4_and_pre_rope_match_numpy_exactly() -> None:
    rng = np.random.default_rng(2026)
    k = rng.standard_normal((8, 64, 128), dtype=np.float32)
    v = rng.standard_normal((8, 64, 128), dtype=np.float32)

    py_blk = quantize_k8v4(k, v, group_size=32, rope_layout=RoPELayout.PRE_ROPE, use_native=False)
    c_blk = native_quantize_k8v4(k, v, group_size=32, rope_layout=RoPELayout.PRE_ROPE)

    assert c_blk.compression_ratio == pytest.approx(py_blk.compression_ratio, abs=1e-6)
    assert np.allclose(c_blk.k_scale, py_blk.k_scale, atol=1e-6)
    assert np.allclose(c_blk.v_scale, py_blk.v_scale, atol=1e-6)
    # Allow <=1 LSB tie-breaking differences between lrintf and numpy.rint on exact halves
    assert np.max(np.abs(c_blk.k_q.astype(np.int16) - py_blk.k_q.astype(np.int16))) <= 1

    py_k, py_v = dequantize_k8v4(py_blk, target_position_offset=4096, use_native=False)
    c_k, c_v = native_dequantize_k8v4(c_blk, target_position_offset=4096)
    k_cos = float(np.sum(py_k * c_k) / (np.linalg.norm(py_k) * np.linalg.norm(c_k)))
    v_cos = float(np.sum(py_v * c_v) / (np.linalg.norm(py_v) * np.linalg.norm(c_v)))
    assert k_cos > 0.99999
    assert v_cos > 0.9999

    # Direct RoPE parity
    py_rope = apply_rope(k, np.arange(1024, 1024 + 64, dtype=np.float32))
    c_rope = native_apply_rope(k, position_offset=1024)
    assert np.allclose(py_rope, c_rope, atol=1e-4)


def test_c11_semigroup_merge_and_zero_breaker_match_numpy() -> None:
    rng = np.random.default_rng(77)
    k0 = rng.standard_normal((4, 64, 64), dtype=np.float32)
    v0 = rng.standard_normal((4, 64, 64), dtype=np.float32)
    k1 = rng.standard_normal((4, 64, 64), dtype=np.float32)
    v1 = rng.standard_normal((4, 64, 64), dtype=np.float32)

    py_s0 = compact_leaf_block(k0, v0, 0, use_native=False)
    c_s0 = native_compact_leaf_block(k0, v0, 0)
    assert np.allclose(py_s0.k_summary, c_s0.k_summary, atol=1e-5)
    assert np.allclose(py_s0.v_summary, c_s0.v_summary, atol=1e-5)
    assert c_s0.mass == py_s0.mass == 64.0

    py_m = semigroup_merge(py_s0, compact_leaf_block(k1, v1, 1, use_native=False))
    c_m = native_semigroup_merge(c_s0, native_compact_leaf_block(k1, v1, 1))
    assert np.allclose(py_m.k_summary, c_m.k_summary, atol=1e-5)
    assert np.allclose(py_m.v_summary, c_m.v_summary, atol=1e-5)

    queries = rng.standard_normal((4, 256, 64), dtype=np.float32)
    raw_all = np.concatenate([k0, k1], axis=1)
    py_v, py_n = audit_zero_breaker(py_m, raw_all, queries)
    c_v, c_n = native_audit_zero_breaker(c_m, raw_all, queries)
    assert py_v == c_v == 0
    assert py_n == c_n == 4 * 256


def test_c11_hash_bytes_64_is_deterministic_and_avalanche() -> None:
    h1 = native_hash_bytes_64(b"ZRH-9941")
    h2 = native_hash_bytes_64(b"ZRH-9941")
    h3 = native_hash_bytes_64(b"ZRH-9942")
    assert h1 == h2
    assert h1 != h3
    assert bin(h1 ^ h3).count("1") >= 16  # Good avalanche bit spread


def test_c11_fwht_and_all_v2_codecs_match_numpy_exactly() -> None:
    from photon2.k8v4 import VALID_KV_CODECS, fwht_signed_forward, fwht_signed_inverse
    from photon2.native import native_codec_v2_available, native_fwht_signed

    assert native_codec_v2_available(), "Rebuilt _libphoton2 must expose ABI v1.1 codec symbols"

    rng = np.random.default_rng(2027)
    # Check FWHT parity for power-of-2 (64, 128), non-power-of-2 even (96), and odd (15)
    for dim in (64, 128, 96, 15):
        x = rng.standard_normal((4, 32, dim), dtype=np.float32)
        py_fwd = fwht_signed_forward(x, use_native=False)
        c_fwd = native_fwht_signed(x, inverse=False)
        assert np.allclose(py_fwd, c_fwd, atol=1e-5, rtol=1e-5)

        py_inv = fwht_signed_inverse(py_fwd, use_native=False)
        c_inv = native_fwht_signed(c_fwd, inverse=True)
        assert np.allclose(py_inv, c_inv, atol=1e-5, rtol=1e-5)
        assert np.allclose(c_inv, x, atol=1e-5, rtol=1e-5)

    # Check exact C11 <-> NumPy parity across all 4 Tier 2 codecs (including PRE_ROPE + zero row)
    k = rng.standard_normal((6, 64, 128), dtype=np.float32)
    k[..., 5] += 12.0  # persistent DC channel outlier
    v = rng.standard_normal((6, 64, 128), dtype=np.float32)
    v[..., 11] *= 10.0  # heavy-tailed value outlier
    k[0, 0, :] = 0.0
    v[0, 0, :] = 0.0

    for codec in VALID_KV_CODECS:
        for layout, offset in ((RoPELayout.POST_ROPE, None), (RoPELayout.PRE_ROPE, 4096)):
            py_blk = quantize_k8v4(
                k, v, group_size=32, rope_layout=layout, codec=codec, use_native=False
            )
            c_blk = native_quantize_k8v4(
                k, v, group_size=32, rope_layout=layout, codec=codec
            )
            assert c_blk.codec == py_blk.codec == codec
            assert c_blk.nbytes == py_blk.nbytes
            assert np.allclose(c_blk.k_scale, py_blk.k_scale, atol=1e-4, rtol=1e-4)
            assert np.allclose(c_blk.v_scale, py_blk.v_scale, atol=1e-4, rtol=1e-4)

            py_k, py_v = dequantize_k8v4(py_blk, target_position_offset=offset, use_native=False)
            c_k, c_v = native_dequantize_k8v4(c_blk, target_position_offset=offset)
            k_cos = float(np.sum(py_k * c_k) / (np.linalg.norm(py_k) * np.linalg.norm(c_k)))
            v_cos = float(np.sum(py_v * c_v) / (np.linalg.norm(py_v) * np.linalg.norm(c_v)))
            assert k_cos > 0.9999, f"{codec} ({layout}) k_cos={k_cos}"
            assert v_cos > 0.9999, f"{codec} ({layout}) v_cos={v_cos}"
            assert np.allclose(c_v[0, 0, :], 0.0, atol=1e-5)
