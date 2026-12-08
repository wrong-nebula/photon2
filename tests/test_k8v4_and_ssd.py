"""Tests for asymmetric k8v4 codec, Pre-RoPE rotation invariance, and encrypted NVMe store."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from photon2.k8v4 import (
    K8V4Block,
    NVMeK8V4Store,
    apply_rope,
    dequantize_k8v4,
    quantize_k8v4,
)
from photon2.types import RoPELayout


def test_k8v4_compression_ratio_and_accuracy() -> None:
    rng = np.random.default_rng(7)
    k = rng.standard_normal((4, 128, 128), dtype=np.float32)
    v = rng.standard_normal((4, 128, 128), dtype=np.float32)

    qblk = quantize_k8v4(k, v, group_size=32)
    # 512 BF16 bytes / 208 k8v4 bytes = 2.4615x
    assert 2.45 <= qblk.compression_ratio <= 2.47

    k_rec, v_rec = dequantize_k8v4(qblk)
    k_cos = float(np.sum(k * k_rec) / (np.linalg.norm(k) * np.linalg.norm(k_rec)))
    v_cos = float(np.sum(v * v_rec) / (np.linalg.norm(v) * np.linalg.norm(v_rec)))
    assert k_cos > 0.9998
    assert v_cos > 0.990

    # Binary roundtrip must be exact
    restored = K8V4Block.from_bytes(qblk.to_bytes())
    assert np.array_equal(restored.k_q, qblk.k_q)
    assert np.array_equal(restored.v_q, qblk.v_q)


def test_pre_rope_order_independent_document_reuse() -> None:
    """Blocks stored Pre-RoPE can be rotated to ANY target offset on dequantization."""
    rng = np.random.default_rng(11)
    k_pre = rng.standard_normal((4, 64, 64), dtype=np.float32)
    v_raw = rng.standard_normal((4, 64, 64), dtype=np.float32)

    qblk = quantize_k8v4(k_pre, v_raw, group_size=32, rope_layout=RoPELayout.PRE_ROPE)

    for offset in (0, 512, 65536):
        k_rot, _ = dequantize_k8v4(qblk, target_position_offset=offset)
        k_exact = apply_rope(k_pre, np.arange(offset, offset + 64, dtype=np.float32))
        cos = float(np.sum(k_rot * k_exact) / (np.linalg.norm(k_rot) * np.linalg.norm(k_exact)))
        assert cos > 0.9998


def test_nvme_store_aes256_gcm_lru_ttl_and_zdr(tmp_path: Path) -> None:
    rng = np.random.default_rng(99)
    k = rng.standard_normal((2, 32, 64), dtype=np.float32)
    v = rng.standard_normal((2, 32, 64), dtype=np.float32)
    blk = quantize_k8v4(k, v, group_size=32)

    key = b"K" * 32
    store = NVMeK8V4Store(
        tmp_path / "encrypted",
        max_bytes=blk.nbytes * 2 + 512,
        ttl_seconds=100.0,
        encrypt=True,
        encryption_key=key,
        namespace="tenant_a",
    )

    assert store.put("b1", blk, now=1000.0)
    assert store.contains("b1", now=1050.0)
    loaded = store.get("b1", now=1050.0)
    assert loaded is not None
    assert np.array_equal(loaded.k_q, blk.k_q)

    # Verify ciphertext on disk does NOT contain plaintext magic header
    disk_files = list((tmp_path / "encrypted").rglob("*.k8v4"))
    assert len(disk_files) == 1
    raw_disk = disk_files[0].read_bytes()
    assert raw_disk.startswith(b"ENC1")
    assert b"P2K8V4" not in raw_disk

    # Verify TTL expiration
    assert not store.contains("b1", now=1101.0)
    assert store.get("b1", now=1101.0) is None

    # Verify ZDR disables disk writes completely
    zdr_store = NVMeK8V4Store(tmp_path / "zdr", zdr=True)
    assert not zdr_store.put("b1", blk)
    assert not (tmp_path / "zdr").exists()


def test_nvme_page_cache_bypass_and_cgroup_omp_cap(tmp_path: Path) -> None:
    from photon2.k8v4 import cap_omp_threads_to_cgroup

    rng = np.random.default_rng(19)
    k = rng.standard_normal((2, 16, 32), dtype=np.float32)
    v = rng.standard_normal((2, 16, 32), dtype=np.float32)
    blk = quantize_k8v4(k, v, group_size=16)

    store = NVMeK8V4Store(tmp_path / "nocache", encrypt=False, bypass_os_page_cache=True)
    assert store.put("k1", blk)
    restored = store.get("k1")
    assert restored is not None
    assert np.array_equal(restored.k_q, blk.k_q)
    assert np.array_equal(restored.v_q, blk.v_q)

    # Synthetic cgroup v2 cpu.max parsing (apply_env=False keeps test runner env untouched)
    cpu_max_limited = tmp_path / "cpu.max.limited"
    cpu_max_limited.write_text("400000 100000\n", encoding="utf-8")
    assert cap_omp_threads_to_cgroup(cgroup_cpu_max_path=cpu_max_limited, apply_env=False) == 4

    cpu_max_unlim = tmp_path / "cpu.max.max"
    cpu_max_unlim.write_text("max 100000\n", encoding="utf-8")
    assert cap_omp_threads_to_cgroup(cgroup_cpu_max_path=cpu_max_unlim, apply_env=False) is None
    assert cap_omp_threads_to_cgroup(cgroup_cpu_max_path=tmp_path / "missing", apply_env=False) is None


def test_fwht_orthogonality_invertibility_and_non_pow2() -> None:
    from photon2.k8v4 import fwht_signed_forward, fwht_signed_inverse

    rng = np.random.default_rng(123)
    for dim in (32, 64, 128, 96, 15):
        x = rng.standard_normal((4, 17, dim), dtype=np.float32)
        y = rng.standard_normal((4, 17, dim), dtype=np.float32)
        fx = fwht_signed_forward(x)
        fy = fwht_signed_forward(y)
        # Exact inner-product & norm preservation
        dot_orig = np.sum(x * y, axis=-1)
        dot_rot = np.sum(fx * fy, axis=-1)
        assert np.allclose(dot_orig, dot_rot, atol=1e-4, rtol=1e-4)
        # Exact invertibility
        rec = fwht_signed_inverse(fx)
        assert np.allclose(x, rec, atol=1e-5, rtol=1e-5)


def test_k8v4_fwht_v_crushes_heavy_tailed_value_outliers() -> None:
    rng = np.random.default_rng(314)
    k = rng.standard_normal((4, 64, 128), dtype=np.float32)
    # Realistic heavy-tailed Transformer Values: unit Gaussian + sparse 15x outlier coordinates
    v = rng.standard_normal((4, 64, 128), dtype=np.float32)
    v[..., 7] += 15.0 * rng.choice([-1.0, 1.0], size=(4, 64)).astype(np.float32)
    v[..., 83] += 12.0 * rng.choice([-1.0, 1.0], size=(4, 64)).astype(np.float32)

    blk_base = quantize_k8v4(k, v, group_size=32, codec="k8v4")
    blk_fwht = quantize_k8v4(k, v, group_size=32, codec="k8v4_fwht_v")

    # k8v4_fwht_v uses 202 B/tok/head vs 208 B/tok/head (fewer bytes than k8v4!)
    assert blk_fwht.nbytes < blk_base.nbytes
    assert blk_fwht.compression_ratio > 2.52

    _, v_base = dequantize_k8v4(blk_base)
    _, v_fwht = dequantize_k8v4(blk_fwht)

    mse_base = float(np.mean((v - v_base) ** 2))
    mse_fwht = float(np.mean((v - v_fwht) ** 2))
    cos_base = float(np.sum(v * v_base) / (np.linalg.norm(v) * np.linalg.norm(v_base)))
    cos_fwht = float(np.sum(v * v_fwht) / (np.linalg.norm(v) * np.linalg.norm(v_fwht)))
    assert mse_fwht < mse_base * 0.60
    assert cos_fwht > cos_base


def test_k4v4_codecs_compression_accuracy_pre_rope_and_encrypted_ssd(tmp_path: Path) -> None:
    rng = np.random.default_rng(2718)
    # Keys with persistent DC-shifted outlier channels (classic Post-RoPE / Qwen / Llama pattern)
    k = rng.standard_normal((4, 64, 128), dtype=np.float32)
    k[..., 3] = -14.0 + 0.4 * rng.standard_normal((4, 64), dtype=np.float32)
    k[..., 61] = 18.0 + 0.5 * rng.standard_normal((4, 64), dtype=np.float32)
    v = rng.standard_normal((4, 64, 128), dtype=np.float32)
    # Include an all-zero vector row to test exact zero preservation
    k[0, 0, :] = 0.0
    v[0, 0, :] = 0.0

    store = NVMeK8V4Store(
        tmp_path / "k4_enc",
        encrypt=True,
        encryption_key=b"Z" * 32,
        namespace="k4_ns",
    )

    for codec, min_ratio, layout in (
        ("k8v4_fwht_v", 2.52, RoPELayout.POST_ROPE),
        ("k4v4_fwht_lut", 3.85, RoPELayout.PRE_ROPE),
        ("k4v4_kvlinc", 3.70, RoPELayout.NOPE),
    ):
        blk = quantize_k8v4(k, v, group_size=32, rope_layout=layout, codec=codec)
        assert blk.codec == codec
        assert blk.compression_ratio >= min_ratio

        # Binary v2 roundtrip + encrypted SSD roundtrip
        raw_bytes = blk.to_bytes()
        assert raw_bytes.startswith(b"P2K8V4\x02\x00")
        restored = K8V4Block.from_bytes(raw_bytes)
        assert restored.codec == codec
        assert restored.rope_layout == layout
        assert np.array_equal(restored.k_q, blk.k_q)
        assert np.array_equal(restored.k_scale, blk.k_scale)
        assert np.array_equal(restored.v_q, blk.v_q)
        assert np.array_equal(restored.v_scale, blk.v_scale)

        assert store.put(f"key_{codec}", blk)
        loaded = store.get(f"key_{codec}")
        assert loaded is not None and loaded.codec == codec

        offset = 2048 if layout == RoPELayout.PRE_ROPE else None
        k_rec, v_rec = dequantize_k8v4(loaded, target_position_offset=offset)
        k_ref = (
            apply_rope(k, np.arange(2048, 2048 + 64, dtype=np.float32))
            if layout == RoPELayout.PRE_ROPE
            else k
        )
        k_cos = float(np.sum(k_ref * k_rec) / (np.linalg.norm(k_ref) * np.linalg.norm(k_rec)))
        v_cos = float(np.sum(v * v_rec) / (np.linalg.norm(v) * np.linalg.norm(v_rec)))
        assert k_cos > 0.990, f"{codec} k_cos={k_cos}"
        assert v_cos > 0.992, f"{codec} v_cos={v_cos}"
        # Zero row stays exact zero on FWHT-LUT V
        assert np.allclose(v_rec[0, 0, :], 0.0, atol=1e-6)

    # Specifically verify KVLinC per-channel K excels on DC-shifted outlier channels
    blk_tq = quantize_k8v4(k, v, codec="k4v4_fwht_lut")
    blk_kv = quantize_k8v4(k, v, codec="k4v4_kvlinc")
    k_tq, _ = dequantize_k8v4(blk_tq)
    k_kv, _ = dequantize_k8v4(blk_kv)
    mse_tq = float(np.mean((k - k_tq) ** 2))
    mse_kv = float(np.mean((k - k_kv) ** 2))
    assert mse_kv < mse_tq

    # Verify ciphertext never leaks plaintext magic
    for p in (tmp_path / "k4_enc").rglob("*.k8v4"):
        raw = p.read_bytes()
        assert raw.startswith(b"ENC1")
        assert b"P2K8V4" not in raw


def test_radix_cache_with_all_kv_codecs_preserves_zero_breaker(tmp_path: Path) -> None:
    from photon2.k8v4 import VALID_KV_CODECS
    from photon2.prefix_compiler import CanonicalPrefixCompiler
    from photon2.radix_cache import ImplicitRadixCache
    from photon2.semigroup import audit_zero_breaker
    from photon2.types import DocumentRef, ModelConfig

    rng = np.random.default_rng(404)
    compiler = CanonicalPrefixCompiler(block_size=32, min_prefix_tokens=64, trailing_window=32)
    cfg = ModelConfig(model="codec-test")
    doc = DocumentRef(
        doc_id="d1",
        text=" ".join(
            f"record_{i} alpha_beta_gamma_delta_epsilon_zeta_eta" for i in range(60)
        )
        + " CRITICAL_CODE_ORION882 "
        + " ".join(f"tail_{i} theta_iota_kappa_lambda" for i in range(30)),
    )
    compiled = compiler.compile(
        config=cfg,
        system_instruction="You are a careful assistant.",
        documents=[doc],
        user_query="What is the CRITICAL_CODE_ORION882 value?",
    )
    raw_by_blk = {
        blk.block_index: (
            rng.standard_normal((2, blk.end_token - blk.start_token, 64), dtype=np.float32),
            rng.standard_normal((2, blk.end_token - blk.start_token, 64), dtype=np.float32),
        )
        for blk in compiled.left_aligned_blocks
    }
    queries = rng.standard_normal((2, 64, 64), dtype=np.float32)

    for codec in VALID_KV_CODECS:
        cache = ImplicitRadixCache(
            n_kv_heads=2,
            head_dim=64,
            min_prefix_tokens=64,
            trailing_window=32,
            ssd_cache_dir=tmp_path / f"ssd_{codec}",
            kv_codec=codec,
        )
        leaf = cache.commit_prefix(compiled, raw_by_blk)
        assert leaf is not None
        match = cache.match_prefix(compiled)
        assert match.matched_tokens >= 64
        sp = cache.fork_query(match, compiled, top_k_evidence=2)
        assert len(sp.promoted_raw_kv) >= 1
        # Zero-Breaker invariant holds on Tier 0 background regardless of Tier 2 codec
        all_k = np.concatenate(
            [raw_by_blk[b][0] for b in range(match.matched_blocks)], axis=1
        )
        for bg in sp.compressed_background:
            viol, total = audit_zero_breaker(bg, all_k, queries)
            assert viol == 0 and total == 128
        sp.release()
