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
