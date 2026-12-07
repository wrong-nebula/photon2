"""Tests for NVMe Radix restart persistence, ZDR cleanliness, and Prime-Then-Parallel fan-out."""

from __future__ import annotations

from pathlib import Path
import threading
import time

from photon2.backends import (
    Gemini4InteractionsBackend,
    LocalPHOTONBackend,
    default_deterministic_kv_synthesizer,
)
from photon2.prefix_compiler import CanonicalPrefixCompiler
from photon2.radix_cache import ImplicitRadixCache
from photon2.router import HybridPHOTONRouter
from photon2.types import (
    CacheTier,
    CompiledPrompt,
    DocumentRef,
    InferenceResult,
    ModelConfig,
    RoPELayout,
    UsageTelemetry,
)


def _handbook() -> DocumentRef:
    lines = [
        f"Clause {i}: Cluster {i % 5} latency target is 10 ms under standard load."
        for i in range(1, 100)
    ]
    lines[18] = "Clause 19: Vault override cipher ORION882 issued by Geneva treasury."
    lines[65] = "Clause 66: Emergency purge opens KESTREL19 manifold immediately."
    return DocumentRef(doc_id="durable_handbook", text="\n".join(lines))


def test_encrypted_nvme_radix_survives_full_process_restart(tmp_path: Path) -> None:
    """Simulated restart: brand-new ImplicitRadixCache warm-starts directly from encrypted SSD."""
    ssd_dir = tmp_path / "durable_ssd"
    enc_key = b"S" * 32
    compiler = CanonicalPrefixCompiler(block_size=32, min_prefix_tokens=192, trailing_window=64)
    cfg = ModelConfig(model="gemini-4-neon", thinking_level="high")
    doc = _handbook()

    # --- Process 1: cold commit to AES-256-GCM NVMe SSD ---
    cache1 = ImplicitRadixCache(
        n_kv_heads=2,
        head_dim=32,
        min_prefix_tokens=192,
        trailing_window=64,
        ssd_cache_dir=ssd_dir,
        encrypt_ssd=True,
        encryption_key=enc_key,
        rope_layout=RoPELayout.PRE_ROPE,
    )
    p1 = compiler.compile(
        config=cfg,
        system_instruction="Use only the handbook.",
        user_query="What cipher does Geneva treasury issue?",
        documents=[doc],
    )
    raw_kv = {
        blk.block_index: default_deterministic_kv_synthesizer(blk, 2, 32, RoPELayout.PRE_ROPE)
        for blk in p1.left_aligned_blocks
    }
    cache1.commit_prefix(p1, raw_kv)
    assert cache1.ssd_store.writes == len(p1.left_aligned_blocks)
    del cache1

    # --- Process 2 (fresh restart): zero in-memory state, reloads manifest from SSD ---
    cache2 = ImplicitRadixCache(
        n_kv_heads=2,
        head_dim=32,
        min_prefix_tokens=192,
        trailing_window=64,
        ssd_cache_dir=ssd_dir,
        encrypt_ssd=True,
        encryption_key=enc_key,
        rope_layout=RoPELayout.PRE_ROPE,
    )
    assert cache2.reloaded_nodes_count == len(p1.left_aligned_blocks)

    p2 = compiler.compile(
        config=cfg,
        system_instruction="Use only the handbook.",
        user_query="Which manifold opens during emergency purge?",
        documents=[doc],
    )
    match = cache2.match_prefix(p2)
    assert match.tier == CacheTier.SSD
    assert match.matched_tokens >= 192
    assert match.milestone is not None

    pad = cache2.fork_query(match, p2, top_k_evidence=3)
    blocks_by_idx = {b.block_index: b.text for b in p2.left_aligned_blocks}
    restored_text = " ".join(blocks_by_idx[i] for i in pad.promoted_block_indices if i in blocks_by_idx)
    assert "KESTREL19" in restored_text
    pad.release()

    # Verify ZDR writes zero files on disk
    zdr_dir = tmp_path / "zdr_ssd"
    zdr_cache = ImplicitRadixCache(
        n_kv_heads=2,
        head_dim=32,
        min_prefix_tokens=192,
        trailing_window=64,
        ssd_cache_dir=zdr_dir,
        zdr=True,
    )
    zdr_cache.commit_prefix(p1, raw_kv)
    assert not zdr_dir.exists()


def test_prime_then_parallel_fanout_ordering_and_concurrency() -> None:
    """Verify Call 0 primes before Calls 1..4 run concurrently in deterministic output order."""
    lock = threading.Lock()
    timings: dict[str, tuple[float, float]] = {}

    class _TimedWorkerBackend:
        name = "timed_worker"

        def generate(
            self,
            compiled: CompiledPrompt,
            *,
            top_k_evidence: int = 8,
            previous_interaction_id: str | None = None,
            store: bool = False,
        ) -> InferenceResult:
            t_start = time.perf_counter()
            time.sleep(0.05)
            t_end = time.perf_counter()
            with lock:
                timings[compiled.active_query_text] = (t_start, t_end)
            return InferenceResult(
                text=f"ans:{compiled.active_query_text}",
                telemetry=UsageTelemetry(
                    total_input_tokens=compiled.total_tokens,
                    total_cached_tokens=0 if compiled.active_query_text == "q0" else compiled.total_tokens - 16,
                    cache_tier=CacheTier.MISS if compiled.active_query_text == "q0" else CacheTier.VRAM,
                    backend_name=self.name,
                ),
            )

    compiler = CanonicalPrefixCompiler(block_size=32, min_prefix_tokens=64, trailing_window=32)
    router = HybridPHOTONRouter(compiler, _TimedWorkerBackend(), Gemini4InteractionsBackend(live=False))
    queries = ["q0", "q1", "q2", "q3", "q4"]

    t0 = time.perf_counter()
    readers, _ = router.fan_out_local_then_synthesize(
        config=ModelConfig(),
        system_instruction="Sys.",
        documents=[DocumentRef("d", "hello " * 100)],
        sub_queries=queries,
        synthesis_prompt="Combine.",
        max_workers=4,
    )
    wall = time.perf_counter() - t0

    # Exact deterministic ordering preserved despite parallel execution
    assert [r.text for r in readers] == [f"ans:{q}" for q in queries]
    assert router.stats.local_calls == 5
    assert router.stats.fanout_local_reads == 5

    # Prime invariant: q0 finished before q1..q4 began
    q0_end = timings["q0"][1]
    for q in queries[1:]:
        assert timings[q][0] >= q0_end - 0.002

    # Parallelism invariant: q1..q4 must overlap in wall time (deterministic even on busy CI VMs)
    parallel_starts = [timings[q][0] for q in queries[1:]]
    parallel_ends = [timings[q][1] for q in queries[1:]]
    assert max(parallel_starts) < min(parallel_ends)
    assert wall < 0.40
