"""Command-line interface for photon2 (demo, benchmark, and manifest generation)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import tempfile
import time

import numpy as np

from .backends import Gemini4InteractionsBackend, LocalPHOTONBackend, PhotonV2Manifest
from .byte_engram import ByteEngramIndex
from .eval_harness import run_full_eval
from .k8v4 import apply_rope, dequantize_k8v4, quantize_k8v4
from .prefix_compiler import AppendOnlyEvidenceLedger, CanonicalPrefixCompiler, EvidenceChunk
from .radix_cache import ImplicitRadixCache
from .router import HybridPHOTONRouter
from .semigroup import audit_zero_breaker, compact_leaf_block, semigroup_merge_many
from .server import create_gateway_server
from .types import DocumentRef, ModelConfig, RoPELayout, ToolSpec


def _build_policy_manual(n_policies: int = 380) -> str:
    lines = []
    for i in range(1, n_policies + 1):
        tier = (i % 3) + 1
        region = (i % 5) + 1
        lines.append(
            f"Policy {i}: Standard SLA response window is {tier * 2} hours for Tier-{tier} "
            f"accounts in Region-{region}. Routine renewals process automatically."
        )
    # Plant two distinct needles inside the archived prefix (well before the 2,050-tok tail)
    lines[40] = (
        "Policy 41 (CRITICAL ESCALATION): Billing disputes above 5000 USD must route "
        "immediately to Zurich Regional Treasury under code ZRH-9941."
    )
    lines[220] = (
        "Policy 221 (DR RECOVERY): Cold standby failover for QuantumLedger clusters "
        "triggers after 17 seconds using quorum protocol HELIOS-7."
    )
    return "\n".join(lines)


def run_demo() -> int:
    print("=== photon2 (IPC-PHOTON v1) End-to-End Hybrid Demo ===\n")
    manual = _build_policy_manual(380)
    config = ModelConfig(model="gemini-4-neon", thinking_level="high")
    system = "Answer operations questions concisely using only the provided handbook."
    tools = [
        ToolSpec(
            name="lookup_order",
            description="Fetch live status for an order ID.",
            parameters={"type": "object", "properties": {"order_id": {"type": "string"}}},
        ),
        ToolSpec(
            name="search_incidents",
            description="Search historical incident tickets across regions.",
            defer_loading=True,
        ),
        ToolSpec(
            name="audit_ledger",
            description="Verify cryptographic ledger checkpoints.",
            defer_loading=True,
        ),
    ]

    with tempfile.TemporaryDirectory(prefix="photon2_demo_") as tmpdir:
        compiler = CanonicalPrefixCompiler(
            block_size=64,
            min_prefix_tokens=4096,
            trailing_window=2050,
        )
        cache = ImplicitRadixCache(
            n_kv_heads=4,
            head_dim=64,
            min_prefix_tokens=4096,
            trailing_window=2050,
            ssd_cache_dir=Path(tmpdir) / "nvme_k8v4",
            encrypt_ssd=True,
            rope_layout=RoPELayout.PRE_ROPE,
        )
        local_be = LocalPHOTONBackend(cache)
        cloud_be = Gemini4InteractionsBackend(live=False)
        router = HybridPHOTONRouter(compiler, local_be, cloud_be)

        doc = DocumentRef(doc_id="ops_handbook_v1", text=manual)

        # 1. Cold local prefill on Q1 (Billing disputes needle)
        r1 = router.route(
            config=config,
            system_instruction=system,
            user_query="Where do billing disputes above 5000 USD route and what is the code?",
            tools=tools,
            documents=[doc],
            private=True,
            session_id="demo_local",
        )
        print(
            f"[1] Cold Local PHOTON   | tier={r1.telemetry.cache_tier.value:<6} "
            f"| cached={r1.telemetry.total_cached_tokens:5d}/{r1.telemetry.total_input_tokens} "
            f"({r1.telemetry.cache_hit_rate:5.1%}) | promoted={list(r1.promoted_block_indices[:4])} "
            f"| ttft={r1.telemetry.ttft_ms:.2f} ms"
        )

        # 2. Warm local Fork-on-Query on Q2 (HELIOS-7 needle — totally different evidence blocks!)
        r2 = router.route(
            config=config,
            system_instruction=system,
            user_query="What quorum protocol handles QuantumLedger cold standby failover?",
            tools=tools,
            documents=[doc],
            private=True,
            session_id="demo_local",
        )
        print(
            f"[2] Warm Fork-on-Query  | tier={r2.telemetry.cache_tier.value:<6} "
            f"| cached={r2.telemetry.total_cached_tokens:5d}/{r2.telemetry.total_input_tokens} "
            f"({r2.telemetry.cache_hit_rate:5.1%}) | promoted={list(r2.promoted_block_indices[:4])} "
            f"| ttft={r2.telemetry.ttft_ms:.2f} ms"
        )

        # 3. TPM-free 6-agent parallel fan-out locally -> 1 cloud Gemini 4 synthesis turn
        ledger = AppendOnlyEvidenceLedger()
        ledger.commit_initial([EvidenceChunk("ops_handbook_v1", "ops_handbook_v1", 0, manual)])
        sub_qs = [
            "What code applies to billing disputes above 5000 USD?",
            "Which protocol handles QuantumLedger failover?",
            "What is the SLA for Tier-1 accounts?",
            "What is the SLA for Tier-2 accounts?",
            "What is the SLA for Tier-3 accounts?",
            "Where is Zurich Regional Treasury referenced?",
        ]
        readers, synth1 = router.fan_out_local_then_synthesize(
            config=config,
            system_instruction=system,
            documents=[doc],
            sub_queries=sub_qs,
            synthesis_prompt="Summarize escalation and DR policies into an executive brief.",
            tools=tools,
            ledger=ledger,
        )
        print(
            f"[3] 6x Local Fan-Out    | local_reads={len(readers)} | cloud_tpm_saved="
            f"{sum(r.telemetry.total_input_tokens for r in readers):,} tok | "
            f"avg_local_hit={sum(r.telemetry.cache_hit_rate for r in readers)/len(readers):.1%}"
        )
        print(
            f"[4] Cloud Synth Call 1  | tier={synth1.telemetry.cache_tier.value:<14} "
            f"| cached={synth1.telemetry.total_cached_tokens:5d}/{synth1.telemetry.total_input_tokens} "
            f"({synth1.telemetry.cache_hit_rate:5.1%}) | cost=${synth1.telemetry.estimated_cost_usd:.5f}"
        )

        # 4. Second frontier call reusing the exact same Zone 1-3 prefix -> hits Gemini 4 95% cache!
        synth2 = router.route(
            config=config,
            system_instruction=system,
            user_query="Now list every numeric threshold (USD amounts and failover seconds) from the handbook.",
            tools=tools,
            documents=ledger.initial_documents,
            require_frontier=True,
            session_id="demo_cloud",
        )
        print(
            f"[5] Cloud Synth Call 2  | tier={synth2.telemetry.cache_tier.value:<14} "
            f"| cached={synth2.telemetry.total_cached_tokens:5d}/{synth2.telemetry.total_input_tokens} "
            f"({synth2.telemetry.cache_hit_rate:5.1%}) | cost=${synth2.telemetry.estimated_cost_usd:.5f} "
            f"(saved ${synth2.telemetry.savings_usd:.5f})"
        )

        print(
            f"\nSummary: local_calls={router.stats.local_calls}, cloud_calls={router.stats.cloud_calls}, "
            f"local_hit_rate={router.stats.local_cache_hit_rate:.1%}, "
            f"cloud_hit_rate={router.stats.cloud_cache_hit_rate:.1%}, "
            f"tpm_saved_locally={router.stats.tpm_tokens_saved_locally:,} tok, "
            f"ssd_encrypted_bytes={cache.ssd_store.used_bytes:,} B"
        )
    return 0


def run_bench() -> int:
    rng = np.random.default_rng(42)

    # 1. k8v4 quantization accuracy + compression ratio (head_dim=128, group=32)
    h_kv, t_len, head_dim = 8, 256, 128
    k_pre = rng.standard_normal((h_kv, t_len, head_dim), dtype=np.float32)
    v_raw = rng.standard_normal((h_kv, t_len, head_dim), dtype=np.float32)

    t0 = time.perf_counter()
    qblk = quantize_k8v4(k_pre, v_raw, group_size=32, rope_layout=RoPELayout.PRE_ROPE)
    k_rec_rot, v_rec = dequantize_k8v4(qblk, target_position_offset=16384)
    k8v4_ms = (time.perf_counter() - t0) * 1000.0

    k_ref_rot = apply_rope(k_pre, np.arange(16384, 16384 + t_len, dtype=np.float32))
    k_cos = float(
        np.sum(k_ref_rot * k_rec_rot)
        / (np.linalg.norm(k_ref_rot) * np.linalg.norm(k_rec_rot))
    )
    v_cos = float(
        np.sum(v_raw * v_rec) / (np.linalg.norm(v_raw) * np.linalg.norm(v_rec))
    )

    # 2. Semigroup hierarchical compaction + Zero-Breaker audit across 8 x 64 = 512 tokens
    leaves = []
    raw_chunks = []
    for b in range(8):
        kb = rng.standard_normal((4, 64, 64), dtype=np.float32)
        vb = rng.standard_normal((4, 64, 64), dtype=np.float32)
        raw_chunks.append(kb)
        leaves.append(compact_leaf_block(kb, vb, block_index=b))
    parent = semigroup_merge_many(leaves)
    all_raw_k = np.concatenate(raw_chunks, axis=1)  # (4, 512, 64)
    queries = rng.standard_normal((4, 1024, 64), dtype=np.float32)
    violations, total_checks = audit_zero_breaker(parent, all_raw_k, queries)

    # 3. Byte-Engram indexing & retrieval over 2,000 blocks (~128K tokens)
    idx = ByteEngramIndex()
    t_idx0 = time.perf_counter()
    for b in range(2000):
        if b == 1337:
            txt = "Project Obsidian relies on Hyperion-9 cryo valves at sector omega-42."
        else:
            txt = f"Routine telemetry packet {b} region {b % 12} nominal sensor stream active."
        idx.add_block(b, txt)
    idx_ms = (time.perf_counter() - t_idx0) * 1000.0

    t_q0 = time.perf_counter()
    hits = idx.retrieve("Which cryo valves does Project Obsidian use?", top_k=5)
    query_ms = (time.perf_counter() - t_q0) * 1000.0

    report = {
        "k8v4_compression_ratio_vs_bf16": round(qblk.compression_ratio, 3),
        "k8v4_pre_rope_rotated_k_cosine": round(k_cos, 6),
        "k8v4_v_cosine": round(v_cos, 6),
        "k8v4_roundtrip_ms": round(k8v4_ms, 2),
        "semigroup_512tok_compression_vs_bf16": round(parent.compression_ratio_vs_bf16(), 1),
        "zero_breaker_violations": violations,
        "zero_breaker_total_checks": total_checks,
        "byte_engram_2000_blocks_index_ms": round(idx_ms, 2),
        "byte_engram_query_ms": round(query_ms, 2),
        "byte_engram_top1_block": hits[0].block_index if hits else None,
        "byte_engram_needle_found_at_top1": bool(hits and hits[0].block_index == 1337),
    }
    print(json.dumps(report, indent=2))
    return 0


def run_manifest(model_id: str, out: str | None) -> int:
    manifest = PhotonV2Manifest(
        model_id=model_id,
        base_format="gguf",
        base_shards=(f"{model_id}-00001-of-00002.gguf", f"{model_id}-00002-of-00002.gguf"),
        base_sha256="0" * 64,
        semigroup_adapter=f"{model_id}.photon-semigroup.safetensors",
        chunk_alignment="left",
        rope_layout="pre_rope",
    )
    if out:
        path = manifest.write(out)
        print(f"Wrote validated .photon v2 manifest to {path}")
    else:
        print(manifest.to_json())
    return 0


def run_eval(live_gemini: bool, out: str | None) -> int:
    report = run_full_eval(live_gemini=live_gemini)
    rendered = json.dumps(report, indent=2)
    if out:
        path = Path(out)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(rendered, encoding="utf-8")
        print(f"Wrote evaluation report to {path}")
    print(rendered)
    return 0


def run_live_smoke(model: str, dry_run: bool, stateless: bool = False) -> int:
    """Minimal 2-call Gemini Implicit Caching verification (API-key-only)."""
    compiler = CanonicalPrefixCompiler(
        block_size=64, min_prefix_tokens=4096, trailing_window=2050
    )
    cfg = ModelConfig(model=model, thinking_level="low")
    system = "Answer policy questions in one concise sentence using only the manual."
    manual = "\n".join(
        f"Policy {i}: Standard SLA response window is 4 hours for tier {i % 3 + 1} "
        f"accounts. Escalate billing disputes above 5000 USD to regional finance."
        for i in range(1, 360)
    )
    doc = DocumentRef(doc_id="smoke_manual", text=manual)

    p1 = compiler.compile(
        config=cfg,
        system_instruction=system,
        user_query="What is the standard SLA response window?",
        documents=[doc],
    )
    backend = Gemini4InteractionsBackend(live=not dry_run)
    use_store = not stateless
    r1 = backend.generate(p1, store=use_store)
    raw1 = backend.last_raw_usage

    if stateless or dry_run:
        p2 = compiler.compile(
            config=cfg,
            system_instruction=system,
            user_query="Where should billing disputes above 5000 USD be escalated?",
            documents=[doc],
            previous=p1,
        )
        r2 = backend.generate(p2, store=False)
    else:
        # Stateful chaining via previous_interaction_id while resending identical config/system
        p2 = compiler.compile(
            config=cfg,
            system_instruction=system,
            user_query="Where should billing disputes above 5000 USD be escalated?",
        )
        r2 = backend.generate(p2, previous_interaction_id=r1.interaction_id, store=True)
    raw2 = backend.last_raw_usage

    mode = (
        "DRY-RUN (offline simulator)"
        if dry_run
        else f"LIVE (GEMINI_API_KEY, {'stateless' if stateless else 'previous_interaction_id'})"
    )
    print(f"=== photon2 live-smoke [{mode}] model={model} ===")
    for idx, (res, comp, raw_u) in enumerate(((r1, p1, raw1), (r2, p2, raw2)), start=1):
        t = res.telemetry
        print(
            f"[Call {idx}] tier={t.cache_tier.value:<14} | cached={t.total_cached_tokens:5d}/"
            f"{t.total_input_tokens} ({t.cache_hit_rate:5.1%}) | cost=${t.estimated_cost_usd:.5f} "
            f"(saved ${t.savings_usd:.5f}) | warnings={len(comp.audit_warnings)}"
        )
        if raw_u is not None:
            print(f"         raw_usage: {json.dumps(raw_u, sort_keys=True)}")
        print(f"         answer: {res.text[:160]}")
    return 0


def run_serve(args: argparse.Namespace) -> int:
    server, state = create_gateway_server(
        host=args.host,
        port=args.port,
        ssd_cache_dir=args.ssd_dir,
        encrypt_ssd=not args.no_encrypt,
        live_gemini=args.live_gemini,
        use_torch_mini=args.torch_mini,
        hf_model=args.hf_model,
        hf_device=args.hf_device,
        local_openai_url=args.local_url,
        local_openai_model=args.local_model,
        local_openai_api_key=args.local_api_key,
        min_prefix_tokens=args.min_prefix_tokens,
        trailing_window=args.trailing_window,
    )
    addr, bound_port = server.server_address
    print(
        f"photon2 gateway listening on http://{addr}:{bound_port} "
        f"(backend={state.backend_label}, live_gemini={args.live_gemini}, "
        f"ssd_dir={args.ssd_dir or 'RAM-only/ZDR'})"
    )
    print(
        "Endpoints: POST /v1beta/interactions | POST /v1/chat/completions | "
        "POST /v1/fanout | POST /v1/audit | GET /v1/cache/stats | GET /metrics | GET /health"
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down photon2 gateway...")
    finally:
        server.server_close()
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="photon2",
        description="IPC-PHOTON v1 — Implicit PHOTON Cache Engine & Hybrid Gemini 4 Router",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("demo", help="Run end-to-end local + Gemini 4 hybrid implicit caching demo")
    sub.add_parser("bench", help="Run k8v4, Zero-Breaker Semigroup, and Byte-Engram benchmarks")

    e_parser = sub.add_parser(
        "eval",
        help="Run reproducible 3-suite evaluation (Full-KV vs PHOTON2, Naive RAG vs Ledger, C11 speedup)",
    )
    e_parser.add_argument("--live-gemini", action="store_true", help="Run cloud arm against live Gemini 4 API")
    e_parser.add_argument("--out", default=None, help="Optional JSON output file path")

    ls_parser = sub.add_parser(
        "live-smoke",
        help="Minimal 2-call Gemini Implicit Caching check (GEMINI_API_KEY only)",
    )
    ls_parser.add_argument("--model", default="gemini-3.5-flash-lite")
    ls_parser.add_argument("--stateless", action="store_true", help="Use store=False instead of previous_interaction_id")
    ls_parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run against offline simulator without making network calls",
    )

    m_parser = sub.add_parser("manifest", help="Emit a validated .photon v2 open manifest")
    m_parser.add_argument("--model-id", default="Qwen3.5-4B")
    m_parser.add_argument("--out", default=None)

    s_parser = sub.add_parser(
        "serve",
        help="Start drop-in HTTP gateway (Gemini 4 Interactions + OpenAI Chat + SSE + /v1/fanout + /metrics)",
    )
    s_parser.add_argument("--host", default="127.0.0.1")
    s_parser.add_argument("--port", type=int, default=8088)
    s_parser.add_argument("--ssd-dir", default=None, help="Directory for encrypted k8v4 NVMe cache (omit for ZDR)")
    s_parser.add_argument("--no-encrypt", action="store_true", help="Disable AES-256-GCM encryption on SSD tier")
    s_parser.add_argument("--live-gemini", action="store_true", help="Send frontier calls to live google-genai API")
    s_parser.add_argument("--torch-mini", action="store_true", help="Use tiny CPU-safe frozen PyTorch Transformer")
    s_parser.add_argument("--hf-model", default=None, help="Local path or HuggingFace model ID to wrap with Photon2TorchEngine")
    s_parser.add_argument("--hf-device", default="cpu", help="Torch device for --hf-model (cpu, cuda, mps)")
    s_parser.add_argument("--local-url", default=None, help="OpenAI-compatible local server URL (llama-server, Ollama, MLX-LM, vLLM)")
    s_parser.add_argument("--local-model", default="local-model", help="Model name for --local-url")
    s_parser.add_argument("--local-api-key", default=None, help="Optional API key for --local-url")
    s_parser.add_argument("--min-prefix-tokens", type=int, default=4096)
    s_parser.add_argument("--trailing-window", type=int, default=2050)

    args = parser.parse_args(argv)
    if args.cmd == "demo":
        return run_demo()
    if args.cmd == "bench":
        return run_bench()
    if args.cmd == "eval":
        return run_eval(args.live_gemini, args.out)
    if args.cmd == "live-smoke":
        return run_live_smoke(args.model, args.dry_run, args.stateless)
    if args.cmd == "manifest":
        return run_manifest(args.model_id, args.out)
    if args.cmd == "serve":
        return run_serve(args)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
