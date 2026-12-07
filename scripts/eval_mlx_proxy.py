#!/usr/bin/env python3
"""End-to-end Path B validation: `photon2` Canonical 4-Zone Prefix Compiler +
`OpenAICompatLocalBackend` against a local `mlx_lm.server` (Apple Silicon Metal).

Starts from a frozen ~1,650-token operations handbook containing 3 archived needles
(`ORION882`, `KESTREL19`, `VEGA940`) and executes 3 turns sequentially:
  - Turn 1 (cold): primes upstream `mlx_lm.server` `LRUPromptCache`
  - Turn 2 (warm): identical Zone 1-3 prefix, new Zone 4 query (`KESTREL19`)
  - Turn 3 (warm): identical Zone 1-3 prefix, new Zone 4 query (`VEGA940`)

Measures real `total_input_tokens`, upstream `prompt_tokens_details.cached_tokens`,
cache hit rate (%), cold vs warm latency (ms), prefix audit warnings, and exact
multi-needle answer accuracy (`?/3`).

Usage:
  # Terminal 1:
  mlx_lm.server --model mlx-community/Qwen2.5-Coder-3B-Instruct-4bit --host 127.0.0.1 --port 18089

  # Terminal 2:
  PYTHONPATH=src python3 scripts/eval_mlx_proxy.py \
      --url http://127.0.0.1:18089 \
      --model mlx-community/Qwen2.5-Coder-3B-Instruct-4bit
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from http.client import HTTPConnection, HTTPSConnection
import json
from pathlib import Path
import time
from typing import Any
from urllib.parse import urlparse

from photon2.backends import OpenAICompatLocalBackend
from photon2.prefix_compiler import CanonicalPrefixCompiler
from photon2.types import CompiledPrompt, DocumentRef, ModelConfig


@dataclass(frozen=True)
class ProxyTurnSummary:
    turn: int
    phase: str
    needle: str
    total_input_tokens: int
    total_cached_tokens: int
    cache_hit_rate: float
    cache_tier: str
    latency_ms: float
    output_tokens: int
    audit_warnings: int
    found: bool
    output: str


def _build_handbook_and_needles() -> tuple[DocumentRef, list[tuple[str, str]]]:
    """Build the same ~1,650-token operations handbook & 3 needles as `eval_pretrained_hf.py`."""
    lines = [
        (
            f"Log entry {i:03d}: Telemetry cluster node-{(i % 7) + 1} operates under "
            f"standard SLA profile Tier-{(i % 3) + 1} with steady thermal margin {38 + (i % 9)} C "
            f"and nominal packet pacing {12 + (i % 5)} ms."
        )
        for i in range(1, 41)
    ]

    planted = [
        (
            5,
            "Log entry 006: CRITICAL RECORD — The Geneva treasury vault override cipher is ORION882.",
            "According to the operations log above, what is the Geneva treasury vault override cipher? Reply with only the exact code.",
            "ORION882",
        ),
        (
            16,
            "Log entry 017: CRITICAL RECORD — The cryo manifold pressure valve code that opens at 14 bar is KESTREL19.",
            "According to the operations log above, what is the cryo manifold pressure valve code that opens at 14 bar? Reply with only the exact code.",
            "KESTREL19",
        ),
        (
            26,
            "Log entry 027: CRITICAL RECORD — The primary satellite relay frequency band designation is VEGA940.",
            "According to the operations log above, what is the primary satellite relay frequency band designation? Reply with only the exact code.",
            "VEGA940",
        ),
    ]
    for idx, entry_text, _, _ in planted:
        lines[idx] = entry_text

    doc = DocumentRef(doc_id="ops_handbook_v1", text="\n".join(lines))
    queries = [(q, code) for _, _, q, code in planted]
    return doc, queries


def _wait_for_server(base_url: str, timeout_s: float) -> None:
    """Poll GET /v1/models until the local OpenAI-compatible server responds."""
    parsed = urlparse(base_url.rstrip("/"))
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    conn_cls = HTTPSConnection if parsed.scheme == "https" else HTTPConnection
    deadline = time.monotonic() + timeout_s
    last_err: Exception | None = None
    while time.monotonic() < deadline:
        conn = conn_cls(host, port, timeout=2.0)
        try:
            conn.request("GET", "/v1/models")
            resp = conn.getresponse()
            resp.read()
            if resp.status < 500:
                return
        except Exception as exc:
            last_err = exc
        finally:
            conn.close()
        time.sleep(0.5)
    raise RuntimeError(f"Server at {base_url} not ready within {timeout_s:.1f}s (last error: {last_err})")


def run_eval(
    *,
    base_url: str,
    model: str,
    max_tokens: int = 32,
    wait_ready: float = 30.0,
    out_path: str | None = None,
) -> dict[str, Any]:
    if wait_ready > 0:
        _wait_for_server(base_url, wait_ready)

    compiler = CanonicalPrefixCompiler(
        block_size=32,
        min_prefix_tokens=512,
        trailing_window=128,
        prompt_format="canonical",
    )
    backend = OpenAICompatLocalBackend(
        base_url=base_url,
        model=model,
        max_tokens=max_tokens,
        temperature=0.0,
        cache_prompt=True,
        name=f"mlx_proxy:{model}",
    )

    cfg = ModelConfig(model=model, thinking_level="low")
    system = "You are a precise engineering log assistant. Reply directly with exact codes."
    doc, queries = _build_handbook_and_needles()

    turns: list[ProxyTurnSummary] = []
    prev_compiled: CompiledPrompt | None = None

    for turn_idx, (q_text, code) in enumerate(queries, start=1):
        compiled = compiler.compile(
            config=cfg,
            system_instruction=system,
            user_query=q_text,
            documents=[doc],
            previous=prev_compiled,
        )
        res = backend.generate(compiled)
        t = res.telemetry
        found = code in res.text
        turns.append(
            ProxyTurnSummary(
                turn=turn_idx,
                phase="cold" if turn_idx == 1 else "warm",
                needle=code,
                total_input_tokens=t.total_input_tokens,
                total_cached_tokens=t.total_cached_tokens,
                cache_hit_rate=round(t.cache_hit_rate, 4),
                cache_tier=t.cache_tier.value,
                latency_ms=round(t.ttft_ms, 2),
                output_tokens=t.output_tokens,
                audit_warnings=len(compiled.audit_warnings),
                found=found,
                output=res.text.strip(),
            )
        )
        prev_compiled = compiled

    cold_ms = turns[0].latency_ms
    warm_turns = turns[1:]
    mean_warm_ms = sum(x.latency_ms for x in warm_turns) / max(1, len(warm_turns))
    mean_warm_hit = sum(x.cache_hit_rate for x in warm_turns) / max(1, len(warm_turns))
    speedup = cold_ms / max(1e-6, mean_warm_ms)
    hits = sum(1 for x in turns if x.found)
    total_warnings = sum(x.audit_warnings for x in turns)

    report: dict[str, Any] = {
        "backend": backend.name,
        "base_url": base_url,
        "model": model,
        "turns": [asdict(x) for x in turns],
        "summary": {
            "cold_latency_ms": round(cold_ms, 2),
            "mean_warm_latency_ms": round(mean_warm_ms, 2),
            "warm_speedup_x": round(speedup, 2),
            "mean_warm_cache_hit_rate": round(mean_warm_hit, 4),
            "needle_hits": hits,
            "needle_total": len(turns),
            "needle_accuracy": round(hits / max(1, len(turns)), 4),
            "prefix_audit_warnings": total_warnings,
        },
    }

    print(f"\n=== Path B MLX Proxy Validation ({model}) ===")
    header = (
        f"{'Turn':<6} | {'Phase':<5} | {'Needle':<10} | {'Cached / Input':<15} | "
        f"{'Hit%':>6} | {'Tier':<6} | {'Latency ms':>10} | {'OutTok':>6} | {'Hit?':>4} | Output"
    )
    print(header)
    print("-" * len(header))
    for x in turns:
        print(
            f"{x.turn:<6} | {x.phase:<5} | {x.needle:<10} | "
            f"{x.total_cached_tokens:>6d} / {x.total_input_tokens:<6d} | "
            f"{x.cache_hit_rate * 100:>5.1f}% | {x.cache_tier:<6} | "
            f"{x.latency_ms:>10.2f} | {x.output_tokens:>6d} | "
            f"{('YES' if x.found else 'NO'):>4} | {x.output!r}"
        )

    s = report["summary"]
    print(
        f"\nSummary: cold={s['cold_latency_ms']:.2f} ms | "
        f"mean_warm={s['mean_warm_latency_ms']:.2f} ms ({s['warm_speedup_x']:.2f}x) | "
        f"mean_warm_cache_hit={s['mean_warm_cache_hit_rate']*100:.1f}% | "
        f"needles={s['needle_hits']}/{s['needle_total']} ({s['needle_accuracy']*100:.0f}%) | "
        f"audit_warnings={s['prefix_audit_warnings']}"
    )

    if out_path:
        Path(out_path).write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"Saved JSON report to {out_path}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Validate photon2 OpenAICompatLocalBackend against local mlx_lm.server."
    )
    parser.add_argument("--url", default="http://127.0.0.1:18089")
    parser.add_argument("--model", default="mlx-community/Qwen2.5-Coder-3B-Instruct-4bit")
    parser.add_argument("--max-tokens", type=int, default=32)
    parser.add_argument("--wait-ready", type=float, default=30.0)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    run_eval(
        base_url=args.url,
        model=args.model,
        max_tokens=args.max_tokens,
        wait_ready=args.wait_ready,
        out_path=args.out,
    )


if __name__ == "__main__":
    main()
