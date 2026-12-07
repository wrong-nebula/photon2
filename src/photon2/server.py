"""Zero-dependency Drop-In HTTP Gateway for photon2 (`photon2 serve`).

Exposes a thread-safe local/self-hosted server speaking:
  - POST /v1beta/interactions   (Gemini 4 Interactions API–compatible)
  - POST /v1/chat/completions   (OpenAI Chat Completions–compatible)
  - POST /v1/fanout             (TPM-free local multi-agent fan-out + 1 cloud synthesis)
  - POST /v1/audit              (Zero-execution 4-zone prefix cache-bust auditor)
  - GET  /v1/cache/stats        (JSON cache, cost, and TPM savings telemetry)
  - GET  /metrics               (Prometheus exposition text metrics)
  - GET  /health                (Liveness and backend capabilities)

Cleanly separates `Photon2GatewayApp.dispatch()` from `ThreadingHTTPServer` so every
endpoint can be embedded in ASGI/WSGI/custom servers or tested in-process without sockets.
"""

from __future__ import annotations

from collections import deque
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import threading
import time
from typing import Any
from urllib.parse import urlparse

from .backends import (
    Gemini4InteractionsBackend,
    HTTPJsonTransport,
    LocalPHOTONBackend,
    OpenAICompatLocalBackend,
)
from .dashboard import DASHBOARD_HTML
from .prefix_compiler import AppendOnlyEvidenceLedger, CanonicalPrefixCompiler, EvidenceChunk
from .radix_cache import ImplicitRadixCache
from .router import HybridPHOTONRouter
from .types import DocumentRef, InferenceResult, ModelConfig, RoPELayout, ToolSpec, TurnStep

MAX_REQUEST_BODY_BYTES = 32 * 1024 * 1024  # 32 MiB safety cap


def _parse_tools(raw_tools: list[dict[str, Any]] | None) -> list[ToolSpec]:
    if not raw_tools:
        return []
    out: list[ToolSpec] = []
    for item in raw_tools:
        if not isinstance(item, dict):
            continue
        t_type = item.get("type", "function")
        if t_type == "tool_search":
            continue
        fn = item.get("function") if isinstance(item.get("function"), dict) else item
        name = str(fn.get("name", "")).strip()
        if not name:
            continue
        kind = "mcp" if t_type == "mcp" else ("builtin" if t_type == "builtin" else "custom")
        out.append(
            ToolSpec(
                name=name,
                description=str(fn.get("description", "")),
                parameters=dict(fn.get("parameters") or {}),
                defer_loading=bool(item.get("defer_loading", fn.get("defer_loading", False))),
                kind=kind,  # type: ignore[arg-type]
                short_description=fn.get("short_description"),
            )
        )
    return out


def _extract_interactions_parts(raw_input: Any) -> tuple[list[DocumentRef], str]:
    """Split Gemini Interactions `input` into immutable Zone 3 docs and Zone 4 active query."""
    if isinstance(raw_input, str):
        return [], raw_input
    if not isinstance(raw_input, list) or not raw_input:
        return [], ""

    docs: list[DocumentRef] = []
    text_blocks: list[str] = []
    for idx, part in enumerate(raw_input):
        if isinstance(part, str):
            text_blocks.append(part)
            continue
        if not isinstance(part, dict):
            continue
        ptype = part.get("type", "text")
        if ptype == "document" or part.get("uri"):
            docs.append(
                DocumentRef(
                    doc_id=str(part.get("doc_id") or f"doc_{idx}"),
                    text=str(part.get("text", "")),
                    uri=part.get("uri"),
                    mime_type=str(part.get("mime_type", "text/plain")),
                )
            )
        elif ptype == "text":
            text_blocks.append(str(part.get("text", "")))

    if len(text_blocks) > 1:
        for i, txt in enumerate(text_blocks[:-1]):
            docs.append(DocumentRef(doc_id=f"prefix_text_{i}", text=txt))
        return docs, text_blocks[-1]
    return docs, (text_blocks[0] if text_blocks else "")


def _extract_openai_messages(
    messages: list[dict[str, Any]],
) -> tuple[str, list[DocumentRef], list[TurnStep], str]:
    """Map OpenAI chat messages cleanly onto Zone 3 (system + docs + history) and Zone 4 (query)."""
    system_parts: list[str] = []
    docs: list[DocumentRef] = []
    history: list[TurnStep] = []
    non_system: list[dict[str, Any]] = []

    for msg in messages:
        role = str(msg.get("role", "user"))
        content = msg.get("content", "")
        if isinstance(content, list):
            parts = []
            for p in content:
                if isinstance(p, dict) and p.get("type") == "text":
                    parts.append(str(p.get("text", "")))
                elif isinstance(p, str):
                    parts.append(p)
            content_str = "\n".join(parts)
        else:
            content_str = str(content)

        if role in ("system", "developer"):
            system_parts.append(content_str)
        else:
            non_system.append({"role": role, "content": content_str, "raw": msg})

    if not non_system:
        return "\n".join(system_parts), docs, history, ""

    for item in non_system[:-1]:
        role = item["role"]
        mapped_role = "model" if role == "assistant" else ("tool" if role == "tool" else "user")
        raw_msg = item["raw"]
        history.append(
            TurnStep(
                role=mapped_role,  # type: ignore[arg-type]
                content=item["content"],
                thought=raw_msg.get("thought"),
                signature=raw_msg.get("signature"),
                tool_name=raw_msg.get("name"),
            )
        )
    return "\n".join(system_parts), docs, history, non_system[-1]["content"]


def _json_response(
    payload: dict[str, Any], status: HTTPStatus = HTTPStatus.OK
) -> tuple[int, str, bytes]:
    return (
        int(status),
        "application/json; charset=utf-8",
        json.dumps(payload, ensure_ascii=False).encode("utf-8"),
    )


def _chunk_stream_text(text: str, words_per_chunk: int = 4) -> list[str]:
    """Split response text into lossless streaming chunks preserving exact spacing."""
    if not text:
        return []
    tokens = text.split(" ")
    chunks: list[str] = []
    for i in range(0, len(tokens), words_per_chunk):
        piece = " ".join(tokens[i : i + words_per_chunk])
        if i + words_per_chunk < len(tokens):
            piece += " "
        chunks.append(piece)
    return chunks


def _format_openai_sse(
    *,
    cmpl_id: str,
    created: int,
    model: str,
    text: str,
    usage: dict[str, Any],
    x_photon2: dict[str, Any],
) -> bytes:
    """Format OpenAI-compatible Server-Sent Events (`text/event-stream`)."""
    events: list[str] = []
    chunks = _chunk_stream_text(text) or [""]
    for idx, piece in enumerate(chunks):
        delta: dict[str, Any] = {"content": piece}
        if idx == 0:
            delta["role"] = "assistant"
        frame = {
            "id": cmpl_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model,
            "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
        }
        events.append(f"data: {json.dumps(frame, ensure_ascii=False)}\n\n")

    final_frame = {
        "id": cmpl_id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
        "usage": usage,
        "x_photon2": x_photon2,
    }
    events.append(f"data: {json.dumps(final_frame, ensure_ascii=False)}\n\n")
    events.append("data: [DONE]\n\n")
    return "".join(events).encode("utf-8")


def _format_interactions_sse(
    *,
    interaction_id: str,
    model: str,
    text: str,
    usage: dict[str, Any],
    photon2_meta: dict[str, Any],
) -> bytes:
    """Format Gemini 4 Interactions API–compatible Server-Sent Events."""
    events: list[str] = [
        f"event: interaction.start\ndata: {json.dumps({'id': interaction_id, 'model': model})}\n\n"
    ]
    for piece in _chunk_stream_text(text):
        delta = {"delta": {"type": "text", "text": piece}}
        events.append(f"event: content.delta\ndata: {json.dumps(delta, ensure_ascii=False)}\n\n")
    complete = {
        "id": interaction_id,
        "model": model,
        "output_text": text,
        "usage": usage,
        "photon2": photon2_meta,
    }
    events.append(
        f"event: interaction.complete\ndata: {json.dumps(complete, ensure_ascii=False)}\n\n"
    )
    return "".join(events).encode("utf-8")


class Photon2GatewayState:
    """Thread-safe container holding router, cache, and per-session ledgers."""

    def __init__(
        self,
        router: HybridPHOTONRouter,
        cache: ImplicitRadixCache,
        *,
        backend_label: str = "local_photon",
    ) -> None:
        self.router = router
        self.cache = cache
        self.backend_label = backend_label
        self.lock = threading.Lock()
        self.started_at = time.time()
        self._ledgers: dict[str, AppendOnlyEvidenceLedger] = {}
        self.recent_requests: deque[dict[str, Any]] = deque(maxlen=25)

    def record_recent(
        self, endpoint: str, res: InferenceResult, warnings: tuple[str, ...]
    ) -> None:
        t = res.telemetry
        self.recent_requests.append(
            {
                "timestamp": round(time.time(), 3),
                "endpoint": endpoint,
                "backend": t.backend_name,
                "cache_tier": t.cache_tier.value,
                "cached_tokens": t.total_cached_tokens,
                "input_tokens": t.total_input_tokens,
                "cache_hit_rate": round(t.cache_hit_rate, 4),
                "ttft_ms": round(t.ttft_ms, 3),
                "route_reason": t.route_reason,
                "audit_warnings": list(warnings),
            }
        )

    def stats_dict(self) -> dict[str, Any]:
        s = self.router.stats
        c = self.cache
        return {
            "uptime_seconds": round(time.time() - self.started_at, 2),
            "backend": self.backend_label,
            "local_calls": s.local_calls,
            "cloud_calls": s.cloud_calls,
            "escalated_calls": s.escalated_calls,
            "snapback_deflections": s.snapback_deflections,
            "fanout_local_reads": s.fanout_local_reads,
            "local_cache_hit_rate": round(s.local_cache_hit_rate, 4),
            "cloud_cache_hit_rate": round(s.cloud_cache_hit_rate, 4),
            "total_local_input_tokens": s.total_local_input_tokens,
            "total_local_cached_tokens": s.total_local_cached_tokens,
            "total_cloud_input_tokens": s.total_cloud_input_tokens,
            "total_cloud_cached_tokens": s.total_cloud_cached_tokens,
            "tpm_tokens_saved_locally": s.tpm_tokens_saved_locally,
            "total_cost_usd": round(s.total_cost_usd, 6),
            "total_savings_usd": round(s.total_savings_usd, 6),
            "cache_tiers": {
                "vram_used_bytes": c.vram_used_bytes,
                "ram_used_bytes": c.ram_used_bytes,
                "ssd_used_bytes": c.ssd_store.used_bytes,
                "vram_hits": c.vram_hits,
                "ram_hits": c.ram_hits,
                "ssd_hits": c.ssd_hits,
                "misses": c.misses,
                "vram_evictions": c.vram_evictions,
                "ram_evictions": c.ram_evictions,
                "reloaded_nodes_count": c.reloaded_nodes_count,
            },
            "recent_requests": list(self.recent_requests),
        }

    def prometheus_metrics(self) -> str:
        d = self.stats_dict()
        ct = d["cache_tiers"]
        lines = [
            "# HELP photon2_calls_total Total routed inference calls by target",
            "# TYPE photon2_calls_total counter",
            f'photon2_calls_total{{target="local"}} {d["local_calls"]}',
            f'photon2_calls_total{{target="cloud"}} {d["cloud_calls"]}',
            f'photon2_calls_total{{target="escalated"}} {d["escalated_calls"]}',
            "# HELP photon2_snapback_deflections_total Short follow-up turns deflected locally",
            "# TYPE photon2_snapback_deflections_total counter",
            f'photon2_snapback_deflections_total {d["snapback_deflections"]}',
            "# HELP photon2_tpm_tokens_saved_total Cloud TPM tokens saved via local PHOTON execution",
            "# TYPE photon2_tpm_tokens_saved_total counter",
            f'photon2_tpm_tokens_saved_total {d["tpm_tokens_saved_locally"]}',
            "# HELP photon2_cache_hit_rate Ratio of cached input tokens to total input tokens",
            "# TYPE photon2_cache_hit_rate gauge",
            f'photon2_cache_hit_rate{{target="local"}} {d["local_cache_hit_rate"]}',
            f'photon2_cache_hit_rate{{target="cloud"}} {d["cloud_cache_hit_rate"]}',
            "# HELP photon2_cache_bytes Current cache storage bytes by tier",
            "# TYPE photon2_cache_bytes gauge",
            f'photon2_cache_bytes{{tier="vram"}} {ct["vram_used_bytes"]}',
            f'photon2_cache_bytes{{tier="ram"}} {ct["ram_used_bytes"]}',
            f'photon2_cache_bytes{{tier="ssd"}} {ct["ssd_used_bytes"]}',
            "# HELP photon2_cost_usd_total Estimated cumulative cloud spend and savings in USD",
            "# TYPE photon2_cost_usd_total counter",
            f'photon2_cost_usd_total{{kind="spent"}} {d["total_cost_usd"]}',
            f'photon2_cost_usd_total{{kind="saved"}} {d["total_savings_usd"]}',
        ]
        return "\n".join(lines) + "\n"


class Photon2GatewayApp:
    """Transport-agnostic HTTP router for photon2 (usable via HTTP server or in-process)."""

    def __init__(self, state: Photon2GatewayState) -> None:
        self.state = state

    def _photon_meta(self, res: InferenceResult, warnings: tuple[str, ...]) -> dict[str, Any]:
        t = res.telemetry
        return {
            "backend": t.backend_name,
            "cache_tier": t.cache_tier.value,
            "cache_hit_rate": round(t.cache_hit_rate, 4),
            "promoted_raw_blocks": t.promoted_raw_blocks,
            "promoted_block_indices": list(res.promoted_block_indices),
            "route_reason": t.route_reason,
            "ttft_ms": round(t.ttft_ms, 3),
            "estimated_cost_usd": round(t.estimated_cost_usd, 6),
            "savings_usd": round(t.savings_usd, 6),
            "audit_warnings": list(warnings),
        }

    def dispatch(
        self, method: str, raw_path: str, raw_body: bytes = b""
    ) -> tuple[int, str, bytes]:
        """Dispatch an HTTP request and return `(status_code, content_type, body_bytes)`."""
        path = urlparse(raw_path).path
        upper = method.upper()

        if upper == "GET":
            if path in ("/", "/dashboard"):
                return (
                    int(HTTPStatus.OK),
                    "text/html; charset=utf-8",
                    DASHBOARD_HTML.encode("utf-8"),
                )
            if path == "/health":
                return _json_response(
                    {
                        "status": "ok",
                        "version": "0.1.0",
                        "spec": "IPC-PHOTON v1",
                        "backend": self.state.backend_label,
                    }
                )
            if path == "/v1/cache/stats":
                with self.state.lock:
                    return _json_response(self.state.stats_dict())
            if path == "/metrics":
                with self.state.lock:
                    text = self.state.prometheus_metrics()
                return (
                    int(HTTPStatus.OK),
                    "text/plain; version=0.0.4; charset=utf-8",
                    text.encode("utf-8"),
                )
            return _json_response({"error": f"Not found: {path}"}, HTTPStatus.NOT_FOUND)

        if upper != "POST":
            return _json_response({"error": f"Method not allowed: {upper}"}, HTTPStatus.METHOD_NOT_ALLOWED)

        if len(raw_body) > MAX_REQUEST_BODY_BYTES:
            return _json_response(
                {"error": f"Request body exceeds {MAX_REQUEST_BODY_BYTES} byte limit"},
                HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
            )
        try:
            body = json.loads(raw_body.decode("utf-8")) if raw_body else {}
        except Exception as exc:
            return _json_response({"error": f"Invalid JSON: {exc}"}, HTTPStatus.BAD_REQUEST)
        if not isinstance(body, dict):
            return _json_response({"error": "JSON body must be an object"}, HTTPStatus.BAD_REQUEST)

        if path == "/v1beta/interactions":
            return self._handle_interactions(body)
        if path == "/v1/chat/completions":
            return self._handle_chat_completions(body)
        if path == "/v1/fanout":
            return self._handle_fanout(body)
        if path == "/v1/audit":
            return self._handle_audit(body)
        return _json_response({"error": f"Not found: {path}"}, HTTPStatus.NOT_FOUND)

    def _handle_interactions(self, body: dict[str, Any]) -> tuple[int, str, bytes]:
        gen_cfg = body.get("generation_config") or {}
        x_opts = body.get("x_photon2") or {}
        resp_fmt = body.get("response_format")
        schema = resp_fmt.get("json_schema") if isinstance(resp_fmt, dict) else None
        cfg = ModelConfig(
            model=str(body.get("model", "gemini-4-neon")),
            thinking_level=gen_cfg.get("thinking_level", "high"),
            structured_json_mode=bool(resp_fmt is not None),
        )
        tools = _parse_tools(body.get("tools"))
        docs, query = _extract_interactions_parts(body.get("input"))
        sys_inst = str(body.get("system_instruction", ""))
        session_id = str(x_opts.get("session_id") or body.get("previous_interaction_id") or "default")

        with self.state.lock:
            prev = self.state.router._last_compiled_by_session.get(session_id)
            audit_compiled = self.state.router.compiler.compile(
                config=cfg,
                system_instruction=sys_inst,
                user_query=query,
                tools=tools,
                documents=docs,
                response_schema=schema,
                previous=prev,
            )
            res = self.state.router.route(
                config=cfg,
                system_instruction=sys_inst,
                user_query=query,
                tools=tools,
                documents=docs,
                response_schema=schema,
                session_id=session_id,
                private=bool(x_opts.get("private", False)),
                require_frontier=bool(x_opts.get("require_frontier", False)),
                long_decode=bool(x_opts.get("long_decode", False)),
                top_k_evidence=int(x_opts.get("top_k_evidence", 8)),
            )
            self.state.record_recent("/v1beta/interactions", res, audit_compiled.audit_warnings)

        t = res.telemetry
        interaction_id = res.interaction_id or f"p2_{int(time.time() * 1000)}"
        usage_dict = {
            "total_input_tokens": t.total_input_tokens,
            "total_cached_tokens": t.total_cached_tokens,
            "uncached_input_tokens": t.uncached_input_tokens,
            "total_output_tokens": t.output_tokens,
            "total_thought_tokens": t.thought_tokens,
        }
        meta = self._photon_meta(res, audit_compiled.audit_warnings)
        if bool(body.get("stream", False)):
            sse = _format_interactions_sse(
                interaction_id=interaction_id,
                model=cfg.model,
                text=res.text,
                usage=usage_dict,
                photon2_meta=meta,
            )
            return int(HTTPStatus.OK), "text/event-stream; charset=utf-8", sse
        return _json_response(
            {
                "id": interaction_id,
                "model": cfg.model,
                "output_text": res.text,
                "usage": usage_dict,
                "photon2": meta,
            }
        )

    def _handle_chat_completions(self, body: dict[str, Any]) -> tuple[int, str, bytes]:
        messages = body.get("messages")
        if not isinstance(messages, list) or not messages:
            return _json_response({"error": "messages must be a non-empty list"}, HTTPStatus.BAD_REQUEST)
        x_opts = body.get("x_photon2") or {}
        resp_fmt = body.get("response_format")
        schema = resp_fmt.get("json_schema") if isinstance(resp_fmt, dict) else None
        cfg = ModelConfig(
            model=str(body.get("model", "gemini-4-neon")),
            thinking_level=x_opts.get("thinking_level", "high"),
            structured_json_mode=bool(resp_fmt is not None),
        )
        tools = _parse_tools(body.get("tools"))
        sys_inst, docs, history, query = _extract_openai_messages(messages)
        session_id = str(x_opts.get("session_id", "openai_default"))

        with self.state.lock:
            prev = self.state.router._last_compiled_by_session.get(session_id)
            audit_compiled = self.state.router.compiler.compile(
                config=cfg,
                system_instruction=sys_inst,
                user_query=query,
                tools=tools,
                documents=docs,
                history=history,
                response_schema=schema,
                previous=prev,
            )
            res = self.state.router.route(
                config=cfg,
                system_instruction=sys_inst,
                user_query=query,
                tools=tools,
                documents=docs,
                history=history,
                response_schema=schema,
                session_id=session_id,
                private=bool(x_opts.get("private", False)),
                require_frontier=bool(x_opts.get("require_frontier", False)),
                long_decode=bool(x_opts.get("long_decode", False)),
                top_k_evidence=int(x_opts.get("top_k_evidence", 8)),
            )
            self.state.record_recent("/v1/chat/completions", res, audit_compiled.audit_warnings)

        t = res.telemetry
        cmpl_id = f"chatcmpl-p2-{int(time.time() * 1000)}"
        created = int(time.time())
        usage_dict = {
            "prompt_tokens": t.total_input_tokens,
            "completion_tokens": t.output_tokens,
            "total_tokens": t.total_input_tokens + t.output_tokens,
            "prompt_tokens_details": {
                "cached_tokens": t.total_cached_tokens,
            },
        }
        meta = self._photon_meta(res, audit_compiled.audit_warnings)
        if bool(body.get("stream", False)):
            sse = _format_openai_sse(
                cmpl_id=cmpl_id,
                created=created,
                model=cfg.model,
                text=res.text,
                usage=usage_dict,
                x_photon2=meta,
            )
            return int(HTTPStatus.OK), "text/event-stream; charset=utf-8", sse
        return _json_response(
            {
                "id": cmpl_id,
                "object": "chat.completion",
                "created": created,
                "model": cfg.model,
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": res.text},
                        "finish_reason": "stop",
                    }
                ],
                "usage": usage_dict,
                "x_photon2": meta,
            }
        )

    def _handle_fanout(self, body: dict[str, Any]) -> tuple[int, str, bytes]:
        raw_docs = body.get("documents") or []
        sub_queries = body.get("sub_queries") or []
        synth_prompt = str(body.get("synthesis_prompt", "Synthesize findings."))
        if not isinstance(sub_queries, list) or not sub_queries:
            return _json_response(
                {"error": "sub_queries must be a non-empty list"}, HTTPStatus.BAD_REQUEST
            )

        docs = [
            DocumentRef(
                doc_id=str(d.get("doc_id") or f"doc_{i}"),
                text=str(d.get("text", "")),
                uri=d.get("uri"),
            )
            for i, d in enumerate(raw_docs)
            if isinstance(d, dict)
        ]
        cfg = ModelConfig(
            model=str(body.get("model", "gemini-4-neon")),
            thinking_level=body.get("thinking_level", "high"),
        )
        sys_inst = str(body.get("system_instruction", "Synthesize accurately."))
        tools = _parse_tools(body.get("tools"))
        ledger_id = str(body.get("ledger_id", "fanout_default"))

        with self.state.lock:
            ledger = self.state._ledgers.get(ledger_id)
            if ledger is None:
                ledger = AppendOnlyEvidenceLedger()
                ledger.commit_initial(
                    [EvidenceChunk(d.doc_id, d.doc_id, i, d.text) for i, d in enumerate(docs)]
                )
                self.state._ledgers[ledger_id] = ledger
            readers, synth = self.state.router.fan_out_local_then_synthesize(
                config=cfg,
                system_instruction=sys_inst,
                documents=docs,
                sub_queries=[str(q) for q in sub_queries],
                synthesis_prompt=synth_prompt,
                tools=tools,
                ledger=ledger,
                top_k_evidence=int(body.get("top_k_evidence", 6)),
            )
            for r in readers:
                self.state.record_recent("/v1/fanout:worker", r, ())
            self.state.record_recent("/v1/fanout:synth", synth, ())

        return _json_response(
            {
                "local_readers": [
                    {
                        "query": q,
                        "text": r.text,
                        "cache_tier": r.telemetry.cache_tier.value,
                        "cache_hit_rate": round(r.telemetry.cache_hit_rate, 4),
                        "promoted_block_indices": list(r.promoted_block_indices),
                    }
                    for q, r in zip(sub_queries, readers)
                ],
                "synthesis": {
                    "output_text": synth.text,
                    "usage": {
                        "total_input_tokens": synth.telemetry.total_input_tokens,
                        "total_cached_tokens": synth.telemetry.total_cached_tokens,
                    },
                    "photon2": self._photon_meta(synth, ()),
                },
                "tpm_tokens_saved_locally": sum(r.telemetry.total_input_tokens for r in readers),
            }
        )

    def _handle_audit(self, body: dict[str, Any]) -> tuple[int, str, bytes]:
        cfg = ModelConfig(
            model=str(body.get("model", "gemini-4-neon")),
            thinking_level=body.get("thinking_level", "high"),
            structured_json_mode=bool(body.get("structured_json_mode", False)),
        )
        tools = _parse_tools(body.get("tools"))
        docs, query = _extract_interactions_parts(body.get("input", body.get("user_query", "")))
        sys_inst = str(body.get("system_instruction", ""))
        with self.state.lock:
            compiled = self.state.router.compiler.compile(
                config=cfg,
                system_instruction=sys_inst,
                user_query=query,
                tools=tools,
                documents=docs,
            )
        return _json_response(
            {
                "namespace_hash": compiled.namespace_hash,
                "prefix_hash": compiled.prefix_hash,
                "total_tokens": compiled.total_tokens,
                "zones": {
                    "zone1_config": compiled.zone1_len,
                    "zone2_tools": compiled.zone2_len,
                    "zone3_system_and_context": compiled.zone3_len,
                    "zone4_volatile_tail": compiled.zone4_len,
                },
                "left_aligned_blocks": len(compiled.left_aligned_blocks),
                "trailing_remainder_tokens": len(compiled.trailing_remainder),
                "milestone_offsets": list(compiled.milestone_offsets),
                "audit_warnings": list(compiled.audit_warnings),
            }
        )


def _build_handler(app: Photon2GatewayApp) -> type[BaseHTTPRequestHandler]:
    class Photon2RequestHandler(BaseHTTPRequestHandler):
        server_version = "photon2/0.1.0"

        def log_message(self, format: str, *args: Any) -> None:
            return

        def _dispatch(self, method: str) -> None:
            raw_body = b""
            if method == "POST":
                try:
                    length = int(self.headers.get("Content-Length", "0"))
                except ValueError:
                    status, ctype, data = _json_response(
                        {"error": "Invalid Content-Length"}, HTTPStatus.BAD_REQUEST
                    )
                    self._write(status, ctype, data)
                    return
                if length < 0 or length > MAX_REQUEST_BODY_BYTES:
                    status, ctype, data = _json_response(
                        {"error": f"Request body exceeds {MAX_REQUEST_BODY_BYTES} byte limit"},
                        HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
                    )
                    self._write(status, ctype, data)
                    return
                raw_body = self.rfile.read(length) if length > 0 else b""
            status, ctype, data = app.dispatch(method, self.path, raw_body)
            self._write(status, ctype, data)

        def _write(self, status: int, content_type: str, data: bytes) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            if content_type.startswith("text/event-stream"):
                self.send_header("Cache-Control", "no-cache")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self) -> None:
            self._dispatch("GET")

        def do_POST(self) -> None:
            self._dispatch("POST")

    return Photon2RequestHandler


def create_gateway_app(
    *,
    ssd_cache_dir: str | Path | None = None,
    encrypt_ssd: bool = True,
    live_gemini: bool = False,
    use_torch_mini: bool = False,
    hf_model: str | None = None,
    hf_device: str = "cpu",
    local_openai_url: str | None = None,
    local_openai_model: str = "local-model",
    local_openai_api_key: str | None = None,
    local_openai_transport: HTTPJsonTransport | None = None,
    min_prefix_tokens: int = 4096,
    trailing_window: int = 2050,
    block_size: int = 64,
) -> tuple[Photon2GatewayApp, Photon2GatewayState]:
    """Build a transport-agnostic `Photon2GatewayApp` wired to local PHOTON + Gemini 4."""
    tokenizer: Any = None
    if hf_model:
        from .torch_engine import load_hf_photon_engine

        local_be: Any
        local_be, tokenizer = load_hf_photon_engine(
            hf_model,
            device=hf_device,
            ssd_cache_dir=str(ssd_cache_dir) if ssd_cache_dir else None,
            encrypt_ssd=encrypt_ssd,
            min_prefix_tokens=min_prefix_tokens,
            trailing_window=trailing_window,
        )
        cache = local_be.cache
        label = f"hf_photon:{hf_model}"
    elif local_openai_url:
        cache = ImplicitRadixCache(
            n_kv_heads=4,
            head_dim=64,
            min_prefix_tokens=min_prefix_tokens,
            trailing_window=trailing_window,
            ssd_cache_dir=ssd_cache_dir,
            encrypt_ssd=encrypt_ssd,
            rope_layout=RoPELayout.PRE_ROPE,
        )
        local_be = OpenAICompatLocalBackend(
            local_openai_url,
            model=local_openai_model,
            api_key=local_openai_api_key,
            transport=local_openai_transport,
        )
        label = f"local_openai:{local_openai_model}"
    elif use_torch_mini:
        from .torch_engine import MiniFrozenTransformer, Photon2TorchEngine

        model = MiniFrozenTransformer(
            vocab_size=2048,
            d_model=64,
            n_layers=2,
            n_heads=4,
            n_kv_heads=2,
            rope_layout=RoPELayout.PRE_ROPE,
        )
        cache = ImplicitRadixCache(
            n_kv_heads=2 * 2,
            head_dim=16,
            min_prefix_tokens=min_prefix_tokens,
            trailing_window=trailing_window,
            ssd_cache_dir=ssd_cache_dir,
            encrypt_ssd=encrypt_ssd,
            rope_layout=RoPELayout.PRE_ROPE,
            k8v4_group_size=16,
        )
        local_be = Photon2TorchEngine(
            model, cache, device="cpu", rope_layout=RoPELayout.PRE_ROPE
        )
        label = "local_photon_torch_cpu"
    else:
        cache = ImplicitRadixCache(
            n_kv_heads=4,
            head_dim=64,
            min_prefix_tokens=min_prefix_tokens,
            trailing_window=trailing_window,
            ssd_cache_dir=ssd_cache_dir,
            encrypt_ssd=encrypt_ssd,
            rope_layout=RoPELayout.PRE_ROPE,
        )
        local_be = LocalPHOTONBackend(cache)
        label = "local_photon"

    compiler = CanonicalPrefixCompiler(
        tokenizer=tokenizer,
        block_size=block_size,
        min_prefix_tokens=min_prefix_tokens,
        trailing_window=trailing_window,
    )
    cloud_be = Gemini4InteractionsBackend(
        live=live_gemini,
        min_prefix_tokens=min_prefix_tokens,
        trailing_window=trailing_window,
    )
    router = HybridPHOTONRouter(compiler, local_be, cloud_be, trailing_window=trailing_window)
    state = Photon2GatewayState(router, cache, backend_label=label)
    return Photon2GatewayApp(state), state


def create_gateway_server(
    host: str = "127.0.0.1",
    port: int = 8088,
    *,
    ssd_cache_dir: str | Path | None = None,
    encrypt_ssd: bool = True,
    live_gemini: bool = False,
    use_torch_mini: bool = False,
    hf_model: str | None = None,
    hf_device: str = "cpu",
    local_openai_url: str | None = None,
    local_openai_model: str = "local-model",
    local_openai_api_key: str | None = None,
    min_prefix_tokens: int = 4096,
    trailing_window: int = 2050,
    block_size: int = 64,
) -> tuple[ThreadingHTTPServer, Photon2GatewayState]:
    """Build a ready-to-serve `ThreadingHTTPServer` bound to `(host, port)`."""
    app, state = create_gateway_app(
        ssd_cache_dir=ssd_cache_dir,
        encrypt_ssd=encrypt_ssd,
        live_gemini=live_gemini,
        use_torch_mini=use_torch_mini,
        hf_model=hf_model,
        hf_device=hf_device,
        local_openai_url=local_openai_url,
        local_openai_model=local_openai_model,
        local_openai_api_key=local_openai_api_key,
        min_prefix_tokens=min_prefix_tokens,
        trailing_window=trailing_window,
        block_size=block_size,
    )
    server = ThreadingHTTPServer((host, port), _build_handler(app))
    return server, state
