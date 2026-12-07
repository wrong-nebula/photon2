"""End-to-end integration tests for the drop-in HTTP Gateway (`photon2 serve`)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from photon2.server import Photon2GatewayApp, create_gateway_app, create_gateway_server


def _dispatch_json(
    app: Photon2GatewayApp, method: str, path: str, payload: dict[str, Any] | None = None
) -> tuple[int, dict[str, Any]]:
    raw = json.dumps(payload).encode("utf-8") if payload is not None else b""
    status, ctype, data = app.dispatch(method, path, raw)
    assert "application/json" in ctype
    return status, json.loads(data.decode("utf-8"))


def _sample_doc_text() -> str:
    lines = [
        f"Section {i}: Region {i % 4} uptime target is 99.95 percent for standard clusters."
        for i in range(1, 100)
    ]
    lines[15] = "Section 16: Treasury escalation cipher ZRH-9941 applies to disputes over 5000 USD."
    lines[55] = "Section 56: Disaster failover uses quorum protocol HELIOS-7 after 17 seconds."
    return "\n".join(lines)


def test_http_gateway_all_endpoints_and_torch_backend(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    app, _ = create_gateway_app(
        ssd_cache_dir=tmp_path / "gw_ssd",
        encrypt_ssd=True,
        live_gemini=False,
        use_torch_mini=True,  # Exercises real frozen CPU PyTorch engine end-to-end!
        min_prefix_tokens=192,
        trailing_window=64,
        block_size=32,
    )

    # 1. GET / (Live Web Telemetry Dashboard) & GET /health
    status, ctype, html_bytes = app.dispatch("GET", "/")
    assert status == 200
    assert "text/html" in ctype
    assert b"photon2" in html_bytes and b"/v1/cache/stats" in html_bytes

    status, health = _dispatch_json(app, "GET", "/health")
    assert status == 200
    assert health["status"] == "ok"
    assert health["backend"] == "local_photon_torch_cpu"

    # 2. POST /v1/audit catches volatile timestamp in system_instruction
    status, audit = _dispatch_json(
        app,
        "POST",
        "/v1/audit",
        {
            "model": "gemini-4-neon",
            "system_instruction": "Current time: 2026-12-07T22:00:00Z",
            "user_query": "Hello",
        },
    )
    assert status == 200
    assert any("ISO timestamp" in w for w in audit["audit_warnings"])

    doc_text = _sample_doc_text()

    # 3. POST /v1beta/interactions (cold local PyTorch -> warm VRAM hit)
    status, i1 = _dispatch_json(
        app,
        "POST",
        "/v1beta/interactions",
        {
            "model": "gemini-4-neon",
            "system_instruction": "Answer concisely from the manual.",
            "generation_config": {"thinking_level": "high"},
            "input": [
                {"type": "text", "text": doc_text},
                {"type": "text", "text": "What cipher applies to disputes over 5000 USD?"},
            ],
            "x_photon2": {"private": True, "session_id": "s_int"},
        },
    )
    assert status == 200
    assert i1["photon2"]["backend"] == "local_photon_torch"
    assert i1["photon2"]["cache_tier"] == "miss"

    status, i2 = _dispatch_json(
        app,
        "POST",
        "/v1beta/interactions",
        {
            "model": "gemini-4-neon",
            "system_instruction": "Answer concisely from the manual.",
            "generation_config": {"thinking_level": "high"},
            "input": [
                {"type": "text", "text": doc_text},
                {"type": "text", "text": "Which quorum protocol handles disaster failover?"},
            ],
            "x_photon2": {"private": True, "session_id": "s_int"},
        },
    )
    assert status == 200
    assert i2["photon2"]["cache_tier"] == "vram"
    assert i2["usage"]["total_cached_tokens"] >= 192
    assert i2["photon2"]["cache_hit_rate"] > 0.70

    # 4. POST /v1/chat/completions (OpenAI-compatible frontier cloud route)
    status, o1 = _dispatch_json(
        app,
        "POST",
        "/v1/chat/completions",
        {
            "model": "gemini-4-neon",
            "messages": [
                {"role": "system", "content": "Answer concisely."},
                {"role": "user", "content": doc_text},
                {"role": "assistant", "content": "Handbook loaded."},
                {"role": "user", "content": "Summarize escalation policy."},
            ],
            "x_photon2": {"require_frontier": True, "session_id": "s_oai"},
        },
    )
    assert status == 200
    assert o1["object"] == "chat.completion"
    assert o1["choices"][0]["message"]["role"] == "assistant"

    status, o2 = _dispatch_json(
        app,
        "POST",
        "/v1/chat/completions",
        {
            "model": "gemini-4-neon",
            "messages": [
                {"role": "system", "content": "Answer concisely."},
                {"role": "user", "content": doc_text},
                {"role": "assistant", "content": "Handbook loaded."},
                {"role": "user", "content": "Summarize disaster failover policy."},
            ],
            "x_photon2": {"require_frontier": True, "session_id": "s_oai"},
        },
    )
    assert status == 200
    assert o2["usage"]["prompt_tokens_details"]["cached_tokens"] >= 192
    assert o2["x_photon2"]["cache_tier"] == "cloud_implicit"

    # 5. POST /v1/fanout (TPM-free 3x local PyTorch reads + 1 cloud synthesis)
    status, fanout = _dispatch_json(
        app,
        "POST",
        "/v1/fanout",
        {
            "model": "gemini-4-neon",
            "system_instruction": "Answer concisely from the manual.",
            "documents": [{"doc_id": "handbook", "text": doc_text}],
            "sub_queries": [
                "Check ZRH-9941 cipher.",
                "Check HELIOS-7 failover.",
                "Check uptime target.",
            ],
            "synthesis_prompt": "Combine into 2 bullets.",
        },
    )
    assert status == 200
    assert len(fanout["local_readers"]) == 3
    assert fanout["tpm_tokens_saved_locally"] > 0

    # 6. GET /v1/cache/stats & GET /metrics
    status, stats = _dispatch_json(app, "GET", "/v1/cache/stats")
    assert status == 200
    assert stats["local_calls"] >= 5
    assert stats["cloud_calls"] >= 3
    assert stats["tpm_tokens_saved_locally"] > 0
    assert stats["cache_tiers"]["ssd_used_bytes"] > 0
    assert len(stats["recent_requests"]) >= 6

    status, ctype, prom_bytes = app.dispatch("GET", "/metrics")
    assert status == 200
    assert "text/plain" in ctype
    prom = prom_bytes.decode("utf-8")
    assert "photon2_tpm_tokens_saved_total" in prom
    assert "photon2_cache_hit_rate" in prom

    # 7. Error handling (404 / 400 / 405)
    status, _ = _dispatch_json(app, "GET", "/does-not-exist")
    assert status == 404
    status, _, _ = app.dispatch("POST", "/v1/audit", b"{not valid json")
    assert status == 400
    status, _, _ = app.dispatch("DELETE", "/health")
    assert status == 405


def test_http_server_factory_binds_and_closes_cleanly(tmp_path: Path) -> None:
    server, state = create_gateway_server(
        host="127.0.0.1",
        port=0,
        ssd_cache_dir=tmp_path / "bind_test",
        use_torch_mini=False,
    )
    try:
        assert server.server_address[1] > 0
        assert state.backend_label == "local_photon"
    finally:
        server.server_close()


def test_sse_streaming_openai_and_interactions(tmp_path: Path) -> None:
    app, _ = create_gateway_app(
        ssd_cache_dir=tmp_path / "sse_ssd",
        min_prefix_tokens=128,
        trailing_window=32,
        block_size=32,
    )
    doc_text = _sample_doc_text()

    # 1. OpenAI SSE streaming (`POST /v1/chat/completions`, stream=True)
    oai_req = json.dumps(
        {
            "model": "gemini-4-neon",
            "stream": True,
            "messages": [
                {"role": "system", "content": "Be concise."},
                {"role": "user", "content": doc_text},
                {"role": "assistant", "content": "Ready."},
                {"role": "user", "content": "What cipher applies to disputes over 5000 USD?"},
            ],
            "x_photon2": {"private": True, "session_id": "sse_oai"},
        }
    ).encode("utf-8")
    status, ctype, raw_sse = app.dispatch("POST", "/v1/chat/completions", oai_req)
    assert status == 200
    assert ctype.startswith("text/event-stream")
    lines = [ln for ln in raw_sse.decode("utf-8").splitlines() if ln.startswith("data: ")]
    assert lines[-1] == "data: [DONE]"
    frames = [json.loads(ln[len("data: ") :]) for ln in lines[:-1]]
    assert frames[0]["object"] == "chat.completion.chunk"
    assert frames[0]["choices"][0]["delta"]["role"] == "assistant"
    reconstructed = "".join(f["choices"][0]["delta"].get("content", "") for f in frames)
    assert len(reconstructed) > 0
    assert frames[-1]["choices"][0]["finish_reason"] == "stop"
    assert "prompt_tokens_details" in frames[-1]["usage"]
    assert "x_photon2" in frames[-1]

    # 2. Gemini Interactions SSE streaming (`POST /v1beta/interactions`, stream=True)
    int_req = json.dumps(
        {
            "model": "gemini-4-neon",
            "stream": True,
            "system_instruction": "Be concise.",
            "input": [
                {"type": "text", "text": doc_text},
                {"type": "text", "text": "Which quorum protocol handles disaster failover?"},
            ],
            "x_photon2": {"private": True, "session_id": "sse_int"},
        }
    ).encode("utf-8")
    status, ctype, raw_int_sse = app.dispatch("POST", "/v1beta/interactions", int_req)
    assert status == 200
    assert ctype.startswith("text/event-stream")
    decoded = raw_int_sse.decode("utf-8")
    assert "event: interaction.start\n" in decoded
    assert "event: content.delta\n" in decoded
    assert "event: interaction.complete\n" in decoded
    # Parse complete event payload
    complete_block = decoded.split("event: interaction.complete\ndata: ", 1)[1].split("\n\n", 1)[0]
    complete_obj = json.loads(complete_block)
    assert complete_obj["usage"]["total_input_tokens"] > 0
    assert complete_obj["photon2"]["backend"] == "local_photon"


def test_local_openai_compat_passthrough_llama_server_and_vllm(tmp_path: Path) -> None:
    """Verify live passthrough to llama-server / Ollama / MLX-LM / vLLM with mock transport."""
    seen_calls: list[tuple[str, dict[str, str], dict[str, Any]]] = []

    def _mock_transport(
        url: str, headers: dict[str, str], payload: dict[str, Any], timeout: float
    ) -> dict[str, Any]:
        seen_calls.append((url, headers, payload))
        if len(seen_calls) == 1:
            # Simulate llama.cpp llama-server response with `timings.cache_n`
            return {
                "choices": [{"message": {"role": "assistant", "content": "ZRH-9941 from llama-server."}}],
                "usage": {"prompt_tokens": 500, "completion_tokens": 6},
                "timings": {"cache_n": 420},
            }
        # Simulate vLLM / SGLang response with OpenAI `prompt_tokens_details.cached_tokens`
        return {
            "choices": [{"message": {"role": "assistant", "content": "HELIOS-7 from vLLM."}}],
            "usage": {
                "prompt_tokens": 510,
                "completion_tokens": 5,
                "prompt_tokens_details": {"cached_tokens": 450},
            },
        }

    app, state = create_gateway_app(
        local_openai_url="http://127.0.0.1:8080/v1",
        local_openai_model="qwen3.5-4b-q4",
        local_openai_api_key="local-secret",
        local_openai_transport=_mock_transport,
        min_prefix_tokens=128,
        trailing_window=32,
    )
    assert state.backend_label == "local_openai:qwen3.5-4b-q4"

    status, r1 = _dispatch_json(
        app,
        "POST",
        "/v1beta/interactions",
        {
            "model": "gemini-4-neon",
            "system_instruction": "Answer concisely.",
            "input": [
                {"type": "text", "text": _sample_doc_text()},
                {"type": "text", "text": "What cipher applies to disputes?"},
            ],
            "x_photon2": {"private": True},
        },
    )
    assert status == 200
    assert r1["output_text"] == "ZRH-9941 from llama-server."
    assert r1["usage"]["total_cached_tokens"] == 420
    assert r1["photon2"]["cache_tier"] == "vram"

    status, r2 = _dispatch_json(
        app,
        "POST",
        "/v1beta/interactions",
        {
            "model": "gemini-4-neon",
            "system_instruction": "Answer concisely.",
            "input": [
                {"type": "text", "text": _sample_doc_text()},
                {"type": "text", "text": "What failover protocol applies?"},
            ],
            "x_photon2": {"private": True},
        },
    )
    assert status == 200
    assert r2["output_text"] == "HELIOS-7 from vLLM."
    assert r2["usage"]["total_cached_tokens"] == 450

    # Verify wire contract sent to upstream local server
    assert len(seen_calls) == 2
    url0, hdrs0, body0 = seen_calls[0]
    assert url0 == "http://127.0.0.1:8080/v1/chat/completions"
    assert hdrs0["Authorization"] == "Bearer local-secret"
    assert body0["model"] == "qwen3.5-4b-q4"
    assert body0["cache_prompt"] is True
    assert body0["messages"][0]["role"] == "system"
    assert body0["messages"][-1]["content"] == "What cipher applies to disputes?"
