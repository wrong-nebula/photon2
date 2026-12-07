"""Execution backends: .photon v2 Manifest, Local PHOTON Backend, and Gemini 4 Interactions Adapter."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
from http.client import HTTPConnection, HTTPSConnection
import json
import os
from pathlib import Path
import time
from typing import Any, Callable, Protocol, Sequence
from urllib.parse import urlparse

import numpy as np

from .k8v4 import apply_rope
from .radix_cache import ImplicitRadixCache, QueryScratchpad
from .types import (
    CacheTier,
    CompiledBlock,
    CompiledPrompt,
    InferenceResult,
    RoPELayout,
    TurnStep,
    UsageTelemetry,
)


class InferenceBackend(Protocol):
    """Unified execution protocol shared by local PHOTON and Gemini 4 backends."""

    name: str

    def generate(
        self,
        compiled: CompiledPrompt,
        *,
        top_k_evidence: int = 8,
        previous_interaction_id: str | None = None,
        store: bool = False,
    ) -> InferenceResult: ...


@dataclass(frozen=True)
class PhotonV2Manifest:
    """Clean-room Apache-2.0 `.photon` v2 manifest specification.

    Supports single or sharded base weights (GGUF or Safetensors), optional HierGen
    and/or Semigroup calibration sidecars, and enforces left-aligned chunking.
    """

    format: str = "ipc-photon-v2"
    schema_version: str = "1.0.0"
    model_id: str = ""
    base_format: str = "gguf"  # "gguf" | "safetensors"
    base_shards: tuple[str, ...] = ()
    base_sha256: str = ""
    hiergen_sidecar: str | None = None
    semigroup_adapter: str | None = None
    chunk_alignment: str = "left"  # MUST be "left" for prefix cache invariance
    fine_chunk_tokens: int = 64
    leaf_block_tokens: int = 64
    super_block_tokens: int = 512
    min_prefix_tokens: int = 4096
    trailing_window: int = 2050
    rope_layout: str = "post_rope"
    k8v4_group_size: int = 32
    extra: dict[str, Any] = field(default_factory=dict)

    def validate(self) -> None:
        if self.chunk_alignment != "left":
            raise ValueError(
                f"IPC-PHOTON v1 requires chunk_alignment='left' (got {self.chunk_alignment!r}); "
                "offset-0 partial chunks break implicit prefix caching."
            )
        if self.leaf_block_tokens <= 0 or self.super_block_tokens % self.leaf_block_tokens != 0:
            raise ValueError("super_block_tokens must be a positive multiple of leaf_block_tokens")
        if self.min_prefix_tokens < self.leaf_block_tokens:
            raise ValueError("min_prefix_tokens must be >= leaf_block_tokens")

    def to_json(self) -> str:
        self.validate()
        return json.dumps(asdict(self), indent=2, sort_keys=True)

    @classmethod
    def from_json(cls, raw: str) -> PhotonV2Manifest:
        data = json.loads(raw)
        data["base_shards"] = tuple(data.get("base_shards", ()))
        manifest = cls(**data)
        manifest.validate()
        return manifest

    def write(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(self.to_json(), encoding="utf-8")
        return out


# Type signature for pluggable KV block synthesis (e.g., llama.cpp / PyTorch hook)
KVBlockSynthesizer = Callable[
    [CompiledBlock, int, int, RoPELayout], tuple[np.ndarray, np.ndarray]
]
LocalDecodeFn = Callable[[CompiledPrompt, QueryScratchpad], tuple[str, float]]


def default_deterministic_kv_synthesizer(
    block: CompiledBlock,
    n_kv_heads: int,
    head_dim: int,
    rope_layout: RoPELayout,
) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic reference KV generator keyed by block tokens (for CPU tests & benchmarks).

    Real native backends (`llama.cpp` via `photon2_cache_abi.h` or PyTorch proxies)
    replace this hook with actual frozen-model attention K/V projections.
    """
    seed = int.from_bytes(
        hashlib.blake2b(block.content_hash.encode("ascii"), digest_size=8).digest(),
        "little",
    )
    rng = np.random.default_rng(seed)
    seq_len = len(block.token_ids)
    k = rng.standard_normal((n_kv_heads, seq_len, head_dim), dtype=np.float32) * 0.5
    v = rng.standard_normal((n_kv_heads, seq_len, head_dim), dtype=np.float32) * 0.5
    if rope_layout == RoPELayout.POST_ROPE:
        positions = np.arange(block.start_token, block.end_token, dtype=np.float32)
        k = apply_rope(k, positions)
    return k, v


def default_grounded_decoder(
    compiled: CompiledPrompt,
    scratchpad: QueryScratchpad,
) -> tuple[str, float]:
    """Reference local response synthesizer grounded in promoted evidence blocks."""
    blocks_by_idx = {b.block_index: b for b in compiled.left_aligned_blocks}
    promoted = scratchpad.promoted_block_indices
    if not promoted:
        return (
            f"[local_photon] Processed query ({compiled.total_tokens} tok, "
            f"cached={scratchpad.matched_tokens}, tier={scratchpad.tier.value}).",
            0.55,
        )
    snippets: list[str] = []
    for idx in promoted[:3]:
        blk = blocks_by_idx.get(idx)
        if blk is not None:
            snippets.append(f"[block {idx}] {blk.text[:140]}")
    top_score = scratchpad.retrieval_hits[0].score if scratchpad.retrieval_hits else 0.0
    second_score = scratchpad.retrieval_hits[1].score if len(scratchpad.retrieval_hits) > 1 else 0.0
    # Confidence margin rises with strong evidence recall
    confidence = min(0.98, 0.50 + 0.12 * min(4.0, top_score) + 0.05 * max(0.0, top_score - second_score))
    body = " | ".join(snippets)
    return (
        f"[local_photon tier={scratchpad.tier.value} promoted={list(promoted)}] {body}",
        float(confidence),
    )


class LocalPHOTONBackend:
    """Reference local PHOTON backend wired directly to `ImplicitRadixCache`."""

    def __init__(
        self,
        cache: ImplicitRadixCache,
        *,
        name: str = "local_photon",
        kv_synthesizer: KVBlockSynthesizer = default_deterministic_kv_synthesizer,
        decoder: LocalDecodeFn = default_grounded_decoder,
    ) -> None:
        self.cache = cache
        self.name = name
        self._kv_synthesizer = kv_synthesizer
        self._decoder = decoder

    def generate(
        self,
        compiled: CompiledPrompt,
        *,
        top_k_evidence: int = 8,
        previous_interaction_id: str | None = None,
        store: bool = False,
    ) -> InferenceResult:
        t0 = time.perf_counter()
        match = self.cache.match_prefix(compiled)

        # Compute raw KV ONLY for uncached blocks (left-aligned from match.matched_blocks)
        new_raw_kv: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        for blk in compiled.left_aligned_blocks[match.matched_blocks :]:
            new_raw_kv[blk.block_index] = self._kv_synthesizer(
                blk,
                self.cache.n_kv_heads,
                self.cache.head_dim,
                self.cache.rope_layout,
            )

        if new_raw_kv and compiled.total_tokens >= self.cache.min_prefix_tokens:
            self.cache.commit_prefix(compiled, new_raw_kv)

        # Fork isolated Copy-on-Write scratchpad on the matched (or newly committed) prefix
        effective_match = match
        if effective_match.node is None and compiled.total_tokens >= self.cache.min_prefix_tokens:
            # First-turn retrieval against just-committed prefix without counting as cache hit
            probe_match = self.cache.match_prefix(compiled)
            # Undo telemetry double-count from internal probe
            self.cache.total_lookups -= 1
            if probe_match.tier == CacheTier.VRAM:
                self.cache.vram_hits = max(0, self.cache.vram_hits - 1)
            elif probe_match.tier == CacheTier.RAM:
                self.cache.ram_hits = max(0, self.cache.ram_hits - 1)
            elif probe_match.tier == CacheTier.SSD:
                self.cache.ssd_hits = max(0, self.cache.ssd_hits - 1)
            else:
                self.cache.misses = max(0, self.cache.misses - 1)
            scratchpad = self.cache.fork_query(
                probe_match, compiled, top_k_evidence=top_k_evidence
            )
            # Keep original cold-miss accounting on the returned telemetry
            scratchpad.matched_tokens = 0
            scratchpad.recompute_tokens = compiled.total_tokens
            scratchpad.tier = CacheTier.MISS
        else:
            scratchpad = self.cache.fork_query(
                effective_match, compiled, top_k_evidence=top_k_evidence
            )

        try:
            text, confidence = self._decoder(compiled, scratchpad)
            promoted = scratchpad.promoted_block_indices
            ttft_ms = (time.perf_counter() - t0) * 1000.0
            out_tokens = max(1, len(text.split()))
            telemetry = UsageTelemetry(
                total_input_tokens=compiled.total_tokens,
                total_cached_tokens=match.matched_tokens,
                output_tokens=out_tokens,
                thought_tokens=0,
                cache_tier=match.tier,
                promoted_raw_blocks=len(promoted),
                ttft_ms=ttft_ms,
                estimated_cost_usd=0.0,
                baseline_cost_usd=0.0,
                backend_name=self.name,
            )
            return InferenceResult(
                text=text,
                telemetry=telemetry,
                promoted_block_indices=promoted,
                confidence_margin=confidence,
                steps=(TurnStep(role="model", content=text),),
            )
        finally:
            scratchpad.release()


# Illustrative per-million input token rates (USD) for cost & savings accounting
_DEFAULT_INPUT_PRICE_PER_M: dict[str, tuple[float, float]] = {
    # model_prefix: (standard_input_per_1M, cache_discount_fraction)
    "gemini-4-neon": (2.50, 0.95),
    "gemini-4-carbon": (1.25, 0.95),
    "gemini-4-hydrogen": (0.40, 0.95),
    "gemini-4-argon": (0.20, 0.95),
    "gemini-3.8-flash": (0.30, 0.90),
    "gemini-3.6-flash": (0.25, 0.90),
    "gemini-3.1-pro-preview": (2.00, 0.90),
}


def _model_pricing(model: str) -> tuple[float, float]:
    for prefix, rates in _DEFAULT_INPUT_PRICE_PER_M.items():
        if model.startswith(prefix):
            return rates
    return (2.50, 0.95)


def _extract_rest_interaction_text(data: dict[str, Any]) -> str:
    """Extract final text from Interactions API REST JSON (`output_text`, `outputs`, or `steps`)."""
    if isinstance(data.get("output_text"), str) and data["output_text"]:
        return data["output_text"]
    texts: list[str] = []
    for key in ("outputs", "steps"):
        items = data.get(key)
        if not isinstance(items, list):
            continue
        for item in items:
            if not isinstance(item, dict):
                continue
            if item.get("type") == "text" and isinstance(item.get("text"), str):
                texts.append(item["text"])
            elif isinstance(item.get("content"), list):
                for part in item["content"]:
                    if isinstance(part, dict) and part.get("type") == "text" and isinstance(part.get("text"), str):
                        texts.append(part["text"])
            elif isinstance(item.get("text"), str) and item.get("type") in (None, "model_output", "text"):
                texts.append(item["text"])
        if texts:
            return "".join(texts)
    return ""


class Gemini4InteractionsBackend:
    """Gemini 4 Interactions API backend with `google-genai` SDK + zero-dependency REST fallback.

    Faithfully models Gemini 4 Implicit Caching semantics:
    - Minimum input floor: 4,096 tokens.
    - Trailing recompute window: 2,050 tokens (snap-back when follow-up delta < 2,050).
    - Exact prefix token matching across Zone 1 -> 2 -> 3 -> 4 (first differing token breaks cache).
    - 95% cached input discount on Gemini 4 models (90% on Gemini 3.8/3.6), zero storage fee.
    - Tracks 1:1 TPM usage (cached tokens still count 1:1 toward TPM quotas).
    """

    def __init__(
        self,
        *,
        live: bool = False,
        api_key: str | None = None,
        min_prefix_tokens: int = 4096,
        trailing_window: int = 2050,
        name: str = "gemini4_implicit",
        endpoint_url: str = "https://generativelanguage.googleapis.com/v1beta/interactions",
        timeout_seconds: float = 120.0,
    ) -> None:
        self.live = bool(live)
        self.min_prefix_tokens = int(min_prefix_tokens)
        self.trailing_window = int(trailing_window)
        self.name = name
        self.endpoint_url = endpoint_url
        self.timeout_seconds = float(timeout_seconds)
        self._api_key: str | None = None
        self._client: Any = None
        if self.live:
            resolved_key = (api_key or os.environ.get("GEMINI_API_KEY") or "").strip()
            if not resolved_key:
                raise ValueError(
                    "Live Gemini mode requires an explicit GEMINI_API_KEY from Google AI Studio "
                    "(https://aistudio.google.com/api-keys). Ambient OAuth/ADC credentials are "
                    "intentionally disabled."
                )
            if resolved_key.startswith("ya29.") or " " in resolved_key:
                raise ValueError(
                    "Refusing OAuth/bearer token in live Gemini mode. Supply an official "
                    "Google AI Studio API key via GEMINI_API_KEY instead."
                )
            self._api_key = resolved_key
            try:
                from google import genai  # type: ignore[import-untyped]

                self._client = genai.Client(api_key=resolved_key)
            except ImportError:
                # Zero-dependency stdlib HTTPS REST fallback (`x-goog-api-key` -> /v1beta/interactions)
                self._client = None

        # Offline simulator prefix store: namespace_hash -> list of cached token prefixes
        self._sim_prefixes: dict[str, list[tuple[int, ...]]] = {}
        self.total_tpm_tokens_billed: int = 0
        self._interaction_counter: int = 0
        self.last_raw_usage: dict[str, Any] | None = None

    def _sim_longest_match(self, namespace_hash: str, tokens: tuple[int, ...]) -> int:
        candidates = self._sim_prefixes.get(namespace_hash, ())
        best = 0
        for cached in candidates:
            limit = min(len(cached), len(tokens))
            i = 0
            while i < limit and cached[i] == tokens[i]:
                i += 1
            if i > best:
                best = i
        return best

    def generate(
        self,
        compiled: CompiledPrompt,
        *,
        top_k_evidence: int = 8,
        previous_interaction_id: str | None = None,
        store: bool = False,
    ) -> InferenceResult:
        t0 = time.perf_counter()
        price_per_m, discount = _model_pricing(compiled.config.model)

        if self.live:
            kwargs = dict(compiled.gemini_payload)
            kwargs["store"] = store
            if previous_interaction_id is not None:
                kwargs["previous_interaction_id"] = previous_interaction_id
            if self._client is not None:
                interaction = self._client.interactions.create(**kwargs)
                usage = interaction.usage
                total_in = int(getattr(usage, "total_input_tokens", None) or compiled.total_tokens)
                cached = int(getattr(usage, "total_cached_tokens", None) or 0)
                out_toks = int(getattr(usage, "total_output_tokens", None) or 0)
                thought_toks = int(getattr(usage, "total_thought_tokens", None) or 0)
                text = str(getattr(interaction, "output_text", "") or "")
                interaction_id = getattr(interaction, "id", None)
            else:
                assert self._api_key is not None
                resp = _default_direct_http_post(
                    self.endpoint_url,
                    {"x-goog-api-key": self._api_key},
                    kwargs,
                    self.timeout_seconds,
                )
                usage_obj = resp.get("usage") or {}
                self.last_raw_usage = dict(usage_obj)
                total_in = int(usage_obj.get("total_input_tokens") or compiled.total_tokens)
                cached = int(
                    usage_obj.get("total_cached_tokens")
                    or usage_obj.get("cached_tokens")
                    or usage_obj.get("cached_content_token_count")
                    or 0
                )
                out_toks = int(usage_obj.get("total_output_tokens") or 0)
                thought_toks = int(usage_obj.get("total_thought_tokens") or 0)
                text = _extract_rest_interaction_text(resp)
                interaction_id = resp.get("id")
        else:
            total_in = compiled.total_tokens
            raw_match = self._sim_longest_match(compiled.namespace_hash, compiled.all_tokens)
            # Gemini 4 trailing 2,050-token recompute window + 4,096-token floor
            max_cacheable = max(0, total_in - self.trailing_window)
            cached = min(raw_match, max_cacheable)
            if total_in < self.min_prefix_tokens or cached < self.min_prefix_tokens:
                cached = 0
            # Populate implicit cache if total_in meets floor
            if total_in >= self.min_prefix_tokens:
                bucket = self._sim_prefixes.setdefault(compiled.namespace_hash, [])
                bucket.append(compiled.all_tokens)
                if len(bucket) > 64:
                    bucket.pop(0)
            out_toks = 64
            thought_toks = 128 if compiled.config.thinking_level in ("medium", "high") else 0
            self._interaction_counter += 1
            interaction_id = f"int_sim_{self._interaction_counter}"
            text = (
                f"[{compiled.config.model} cached={cached}/{total_in} "
                f"({(cached / max(1, total_in)):.1%})] Answered: {compiled.active_query_text[:120]}"
            )

        # Cached tokens still count 1:1 toward standard TPM quotas
        self.total_tpm_tokens_billed += total_in

        uncached = max(0, total_in - cached)
        baseline_cost = (total_in / 1_000_000.0) * price_per_m
        effective_cost = (
            (uncached / 1_000_000.0) * price_per_m
            + (cached / 1_000_000.0) * price_per_m * (1.0 - discount)
        )
        ttft_ms = (time.perf_counter() - t0) * 1000.0

        telemetry = UsageTelemetry(
            total_input_tokens=total_in,
            total_cached_tokens=cached,
            output_tokens=out_toks,
            thought_tokens=thought_toks,
            cache_tier=CacheTier.CLOUD_IMPLICIT if cached > 0 else CacheTier.MISS,
            promoted_raw_blocks=0,
            ttft_ms=ttft_ms,
            estimated_cost_usd=effective_cost,
            baseline_cost_usd=baseline_cost,
            backend_name=self.name,
        )
        return InferenceResult(
            text=text,
            telemetry=telemetry,
            confidence_margin=1.0,
            interaction_id=interaction_id,
            steps=(
                TurnStep(
                    role="model",
                    content=text,
                    thought="reasoning" if thought_toks else None,
                    signature=f"sig_{interaction_id}" if thought_toks else None,
                ),
            ),
        )


HTTPJsonTransport = Callable[[str, dict[str, str], dict[str, Any], float], dict[str, Any]]


def _default_direct_http_post(
    url: str,
    headers: dict[str, str],
    payload: dict[str, Any],
    timeout_seconds: float,
) -> dict[str, Any]:
    """Direct stdlib HTTP/HTTPS JSON POST bypassing environment proxies for loopback servers."""
    parsed = urlparse(url)
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    path = parsed.path or "/"
    if parsed.query:
        path = f"{path}?{parsed.query}"
    conn_cls = HTTPSConnection if parsed.scheme == "https" else HTTPConnection
    conn = conn_cls(host, port, timeout=timeout_seconds)
    try:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        req_headers = {"Content-Type": "application/json", **headers}
        conn.request("POST", path, body=body, headers=req_headers)
        resp = conn.getresponse()
        raw = resp.read().decode("utf-8")
        if resp.status >= 400:
            raise RuntimeError(f"HTTP {resp.status} from {url}: {raw[:400]}")
        return json.loads(raw)
    finally:
        conn.close()


class OpenAICompatLocalBackend:
    """Drop-in local backend delegating to llama-server, Ollama, MLX-LM, vLLM, or SGLang.

    Preserves the exact canonical 4-zone prompt ordering when forwarding so upstream
    local KV prefix caches (`llama-server` `cache_prompt: true`, vLLM APC, SGLang Radix)
    achieve maximum prefix hits, and parses both OpenAI `prompt_tokens_details.cached_tokens`
    and `llama.cpp` `timings.cache_n` into unified `UsageTelemetry`.
    """

    def __init__(
        self,
        base_url: str,
        *,
        model: str = "local-model",
        api_key: str | None = None,
        timeout_seconds: float = 120.0,
        max_tokens: int = 512,
        temperature: float = 0.0,
        cache_prompt: bool = True,
        name: str = "local_openai_compat",
        transport: HTTPJsonTransport | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.timeout_seconds = float(timeout_seconds)
        self.max_tokens = int(max_tokens)
        self.temperature = float(temperature)
        self.cache_prompt = bool(cache_prompt)
        self.name = name
        self._transport: HTTPJsonTransport = transport or _default_direct_http_post

    def _endpoint(self) -> str:
        if self.base_url.endswith("/chat/completions"):
            return self.base_url
        if self.base_url.endswith("/v1"):
            return f"{self.base_url}/chat/completions"
        return f"{self.base_url}/v1/chat/completions"

    def _build_messages(self, compiled: CompiledPrompt) -> list[dict[str, str]]:
        messages: list[dict[str, str]] = []
        sys_inst = str(compiled.gemini_payload.get("system_instruction", "")).strip()
        if sys_inst:
            messages.append({"role": "system", "content": sys_inst})

        # Keep Zone 3 reference text blocks strictly before Zone 4 active user query
        prefix_chunks: list[str] = []
        raw_inputs = compiled.gemini_payload.get("input") or []
        for item in raw_inputs[:-1]:
            if isinstance(item, dict):
                txt = str(item.get("text") or item.get("uri") or "")
                if txt:
                    prefix_chunks.append(txt)
        if prefix_chunks:
            messages.append({"role": "user", "content": "\n\n".join(prefix_chunks)})
            messages.append({"role": "assistant", "content": "Context indexed."})

        messages.append({"role": "user", "content": compiled.active_query_text})
        return messages

    def generate(
        self,
        compiled: CompiledPrompt,
        *,
        top_k_evidence: int = 8,
        previous_interaction_id: str | None = None,
        store: bool = False,
    ) -> InferenceResult:
        t0 = time.perf_counter()
        headers: dict[str, str] = {}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        payload: dict[str, Any] = {
            "model": self.model,
            "messages": self._build_messages(compiled),
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
            "cache_prompt": self.cache_prompt,  # llama.cpp llama-server native KV reuse hint
        }
        if compiled.gemini_payload.get("tools"):
            payload["tools"] = compiled.gemini_payload["tools"]

        data = self._transport(self._endpoint(), headers, payload, self.timeout_seconds)
        ttft_ms = (time.perf_counter() - t0) * 1000.0

        choices = data.get("choices") or []
        text = ""
        thought_text: str | None = None
        if choices and isinstance(choices[0], dict):
            msg = choices[0].get("message") or {}
            text = str(msg.get("content") or "")
            raw_reasoning = msg.get("reasoning") or msg.get("reasoning_content")
            if isinstance(raw_reasoning, str) and raw_reasoning.strip():
                thought_text = raw_reasoning.strip()
            if not text and thought_text:
                text = thought_text

        usage = data.get("usage") or {}
        prompt_toks = int(usage.get("prompt_tokens") or compiled.total_tokens)
        comp_toks = int(usage.get("completion_tokens") or max(1, len(text.split())))
        details = usage.get("prompt_tokens_details") or {}
        comp_details = usage.get("completion_tokens_details") or {}
        thought_toks = int(comp_details.get("reasoning_tokens") or 0)
        timings = data.get("timings") or {}
        cached_toks = int(
            details.get("cached_tokens")
            if details.get("cached_tokens") is not None
            else (timings.get("cache_n") or 0)
        )
        cached_toks = min(prompt_toks, max(0, cached_toks))

        telemetry = UsageTelemetry(
            total_input_tokens=prompt_toks,
            total_cached_tokens=cached_toks,
            output_tokens=comp_toks,
            thought_tokens=thought_toks,
            cache_tier=CacheTier.VRAM if cached_toks > 0 else CacheTier.MISS,
            promoted_raw_blocks=0,
            ttft_ms=ttft_ms,
            estimated_cost_usd=0.0,
            baseline_cost_usd=0.0,
            backend_name=self.name,
        )
        return InferenceResult(
            text=text,
            telemetry=telemetry,
            confidence_margin=0.85,
            steps=(TurnStep(role="model", content=text, thought=thought_text),),
        )
