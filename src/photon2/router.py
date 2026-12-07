"""Hybrid Cloud-Local Arbitrage Router (Local PHOTON + Gemini 4 Implicit Caching).

Implements Layer 5 of IPC-PHOTON v1:
- Shares ONE canonical 4-Zone Prefix Contract across local PHOTON and Gemini 4.
- Deflects `< 2,050`-token micro-turns to local PHOTON to avoid Gemini 4's trailing
  recompute snap-back penalty.
- Executes multi-agent parallel fan-out reads against a single shared read-only local
  PHOTON prefix (0 cloud TPM usage, 0 cloud eviction spikes).
- Enforces strict local routing for private / ZDR requests.
- Supports ExStrata-style confidence escalation from local PHOTON to Gemini 4 on the
  exact same append-only canonical prefix.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
import threading
from typing import Any, Sequence

from .backends import Gemini4InteractionsBackend, InferenceBackend
from .prefix_compiler import (
    AppendOnlyEvidenceLedger,
    CanonicalPrefixCompiler,
    DEFAULT_TRAILING_WINDOW,
    EvidenceChunk,
)
from .types import (
    CompiledPrompt,
    DocumentRef,
    InferenceResult,
    ModelConfig,
    ToolSpec,
    TurnStep,
    UsageTelemetry,
)


@dataclass
class RouterStats:
    """Cumulative cost, TPM, and cache-hit metrics across hybrid execution."""

    local_calls: int = 0
    cloud_calls: int = 0
    escalated_calls: int = 0
    snapback_deflections: int = 0
    fanout_local_reads: int = 0
    tpm_tokens_saved_locally: int = 0
    total_cloud_input_tokens: int = 0
    total_cloud_cached_tokens: int = 0
    total_local_input_tokens: int = 0
    total_local_cached_tokens: int = 0
    total_cost_usd: float = 0.0
    total_savings_usd: float = 0.0
    history: list[UsageTelemetry] = field(default_factory=list)

    @property
    def cloud_cache_hit_rate(self) -> float:
        if self.total_cloud_input_tokens <= 0:
            return 0.0
        return self.total_cloud_cached_tokens / float(self.total_cloud_input_tokens)

    @property
    def local_cache_hit_rate(self) -> float:
        if self.total_local_input_tokens <= 0:
            return 0.0
        return self.total_local_cached_tokens / float(self.total_local_input_tokens)


class HybridPHOTONRouter:
    """Routes requests optimally between Local PHOTON and Gemini 4 Implicit Caching."""

    def __init__(
        self,
        compiler: CanonicalPrefixCompiler,
        local_backend: InferenceBackend,
        cloud_backend: Gemini4InteractionsBackend,
        *,
        trailing_window: int = DEFAULT_TRAILING_WINDOW,
        escalation_confidence_threshold: float = 0.65,
    ) -> None:
        self.compiler = compiler
        self.local = local_backend
        self.cloud = cloud_backend
        self.trailing_window = int(trailing_window)
        self.escalation_confidence_threshold = float(escalation_confidence_threshold)
        self.stats = RouterStats()
        self._stats_lock = threading.Lock()
        self._last_compiled_by_session: dict[str, CompiledPrompt] = {}
        self._last_cloud_interaction_id: dict[str, str] = {}

    def _record(self, res: InferenceResult, *, is_cloud: bool, route_reason: str) -> InferenceResult:
        tel = replace(res.telemetry, route_reason=route_reason)
        wrapped = replace(res, telemetry=tel)
        with self._stats_lock:
            self.stats.history.append(tel)
            if is_cloud:
                self.stats.cloud_calls += 1
                self.stats.total_cloud_input_tokens += tel.total_input_tokens
                self.stats.total_cloud_cached_tokens += tel.total_cached_tokens
                self.stats.total_cost_usd += tel.estimated_cost_usd
                self.stats.total_savings_usd += tel.savings_usd
            else:
                self.stats.local_calls += 1
                self.stats.total_local_input_tokens += tel.total_input_tokens
                self.stats.total_local_cached_tokens += tel.total_cached_tokens
                self.stats.tpm_tokens_saved_locally += tel.total_input_tokens
        return wrapped

    def route(
        self,
        *,
        config: ModelConfig,
        system_instruction: str,
        user_query: str,
        tools: Sequence[ToolSpec] = (),
        documents: Sequence[DocumentRef] = (),
        history: Sequence[TurnStep] = (),
        response_schema: dict[str, Any] | None = None,
        volatile_metadata: dict[str, Any] | None = None,
        session_id: str = "default",
        private: bool = False,
        require_frontier: bool = False,
        long_decode: bool = False,
        top_k_evidence: int = 8,
    ) -> InferenceResult:
        """Compile with canonical 4-zone ordering and dispatch to the optimal tier."""
        prev = self._last_compiled_by_session.get(session_id)
        compiled = self.compiler.compile(
            config=config,
            system_instruction=system_instruction,
            user_query=user_query,
            tools=tools,
            documents=documents,
            history=history,
            response_schema=response_schema,
            volatile_metadata=volatile_metadata,
            previous=prev,
        )
        self._last_compiled_by_session[session_id] = compiled

        # Rule 1: Strict privacy / ZDR stays 100% local
        if private:
            res = self.local.generate(compiled, top_k_evidence=top_k_evidence)
            return self._record(res, is_cloud=False, route_reason="private_local_only")

        # Rule 2: Explicit frontier reasoning or >65K Long Decode goes directly to Gemini 4
        if require_frontier or long_decode:
            prev_id = self._last_cloud_interaction_id.get(session_id) if self.cloud.live else None
            if prev_id is not None:
                # Stateful follow-up: resend identical config/tools/system + only new turn text
                cloud_compiled = self.compiler.compile(
                    config=config,
                    system_instruction=system_instruction,
                    user_query=user_query,
                    tools=tools,
                    response_schema=response_schema,
                    volatile_metadata=volatile_metadata,
                )
                res = self.cloud.generate(
                    cloud_compiled, previous_interaction_id=prev_id, store=True
                )
            else:
                res = self.cloud.generate(compiled, store=self.cloud.live)
            if self.cloud.live and res.interaction_id:
                self._last_cloud_interaction_id[session_id] = res.interaction_id
            reason = "long_decode_cloud" if long_decode else "frontier_cloud"
            return self._record(res, is_cloud=True, route_reason=reason)

        # Rule 3: Snap-back arbitrage — small follow-up delta (< 2,050 tok) handled locally
        if prev is not None:
            delta = compiled.total_tokens - prev.total_tokens
            if 0 <= delta < self.trailing_window:
                self.stats.snapback_deflections += 1
                res = self.local.generate(compiled, top_k_evidence=top_k_evidence)
                return self._record(
                    res,
                    is_cloud=False,
                    route_reason=f"snapback_deflect(delta={delta}<{self.trailing_window})",
                )

        # Rule 4: Local-first with ExStrata-style confidence escalation to Gemini 4
        local_res = self.local.generate(compiled, top_k_evidence=top_k_evidence)
        if local_res.confidence_margin >= self.escalation_confidence_threshold:
            return self._record(local_res, is_cloud=False, route_reason="local_confident")

        self.stats.escalated_calls += 1
        cloud_res = self.cloud.generate(compiled)
        return self._record(
            cloud_res,
            is_cloud=True,
            route_reason=(
                f"escalated_low_confidence("
                f"{local_res.confidence_margin:.2f}<{self.escalation_confidence_threshold:.2f})"
            ),
        )

    def fan_out_local_then_synthesize(
        self,
        *,
        config: ModelConfig,
        system_instruction: str,
        documents: Sequence[DocumentRef],
        sub_queries: Sequence[str],
        synthesis_prompt: str,
        tools: Sequence[ToolSpec] = (),
        ledger: AppendOnlyEvidenceLedger | None = None,
        top_k_evidence: int = 6,
        max_workers: int = 4,
    ) -> tuple[list[InferenceResult], InferenceResult]:
        """TPM-free Prime-Then-Parallel multi-agent fan-out pattern:

        1. Runs `sub_queries[0]` first to prime the shared local/upstream prefix cache
           (eliminating cold-prefill thundering herds).
        2. Fans out `sub_queries[1:]` concurrently via `ThreadPoolExecutor` against the
           now-warm read-only prefix (0 cloud TPM burned, Fork-on-Query isolation).
        3. Commits compact findings via Append-Only Ledger (never mutating Zone 3 prefix)
           and synthesizes once on Gemini with implicit cache reuse.
        """
        compiled_list = [
            self.compiler.compile(
                config=config,
                system_instruction=system_instruction,
                user_query=sq,
                tools=tools,
                documents=documents,
            )
            for sq in sub_queries
        ]

        def _run_one(comp: CompiledPrompt) -> InferenceResult:
            res = self.local.generate(comp, top_k_evidence=top_k_evidence)
            wrapped = self._record(res, is_cloud=False, route_reason="tpm_free_local_fanout")
            with self._stats_lock:
                self.stats.fanout_local_reads += 1
            return wrapped

        reader_results: list[InferenceResult] = []
        if compiled_list:
            # Prime call 0 first so all concurrent workers 1..N hit the warm shared prefix!
            reader_results.append(_run_one(compiled_list[0]))
            remaining = compiled_list[1:]
            if remaining:
                pool_size = max(1, min(int(max_workers), len(remaining)))
                if pool_size == 1:
                    reader_results.extend(_run_one(c) for c in remaining)
                else:
                    with ThreadPoolExecutor(max_workers=pool_size) as pool:
                        futures = [pool.submit(_run_one, c) for c in remaining]
                        reader_results.extend(f.result() for f in futures)

        findings_chunks = [
            EvidenceChunk(
                chunk_id=f"fanout_{idx}",
                doc_id="local_fanout_summary",
                chunk_index=idx,
                text=f"Q: {sq}\nFinding: {wrapped.text}",
            )
            for idx, (sq, wrapped) in enumerate(zip(sub_queries, reader_results))
        ]

        # Build append-only synthesis turn for Gemini 4 coordinator
        if ledger is not None:
            delta = ledger.append_discovered(findings_chunks)
            delta_text = ledger.format_inline_delta(delta)
            synth_docs = ledger.initial_documents
        else:
            delta_text = "\n".join(c.text for c in findings_chunks)
            synth_docs = tuple(documents)

        synth_prompt_full = f"{delta_text}\n\nSynthesize: {synthesis_prompt}"
        synth_compiled = self.compiler.compile(
            config=config,
            system_instruction=system_instruction,
            user_query=synth_prompt_full,
            tools=tools,
            documents=synth_docs,
        )
        cloud_res = self.cloud.generate(synth_compiled, store=self.cloud.live)
        if self.cloud.live and cloud_res.interaction_id:
            self._last_cloud_interaction_id["fanout_coordinator"] = cloud_res.interaction_id
        wrapped_cloud = self._record(
            cloud_res, is_cloud=True, route_reason="coordinator_cloud_synthesis"
        )
        return reader_results, wrapped_cloud
