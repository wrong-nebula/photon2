"""Canonical 4-Zone Prefix Compiler, Cache-Bust Auditor, and Append-Only Evidence Ledger.

Implements Layer 1 of IPC-PHOTON v1:
- Exact 4-zone serialization isomorphic to Gemini 4 Interactions API:
    Zone 1: Model config (`thinking_level`, JSON mode flag, built-in server tools)
    Zone 2: Tools (built-ins -> `tool_search` + alphabetically sorted deferred tools
            -> fixed non-deferred custom functions -> fixed MCP tools)
    Zone 3: Static `system_instruction` -> fixed-order documents -> append-only turns
    Zone 4: Injected `response_format` JSON schema -> volatile metadata -> active user turn
- Strict left-aligned chunking from token offset 0 (fixing offset-0 partial chunk drift).
- Append-Only Evidence Ledger guaranteeing 0% prefix invalidation on multi-turn retrieval.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import re
from typing import Any, Protocol, Sequence

from .types import (
    CompiledBlock,
    CompiledPrompt,
    DocumentRef,
    ModelConfig,
    ToolSpec,
    TurnStep,
)

# Gemini 4 / IPC-PHOTON v1 standard thresholds
DEFAULT_MIN_PREFIX_TOKENS = 4096
DEFAULT_TRAILING_WINDOW = 2050
DEFAULT_BLOCK_SIZE = 64

_VOLATILE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "ISO timestamp in system_instruction",
        re.compile(r"\b\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}"),
    ),
    (
        "UUID in system_instruction",
        re.compile(r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b"),
    ),
    (
        "Volatile request/session ID in system_instruction",
        re.compile(r"\b(?:request_id|session_id|trace_id)\s*[:=]\s*\S+", re.IGNORECASE),
    ),
)

_TOKEN_RE = re.compile(r"\w+|[^\w\s]|\n", re.UNICODE)


class Tokenizer(Protocol):
    """Minimal tokenizer protocol pluggable for llama.cpp, tiktoken, or HF tokenizers."""

    def encode(self, text: str) -> list[int]: ...
    def decode(self, token_ids: Sequence[int]) -> str: ...


class DeterministicHashTokenizer:
    """Zero-dependency deterministic word/punctuation tokenizer for clean-room core & tests.

    Maps each lexical token to a stable 31-bit integer ID via BLAKE2b and retains
    an inverse vocabulary table so `decode()` reconstructs readable block text.
    """

    def __init__(self) -> None:
        self._id_to_piece: dict[int, str] = {}

    def _piece_id(self, piece: str) -> int:
        digest = hashlib.blake2b(piece.encode("utf-8"), digest_size=4).digest()
        tid = int.from_bytes(digest, "little") & 0x7FFFFFFF
        if tid == 0:
            tid = 1
        self._id_to_piece.setdefault(tid, piece)
        return tid

    def encode(self, text: str) -> list[int]:
        if not text:
            return []
        return [self._piece_id(m.group(0)) for m in _TOKEN_RE.finditer(text)]

    def decode(self, token_ids: Sequence[int]) -> str:
        pieces = [self._id_to_piece.get(tid, f"<tok:{tid}>") for tid in token_ids]
        return " ".join(pieces)


def _canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _blake2b_hex(data: bytes, digest_size: int = 16) -> str:
    return hashlib.blake2b(data, digest_size=digest_size).hexdigest()


def _pack_tokens(token_ids: Sequence[int]) -> bytes:
    out = bytearray(len(token_ids) * 4)
    for idx, tid in enumerate(token_ids):
        out[idx * 4 : (idx + 1) * 4] = int(tid & 0xFFFFFFFF).to_bytes(4, "little")
    return bytes(out)


@dataclass(frozen=True)
class EvidenceChunk:
    """A single retrievable passage committed to an AppendOnlyEvidenceLedger."""

    chunk_id: str
    doc_id: str
    chunk_index: int
    text: str


class AppendOnlyEvidenceLedger:
    """Monotonic evidence registry that never invalidates earlier prefix blocks.

    - `commit_initial()`: sorts initial evidence canonically by `(doc_id, chunk_index)`
      and freezes it into Zone 3.
    - `append_discovered()`: deduplicates against already-committed IDs and returns ONLY
      new passages to append inline inside the active turn (preserving 100% of earlier
      prefix cache hits on both Gemini 4 and local PHOTON).
    """

    def __init__(self) -> None:
        self._initial_docs: list[EvidenceChunk] = []
        self._committed_ids: set[str] = set()
        self._appended_turns: list[tuple[EvidenceChunk, ...]] = []
        self._frozen_initial: bool = False

    @property
    def committed_count(self) -> int:
        return len(self._committed_ids)

    @property
    def initial_documents(self) -> tuple[DocumentRef, ...]:
        return tuple(
            DocumentRef(doc_id=c.chunk_id, text=c.text, mime_type="text/plain")
            for c in self._initial_docs
        )

    def commit_initial(self, chunks: Sequence[EvidenceChunk]) -> tuple[EvidenceChunk, ...]:
        """Freeze initial Turn-1 evidence in deterministic canonical order."""
        if self._frozen_initial:
            raise RuntimeError(
                "Initial evidence prefix is already frozen; use append_discovered() "
                "to avoid busting the implicit prefix cache."
            )
        ordered = sorted(chunks, key=lambda c: (c.doc_id, c.chunk_index, c.chunk_id))
        unique: list[EvidenceChunk] = []
        for chunk in ordered:
            if chunk.chunk_id not in self._committed_ids:
                self._committed_ids.add(chunk.chunk_id)
                unique.append(chunk)
        self._initial_docs = unique
        self._frozen_initial = True
        return tuple(unique)

    def append_discovered(self, chunks: Sequence[EvidenceChunk]) -> tuple[EvidenceChunk, ...]:
        """Deduplicate newly found evidence and commit it as an inline append-only delta."""
        if not self._frozen_initial:
            return self.commit_initial(chunks)
        ordered = sorted(chunks, key=lambda c: (c.doc_id, c.chunk_index, c.chunk_id))
        delta: list[EvidenceChunk] = []
        for chunk in ordered:
            if chunk.chunk_id not in self._committed_ids:
                self._committed_ids.add(chunk.chunk_id)
                delta.append(chunk)
        delta_tuple = tuple(delta)
        if delta_tuple:
            self._appended_turns.append(delta_tuple)
        return delta_tuple

    def format_inline_delta(self, delta: Sequence[EvidenceChunk]) -> str:
        """Render newly discovered chunks as an inline block for the active turn."""
        if not delta:
            return ""
        parts = ["<additional_evidence>"]
        for c in delta:
            parts.append(f"[{c.doc_id}#{c.chunk_index}] {c.text}")
        parts.append("</additional_evidence>")
        return "\n".join(parts)


class CanonicalPrefixCompiler:
    """Compiles requests into Gemini 4–isomorphic 4-zone, left-aligned prefix blocks."""

    def __init__(
        self,
        tokenizer: Tokenizer | None = None,
        *,
        block_size: int = DEFAULT_BLOCK_SIZE,
        min_prefix_tokens: int = DEFAULT_MIN_PREFIX_TOKENS,
        trailing_window: int = DEFAULT_TRAILING_WINDOW,
        milestone_stride: int = 4096,
        prompt_format: str = "canonical",
    ) -> None:
        if block_size <= 0:
            raise ValueError("block_size must be positive")
        if prompt_format not in ("canonical", "chatml"):
            raise ValueError(f"Unsupported prompt_format: {prompt_format!r}")
        self.tokenizer: Tokenizer = tokenizer or DeterministicHashTokenizer()
        self.block_size = int(block_size)
        self.min_prefix_tokens = int(min_prefix_tokens)
        self.trailing_window = int(trailing_window)
        self.milestone_stride = max(self.block_size, int(milestone_stride))
        self.prompt_format = prompt_format

    def _serialize_zone1(self, config: ModelConfig) -> str:
        payload: dict[str, Any] = {
            "model": config.model,
            "thinking_level": config.thinking_level,
            "structured_json_mode": config.structured_json_mode,
            "builtin_server_tools": sorted(config.builtin_server_tools),
        }
        if config.runtime_profile_id is not None:
            payload["runtime_profile_id"] = config.runtime_profile_id
        return f"<|zone1_config|>{_canonical_json(payload)}<|end_zone1|>\n"

    def _serialize_zone2(
        self, tools: Sequence[ToolSpec]
    ) -> tuple[str, tuple[str, ...], list[dict[str, Any]]]:
        builtins = [t for t in tools if t.kind == "builtin" and not t.defer_loading]
        deferred = sorted(
            (t for t in tools if t.defer_loading), key=lambda t: t.name
        )
        custom = [t for t in tools if t.kind == "custom" and not t.defer_loading]
        mcp = [t for t in tools if t.kind == "mcp" and not t.defer_loading]

        lines: list[str] = ["<|zone2_tools|>"]
        gemini_tools: list[dict[str, Any]] = []

        for t in builtins:
            entry = {"type": "builtin", "name": t.name, "description": t.description}
            lines.append(_canonical_json(entry))
            gemini_tools.append(entry)

        if deferred:
            lines.append(_canonical_json({"type": "tool_search"}))
            gemini_tools.append({"type": "tool_search"})
            for t in deferred:
                compact = {
                    "type": "function" if t.kind != "mcp" else "mcp",
                    "name": t.name,
                    "short_description": t.summary_line(),
                    "defer_loading": True,
                }
                lines.append(_canonical_json(compact))
                gemini_tools.append(
                    {
                        "type": "function",
                        "name": t.name,
                        "description": t.description,
                        "parameters": t.parameters,
                        "defer_loading": True,
                    }
                )

        non_deferred_names: list[str] = []
        for t in (*custom, *mcp):
            non_deferred_names.append(t.name)
            entry = {
                "type": "function" if t.kind == "custom" else "mcp",
                "name": t.name,
                "description": t.description,
                "parameters": t.parameters,
            }
            lines.append(_canonical_json(entry))
            gemini_tools.append(entry)

        lines.append("<|end_zone2|>\n")
        return "\n".join(lines), tuple(non_deferred_names), gemini_tools

    def _serialize_step(self, step: TurnStep) -> str:
        parts = [f"<|step:{step.role}|>"]
        if step.tool_name:
            parts.append(f"tool={step.tool_name}")
        if step.thought is not None:
            parts.append(f"<|thought|>{step.thought}<|/thought|>")
        if step.signature is not None:
            parts.append(f"<|sig|>{step.signature}<|/sig|>")
        parts.append(step.content)
        parts.append("<|/step|>\n")
        return "".join(parts)

    def compile(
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
        previous: CompiledPrompt | None = None,
    ) -> CompiledPrompt:
        """Compile a request into canonical 4-zone, left-aligned token blocks."""
        warnings: list[str] = []

        # Audit system_instruction for volatile fields
        for label, pat in _VOLATILE_PATTERNS:
            if pat.search(system_instruction):
                warnings.append(
                    f"Cache-bust risk: {label}. Move volatile fields into volatile_metadata (Zone 4)."
                )

        is_chatml = self.prompt_format == "chatml"

        # Zone 1
        z1_text = self._serialize_zone1(config)
        namespace_hash = _blake2b_hex(z1_text.encode("utf-8"), digest_size=16)
        z1_tokens = [] if is_chatml else self.tokenizer.encode(z1_text)

        # Zone 2
        z2_text, non_deferred_order, gemini_tools = self._serialize_zone2(tools)
        z2_tokens = [] if (is_chatml and not tools) else self.tokenizer.encode(z2_text)

        # Zone 3: static system -> fixed-order documents -> append-only prior turns
        if is_chatml:
            sys_text = f"<|im_start|>system\n{system_instruction}<|im_end|>\n<|im_start|>user\n"
        else:
            sys_text = f"<|zone3_system|>{system_instruction}<|end_system|>\n"
        sys_tokens = self.tokenizer.encode(sys_text)
        pinned_control_plane_len = len(z1_tokens) + len(z2_tokens) + len(sys_tokens)

        z3_tokens: list[int] = list(sys_tokens)
        milestones: set[int] = {pinned_control_plane_len}
        doc_order: list[str] = []
        gemini_inputs: list[dict[str, Any]] = []

        for doc in documents:
            doc_order.append(doc.doc_id)
            if doc.uri:
                gemini_inputs.append(
                    {"type": "document", "uri": doc.uri, "mime_type": doc.mime_type}
                )
                doc_text = (
                    f"Document ({doc.doc_id}, uri={doc.uri}):\n{doc.text}\n\n"
                    if is_chatml
                    else f"<|doc:{doc.doc_id}|>uri={doc.uri}\n{doc.text}<|/doc|>\n"
                )
            else:
                gemini_inputs.append({"type": "text", "text": doc.text})
                doc_text = (
                    f"Document ({doc.doc_id}):\n{doc.text}\n\n"
                    if is_chatml
                    else f"<|doc:{doc.doc_id}|>{doc.text}<|/doc|>\n"
                )
            z3_tokens.extend(self.tokenizer.encode(doc_text))
            milestones.add(len(z1_tokens) + len(z2_tokens) + len(z3_tokens))

        for step in history:
            if step.role in ("model", "tool_search_call") and step.thought and not step.signature:
                warnings.append(
                    "Cache-bust risk: model/tool step has thought without signature in stateless replay."
                )
            if is_chatml:
                chat_role = "assistant" if step.role == "model" else step.role
                step_text = f"<|im_end|>\n<|im_start|>{chat_role}\n{step.content}<|im_end|>\n<|im_start|>user\n"
            else:
                step_text = self._serialize_step(step)
            z3_tokens.extend(self.tokenizer.encode(step_text))
            milestones.add(len(z1_tokens) + len(z2_tokens) + len(z3_tokens))
            gemini_inputs.append({"type": "text", "text": step_text})

        # Zone 4: response_format JSON schema -> volatile metadata -> active user message
        z4_parts: list[str] = []
        if response_schema is not None:
            if not config.structured_json_mode:
                warnings.append(
                    "response_schema provided with structured_json_mode=False; "
                    "toggling JSON mode later will invalidate Zone 1."
                )
            z4_parts.append(
                f"Response JSON schema: {_canonical_json(response_schema)}\n"
                if is_chatml
                else f"<|schema|>{_canonical_json(response_schema)}<|/schema|>\n"
            )
        if volatile_metadata:
            z4_parts.append(
                f"Metadata: {_canonical_json(volatile_metadata)}\n"
                if is_chatml
                else f"<|meta|>{_canonical_json(volatile_metadata)}<|/meta|>\n"
            )
        z4_parts.append(
            f"{user_query}<|im_end|>\n<|im_start|>assistant\n"
            if is_chatml
            else f"<|user|>{user_query}<|/user|>"
        )
        z4_text = "".join(z4_parts)
        z4_tokens = self.tokenizer.encode(z4_text)
        gemini_inputs.append({"type": "text", "text": z4_text})

        # Concatenate strictly in Zone 1 -> 2 -> 3 -> 4 order
        all_tokens_list = z1_tokens + z2_tokens + z3_tokens + z4_tokens
        total_len = len(all_tokens_list)

        # Add periodic superblock milestones for recurrent state seekability (DeltaNet / Conv)
        pos = self.milestone_stride
        while pos < total_len:
            milestones.add((pos // self.block_size) * self.block_size)
            pos += self.milestone_stride
        # Align all milestones downward to left-aligned block boundaries
        aligned_milestones = sorted(
            {
                (m // self.block_size) * self.block_size
                for m in milestones
                if (m // self.block_size) * self.block_size > 0
            }
        )

        # Strict left-aligned chunking from offset 0 (fixes Shino offset-0 partial drift!)
        z1_end = len(z1_tokens)
        z2_end = z1_end + len(z2_tokens)
        z3_end = z2_end + len(z3_tokens)

        n_full_blocks = total_len // self.block_size
        blocks: list[CompiledBlock] = []
        rolling_hash = namespace_hash
        for b_idx in range(n_full_blocks):
            s = b_idx * self.block_size
            e = s + self.block_size
            toks = tuple(all_tokens_list[s:e])
            if e <= z1_end:
                zone = 1
            elif e <= z2_end:
                zone = 2
            elif e <= z3_end:
                zone = 3
            else:
                zone = 4
            raw_bytes = _pack_tokens(toks)
            content_hash = _blake2b_hex(raw_bytes, digest_size=16)
            rolling_hash = _blake2b_hex(
                f"{rolling_hash}:{zone}:".encode("ascii") + raw_bytes,
                digest_size=16,
            )
            blocks.append(
                CompiledBlock(
                    block_index=b_idx,
                    start_token=s,
                    end_token=e,
                    zone=zone,
                    token_ids=toks,
                    rolling_hash=rolling_hash,
                    content_hash=content_hash,
                    text=self.tokenizer.decode(toks),
                )
            )
        trailing_remainder = tuple(all_tokens_list[n_full_blocks * self.block_size :])

        # Cross-turn regression checks against `previous`
        if previous is not None:
            if previous.config.thinking_level != config.thinking_level:
                warnings.append(
                    f"100% cache bust: thinking_level changed "
                    f"({previous.config.thinking_level!r} -> {config.thinking_level!r})."
                )
            if previous.config.structured_json_mode != config.structured_json_mode:
                warnings.append(
                    "100% cache bust: structured_json_mode toggled mid-session."
                )
            if previous.non_deferred_tool_order != non_deferred_order:
                warnings.append(
                    "Zone 2+ cache bust: non-deferred tools mutated or reordered. "
                    "Mark dynamic tools with defer_loading=True."
                )
            prev_docs = previous.doc_order
            if prev_docs and tuple(doc_order[: len(prev_docs)]) != prev_docs:
                warnings.append(
                    "Zone 3 cache bust: prior documents were reordered or removed. "
                    "Use AppendOnlyEvidenceLedger."
                )
            delta = total_len - previous.total_tokens
            if 0 < delta < self.trailing_window:
                warnings.append(
                    f"Snap-back advisory: turn delta ({delta} tok) < trailing window "
                    f"({self.trailing_window} tok); Gemini 4 will recompute last {self.trailing_window} tok "
                    "at standard rate (consider routing locally or batching)."
                )
        elif total_len < self.min_prefix_tokens:
            warnings.append(
                f"Below cache floor: total_tokens ({total_len}) < min_prefix_tokens "
                f"({self.min_prefix_tokens}); implicit caching inactive until prefix grows."
            )

        # Gemini 4 Interactions API–compatible payload
        gemini_payload: dict[str, Any] = {
            "model": config.model,
            "system_instruction": system_instruction,
            "input": gemini_inputs,
        }
        if not config.model.startswith("gemini-2."):
            gemini_payload["generation_config"] = {"thinking_level": config.thinking_level}
        if gemini_tools:
            gemini_payload["tools"] = gemini_tools
        if response_schema is not None:
            gemini_payload["response_format"] = {
                "type": "json_schema",
                "json_schema": response_schema,
            }

        return CompiledPrompt(
            config=config,
            namespace_hash=namespace_hash,
            zone1_len=len(z1_tokens),
            zone2_len=len(z2_tokens),
            zone3_len=len(z3_tokens),
            zone4_len=len(z4_tokens),
            pinned_control_plane_len=pinned_control_plane_len,
            all_tokens=tuple(all_tokens_list),
            left_aligned_blocks=tuple(blocks),
            trailing_remainder=trailing_remainder,
            block_size=self.block_size,
            milestone_offsets=tuple(aligned_milestones),
            doc_order=tuple(doc_order),
            non_deferred_tool_order=non_deferred_order,
            audit_warnings=tuple(warnings),
            gemini_payload=gemini_payload,
            active_query_text=user_query,
        )
