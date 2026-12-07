"""Core types and telemetry schemas for IPC-PHOTON v1 (photon2)."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Literal


class CacheTier(str, Enum):
    """Storage tier that satisfied a prefix cache lookup."""

    MISS = "miss"
    VRAM = "vram"
    RAM = "ram"
    SSD = "ssd"
    CLOUD_IMPLICIT = "cloud_implicit"


class RoPELayout(str, Enum):
    """Key storage layout with respect to Rotary Position Embeddings."""

    POST_ROPE = "post_rope"
    PRE_ROPE = "pre_rope"
    NOPE = "nope"


ThinkingLevel = Literal["none", "low", "medium", "high"]
ToolKind = Literal["builtin", "custom", "mcp"]


@dataclass(frozen=True)
class ModelConfig:
    """Zone 1 configuration; mutating any field invalidates 100% of the prefix.

    `runtime_profile_id`: optional opaque identifier for external zero-weight-edit
    runtime hooks (e.g., LoRA adapter, control/steering vector profile + dose). When
    set, it salts the Zone 1 namespace hash so steered and stock KV caches never collide.
    """

    model: str = "gemini-4-neon"
    thinking_level: ThinkingLevel = "high"
    structured_json_mode: bool = False
    builtin_server_tools: tuple[str, ...] = ()
    runtime_profile_id: str | None = None


@dataclass(frozen=True)
class ToolSpec:
    """Zone 2 tool declaration."""

    name: str
    description: str
    parameters: dict[str, Any] = field(default_factory=dict)
    defer_loading: bool = False
    kind: ToolKind = "custom"
    short_description: str | None = None

    def summary_line(self) -> str:
        """Compact summary emitted in Zone 2 when `defer_loading=True`."""
        if self.short_description:
            return self.short_description.strip()
        first_sentence = self.description.strip().split(".", 1)[0].strip()
        return f"{first_sentence}." if first_sentence else self.name


@dataclass(frozen=True)
class DocumentRef:
    """Immutable reference document placed in Zone 3 before variable queries."""

    doc_id: str
    text: str = ""
    uri: str | None = None
    mime_type: str = "text/plain"


@dataclass(frozen=True)
class TurnStep:
    """One conversation step in Zone 3 history (oldest-first, verbatim)."""

    role: Literal["user", "model", "tool", "tool_search_call", "tool_search_result"]
    content: str
    thought: str | None = None
    signature: str | None = None
    tool_name: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class CompiledBlock:
    """A single left-aligned token block addressable by rolling prefix hash."""

    block_index: int
    start_token: int
    end_token: int
    zone: int
    token_ids: tuple[int, ...]
    rolling_hash: str
    content_hash: str
    text: str


@dataclass(frozen=True)
class CompiledPrompt:
    """Canonical 4-zone compiled prompt shared across local PHOTON and Gemini 4."""

    config: ModelConfig
    namespace_hash: str
    zone1_len: int
    zone2_len: int
    zone3_len: int
    zone4_len: int
    pinned_control_plane_len: int
    all_tokens: tuple[int, ...]
    left_aligned_blocks: tuple[CompiledBlock, ...]
    trailing_remainder: tuple[int, ...]
    block_size: int
    milestone_offsets: tuple[int, ...]
    doc_order: tuple[str, ...]
    non_deferred_tool_order: tuple[str, ...]
    audit_warnings: tuple[str, ...]
    gemini_payload: dict[str, Any]
    active_query_text: str

    @property
    def total_tokens(self) -> int:
        return len(self.all_tokens)

    @property
    def prefix_hash(self) -> str:
        if self.left_aligned_blocks:
            return self.left_aligned_blocks[-1].rolling_hash
        return self.namespace_hash


@dataclass(frozen=True)
class UsageTelemetry:
    """Unified cache and latency telemetry (Gemini 4 + local PHOTON)."""

    total_input_tokens: int
    total_cached_tokens: int
    output_tokens: int = 0
    thought_tokens: int = 0
    cache_tier: CacheTier = CacheTier.MISS
    promoted_raw_blocks: int = 0
    ttft_ms: float = 0.0
    estimated_cost_usd: float = 0.0
    baseline_cost_usd: float = 0.0
    backend_name: str = "local_photon"
    route_reason: str = ""

    @property
    def uncached_input_tokens(self) -> int:
        return max(0, self.total_input_tokens - self.total_cached_tokens)

    @property
    def cache_hit_rate(self) -> float:
        if self.total_input_tokens <= 0:
            return 0.0
        return self.total_cached_tokens / float(self.total_input_tokens)

    @property
    def savings_usd(self) -> float:
        return max(0.0, self.baseline_cost_usd - self.estimated_cost_usd)


@dataclass(frozen=True)
class InferenceResult:
    """Standardized response returned by both local PHOTON and Gemini 4 backends."""

    text: str
    telemetry: UsageTelemetry
    promoted_block_indices: tuple[int, ...] = ()
    confidence_margin: float = 1.0
    interaction_id: str | None = None
    steps: tuple[TurnStep, ...] = ()
