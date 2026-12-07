# IPC-PHOTON v1 — Implicit PHOTON Cache Engine Open Specification

**Status:** Draft v1.0 (Experimental Reference Spec, Apache-2.0 — see [`NOTICE`](NOTICE) for IP/patent scope)  
**Scope:** Unified architecture combining zero-setup Implicit Prefix Caching, Hierarchical KV Compression with Dynamic Raw Restoration, Portable Native Execution, and Hybrid Cloud Escalation.

---

## 1. Design Motivation

Long-context serving faces a three-way trilemma:

1. **Flat Prefix Caches (`vLLM`, `SGLang`, `llama.cpp`, Cloud KV caches)** preserve exact token fidelity but store uncompressed KV states (20–100+ GB per 1M-token context), limiting prefix concurrency and exhausting HBM/RAM. On hosted APIs, cached input tokens still count 1:1 toward Tokens-Per-Minute (TPM) limits and incur trailing recompute penalties on short follow-ups.
2. **Compressed-Only Hierarchical Inference** shrinks VRAM by 64×–512× but degrades sharply on fine-grained long-document reading comprehension and still incurs multi-minute cold prefills when contexts are rebuilt from token 0.
3. **Research Retrofits** achieve high reading accuracy via compressed global scanning plus dynamic raw KV restoration, yet lack serving-grade multi-tier implicit radix caching, cross-platform C++/GGML portability, and cloud-isomorphic prefix contracts.

**IPC-PHOTON v1** resolves this trilemma with five orthogonal layers:

```text
Layer 1: Canonical 4-Zone Prefix Protocol (Gemini 4 Interactions–isomorphic)
Layer 2: 3-Tier Content-Addressed Implicit Radix Cache (VRAM → RAM → k8v4 NVMe)
Layer 3: Fork-on-Query Exactness Engine (Byte-Engram 2-Hop + Async k8v4 Restore)
Layer 4: Portable Native Execution ABI & Open .photon v2 Manifest
Layer 5: Transparent Cloud Escalation & Arbitrage Router
```

---

## 2. Layer 1 — Canonical 4-Zone Prefix Contract

Every request—whether routed to a local PHOTON runtime or a cloud Interactions API—MUST serialize into a deterministic four-zone sequence ordered strictly from **most static** to **most volatile**:

| Zone | Contents | Cache Behavior | Local PHOTON Treatment |
| :--- | :--- | :--- | :--- |
| **Zone 1: Model Config** | `thinking_level`, structured output mode flag, built-in server tools | Changing any field invalidates 100% of downstream prefix | Part of root radix namespace key |
| **Zone 2: Control Plane (Tools)** | Built-in tools → `tool_search` + alphabetically sorted `defer_loading: true` tool summaries → fixed non-deferred functions → fixed MCP tools | Static; deferred tool full schemas append inline in Zone 3/4 upon retrieval instead of mutating Zone 2 | Pinned **uncompressed** in Sink / Control-Plane slots |
| **Zone 3: System & Append-Only Context** | Static `system_instruction` (zero timestamps/UUIDs) → uploaded files/docs in fixed canonical order → prior turns verbatim (preserving `thought` and tool `signature` fields) | Left-aligned to block boundaries; immutable once written; new evidence appends strictly at the end | System pinned uncompressed; docs/history hierarchically compressed & indexed |
| **Zone 4: Volatile Tail** | Injected `response_format` JSON schema, grounding context, timestamps, request IDs, active user message / latest tool result | **Always recomputed fresh** (up to trailing window $W_{\text{tail}}$) | Held uncompressed in active tail; drives read-only query probe & evidence restore |

### 2.1 Alignment & Window Invariants

- **Minimum Cache Floor ($T_{\min}$):** Default `4,096` tokens (matches Gemini 4 / 3 floor). Requests with prefix length $< T_{\min}$ bypass radix insertion to avoid metadata churn.
- **Trailing Recompute Window ($W_{\text{tail}}$):** Default `2,050` tokens (aligned with Gemini 4's `2,050`-token trailing window and Strata KVA's `exact_suffix = 2,048`). When a follow-up appends $\Delta < W_{\text{tail}}$ tokens, cache lookup snaps back to the highest valid block boundary $\le L - W_{\text{tail}}$ and recomputes the tail cleanly.
- **Strict Left-Aligned Chunking (Mandatory):**
  All hierarchical chunks ($C_{\text{fine}} = 64$, leaf blocks $C_b = 32$, semigroup superblocks $C_{\text{super}} = 512$ or $4,096$) MUST begin at **token offset `0`**, placing any remainder `L % C` exclusively at the **trailing end** in Zone 4. Placing a partial chunk at offset `0` shifts all downstream chunk boundaries on any length change and destroys prefix cacheability.
- **Append-Only Evidence Ledger:**
  When local retrieval surfaces new passages/files on Turn $t > 1$, the ledger MUST NEVER re-sort, rewrite, or evict passages committed in Turns $1 \dots t-1$. New evidence MUST be deduplicated against already-committed chunk IDs and appended inline inside the new turn.

### 2.2 Required Telemetry

Every response MUST report:
- `total_input_tokens`: Total input tokens processed.
- `total_cached_tokens`: Prefix tokens satisfied without recomputation.
- `uncached_input_tokens`: `total_input_tokens - total_cached_tokens`.
- `cache_hit_rate`: `total_cached_tokens / max(1, total_input_tokens)`.
- `cache_tier`: `"vram" | "ram" | "ssd" | "cloud_implicit" | "miss"`.

---

## 3. Layer 2 — 3-Tier Content-Addressed Implicit Radix Prefix Cache

Instead of storing flat, per-session uncompressed KV tensors, IPC-PHOTON indexes **left-aligned block chains** in a Radix Tree keyed by rolling `BLAKE2b-128` block hashes:

$$h_i = \text{BLAKE2b}_{128}\!\left(h_{i-1} \;\|\; \text{model\_sig} \;\|\; \text{zone\_tag} \;\|\; \text{tokens}[b_i]\right)$$

Each committed radix node is **strictly immutable (read-only)** and spans three storage tiers:

### Tier 0 — Hot VRAM (Compressed Global Representation)
- **Semigroup Compressed KV Slots:** Associative parent-compacted KV summaries with:
  - **Mass Conservation:** Each compressed slot carries exact token count mass $m_s > 0$ so merging blocks $A$ and $B$ preserves total attention mass $m_{A \cup B} = m_A + m_B$ via weighted log-mass attention bias $+\log(m_s)$.
  - **Causal Welford DC Invariance ($\Delta_{\text{DC}} \equiv 0$):** Each radix node stores its cumulative causal key DC snapshot $(\mu_k, n_k)$ so branching suffixes never drift upstream DC centroids.
  - **Post-RoPE Convex-Hull Zero-Breaker Guard:** Every compressed key vector $\hat{k}$ MUST satisfy the convex-hull norm bound $\max_j \langle q, \hat{k} \rangle \le \max_{i \in \text{block}} \langle q, k_i \rangle$ (enforced by projecting/scaling $\hat{k}$ into the block's convex hull / bounding sphere) so compressed background slots never outscore exact tokens.
- **Pinned Control Plane:** Zone 1/2 tokens remain uncompressed.
- **Footprint:** ~0.5 GB VRAM per 1M-token prefix (~280×–313× vs FP16/BF16 Full-KV).

### Tier 1 — Warm Host RAM (Evicted Prefixes, Index & Recurrent Milestones)
- **LRU-evicted Tier 0 compressed states** (best-effort TTL up to 24h).
- **Seekable Recurrent State Checkpoints:** For hybrid architectures (`Gated DeltaNet`, `Mamba`, `Dynamic Short-Conv`), forward-only recurrent matrices cannot be sliced backward. Tier 1 stores boundary snapshots at coarse milestones (end of system prompt, document boundaries, turn boundaries, and every $4,096$ tokens), turning irreversible recurrent states into a seekable prefix tree.
- **Incremental Byte-Engram Index:** Per-block 64-bit rolling UTF-8 n-gram postings (`block_id -> hash_set`). Because postings are per-block, merging a cached prefix index with newly appended suffix blocks is $O(\Delta)$.

### Tier 2 — Cold Durable NVMe SSD (`k8v4` Content-Addressed Backing)
- Mirrors Gemini 4's encrypted durable SSD cache tier (best-effort TTL up to 12h, zero per-query setup).
- Stores exact raw KV blocks quantized in **asymmetric `k8v4`** format:
  - **Keys:** Per-group symmetric `INT8` (`[-127, 127]`, FP16 scale per group of 32 dims) — preserves attention dot-product & RoPE phase accuracy ($K_{\cos} > 0.9999$).
  - **Values:** Per-group symmetric `INT4` (`[-7, 7]` offset by `+8`, packed 2 values/byte, FP16 scale) — cuts RAM, disk, and PCIe bandwidth by **~2.46×** vs BF16/FP16.
- **Optional Encryption at Rest:** AES-256-GCM per-block authenticated encryption bound to project/tenant namespace key (disabled under strict Zero Data Retention, which stays RAM-only).
- **Pre-RoPE Order-Independent Reuse (Optional Extension):** For NoPE models or blocks stored **Pre-RoPE** in Tier 2, identical document blocks are addressable by pure content hash (`content_key`) and re-rotated to their target position offset upon H2D dequantization.

---

## 4. Layer 3 — Fork-on-Query Exactness Protocol

Caching compressed KV alone fails on precision retrieval and multi-hop comprehension; conversely, mutating a cached prefix with query-specific restored raw blocks corrupts concurrent or subsequent queries.

IPC-PHOTON enforces **Strict Copy-on-Write (Fork-on-Query)**:

1. **Prefix Match:** Locate longest matched radix node $u$ with length $P \le L - W_{\text{tail}}$ (or full prefix when $L$ ends at a clean turn boundary for exact verification). Promote Tier 1/2 metadata if needed.
2. **Scratchpad Fork:** Allocate an ephemeral per-request overlay `QueryScratchpad(base_node=u)` referencing `u`'s read-only compressed arena and recurrent milestone state.
3. **Read-Only Query Probe & Evidence Selection:** Using the Zone 4 query tokens:
   - Score archived blocks via **64-bit Byte-Engram IDF** + **2-Hop Bridge Expansion** (linking query terms to co-occurring entity/anchor terms in top blocks).
   - Apply **Post-2Hop Multi-Term Proximity Synergy** (bounded boost when $\ge 2$ distinct query terms co-occur within $\pm r$ blocks, gated by document-frequency cap `df_cap = 256` to reject boilerplate).
   - Apply **Zero-Regression Uncovered-Term Rescue** (strict no-op if all rare query terms are already covered; rescues displaced rare predicates near anchor hits).
4. **Async `k8v4` Evidence Promotion:** Fetch *only* the selected top-$K$ raw blocks from Tier 2 NVMe / Tier 1 RAM, dequantize `k8v4 → BF16/FP16` (applying target RoPE if stored Pre-RoPE), and overlay them into the per-request scratchpad with exact inclusion-exclusion subtraction of their shadowed compressed mass.
5. **Clean-State Co-Refresh & Decode:** Replay the active Zone 4 tail + promoted evidence from the clean recurrent milestone checkpoint, decode tokens, and discard the scratchpad—leaving node `u` 100% uncontaminated for concurrent requests.

---

## 5. Layer 4 — Portable Native ABI & Open `.photon` v2 Format

To ensure portability across CUDA, Apple Silicon Metal, Vulkan, and CPU (`llama.cpp` / GGML / PyTorch / Rust), native backends implement the C11 ABI in [`include/photon2_cache_abi.h`](include/photon2_cache_abi.h):

- `p2_cache_open` / `p2_cache_close` — initialize 3-tier cache budgets & optional encryption key.
- `p2_radix_match` — O(depth) longest left-aligned prefix match with snap-back window $W_{\text{tail}}$.
- `p2_scratchpad_fork` / `p2_scratchpad_promote_k8v4` / `p2_scratchpad_release` — zero-copy read-only prefix sharing with per-request raw-block overlays.
- `p2_k8v4_quantize` / `p2_k8v4_dequantize` — portable asymmetric KV codec.
- `p2_semigroup_compact` — Zero-Breaker convex-hull-guarded block compaction.

### `.photon` v2 Open Container Manifest
Extends single-file base+sidecar bundling with an open JSON manifest supporting:
- Byte-for-byte frozen `base` weights (single or sharded GGUF / Safetensors with SHA-256 verification).
- Optional **HierGen** latent sidecar AND/OR **Semigroup/DC** calibration sidecar.
- Explicit alignment declaration (`chunk_alignment: "left"`, `fine_chunk`, `leaf_block`, `super_block`, `trailing_window`).

---

## 6. Layer 5 — Hybrid Cloud–Local Routing & Arbitrage

Because Layer 1 matches Gemini 4's Interactions API wire layout verbatim, a single router coordinates local PHOTON workers and cloud Gemini 4 endpoints:

| Workload Pattern | Target | Why |
| :--- | :--- | :--- |
| **Short follow-up ($\Delta < 2,050$ tok) & routine tool loops** | **Local PHOTON** (or local batch buffer until $\Delta \ge 2,050$) | Avoids Gemini 4's `2,050`-token full-rate trailing snap-back penalty |
| **Multi-agent parallel fan-out (N readers over 1 repo/doc)** | **Local PHOTON** (shared read-only VRAM prefix) | Avoids 1:1 TPM quota exhaustion on cloud cached tokens |
| **Private / ZDR / >1M raw corpus indexing & evidence distillation** | **Local PHOTON** (`Byte-Engram` + `k8v4` NVMe) | \$0 marginal spend, 100% local privacy; emits append-only ledger packs to cloud |
| **Complex synthesis, deep reasoning (`thinking_level="high"`), >65K Long Decode** | **Gemini 4 Interactions API** | Frontier quality at **95% cached input discount** using the exact same canonical prefix |
| **Low-confidence local draft (ExStrata entropy / margin gate fails)** | **Escalate → Gemini 4** | Seamless fallback on identical 4-zone prefix without re-engineering prompts |
