/*
 * Copyright 2026 photon2 Contributors
 * Licensed under the Apache License, Version 2.0 (Apache-2.0)
 *
 * Upstream `llama.cpp` / GGML integration layer for IPC-PHOTON v1:
 *   - Stride-aware (`nb[0..3]`) GGML F16/F32 KV tensor capture & write-back
 *     matching `llama_kv_cache`'s `k` / `v` (`k_stream` / `v_stream`) buffers.
 *   - `kq_mask` additive `log(m)` mass-bias injection for Tier 0 Semigroup slots
 *     (compatible with `llama_kv_cache::set_input_attn_mask` and `ggml_flash_attn_ext`).
 *   - Zero-Python C++17 64-bit Byte-Engram 4-stage block scorer built directly on
 *     `p2_hash_bytes_64` (IDF + 2-hop bridge + proximity synergy + uncovered rescue)
 *     with Block 0 sink pinning and right-neighbor continuation guard.
 *   - Optional Layer-Selective Retrieval Tiering (`critical_layers`) so non-critical
 *     layers restore only sink + top-1 + matched inclusion-exclusion residual slots.
 */

#ifndef PHOTON2_LLAMA_HOOK_HPP
#define PHOTON2_LLAMA_HOOK_HPP

#include "photon2_ggml_adapter.hpp"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace photon2 {

/**
 * Lightweight, zero-dependency mirror of GGML's `struct ggml_tensor` metadata.
 * Allows stride-accurate (`nb[0..3]`) reads/writes in standalone builds without
 * requiring `ggml.h`, and zero-overhead conversion when `ggml.h` is included.
 */
struct GgmlTensorView {
    GgmlKvDtype dtype = GgmlKvDtype::F16; /* Matches GGML_TYPE_F32 (0) / GGML_TYPE_F16 (1) */
    int64_t ne[4] = {0, 1, 1, 1};         /* Element counts along dims 0..3 */
    size_t nb[4] = {0, 0, 0, 0};          /* Byte strides along dims 0..3 */
    void *data = nullptr;                 /* Host-accessible buffer pointer */
};

/** Memory layout of `llama_kv_cache` K/V tensors. */
enum class KvTensorLayout : uint8_t {
    /**
     * Upstream `llama.cpp` standard layout (`k`, `v` when `v_trans == false`):
     *   ne = [n_heads_kv * head_dim, kv_size, n_stream, 1]
     *   offset(s, cell, h, d) = s * nb[2] + cell * nb[1] + (h * head_dim + d) * nb[0]
     */
    LlamaRowMajor = 0,

    /**
     * Upstream `llama.cpp` transposed V cache (`v_trans == true` non-FA path):
     *   ne = [kv_size, n_heads_kv * head_dim, n_stream, 1]
     *   offset(s, cell, h, d) = s * nb[2] + (h * head_dim + d) * nb[1] + cell * nb[0]
     */
    LlamaTransposedV = 1,

    /**
     * Explicit 3D head-split view:
     *   ne = [head_dim, n_heads_kv, kv_size, 1]
     *   offset(0, cell, h, d) = cell * nb[2] + h * nb[1] + d * nb[0]
     */
    HeadSplit3D = 2,
};

/** Construct a contiguous `GgmlTensorView` with optional extra byte padding per row/plane. */
GgmlTensorView make_ggml_tensor_view(
    GgmlKvDtype dtype,
    int64_t ne0,
    int64_t ne1,
    int64_t ne2,
    int64_t ne3,
    void *data,
    size_t row_pad_bytes = 0u,
    size_t plane_pad_bytes = 0u
) noexcept;

#ifdef GGML_MAX_DIMS
/** Zero-overhead conversion from an upstream `struct ggml_tensor *`. */
inline bool ggml_tensor_to_view(
    const struct ggml_tensor *t,
    GgmlTensorView *out_view,
    void *host_data_override = nullptr
) noexcept {
    if (!t || !out_view) return false;
    if (t->type == GGML_TYPE_F32) {
        out_view->dtype = GgmlKvDtype::F32;
    } else if (t->type == GGML_TYPE_F16) {
        out_view->dtype = GgmlKvDtype::F16;
    } else {
        return false;
    }
    for (int i = 0; i < 4; ++i) {
        out_view->ne[i] = t->ne[i];
        out_view->nb[i] = t->nb[i];
    }
    out_view->data = host_data_override ? host_data_override : t->data;
    return out_view->data != nullptr;
}
#endif

/* ---------- Stride-Aware GGML KV Extraction, Write-Back, & Mask Bias ---------- */

/**
 * Extract one contiguous `[n_heads_kv, n_tokens, head_dim]` FP32 KV block from a
 * strided GGML `k_l` / `v_l` tensor view using `nb[0..3]` byte strides.
 */
p2_status_t ggml_extract_kv_block(
    const GgmlTensorView &tensor,
    uint32_t n_heads_kv,
    uint32_t head_dim,
    uint32_t cell_offset,
    uint32_t n_tokens,
    uint32_t stream_idx,
    KvTensorLayout layout,
    std::vector<float> *out_fp32
);

/**
 * Write contiguous `[n_heads_kv, n_slots, head_dim]` FP32 KV slots back into a
 * strided GGML `k_l` / `v_l` tensor view (F16 or F32) using `nb[0..3]` byte strides.
 */
p2_status_t ggml_write_kv_slots(
    const GgmlTensorView &tensor,
    uint32_t n_heads_kv,
    uint32_t head_dim,
    uint32_t dst_cell_offset,
    uint32_t n_slots,
    uint32_t stream_idx,
    KvTensorLayout layout,
    const float *src_fp32
);

/**
 * Inject Tier 0 Semigroup `log(m)` attention logit offsets into `kq_mask`
 * (`ne = [n_kv, n_queries, 1, 1]`, F32 or F16, stride-aware via `nb[0..1]`).
 *
 * Preserves masked cells (`!isfinite(val)` or `val <= -1e4f`) verbatim while adding
 * `attn_log_mass_bias[s]` (`log(mass_s)` for compressed background slots, `0.0f` for
 * promoted raw tokens) to visible cells at `[kv_cell_offset + s]` across query rows
 * `[query_row_offset, query_row_offset + n_queries)`.
 */
p2_status_t apply_kq_mask_log_mass_bias(
    const GgmlTensorView &kq_mask,
    uint32_t n_queries,
    uint32_t kv_cell_offset,
    const std::vector<float> &attn_log_mass_bias,
    uint32_t query_row_offset = 0u
);

/* ---------- Zero-Python C++17 64-bit Byte-Engram Evidence Scorer ---------- */

struct EngramHit {
    uint32_t block_index = 0u;
    double score = 0.0;
    double stage1_score = 0.0;
    double bridge_score = 0.0;
    double synergy_score = 0.0;
    bool rescued = false;
};

struct EvidenceSelectionOptions {
    /** Blocks picked by shared terms (`ByteEngramScorer`); 0 picks none that way. */
    uint32_t top_k = 4u;
    uint32_t df_cap = 256u;
    int32_t prox_radius = 3;
    double bridge_discount = 0.45;
    double synergy_weight = 0.24;
    bool pin_sink_block = true;
    bool expand_right_neighbor = true;
    /**
     * Blocks picked by value similarity (`ValueBlockIndex`): the blocks whose values (V)
     * are most like the values of the query decoded on its own. They are added to the
     * blocks picked by shared terms, with their right neighbours if
     * `expand_right_neighbor`. Needs the query's values (`QueryValues`); 0 picks none.
     */
    uint32_t value_top_k = 4u;
};

/**
 * Lightweight, zero-dependency C++17 64-bit Byte-Engram & token-ID evidence
 * scorer backed directly by `p2_hash_bytes_64`.
 *
 * Implements 4-stage retrieval without Python:
 *   1. IDF-weighted lexical/token + 64-bit UTF-8 byte-shingle scoring
 *   2. 2-Hop salient bridge expansion from top seed blocks
 *   3. Post-2Hop multi-term proximity synergy (`±prox_radius`, bounded `df_cap`)
 *   4. Zero-regression uncovered-term proximity rescue
 */
class ByteEngramScorer {
public:
    void clear();
    size_t num_blocks() const noexcept;

    /** Index a leaf block's UTF-8 text via 64-bit `p2_hash_bytes_64` term & byte shingles. */
    void index_block_text(uint32_t block_index, const std::string &text);

    /** Index a leaf block's `llama_token` (`int32_t`) sequence via `p2_hash_bytes_64`. */
    void index_block_tokens(uint32_t block_index, const int32_t *token_ids, uint32_t n_tokens);

    /** Score archived blocks `[0, max_block_exclusive)` for a UTF-8 query and/or query tokens. */
    std::vector<EngramHit> score_blocks(
        const std::string &query_text,
        const int32_t *query_tokens,
        uint32_t n_query_tokens,
        uint32_t max_block_exclusive,
        const EvidenceSelectionOptions &opts = EvidenceSelectionOptions{}
    ) const;

    /**
     * Select sorted evidence block indices ready for Fork-on-Query promotion:
     *   - `out_full_blocks`: Block 0 sink (if enabled) + top-K hits + right-neighbor
     *     continuation blocks (`b + 1 < max_block_exclusive`).
     *   - `out_light_blocks`: Block 0 sink (if enabled) + top-1 hit (used for
     *     non-critical layers under Layer-Selective Retrieval Tiering).
     */
    void select_evidence_blocks(
        const std::string &query_text,
        const int32_t *query_tokens,
        uint32_t n_query_tokens,
        uint32_t max_block_exclusive,
        const EvidenceSelectionOptions &opts,
        std::vector<uint32_t> *out_full_blocks,
        std::vector<uint32_t> *out_light_blocks = nullptr,
        std::vector<EngramHit> *out_hits = nullptr
    ) const;

private:
    std::unordered_map<uint32_t, std::unordered_set<uint64_t>> block_terms_;
    std::unordered_map<uint32_t, std::unordered_set<uint64_t>> block_engrams_;
    std::unordered_map<uint64_t, std::unordered_set<uint32_t>> term_postings_;
    std::unordered_map<uint64_t, std::unordered_set<uint32_t>> engram_postings_;
    std::unordered_set<uint64_t> rare_boost_hashes_;
};

/* ---------- Block Selection by Value Similarity ---------- */

/**
 * The values (V) of a query that was decoded on its own, for the layers a
 * `ValueBlockIndex` keeps (`LlamaPhoton2Hook::value_layers()`): `per_layer[i]` holds one
 * row of `n_heads_kv * head_dim` floats per query token, heads one after the other.
 */
struct QueryValues {
    std::vector<std::vector<float>> per_layer;
};

/**
 * Picks the blocks of a prefix that a query asks about by what the tokens mean rather
 * than by the terms they share with the query, so that a question in other words than
 * the document still finds the block that answers it.
 *
 * It keeps the values (V) of every token of the prefix for a few layers, as the model
 * computed them in the context of the document. A block's score for a query is, summed
 * over the query's tokens, how far the best match of that token inside the block stands
 * above its typical best match in the other blocks: per query token, the cosine of the
 * best matching token of each block (averaged over the layers), turned into a z-score
 * over the blocks, and only the positive part counted.
 *
 * Both sides are scaled per dimension by the spread of the document's values. The
 * document's values are centred by their mean over the prefix and the query's by their
 * mean over the query, because a query decoded on its own sits at a different place in
 * value space than the same words inside a long document.
 */
class ValueBlockIndex {
public:
    void clear();
    uint32_t num_blocks() const noexcept;
    uint32_t num_layers() const noexcept { return static_cast<uint32_t>(rows_.size()); }
    /** Bytes held for the values and their statistics. */
    size_t memory_bytes() const noexcept;

    /**
     * Add the values of leaf blocks `[0, n_blocks)`: `values_per_layer[i]` holds
     * `n_blocks * block_size` rows of `row_dim` floats, token after token. Only the blocks
     * the index does not hold yet are taken, so the values first committed for a block stay,
     * as its K and V in the cache do; an index of another shape is replaced.
     */
    void set_blocks(
        uint32_t block_size,
        uint32_t row_dim,
        uint32_t n_blocks,
        const std::vector<std::vector<float>> &values_per_layer
    );

    /**
     * Score of each block `[0, min(num_blocks(), max_block_exclusive))` for the query,
     * higher is better and 0 means no evidence. Empty if the query does not fit the index.
     */
    std::vector<double> score_blocks(const QueryValues &query, uint32_t max_block_exclusive) const;

private:
    uint32_t block_size_ = 0u;
    uint32_t row_dim_ = 0u;
    uint32_t n_rows_ = 0u;
    std::vector<std::vector<uint16_t>> rows_;  /* per layer, n_rows_ x row_dim_, F16 */
    std::vector<std::vector<float>> mean_;     /* per layer, per dimension */
    std::vector<std::vector<float>> inv_sd_;   /* per layer, per dimension */
};

/* ---------- High-Level Thread-Safe `llama.cpp` Integration Hook ---------- */

struct LlamaHookConfig {
    p2_cache_config_t cache_cfg = default_cache_config();
    GgmlModelShape shape{};
    EvidenceSelectionOptions retrieval{};
    GgmlKvDtype kv_dtype = GgmlKvDtype::F16;
    KvTensorLayout k_layout = KvTensorLayout::LlamaRowMajor;
    KvTensorLayout v_layout = KvTensorLayout::LlamaRowMajor;
    KvCodec kv_codec = KvCodec::K8V4_FWHT_V;

    /**
     * Optional Layer-Selective Retrieval Tiering mask:
     *   - Empty: uniform full evidence restoration across all layers.
     *   - Non-empty: layers listed here restore `full_blocks` (sink + top-K + right
     *     neighbor); all other layers restore ONLY `light_blocks` (sink + top-1) +
     *     matched exact inclusion-exclusion residual background.
     */
    std::vector<uint32_t> critical_layers;

    /**
     * Layers whose values (V) the evidence index keeps for the selection by value
     * similarity (`EvidenceSelectionOptions::value_top_k`): every `value_layer_stride`-th
     * layer, starting at `value_layer_stride / 2` (layers 2, 6, 10, ... for 4), or the
     * middle layer of a model with fewer layers. 0 keeps none, which turns the selection
     * by value similarity off. The index costs `2 * n_heads_kv * head_dim` bytes per token
     * and kept layer.
     */
    uint32_t value_layer_stride = 4u;

    /**
     * Optional Zone 1 cache-isolation salt for external zero-weight-edit runtime hooks
     * (e.g., `--control-vector`, dynamic LoRA, or activation-steering profiles). When
     * non-empty, commits and lookups derive an isolated namespace hash so stock and
     * hooked KV prefixes can never cross-contaminate.
     */
    std::string runtime_profile_id;
};

struct SlotRestoreResult {
    bool hit = false;
    p2_match_result_t match{};
    p2_usage_telemetry_t telemetry{};
    std::vector<EngramHit> evidence_hits;
    /** Blocks picked by value similarity, best first (`block_index` and `score` only). */
    std::vector<EngramHit> value_hits;
    std::vector<uint32_t> full_promoted_blocks;
    std::vector<uint32_t> light_promoted_blocks;
    std::vector<uint32_t> per_layer_kv_slots;
    std::vector<double> per_layer_conserved_mass;
    uint64_t total_kv_slots_used = 0u;
    uint64_t uniform_full_kv_slots = 0u;
    double kv_slot_reduction_ratio = 0.0; /* 1.0 - total_kv_slots_used / uniform_full_kv_slots */
    RestoredAttentionContext restored_ctx;
};

/**
 * Metadata of one KV cell of a restored prefix, in the order the cells are stored
 * (`LayerRestoredKv`: pooled background slots first, then the promoted raw tokens).
 * This is what a runtime needs to register the cell in its own bookkeeping
 * (`llama_kv_cells` in `llama.cpp`).
 */
struct RestoredCell {
    /**
     * Sequence position of the cell.
     *   - Raw token: the position it had when it was captured (its index in the prompt),
     *     which is the position its Post-RoPE key is rotated to.
     *   - Pooled slot: the position of the last token of the highest leaf block the slot
     *     stands for. A causal mask then shows the slot only to queries that come after
     *     every token it summarises, and the highest position of a restored prefix is
     *     always `matched_tokens - 1`, so the next token goes to `matched_tokens`.
     */
    int32_t pos = 0;
    int32_t token = -1;         /* Token id of a raw cell, -1 for a pooled slot */
    float log_mass_bias = 0.0f; /* Additive attention bias: log(mass) pooled, 0 raw */
    uint32_t n_tokens = 1u;     /* Number of prompt tokens the cell stands for */
};

/**
 * Thread-safe integration facade wired into `llama_context` and `llama_kv_cache`.
 *
 * Connects:
 *   - Strided GGML `k_l` / `v_l` capture & write-back
 *   - `photon2::GgmlKvBridge` (3-tier radix cache + NVMe `.pk8v4` + Semigroup summaries)
 *   - Zero-Python C++17 `ByteEngramScorer`
 *   - Layer-Selective Retrieval Tiering (`critical_layers`)
 *   - Per-`seq_id` `kq_mask` `log(m)` bias table for `llama_kv_cache::set_input_attn_mask`
 */
class LlamaPhoton2Hook {
public:
    explicit LlamaPhoton2Hook(const LlamaHookConfig &config);
    ~LlamaPhoton2Hook() = default;

    LlamaPhoton2Hook(const LlamaPhoton2Hook &) = delete;
    LlamaPhoton2Hook &operator=(const LlamaPhoton2Hook &) = delete;

    bool is_ready() const noexcept { return bridge_.is_open(); }
    bool is_critical_layer(uint32_t layer_idx) const noexcept;
    Hash128 effective_namespace_hash(const Hash128 &base_namespace_hash) const;
    const LlamaHookConfig &config() const noexcept { return cfg_; }

    /** Replace the evidence selection options (`config().retrieval`) for later restores. */
    void set_retrieval_options(const EvidenceSelectionOptions &opts);
    GgmlKvBridge &bridge() noexcept { return bridge_; }
    const GgmlKvBridge &bridge() const noexcept { return bridge_; }

    /**
     * Capture one left-aligned leaf block from strided GGML `k_l` and `v_l` tensors.
     * For the layers in `value_layers()` the values are also staged for the evidence index,
     * which `commit_evaluated_prefix` builds from them.
     */
    p2_status_t capture_kv_cache_block(
        uint32_t layer_idx,
        uint32_t block_index,
        const GgmlTensorView &k_tensor,
        const GgmlTensorView &v_tensor,
        uint32_t cell_offset,
        uint32_t n_tokens,
        uint32_t stream_idx = 0u
    );

    /** Drop every captured block that was not committed yet (`GgmlKvBridge` and index). */
    void clear_staged_blocks();

    /** Layers whose values the evidence index keeps (`LlamaHookConfig::value_layer_stride`). */
    const std::vector<uint32_t> &value_layers() const noexcept { return value_layers_; }

    /**
     * Append the values of the query tokens in cells `[cell_offset, cell_offset + n_tokens)`
     * of layer `layer_idx` (one of `value_layers()`) to `query`, for a query that was
     * decoded on its own. Call it in token order for each layer of `value_layers()`.
     */
    p2_status_t capture_query_values(
        uint32_t layer_idx,
        const GgmlTensorView &v_tensor,
        uint32_t cell_offset,
        uint32_t n_tokens,
        uint32_t stream_idx,
        QueryValues *query
    ) const;

    /** Bytes held by the evidence indexes for the selection by value similarity. */
    size_t value_index_bytes() const;

    /** Whether the namespace has an index for the selection by value similarity. */
    bool has_value_index(const Hash128 &namespace_hash) const;

    /**
     * Commit staged left-aligned KV blocks into the 3-tier radix cache and index all
     * blocks into the zero-Python C++17 Byte-Engram scorer.
     * `block_texts` is optional (may be nullptr; token IDs are always indexed).
     * The staged values of `value_layers()` go into the index for the selection by value
     * similarity, for the leading blocks that have them in every such layer.
     * Every staged block is dropped afterwards, committed or not.
     */
    p2_status_t commit_evaluated_prefix(
        const Hash128 &namespace_hash,
        const int32_t *token_ids,
        uint32_t n_tokens,
        const std::vector<std::string> *block_texts = nullptr,
        const p2_radix_node_t **out_tip_node = nullptr
    );

    /**
     * Steps 1 to 3 of `restore_prefix_for_slot`: radix match, evidence discovery and the
     * tiered Fork-on-Query restore into host buffers (`out_result->restored_ctx`).
     * Writes no KV tensor and registers no bias, so the caller can size and place the
     * cells first (`restored_cell_layout`) and then call `write_restored_kv`.
     * `out_result->hit` is false on a miss.
     * `query_values` (optional) are the values of the query decoded on its own; with them
     * the blocks picked by value similarity are restored raw as well.
     */
    p2_status_t plan_prefix_restore(
        const Hash128 &namespace_hash,
        const int32_t *prompt_tokens,
        uint32_t n_prompt_tokens,
        const std::string &query_text,
        const int32_t *query_tokens,
        uint32_t n_query_tokens,
        SlotRestoreResult *out_result,
        const QueryValues *query_values = nullptr
    );

    /**
     * Per-cell position, token and `log(m)` bias of a planned restore, in storage order.
     * Requires every layer to restore the same slots (no `critical_layers`), since a
     * runtime with one set of cells per sequence cannot express per-layer layouts;
     * returns `P2_ERR_INVALID_ARG` otherwise. `prompt_tokens` is the prompt the restore
     * was planned for.
     */
    p2_status_t restored_cell_layout(
        const SlotRestoreResult &result,
        const int32_t *prompt_tokens,
        uint32_t n_prompt_tokens,
        std::vector<RestoredCell> *out_cells
    ) const;

    /**
     * Step 4 of `restore_prefix_for_slot`: stride-aware write of a planned restore into
     * `k_tensors[l]` / `v_tensors[l]`, cells `[dst_cell_offset, dst_cell_offset + slots)`.
     */
    p2_status_t write_restored_kv(
        const SlotRestoreResult &result,
        const std::vector<GgmlTensorView> &k_tensors_per_layer,
        const std::vector<GgmlTensorView> &v_tensors_per_layer,
        uint32_t dst_cell_offset,
        uint32_t stream_idx
    ) const;

    /**
     * End-to-end Fork-on-Query restore for one concurrent `llama_seq_id` slot:
     *   1. Left-aligned radix match enforcing `trailing_window` & `min_prefix_tokens`
     *   2. Zero-Python C++17 Byte-Engram evidence block discovery + sink + right-neighbor
     *   3. Layer-Selective Retrieval Tiering (`critical_layers`) single-pass NVMe restore
     *   4. Stride-aware write-back into `k_tensors[l]` / `v_tensors[l]` at `dst_cell_offset`
     *   5. Registration of per-layer `attn_log_mass_bias` for `inject_kq_mask_bias`
     *
     * This is `plan_prefix_restore` + `write_restored_kv` plus the per-`seq_id` bias table.
     * The `llama.cpp` patch does not use it: it keeps the bias on the cell itself and
     * calls the two steps separately, see `llama_context::photon2_restore_prefix`.
     */
    p2_status_t restore_prefix_for_slot(
        int32_t seq_id,
        const Hash128 &namespace_hash,
        const int32_t *prompt_tokens,
        uint32_t n_prompt_tokens,
        const std::string &query_text,
        const int32_t *query_tokens,
        uint32_t n_query_tokens,
        const std::vector<GgmlTensorView> &k_tensors_per_layer,
        const std::vector<GgmlTensorView> &v_tensors_per_layer,
        uint32_t dst_cell_offset,
        uint32_t stream_idx,
        SlotRestoreResult *out_result,
        const QueryValues *query_values = nullptr
    );

    /**
     * Apply the registered `log(m)` Semigroup bias for `(seq_id, layer_idx)` to `kq_mask`.
     * Safe no-op (`P2_OK`) if `seq_id` has no active Photon2 restored prefix.
     */
    p2_status_t inject_kq_mask_bias(
        int32_t seq_id,
        uint32_t layer_idx,
        const GgmlTensorView &kq_mask,
        uint32_t n_queries,
        uint32_t query_row_offset = 0u
    ) const;

    /** Query active cell count written for `(seq_id, layer_idx)`, or 0 if inactive. */
    uint32_t active_slot_kv_count(int32_t seq_id, uint32_t layer_idx) const;

    /** Release per-slot bias state when a sequence completes or is cleared. */
    void release_slot(int32_t seq_id);

    CacheStats cache_stats() const { return bridge_.stats(); }

private:
    struct ActiveSlotBias {
        uint32_t cell_offset = 0u;
        std::vector<std::vector<float>> bias_per_layer;
    };

    struct Hash128KeyHasher {
        size_t operator()(const Hash128 &h) const noexcept {
            uint64_t lo = 0u;
            uint64_t hi = 0u;
            std::memcpy(&lo, h.data(), 8u);
            std::memcpy(&hi, h.data() + 8u, 8u);
            return static_cast<size_t>(lo ^ (hi * 0x9E3779B97F4A7C15ULL));
        }
    };

    /** Position of `layer_idx` in `value_layers_`, or -1. */
    int32_t value_layer_slot(uint32_t layer_idx) const noexcept;

    LlamaHookConfig cfg_;
    std::unordered_set<uint32_t> critical_layer_set_;
    std::vector<uint32_t> value_layers_;
    GgmlKvBridge bridge_;

    mutable std::mutex index_mu_;
    std::unordered_map<Hash128, ByteEngramScorer, Hash128KeyHasher> engram_by_ns_;
    std::unordered_map<Hash128, ValueBlockIndex, Hash128KeyHasher> value_index_by_ns_;

    /* values of `value_layers_` captured for the next commit: [slot][block] -> rows, token-major */
    mutable std::mutex staged_mu_;
    std::vector<std::map<uint32_t, std::vector<float>>> staged_values_;
    uint32_t staged_block_tokens_ = 0u;

    mutable std::mutex slot_mu_;
    std::unordered_map<int32_t, ActiveSlotBias> active_slot_biases_;
};

}  // namespace photon2

#endif /* PHOTON2_LLAMA_HOOK_HPP */
