/*
 * Copyright 2026 photon2 Contributors
 * Licensed under the Apache License, Version 2.0 (Apache-2.0)
 *
 * Zero-dependency C++17 llama.cpp / GGML consumer bridge implementing the
 * IPC-PHOTON v1 native cache ABI (`include/photon2_cache_abi.h`).
 *
 * Features:
 *   - Full thread-safe C ABI lifecycle (`p2_cache_open`, `p2_cache_close`,
 *     `p2_radix_match`, `p2_scratchpad_fork`, `p2_scratchpad_promote_k8v4`,
 *     `p2_scratchpad_release`).
 *   - Strict left-aligned radix prefix tree with trailing recompute window
 *     enforcement and minimum prefix floor.
 *   - Tier 0 Semigroup compressed KV summaries (`p2_semigroup_compact_heads` +
 *     `p2_semigroup_merge`) with exact inclusion-exclusion residual subtraction.
 *   - Tier 2 NVMe `.pk8v4` binary persistence (`p2_k8v4_quantize` /
 *     `p2_k8v4_dequantize`) with Pre-RoPE order-independent reuse
 *     (`p2_apply_rope_inplace`), integrity checksums, LRU budget & TTL.
 *   - IEEE-754 FP16 <-> FP32 conversion for direct `GGML_TYPE_F16` KV buffers.
 */

#ifndef PHOTON2_GGML_ADAPTER_HPP
#define PHOTON2_GGML_ADAPTER_HPP

#include "photon2_cache_abi.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <vector>

namespace photon2 {

/** Sentinel `target_position_offset` keeping each block's native prefix start token. */
constexpr uint32_t kPosKeepOriginal = std::numeric_limits<uint32_t>::max();

/** KV tensor storage dtype matching GGML (`GGML_TYPE_F32` / `GGML_TYPE_F16`). */
enum class GgmlKvDtype : uint8_t {
    F32 = 0,
    F16 = 1,
};

/** Tier 2 KV quantization codec (backed by C11 ABI v1.1 kernels). */
enum class KvCodec : uint8_t {
    K8V4 = 0,          /* Per-group INT8 K + per-group packed INT4 V (2.46x vs BF16) */
    K8V4_FWHT_V = 1,   /* Per-group INT8 K + Signed-FWHT 4-bit Lloyd-Max LUT V (2.54x) */
    K4V4_FWHT_LUT = 2, /* Signed-FWHT 4-bit Lloyd-Max LUT K & V (3.88x) */
    K4V4_KVLINC = 3,   /* Per-channel asymmetric 4-bit K (no Hadamard) + FWHT-LUT V (3.71x+) */
};

/** 128-bit digest used for namespace hashes, rolling prefix hashes, and content hashes. */
using Hash128 = std::array<uint8_t, 16>;

/** Transformer KV geometry for multi-layer `llama_kv_cache` integration. */
struct GgmlModelShape {
    uint32_t n_layers = 1;
    uint32_t n_heads_kv = 4;
    uint32_t head_dim = 64;
    float rope_theta = 10000.0f;
};

/** Owned quantized Tier 2 KV payload for one transformer layer of one leaf block. */
struct K8V4LayerBlock {
    uint32_t n_heads_kv = 0;
    uint32_t n_tokens = 0;
    uint32_t head_dim = 0;
    uint32_t group_size = 32;
    p2_rope_layout_t rope_layout = P2_ROPE_POST;
    KvCodec codec = KvCodec::K8V4;

    /* For K8V4*: INT8 [n_heads_kv, n_tokens, head_dim]; for K4V4*: packed u4 [..., head_dim / 2] */
    std::vector<int8_t> k_int8;
    /* K8V4*: [n_rows, n_groups]; K4V4_FWHT_LUT: [n_rows]; K4V4_KVLINC: [n_heads_kv, 2, head_dim] */
    std::vector<uint16_t> k_scales_fp16;
    std::vector<uint8_t> v_packed_int4;   /* [n_heads_kv, n_tokens, head_dim / 2] */
    /* K8V4: [n_rows, n_groups]; FWHT-LUT V codecs: [n_rows] */
    std::vector<uint16_t> v_scales_fp16;

    p2_k8v4_block_t view_mut() noexcept;
    p2_k8v4_block_t view() const noexcept;
    size_t payload_bytes() const noexcept;
};

/** One compressed Tier 0 Semigroup KV slot for a single transformer layer. */
struct SemigroupSlot {
    uint32_t n_heads_kv = 0;
    uint32_t head_dim = 0;
    std::vector<float> k_summary; /* [n_heads_kv, head_dim] */
    std::vector<float> v_summary; /* [n_heads_kv, head_dim] */
    float mass = 0.0f;
    float log_mass_bias = 0.0f;
    std::vector<uint32_t> block_indices;
};

/**
 * Contiguous attention-ready KV buffers for one transformer layer returned by
 * `GgmlKvBridge::fork_and_restore`.
 *
 * Layout of `k_fp32`/`v_fp32` (and `k_fp16`/`v_fp16` when `F16` output is requested):
 *   `[n_heads_kv, total_kv_slots, head_dim]`
 * where:
 *   - slots `[0, n_background_slots)` hold inclusion-exclusion residual Semigroup summaries,
 *   - slots `[n_background_slots, total_kv_slots)` hold dequantized promoted raw tokens,
 *   - `attn_log_mass_bias[s]` is `log(mass_s)` for background slot `s` and `0.0f` for
 *     promoted raw tokens — ready for `ggml_flash_attn_ext` additive attention bias.
 */
struct LayerRestoredKv {
    uint32_t layer_idx = 0;
    uint32_t n_heads_kv = 0;
    uint32_t head_dim = 0;
    uint32_t n_background_slots = 0;
    uint32_t n_promoted_tokens = 0;
    uint32_t total_kv_slots = 0;

    std::vector<float> k_fp32;
    std::vector<float> v_fp32;
    std::vector<uint16_t> k_fp16;
    std::vector<uint16_t> v_fp16;
    std::vector<float> attn_log_mass_bias;

    std::vector<SemigroupSlot> background_slots;
    std::vector<uint32_t> promoted_block_indices;
};

/** Full per-query restored context returned by `GgmlKvBridge::fork_and_restore`. */
struct RestoredAttentionContext {
    p2_match_result_t match{};
    p2_usage_telemetry_t telemetry{};
    std::vector<LayerRestoredKv> layers;
    double total_mass_conserved = 0.0;
};

/** Runtime cache telemetry counters for observability and testing. */
struct CacheStats {
    uint64_t radix_lookups = 0;
    uint64_t vram_hits = 0;
    uint64_t ram_hits = 0;
    uint64_t ssd_hits = 0;
    uint64_t misses = 0;
    uint64_t ssd_writes = 0;
    uint64_t ssd_reads = 0;
    uint64_t ssd_evictions = 0;
    uint64_t committed_blocks = 0;
    uint64_t content_reuses = 0;
    uint64_t active_scratchpads = 0;
    uint64_t ssd_used_bytes = 0;
};

/* ---------- Portable IEEE-754 FP16 <-> FP32 Conversions (GGML_TYPE_F16) ---------- */

uint16_t fp32_to_fp16(float value) noexcept;
float fp16_to_fp32(uint16_t bits) noexcept;
void fp32_to_fp16_buffer(const float *src, uint16_t *dst, size_t count) noexcept;
void fp16_to_fp32_buffer(const uint16_t *src, float *dst, size_t count) noexcept;

/* ---------- Deterministic Hashing & Default Configuration Helpers ---------- */

p2_cache_config_t default_cache_config() noexcept;
Hash128 make_namespace_hash(const std::string &model_signature,
                            const std::string &zone1_config = "");
Hash128 hash_block_content(const int32_t *token_ids, uint32_t n_tokens);

/* ---------- Semigroup Algebra Helpers (Backed by C11 ABI Kernels) ---------- */

p2_status_t semigroup_compact_layer(
    const float *k_fp32,
    const float *v_fp32,
    uint32_t n_heads_kv,
    uint32_t n_tokens,
    uint32_t head_dim,
    uint32_t block_index,
    SemigroupSlot *out_slot
);

p2_status_t semigroup_merge_slots(
    const SemigroupSlot &a,
    const SemigroupSlot &b,
    SemigroupSlot *out_merged
);

/**
 * Exact inclusion-exclusion residual subtraction: removes `promoted_leaf`'s mass
 * and weighted K/V contribution from `parent` so restored raw tokens are never
 * double-counted alongside compressed background slots.
 * Returns `std::nullopt` when subtracting `promoted_leaf` exhausts `parent`'s mass.
 */
std::optional<SemigroupSlot> semigroup_subtract_leaf(
    const SemigroupSlot &parent,
    const SemigroupSlot &promoted_leaf
);

p2_status_t audit_zero_breaker(
    const SemigroupSlot &summary,
    const float *raw_keys_fp32,
    const float *queries_fp32,
    uint32_t n_tokens,
    uint32_t n_queries,
    float atol,
    uint64_t *out_violations,
    uint64_t *out_total_checks
);

/* ---------- Tier 2 Codec & Binary `.pk8v4` Persistence Helpers ---------- */

p2_status_t quantize_layer_block(
    const float *k_fp32,
    const float *v_fp32,
    uint32_t n_heads_kv,
    uint32_t n_tokens,
    uint32_t head_dim,
    uint32_t group_size,
    p2_rope_layout_t rope_layout,
    KvCodec codec,
    K8V4LayerBlock *out_block
);

p2_status_t dequantize_layer_block(
    const K8V4LayerBlock &block,
    float *out_k_fp32,
    float *out_v_fp32
);

p2_status_t save_pk8v4_file(
    const std::string &path,
    const std::vector<K8V4LayerBlock> &layers,
    const uint8_t *encryption_key_32 = nullptr
);

p2_status_t load_pk8v4_file(
    const std::string &path,
    std::vector<K8V4LayerBlock> *out_layers,
    const uint8_t *encryption_key_32 = nullptr
);

/* ---------- C++17 llama.cpp / GGML KV Cache Bridge ---------- */

/**
 * High-level thread-safe C++17 bridge wrapping a `p2_cache_t*` handle for
 * `llama.cpp` / GGML KV cache integration.
 *
 * Typical integration lifecycle in `llama_context::decode`:
 *   1. `match_prefix()` before prefill to discover the longest left-aligned cached prefix.
 *   2. `fork_and_restore()` on a hit to materialize contiguous compressed Semigroup
 *      background slots + promoted `k8v4` raw blocks + `log(m)` attention bias.
 *   3. `capture_ggml_block()` for newly evaluated KV blocks (FP32 or `GGML_TYPE_F16`),
 *      followed by `commit_prefix()` to insert into Tier 0/1/2.
 */
class GgmlKvBridge {
public:
    GgmlKvBridge(
        const p2_cache_config_t &cfg,
        const GgmlModelShape &shape,
        KvCodec kv_codec = KvCodec::K8V4
    );
    ~GgmlKvBridge();

    GgmlKvBridge(const GgmlKvBridge &) = delete;
    GgmlKvBridge &operator=(const GgmlKvBridge &) = delete;
    GgmlKvBridge(GgmlKvBridge &&other) noexcept;
    GgmlKvBridge &operator=(GgmlKvBridge &&other) noexcept;

    bool is_open() const noexcept { return cache_ != nullptr; }
    p2_cache_t *raw_cache() noexcept { return cache_; }
    const p2_cache_t *raw_cache() const noexcept { return cache_; }
    const GgmlModelShape &shape() const noexcept { return shape_; }
    const p2_cache_config_t &config() const noexcept { return cfg_; }
    KvCodec kv_codec() const noexcept;
    void set_kv_codec(KvCodec codec);

    /**
     * Capture one left-aligned KV leaf block from a GGML tensor buffer.
     * Input layout: `[n_heads_kv, n_tokens, head_dim]` contiguous in FP32 or FP16.
     */
    p2_status_t capture_ggml_block(
        uint32_t layer_idx,
        uint32_t block_index,
        const void *k_data,
        const void *v_data,
        uint32_t n_tokens,
        GgmlKvDtype dtype
    );

    p2_status_t capture_ggml_block(
        uint32_t layer_idx,
        uint32_t block_index,
        const float *k_fp32,
        const float *v_fp32,
        uint32_t n_tokens
    );

    p2_status_t capture_ggml_block(
        uint32_t layer_idx,
        uint32_t block_index,
        const uint16_t *k_fp16,
        const uint16_t *v_fp16,
        uint32_t n_tokens
    );

    /** Discard any uncommitted staged blocks. */
    void clear_staged_blocks();

    /**
     * Commit staged left-aligned blocks for `token_ids[0..n_tokens)` into the
     * 3-tier Implicit Radix Cache (Tier 0 Semigroup + Tier 2 `.pk8v4` NVMe).
     * Respects `cfg.min_prefix_tokens`; clears staged blocks for committed indices.
     */
    p2_status_t commit_prefix(
        const Hash128 &namespace_hash,
        const int32_t *token_ids,
        uint32_t n_tokens,
        const p2_radix_node_t **out_tip_node = nullptr
    );

    p2_status_t commit_prefix(
        const Hash128 &namespace_hash,
        const std::vector<int32_t> &token_ids,
        const p2_radix_node_t **out_tip_node = nullptr
    );

    /** O(depth) left-aligned radix lookup enforcing `trailing_window` and `min_prefix_tokens`. */
    p2_status_t match_prefix(
        const Hash128 &namespace_hash,
        const int32_t *token_ids,
        uint32_t n_tokens,
        p2_match_result_t *out_match
    );

    p2_status_t match_prefix(
        const Hash128 &namespace_hash,
        const std::vector<int32_t> &token_ids,
        p2_match_result_t *out_match
    );

    /**
     * Fork a thread-safe Copy-on-Write scratchpad on the matched prefix, promote the
     * requested raw leaf blocks from Tier 2 `k8v4` (applying Pre-RoPE rotation when
     * `rope_layout == P2_ROPE_PRE`), perform exact inclusion-exclusion subtraction on
     * shadowed Semigroup superblocks, and return contiguous FP32/FP16 KV buffers plus
     * `log(m)` attention bias arrays ready for `ggml_flash_attn_ext` / `llama_kv_cache`.
     */
    p2_status_t fork_and_restore(
        const Hash128 &namespace_hash,
        const int32_t *token_ids,
        uint32_t n_tokens,
        const std::vector<uint32_t> &promote_block_indices,
        RestoredAttentionContext *out_context,
        GgmlKvDtype output_dtype = GgmlKvDtype::F32,
        uint32_t target_position_offset = kPosKeepOriginal
    );

    /**
     * Layer-Selective Retrieval Tiering variant of `fork_and_restore`:
     * loads the union of requested `.pk8v4` blocks from Tier 2 NVMe once, then
     * materializes each layer `l` with ONLY `per_layer_promote_blocks[l]` raw blocks
     * and exact per-layer inclusion-exclusion residual Semigroup background.
     */
    p2_status_t fork_and_restore_tiered(
        const Hash128 &namespace_hash,
        const int32_t *token_ids,
        uint32_t n_tokens,
        const std::vector<std::vector<uint32_t>> &per_layer_promote_blocks,
        RestoredAttentionContext *out_context,
        GgmlKvDtype output_dtype = GgmlKvDtype::F32,
        uint32_t target_position_offset = kPosKeepOriginal
    );

    /**
     * Pre-RoPE order-independent document block reuse: looks up a previously cached
     * leaf block by pure token content hash (independent of its prior prefix position),
     * reloads its `.pk8v4` payload from NVMe/RAM, dequantizes, and applies RoPE at
     * `[target_position_offset, target_position_offset + n_tokens)`.
     */
    p2_status_t reuse_pre_rope_block(
        uint32_t layer_idx,
        const int32_t *block_tokens,
        uint32_t n_tokens,
        uint32_t target_position_offset,
        std::vector<float> *out_k_fp32,
        std::vector<float> *out_v_fp32
    );

    /** Read-only telemetry counters from the underlying `p2_cache_t`. */
    CacheStats stats() const;

private:
    p2_cache_config_t cfg_{};
    GgmlModelShape shape_{};
    p2_cache_t *cache_ = nullptr;
    std::string ssd_dir_storage_;
    std::array<uint8_t, 32> key_storage_{};
};

/* ---------- Extended Scratchpad Inspection Helpers (C++ Consumers) ---------- */

/**
 * Extract assembled per-layer KV + Semigroup residual background + `log(m)` bias from
 * an already-forked and promoted `p2_scratchpad_t*` handle.
 */
p2_status_t scratchpad_materialize_layers(
    const p2_scratchpad_t *scratchpad,
    GgmlKvDtype output_dtype,
    std::vector<LayerRestoredKv> *out_layers,
    double *out_total_mass = nullptr
);

/**
 * Layer-selective variant: materializes each layer `l` with its own promoted block
 * subset `per_layer_promote_blocks[l]` (must be a subset of blocks already promoted
 * into `scratchpad`), recomputing exact inclusion-exclusion residual Semigroup
 * summaries per layer so total token mass is strictly conserved on every layer.
 */
p2_status_t scratchpad_materialize_layers_tiered(
    const p2_scratchpad_t *scratchpad,
    GgmlKvDtype output_dtype,
    const std::vector<std::vector<uint32_t>> &per_layer_promote_blocks,
    std::vector<LayerRestoredKv> *out_layers,
    double *out_total_mass = nullptr
);

/** Inspect number of raw blocks promoted in a `p2_scratchpad_t*`. */
uint32_t scratchpad_promoted_block_count(const p2_scratchpad_t *scratchpad) noexcept;

/**
 * Number of prompt tokens a radix node covers from the start of its prefix, i.e. the
 * length of the cached prefix that ends at this node. 0 for `nullptr`.
 */
uint32_t radix_node_end_token(const p2_radix_node_t *node) noexcept;

}  // namespace photon2

#endif /* PHOTON2_GGML_ADAPTER_HPP */
