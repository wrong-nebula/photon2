/*
 * Copyright 2026 photon2 Contributors
 * Licensed under the Apache License, Version 2.0 (Apache-2.0)
 *
 * Clean-room C11 ABI for IPC-PHOTON v1 Native Execution Backends
 * (llama.cpp / GGML CUDA, Metal, Vulkan, CPU, and Rust FFI bindings).
 */

#ifndef PHOTON2_CACHE_ABI_H
#define PHOTON2_CACHE_ABI_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define PHOTON2_ABI_VERSION_MAJOR 1
#define PHOTON2_ABI_VERSION_MINOR 1
#define PHOTON2_FWHT_DEFAULT_SEED 0x5032465748540001ULL

typedef enum p2_status {
    P2_OK = 0,
    P2_ERR_INVALID_ARG = -1,
    P2_ERR_OUT_OF_MEMORY = -2,
    P2_ERR_IO = -3,
    P2_ERR_INTEGRITY = -4,
    P2_ERR_ALIGNMENT = -5,
    P2_ERR_NOT_FOUND = -6
} p2_status_t;

typedef enum p2_cache_tier {
    P2_TIER_MISS = 0,
    P2_TIER_VRAM = 1,
    P2_TIER_RAM = 2,
    P2_TIER_SSD = 3,
    P2_TIER_CLOUD = 4
} p2_cache_tier_t;

typedef enum p2_rope_layout {
    P2_ROPE_POST = 0, /* Keys stored after RoPE (prefix-order dependent) */
    P2_ROPE_PRE = 1,  /* Keys stored pre-RoPE (order-independent doc reuse) */
    P2_ROPE_NONE = 2  /* Pure NoPE model (rotary_dim == 0) */
} p2_rope_layout_t;

/* Configuration for a 3-tier Implicit PHOTON Radix Cache instance. */
typedef struct p2_cache_config {
    uint32_t min_prefix_tokens;     /* Default: 4096 (Gemini 4 floor) */
    uint32_t trailing_window;       /* Default: 2050 (recompute window) */
    uint32_t leaf_block_tokens;     /* Default: 32 or 64 (strictly left-aligned) */
    uint32_t super_block_tokens;    /* Default: 512 (Semigroup parent unit) */
    uint32_t k8v4_group_size;       /* Default: 32 */
    uint64_t vram_budget_bytes;     /* Tier 0 compressed KV cap */
    uint64_t ram_budget_bytes;      /* Tier 1 warm + recurrent checkpoint cap */
    uint64_t ssd_budget_bytes;      /* Tier 2 cold k8v4 NVMe cap */
    uint32_t ram_ttl_seconds;       /* Default: 86400 (24h best-effort) */
    uint32_t ssd_ttl_seconds;       /* Default: 43200 (12h best-effort) */
    p2_rope_layout_t rope_layout;
    uint8_t enable_ssd_encryption;  /* 1 = AES-256-GCM at rest, 0 = disabled/ZDR */
    const char *ssd_cache_dir;      /* NULL = RAM-only (ZDR mode) */
    const uint8_t *encryption_key;  /* 32 bytes if enable_ssd_encryption == 1 */
} p2_cache_config_t;

/* Opaque handles for cache, radix node, and Fork-on-Query scratchpad. */
typedef struct p2_cache p2_cache_t;
typedef struct p2_radix_node p2_radix_node_t;
typedef struct p2_scratchpad p2_scratchpad_t;

/* Result of an O(depth) left-aligned radix prefix lookup. */
typedef struct p2_match_result {
    const p2_radix_node_t *node;    /* Read-only matched prefix node (NULL on miss) */
    uint32_t matched_tokens;        /* Multiple of leaf_block_tokens, <= len - trailing_window */
    uint32_t recompute_tokens;      /* Remaining trailing tokens to compute fresh */
    uint32_t milestone_offset;      /* Nearest seekable recurrent checkpoint <= matched_tokens */
    p2_cache_tier_t tier;
    uint8_t prefix_hash[16];        /* BLAKE2b-128 digest of matched prefix */
} p2_match_result_t;

/* Asymmetric k8v4 quantized KV block view (INT8 Keys + Packed INT4 Values). */
typedef struct p2_k8v4_block {
    uint32_t n_heads_kv;
    uint32_t n_tokens;
    uint32_t head_dim;
    uint32_t group_size;
    p2_rope_layout_t rope_layout;
    int8_t *k_int8;                 /* [n_heads_kv, n_tokens, head_dim] */
    uint16_t *k_scales_fp16;        /* [n_heads_kv, n_tokens, head_dim / group_size] */
    uint8_t *v_packed_int4;         /* [n_heads_kv, n_tokens, head_dim / 2] */
    uint16_t *v_scales_fp16;        /* [n_heads_kv, n_tokens, head_dim / group_size] */
} p2_k8v4_block_t;

/* Usage telemetry mirrored from Gemini 4 Implicit Caching semantics. */
typedef struct p2_usage_telemetry {
    uint32_t total_input_tokens;
    uint32_t total_cached_tokens;
    uint32_t uncached_input_tokens;
    uint32_t promoted_raw_blocks;
    p2_cache_tier_t cache_tier;
    double ttft_ms;
} p2_usage_telemetry_t;

/* Lifecycle */
p2_status_t p2_cache_open(const p2_cache_config_t *cfg, p2_cache_t **out_cache);
void p2_cache_close(p2_cache_t *cache);

/* Left-aligned radix lookup & immutable commit */
p2_status_t p2_radix_match(
    p2_cache_t *cache,
    const uint8_t namespace_hash[16],
    const int32_t *token_ids,
    uint32_t n_tokens,
    p2_match_result_t *out_match
);

/* Fork-on-Query read-only scratchpad lifecycle (thread-safe across concurrent queries) */
p2_status_t p2_scratchpad_fork(
    p2_cache_t *cache,
    const p2_radix_node_t *base_node,
    p2_scratchpad_t **out_scratchpad
);

p2_status_t p2_scratchpad_promote_k8v4(
    p2_scratchpad_t *scratchpad,
    const uint32_t *block_indices,
    uint32_t n_blocks,
    uint32_t target_position_offset /* Used when rope_layout == P2_ROPE_PRE */
);

void p2_scratchpad_release(p2_scratchpad_t *scratchpad);

/* Portable k8v4 codec & Pre-RoPE rotation */
p2_status_t p2_k8v4_quantize(
    const float *k_fp32,
    const float *v_fp32,
    p2_k8v4_block_t *out_block
);

p2_status_t p2_k8v4_dequantize(
    const p2_k8v4_block_t *block,
    float *out_k_fp32,
    float *out_v_fp32
);

p2_status_t p2_apply_rope_inplace(
    float *x_fp32,
    uint32_t n_heads,
    uint32_t n_tokens,
    uint32_t head_dim,
    int32_t position_offset,
    float theta_base
);

/* Orthogonal Signed Walsh-Hadamard pre-rotation (block-diagonal on largest pow2 divisor of dim).
 * Forward (inverse == 0): y = H_B (s * x).
 * Inverse (inverse != 0): x = s * (H_B y).
 */
p2_status_t p2_fwht_signed_inplace(
    float *data_fp32,
    size_t n_vecs,
    uint32_t dim,
    uint64_t seed,
    int inverse
);

/* Standalone per-group symmetric INT8 K quantize / dequantize (shared by k8v4_fwht_v). */
p2_status_t p2_k8_quantize(
    const float *k_fp32,
    size_t n_vecs,
    uint32_t head_dim,
    uint32_t group_size,
    int8_t *out_k_int8,
    uint16_t *out_k_scales_fp16
);

p2_status_t p2_k8_dequantize(
    const int8_t *k_int8,
    const uint16_t *k_scales_fp16,
    size_t n_vecs,
    uint32_t head_dim,
    uint32_t group_size,
    float *out_k_fp32
);

/* Signed-FWHT + 4-bit optimal N(0,1) Lloyd-Max LUT quantize / dequantize (TurboQuant-style).
 * Stores packed nibbles [n_vecs, head_dim / 2] and per-vector FP16 RMS scales [n_vecs].
 */
p2_status_t p2_fwht_lut4_quantize(
    const float *in_fp32,
    size_t n_vecs,
    uint32_t head_dim,
    uint64_t seed,
    uint8_t *out_packed_u4,
    uint16_t *out_rms_scales_fp16
);

p2_status_t p2_fwht_lut4_dequantize(
    const uint8_t *packed_u4,
    const uint16_t *rms_scales_fp16,
    size_t n_vecs,
    uint32_t head_dim,
    uint64_t seed,
    float *out_fp32
);

/* KVLinC-style per-channel asymmetric 4-bit K quantize / dequantize (no Hadamard on K).
 * params_fp16 layout: [n_heads_kv, 2, head_dim] where [h, 0, d] = scale, [h, 1, d] = min.
 */
p2_status_t p2_k4_per_channel_quantize(
    const float *k_fp32,
    uint32_t n_heads_kv,
    uint32_t n_tokens,
    uint32_t head_dim,
    uint8_t *out_packed_u4,
    uint16_t *out_params_fp16
);

p2_status_t p2_k4_per_channel_dequantize(
    const uint8_t *packed_u4,
    const uint16_t *params_fp16,
    uint32_t n_heads_kv,
    uint32_t n_tokens,
    uint32_t head_dim,
    float *out_k_fp32
);

/* Convex-hull Zero-Breaker guarded semigroup block compaction, merge & audit */
p2_status_t p2_semigroup_compact(
    const float *k_block,
    const float *v_block,
    uint32_t n_tokens,
    uint32_t head_dim,
    float *out_k_summary,
    float *out_v_summary,
    float *out_mass
);

p2_status_t p2_semigroup_compact_heads(
    const float *k_heads,
    const float *v_heads,
    uint32_t n_heads_kv,
    uint32_t n_tokens,
    uint32_t head_dim,
    float *out_k_summary,
    float *out_v_summary,
    float *out_mass
);

p2_status_t p2_semigroup_merge(
    const float *k_a,
    const float *v_a,
    float mass_a,
    const float *k_b,
    const float *v_b,
    float mass_b,
    uint32_t n_heads_kv,
    uint32_t head_dim,
    float *out_k,
    float *out_v,
    float *out_mass
);

p2_status_t p2_audit_zero_breaker(
    const float *k_summary,
    const float *k_raw,
    const float *queries,
    uint32_t n_heads_kv,
    uint32_t n_tokens,
    uint32_t n_queries,
    uint32_t head_dim,
    float atol,
    uint64_t *out_violations,
    uint64_t *out_total_checks
);

/* Fast 64-bit UTF-8 byte-engram hashing */
uint64_t p2_hash_bytes_64(const uint8_t *data, size_t len);

#ifdef __cplusplus
}
#endif

#endif /* PHOTON2_CACHE_ABI_H */
