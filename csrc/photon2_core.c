/*
 * Copyright 2026 photon2 Contributors
 * Licensed under the Apache License, Version 2.0 (Apache-2.0)
 *
 * Portable, zero-dependency C11 reference implementation of photon2_cache_abi.h:
 *   - Asymmetric k8v4 KV quantization / dequantization (INT8 Keys + Packed INT4 Values)
 *   - In-place Pre-RoPE / Post-RoPE rotary position transform
 *   - Convex-hull Zero-Breaker guarded Semigroup compaction, merge, and audit
 *   - 64-bit UTF-8 byte-engram avalanche hashing
 *   - C-ABI cache & Fork-on-Query scratchpad lifecycle handles
 */

#include "photon2_cache_abi.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

/* ---------- Portable IEEE-754 FP32 <-> FP16 bit conversion ---------- */

static inline uint16_t p2_f32_to_f16(float value) {
    uint32_t bits;
    memcpy(&bits, &value, sizeof(bits));
    uint32_t sign = (bits >> 16) & 0x8000u;
    int32_t exp = (int32_t)((bits >> 23) & 0xFFu) - 127 + 15;
    uint32_t frac = bits & 0x007FFFFFu;

    if (exp <= 0) {
        if (exp < -10) {
            return (uint16_t)sign;
        }
        frac |= 0x00800000u;
        uint32_t shift = (uint32_t)(14 - exp);
        uint32_t half_lsb = (1u << (shift - 1u));
        uint32_t rounded = (frac + half_lsb + ((frac >> shift) & 1u)) >> shift;
        return (uint16_t)(sign | rounded);
    }
    if (exp >= 31) {
        if (((bits >> 23) & 0xFFu) == 0xFFu && frac != 0u) {
            return (uint16_t)(sign | 0x7E00u | (frac >> 13)); /* NaN */
        }
        return (uint16_t)(sign | 0x7C00u); /* Inf */
    }
    /* Round-to-nearest-even */
    uint32_t mant = frac + 0x00000FFFu + ((frac >> 13) & 1u);
    if (mant & 0x00800000u) {
        mant = 0u;
        exp += 1;
        if (exp >= 31) {
            return (uint16_t)(sign | 0x7C00u);
        }
    }
    return (uint16_t)(sign | ((uint32_t)exp << 10) | (mant >> 13));
}

static inline float p2_f16_to_f32(uint16_t h) {
    uint32_t sign = ((uint32_t)(h & 0x8000u)) << 16;
    uint32_t exp = (uint32_t)((h >> 10) & 0x1Fu);
    uint32_t frac = (uint32_t)(h & 0x03FFu);
    uint32_t bits;

    if (exp == 0u) {
        if (frac == 0u) {
            bits = sign;
        } else {
            /* Subnormal */
            exp = 127u - 14u;
            while ((frac & 0x0400u) == 0u) {
                frac <<= 1;
                exp -= 1u;
            }
            frac &= 0x03FFu;
            bits = sign | (exp << 23) | (frac << 13);
        }
    } else if (exp == 31u) {
        bits = sign | 0x7F800000u | (frac << 13);
    } else {
        bits = sign | ((exp + (127u - 15u)) << 23) | (frac << 13);
    }
    float out;
    memcpy(&out, &bits, sizeof(out));
    return out;
}

static inline int32_t p2_clamp_i32(int32_t v, int32_t lo, int32_t hi) {
    if (v < lo) return lo;
    if (v > hi) return hi;
    return v;
}

/* ---------- Portable k8v4 Asymmetric KV Codec ---------- */

p2_status_t p2_k8v4_quantize(
    const float *k_fp32,
    const float *v_fp32,
    p2_k8v4_block_t *out_block
) {
    if (!k_fp32 || !v_fp32 || !out_block) return P2_ERR_INVALID_ARG;
    if (!out_block->k_int8 || !out_block->k_scales_fp16 ||
        !out_block->v_packed_int4 || !out_block->v_scales_fp16) {
        return P2_ERR_INVALID_ARG;
    }

    const uint32_t d = out_block->head_dim;
    const uint32_t g = out_block->group_size;
    if (d == 0u || (d % 2u) != 0u || g == 0u || (d % g) != 0u) {
        return P2_ERR_ALIGNMENT;
    }

    const size_t n_rows = (size_t)out_block->n_heads_kv * (size_t)out_block->n_tokens;
    const uint32_t n_groups = d / g;
    const uint32_t half_d = d / 2u;

    for (size_t row = 0; row < n_rows; ++row) {
        const float *k_row = k_fp32 + row * d;
        const float *v_row = v_fp32 + row * d;
        int8_t *kq_row = out_block->k_int8 + row * d;
        uint16_t *ks_row = out_block->k_scales_fp16 + row * n_groups;
        uint8_t *vq_row = out_block->v_packed_int4 + row * half_d;
        uint16_t *vs_row = out_block->v_scales_fp16 + row * n_groups;

        for (uint32_t grp = 0; grp < n_groups; ++grp) {
            const uint32_t base = grp * g;
            float k_amax = 0.0f;
            float v_amax = 0.0f;
            for (uint32_t j = 0; j < g; ++j) {
                float ak = fabsf(k_row[base + j]);
                float av = fabsf(v_row[base + j]);
                if (ak > k_amax) k_amax = ak;
                if (av > v_amax) v_amax = av;
            }
            float k_sc_f32 = k_amax / 127.0f;
            if (k_sc_f32 < 1e-6f) k_sc_f32 = 1e-6f;
            uint16_t k_sc_h = p2_f32_to_f16(k_sc_f32);
            ks_row[grp] = k_sc_h;
            float k_inv = 1.0f / p2_f16_to_f32(k_sc_h);

            float v_sc_f32 = v_amax / 7.0f;
            if (v_sc_f32 < 1e-6f) v_sc_f32 = 1e-6f;
            uint16_t v_sc_h = p2_f32_to_f16(v_sc_f32);
            vs_row[grp] = v_sc_h;
            float v_inv = 1.0f / p2_f16_to_f32(v_sc_h);

            for (uint32_t j = 0; j < g; ++j) {
                int32_t qk = (int32_t)lrintf(k_row[base + j] * k_inv);
                kq_row[base + j] = (int8_t)p2_clamp_i32(qk, -127, 127);
            }
            for (uint32_t j = 0; j < g; j += 2u) {
                int32_t q0 = p2_clamp_i32((int32_t)lrintf(v_row[base + j] * v_inv), -7, 7) + 8;
                int32_t q1 = p2_clamp_i32((int32_t)lrintf(v_row[base + j + 1u] * v_inv), -7, 7) + 8;
                vq_row[(base + j) / 2u] = (uint8_t)((q0 & 0x0F) | ((q1 & 0x0F) << 4));
            }
        }
    }
    return P2_OK;
}

p2_status_t p2_k8v4_dequantize(
    const p2_k8v4_block_t *block,
    float *out_k_fp32,
    float *out_v_fp32
) {
    if (!block || !out_k_fp32 || !out_v_fp32) return P2_ERR_INVALID_ARG;
    if (!block->k_int8 || !block->k_scales_fp16 ||
        !block->v_packed_int4 || !block->v_scales_fp16) {
        return P2_ERR_INVALID_ARG;
    }

    const uint32_t d = block->head_dim;
    const uint32_t g = block->group_size;
    if (d == 0u || (d % 2u) != 0u || g == 0u || (d % g) != 0u) {
        return P2_ERR_ALIGNMENT;
    }

    const size_t n_rows = (size_t)block->n_heads_kv * (size_t)block->n_tokens;
    const uint32_t n_groups = d / g;
    const uint32_t half_d = d / 2u;

    for (size_t row = 0; row < n_rows; ++row) {
        const int8_t *kq_row = block->k_int8 + row * d;
        const uint16_t *ks_row = block->k_scales_fp16 + row * n_groups;
        const uint8_t *vq_row = block->v_packed_int4 + row * half_d;
        const uint16_t *vs_row = block->v_scales_fp16 + row * n_groups;
        float *k_out = out_k_fp32 + row * d;
        float *v_out = out_v_fp32 + row * d;

        for (uint32_t grp = 0; grp < n_groups; ++grp) {
            const uint32_t base = grp * g;
            const float k_sc = p2_f16_to_f32(ks_row[grp]);
            const float v_sc = p2_f16_to_f32(vs_row[grp]);

            for (uint32_t j = 0; j < g; ++j) {
                k_out[base + j] = (float)kq_row[base + j] * k_sc;
            }
            for (uint32_t j = 0; j < g; j += 2u) {
                uint8_t packed = vq_row[(base + j) / 2u];
                int32_t lo = (int32_t)(packed & 0x0Fu) - 8;
                int32_t hi = (int32_t)((packed >> 4) & 0x0Fu) - 8;
                v_out[base + j] = (float)lo * v_sc;
                v_out[base + j + 1u] = (float)hi * v_sc;
            }
        }
    }
    return P2_OK;
}

p2_status_t p2_apply_rope_inplace(
    float *x_fp32,
    uint32_t n_heads,
    uint32_t n_tokens,
    uint32_t head_dim,
    int32_t position_offset,
    float theta_base
) {
    if (!x_fp32 || head_dim == 0u || (head_dim % 2u) != 0u || theta_base <= 0.0f) {
        return P2_ERR_INVALID_ARG;
    }
    const uint32_t half = head_dim / 2u;
    double *inv_freq = (double *)malloc((size_t)half * sizeof(double));
    if (!inv_freq) return P2_ERR_OUT_OF_MEMORY;

    for (uint32_t i = 0; i < half; ++i) {
        inv_freq[i] = 1.0 / pow((double)theta_base, (2.0 * (double)i) / (double)head_dim);
    }

    for (uint32_t t = 0; t < n_tokens; ++t) {
        const double pos = (double)((int64_t)position_offset + (int64_t)t);
        for (uint32_t i = 0; i < half; ++i) {
            const double angle = pos * inv_freq[i];
            const float c = (float)cos(angle);
            const float s = (float)sin(angle);
            const uint32_t e_idx = 2u * i;
            const uint32_t o_idx = e_idx + 1u;

            for (uint32_t h = 0; h < n_heads; ++h) {
                float *row = x_fp32 + ((size_t)h * n_tokens + t) * head_dim;
                float xe = row[e_idx];
                float xo = row[o_idx];
                row[e_idx] = xe * c - xo * s;
                row[o_idx] = xe * s + xo * c;
            }
        }
    }

    free(inv_freq);
    return P2_OK;
}

/* ---------- Convex-Hull Zero-Breaker Semigroup Compaction & Audit ---------- */

p2_status_t p2_semigroup_compact(
    const float *k_block,
    const float *v_block,
    uint32_t n_tokens,
    uint32_t head_dim,
    float *out_k_summary,
    float *out_v_summary,
    float *out_mass
) {
    return p2_semigroup_compact_heads(
        k_block, v_block, 1u, n_tokens, head_dim, out_k_summary, out_v_summary, out_mass
    );
}

p2_status_t p2_semigroup_compact_heads(
    const float *k_heads,
    const float *v_heads,
    uint32_t n_heads_kv,
    uint32_t n_tokens,
    uint32_t head_dim,
    float *out_k_summary,
    float *out_v_summary,
    float *out_mass
) {
    if (!k_heads || !v_heads || !out_k_summary || !out_v_summary || !out_mass) {
        return P2_ERR_INVALID_ARG;
    }
    if (n_heads_kv == 0u || n_tokens == 0u || head_dim == 0u) {
        return P2_ERR_INVALID_ARG;
    }

    double *weights = (double *)malloc((size_t)n_tokens * sizeof(double));
    double *k_acc = (double *)malloc((size_t)head_dim * sizeof(double));
    double *v_acc = (double *)malloc((size_t)head_dim * sizeof(double));
    if (!weights || !k_acc || !v_acc) {
        free(weights);
        free(k_acc);
        free(v_acc);
        return P2_ERR_OUT_OF_MEMORY;
    }

    for (uint32_t h = 0; h < n_heads_kv; ++h) {
        const float *kh = k_heads + (size_t)h * n_tokens * head_dim;
        const float *vh = v_heads + (size_t)h * n_tokens * head_dim;

        double w_sum = 0.0;
        for (uint32_t t = 0; t < n_tokens; ++t) {
            const float *vt = vh + (size_t)t * head_dim;
            double sq = 0.0;
            for (uint32_t d = 0; d < head_dim; ++d) {
                double vd = (double)vt[d];
                sq += vd * vd;
            }
            double w = sqrt(sq) + 1e-6;
            weights[t] = w;
            w_sum += w;
        }
        const double inv_w = (w_sum > 1e-12) ? (1.0 / w_sum) : (1.0 / (double)n_tokens);

        memset(k_acc, 0, (size_t)head_dim * sizeof(double));
        memset(v_acc, 0, (size_t)head_dim * sizeof(double));
        for (uint32_t t = 0; t < n_tokens; ++t) {
            const double wt = (w_sum > 1e-12) ? (weights[t] * inv_w) : inv_w;
            const float *kt = kh + (size_t)t * head_dim;
            const float *vt = vh + (size_t)t * head_dim;
            for (uint32_t d = 0; d < head_dim; ++d) {
                k_acc[d] += wt * (double)kt[d];
                v_acc[d] += wt * (double)vt[d];
            }
        }

        float *ko = out_k_summary + (size_t)h * head_dim;
        float *vo = out_v_summary + (size_t)h * head_dim;
        for (uint32_t d = 0; d < head_dim; ++d) {
            ko[d] = (float)k_acc[d];
            vo[d] = (float)v_acc[d];
        }
    }

    *out_mass = (float)n_tokens;
    free(weights);
    free(k_acc);
    free(v_acc);
    return P2_OK;
}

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
) {
    if (!k_a || !v_a || !k_b || !v_b || !out_k || !out_v || !out_mass) {
        return P2_ERR_INVALID_ARG;
    }
    const double total = (double)mass_a + (double)mass_b;
    if (total <= 0.0) return P2_ERR_INVALID_ARG;
    const double wa = (double)mass_a / total;
    const double wb = (double)mass_b / total;
    const size_t n = (size_t)n_heads_kv * (size_t)head_dim;
    for (size_t i = 0; i < n; ++i) {
        out_k[i] = (float)(wa * (double)k_a[i] + wb * (double)k_b[i]);
        out_v[i] = (float)(wa * (double)v_a[i] + wb * (double)v_b[i]);
    }
    *out_mass = (float)total;
    return P2_OK;
}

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
) {
    if (!k_summary || !k_raw || !queries || !out_violations || !out_total_checks) {
        return P2_ERR_INVALID_ARG;
    }
    uint64_t violations = 0u;
    const uint64_t total = (uint64_t)n_heads_kv * (uint64_t)n_queries;

    for (uint32_t h = 0; h < n_heads_kv; ++h) {
        const float *ks = k_summary + (size_t)h * head_dim;
        const float *kr = k_raw + (size_t)h * n_tokens * head_dim;
        const float *qh = queries + (size_t)h * n_queries * head_dim;

        for (uint32_t q = 0; q < n_queries; ++q) {
            const float *qv = qh + (size_t)q * head_dim;
            float comp_dot = 0.0f;
            for (uint32_t d = 0; d < head_dim; ++d) {
                comp_dot += qv[d] * ks[d];
            }
            float raw_max = -1e30f;
            for (uint32_t t = 0; t < n_tokens; ++t) {
                const float *kt = kr + (size_t)t * head_dim;
                float dot = 0.0f;
                for (uint32_t d = 0; d < head_dim; ++d) {
                    dot += qv[d] * kt[d];
                }
                if (dot > raw_max) raw_max = dot;
            }
            if (comp_dot > raw_max + atol) {
                violations += 1u;
            }
        }
    }

    *out_violations = violations;
    *out_total_checks = total;
    return P2_OK;
}

/* ---------- 64-bit Byte-Engram Avalanche Hash (FNV-1a + SplitMix64 finalizer) ---------- */

uint64_t p2_hash_bytes_64(const uint8_t *data, size_t len) {
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < len; ++i) {
        h ^= (uint64_t)data[i];
        h *= 1099511628211ULL;
    }
    /* SplitMix64 avalanche finalizer */
    h ^= h >> 30;
    h *= 0xBF58476D1CE4E5B9ULL;
    h ^= h >> 27;
    h *= 0x94D049BB133111EBULL;
    h ^= h >> 31;
    return h;
}

/* ---------- Minimal Native Handle Implementations for Full ABI Linkability ---------- */

struct p2_cache {
    p2_cache_config_t cfg;
};

struct p2_scratchpad {
    const p2_radix_node_t *base_node;
    uint32_t promoted_count;
};

p2_status_t p2_cache_open(const p2_cache_config_t *cfg, p2_cache_t **out_cache) {
    if (!cfg || !out_cache) return P2_ERR_INVALID_ARG;
    p2_cache_t *c = (p2_cache_t *)calloc(1, sizeof(p2_cache_t));
    if (!c) return P2_ERR_OUT_OF_MEMORY;
    c->cfg = *cfg;
    *out_cache = c;
    return P2_OK;
}

void p2_cache_close(p2_cache_t *cache) {
    free(cache);
}

p2_status_t p2_radix_match(
    p2_cache_t *cache,
    const uint8_t namespace_hash[16],
    const int32_t *token_ids,
    uint32_t n_tokens,
    p2_match_result_t *out_match
) {
    if (!cache || !namespace_hash || (!token_ids && n_tokens > 0u) || !out_match) {
        return P2_ERR_INVALID_ARG;
    }
    memset(out_match, 0, sizeof(*out_match));
    out_match->recompute_tokens = n_tokens;
    out_match->tier = P2_TIER_MISS;
    memcpy(out_match->prefix_hash, namespace_hash, 16u);
    return P2_OK;
}

p2_status_t p2_scratchpad_fork(
    p2_cache_t *cache,
    const p2_radix_node_t *base_node,
    p2_scratchpad_t **out_scratchpad
) {
    if (!cache || !out_scratchpad) return P2_ERR_INVALID_ARG;
    p2_scratchpad_t *sp = (p2_scratchpad_t *)calloc(1, sizeof(p2_scratchpad_t));
    if (!sp) return P2_ERR_OUT_OF_MEMORY;
    sp->base_node = base_node;
    *out_scratchpad = sp;
    return P2_OK;
}

p2_status_t p2_scratchpad_promote_k8v4(
    p2_scratchpad_t *scratchpad,
    const uint32_t *block_indices,
    uint32_t n_blocks,
    uint32_t target_position_offset
) {
    (void)block_indices;
    (void)target_position_offset;
    if (!scratchpad) return P2_ERR_INVALID_ARG;
    scratchpad->promoted_count += n_blocks;
    return P2_OK;
}

void p2_scratchpad_release(p2_scratchpad_t *scratchpad) {
    free(scratchpad);
}
