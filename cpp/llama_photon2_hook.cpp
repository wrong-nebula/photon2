/*
 * Copyright 2026 photon2 Contributors
 * Licensed under the Apache License, Version 2.0 (Apache-2.0)
 *
 * Upstream `llama.cpp` / GGML integration layer implementation:
 *   - Stride-aware (`nb[0..3]`) F16/F32 KV tensor extraction & write-back
 *   - `kq_mask` additive `log(m)` mass-bias injection
 *   - Zero-Python C++17 64-bit Byte-Engram 4-stage evidence block scorer
 *   - Thread-safe `LlamaPhoton2Hook` with Layer-Selective Retrieval Tiering
 */

#include "llama_photon2_hook.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstring>
#include <limits>
#include <set>
#include <unordered_map>
#include <utility>

namespace photon2 {

namespace {

inline size_t dtype_elem_bytes(GgmlKvDtype dtype) noexcept {
    return (dtype == GgmlKvDtype::F16) ? sizeof(uint16_t) : sizeof(float);
}

inline float read_scalar_at(const uint8_t *ptr, GgmlKvDtype dtype) noexcept {
    if (dtype == GgmlKvDtype::F16) {
        uint16_t h = 0u;
        std::memcpy(&h, ptr, sizeof(uint16_t));
        return fp16_to_fp32(h);
    }
    float f = 0.0f;
    std::memcpy(&f, ptr, sizeof(float));
    return f;
}

inline void write_scalar_at(uint8_t *ptr, GgmlKvDtype dtype, float value) noexcept {
    if (dtype == GgmlKvDtype::F16) {
        const uint16_t h = fp32_to_fp16(value);
        std::memcpy(ptr, &h, sizeof(uint16_t));
    } else {
        std::memcpy(ptr, &value, sizeof(float));
    }
}

bool validate_kv_tensor(
    const GgmlTensorView &t,
    uint32_t n_heads_kv,
    uint32_t head_dim,
    uint32_t cell_offset,
    uint32_t n_cells,
    uint32_t stream_idx,
    KvTensorLayout layout
) noexcept {
    if (!t.data || n_heads_kv == 0u || head_dim == 0u || n_cells == 0u) {
        return false;
    }
    const size_t elem_sz = dtype_elem_bytes(t.dtype);
    if (t.nb[0] < elem_sz) {
        return false;
    }
    const int64_t gqa_dim = static_cast<int64_t>(n_heads_kv) * static_cast<int64_t>(head_dim);
    const int64_t end_cell = static_cast<int64_t>(cell_offset) + static_cast<int64_t>(n_cells);

    switch (layout) {
        case KvTensorLayout::LlamaRowMajor:
            return t.ne[0] >= gqa_dim &&
                   t.ne[1] >= end_cell &&
                   static_cast<int64_t>(stream_idx) < t.ne[2];
        case KvTensorLayout::LlamaTransposedV:
            return t.ne[0] >= end_cell &&
                   t.ne[1] >= gqa_dim &&
                   static_cast<int64_t>(stream_idx) < t.ne[2];
        case KvTensorLayout::HeadSplit3D:
            return stream_idx == 0u &&
                   t.ne[0] >= static_cast<int64_t>(head_dim) &&
                   t.ne[1] >= static_cast<int64_t>(n_heads_kv) &&
                   t.ne[2] >= end_cell;
    }
    return false;
}

inline size_t kv_element_byte_offset(
    const GgmlTensorView &t,
    uint32_t head_dim,
    uint32_t stream_idx,
    uint32_t h,
    uint32_t cell,
    uint32_t d,
    KvTensorLayout layout
) noexcept {
    const size_t hd_idx = static_cast<size_t>(h) * head_dim + d;
    switch (layout) {
        case KvTensorLayout::LlamaRowMajor:
            return static_cast<size_t>(stream_idx) * t.nb[2] +
                   static_cast<size_t>(cell) * t.nb[1] +
                   hd_idx * t.nb[0];
        case KvTensorLayout::LlamaTransposedV:
            return static_cast<size_t>(stream_idx) * t.nb[2] +
                   hd_idx * t.nb[1] +
                   static_cast<size_t>(cell) * t.nb[0];
        case KvTensorLayout::HeadSplit3D:
            return static_cast<size_t>(cell) * t.nb[2] +
                   static_cast<size_t>(h) * t.nb[1] +
                   static_cast<size_t>(d) * t.nb[0];
    }
    return 0u;
}

/* ---------- UTF-8 Word / Byte-Engram Extraction Over `p2_hash_bytes_64` ---------- */

const std::unordered_set<std::string> &stopwords() {
    static const std::unordered_set<std::string> kStop = {
        "the", "a", "an", "and", "or", "but", "if", "then", "else", "for", "of",
        "to", "in", "on", "at", "by", "with", "from", "as", "is", "are", "was",
        "were", "be", "been", "being", "it", "its", "this", "that", "these",
        "those", "what", "which", "who", "whom", "where", "when", "why", "how",
        "do", "does", "did", "can", "could", "should", "would", "will", "shall",
        "have", "has", "had", "not", "no", "yes", "all", "any", "each", "some",
        "into", "over", "under", "about", "after", "before", "between", "through",
        "during", "without", "within", "using", "only", "also", "very", "more",
        "most", "other", "such", "than", "too", "just", "there", "here", "their",
        "they", "them", "you", "your", "we", "our", "he", "she", "his", "her",
    };
    return kStop;
}

inline uint64_t hash_tagged_bytes(const char prefix[2], const uint8_t *data, size_t len) {
    std::vector<uint8_t> buf;
    buf.reserve(len + 2u);
    buf.push_back(static_cast<uint8_t>(prefix[0]));
    buf.push_back(static_cast<uint8_t>(prefix[1]));
    buf.insert(buf.end(), data, data + len);
    return p2_hash_bytes_64(buf.data(), buf.size());
}

inline uint64_t hash_token_id_unigram(int32_t tok) {
    uint8_t buf[6];
    buf[0] = 'I';
    buf[1] = ':';
    const uint32_t u = static_cast<uint32_t>(tok);
    buf[2] = static_cast<uint8_t>(u & 0xFFu);
    buf[3] = static_cast<uint8_t>((u >> 8) & 0xFFu);
    buf[4] = static_cast<uint8_t>((u >> 16) & 0xFFu);
    buf[5] = static_cast<uint8_t>((u >> 24) & 0xFFu);
    return p2_hash_bytes_64(buf, sizeof(buf));
}

inline uint64_t hash_token_id_bigram(int32_t a, int32_t b) {
    uint8_t buf[10];
    buf[0] = 'G';
    buf[1] = ':';
    const uint32_t ua = static_cast<uint32_t>(a);
    const uint32_t ub = static_cast<uint32_t>(b);
    buf[2] = static_cast<uint8_t>(ua & 0xFFu);
    buf[3] = static_cast<uint8_t>((ua >> 8) & 0xFFu);
    buf[4] = static_cast<uint8_t>((ua >> 16) & 0xFFu);
    buf[5] = static_cast<uint8_t>((ua >> 24) & 0xFFu);
    buf[6] = static_cast<uint8_t>(ub & 0xFFu);
    buf[7] = static_cast<uint8_t>((ub >> 8) & 0xFFu);
    buf[8] = static_cast<uint8_t>((ub >> 16) & 0xFFu);
    buf[9] = static_cast<uint8_t>((ub >> 24) & 0xFFu);
    return p2_hash_bytes_64(buf, sizeof(buf));
}

inline bool is_ascii_word_char(unsigned char c) noexcept {
    return std::isalnum(c) != 0 || c == '_';
}

struct ExtractedTerm {
    uint64_t term_hash = 0u;
    bool has_digit = false;
    std::vector<uint64_t> shingles;
};

std::vector<ExtractedTerm> extract_text_terms(const std::string &text) {
    std::vector<ExtractedTerm> out;
    const auto &stop = stopwords();

    size_t i = 0u;
    const size_t n = text.size();
    while (i < n) {
        const unsigned char c = static_cast<unsigned char>(text[i]);
        std::string tok;
        bool is_ascii = true;

        if (is_ascii_word_char(c)) {
            while (i < n && is_ascii_word_char(static_cast<unsigned char>(text[i]))) {
                tok.push_back(static_cast<char>(
                    std::tolower(static_cast<unsigned char>(text[i]))));
                ++i;
            }
        } else if (c >= 0x80u) {
            /* Non-ASCII UTF-8 run (CJK / accented scripts) */
            is_ascii = false;
            while (i < n && static_cast<unsigned char>(text[i]) >= 0x80u) {
                tok.push_back(text[i]);
                ++i;
            }
        } else {
            ++i;
            continue;
        }

        if (is_ascii && (tok.size() <= 1u || stop.find(tok) != stop.end())) {
            continue;
        }

        ExtractedTerm et{};
        et.term_hash = hash_tagged_bytes(
            "T:", reinterpret_cast<const uint8_t *>(tok.data()), tok.size());
        for (char ch : tok) {
            if (std::isdigit(static_cast<unsigned char>(ch)) != 0) {
                et.has_digit = true;
                break;
            }
        }

        constexpr size_t kShingleBytes = 4u;
        if (tok.size() >= kShingleBytes) {
            const size_t span = tok.size() - kShingleBytes;
            const size_t step = std::max<size_t>(1u, span / 8u + 1u);
            for (size_t pos = 0u; pos <= span; pos += step) {
                et.shingles.push_back(hash_tagged_bytes(
                    "B:",
                    reinterpret_cast<const uint8_t *>(tok.data() + pos),
                    kShingleBytes));
            }
        }
        out.push_back(std::move(et));
    }
    return out;
}

inline double compute_idf(size_t df, size_t total_blocks) noexcept {
    return std::log(1.0 + (static_cast<double>(total_blocks) + 1.0) /
                              (static_cast<double>(df) + 1.0));
}

}  // namespace

/* ---------- GgmlTensorView Factory & Stride-Aware KV Operations ---------- */

GgmlTensorView make_ggml_tensor_view(
    GgmlKvDtype dtype,
    int64_t ne0,
    int64_t ne1,
    int64_t ne2,
    int64_t ne3,
    void *data,
    size_t row_pad_bytes,
    size_t plane_pad_bytes
) noexcept {
    GgmlTensorView v{};
    v.dtype = dtype;
    v.ne[0] = ne0;
    v.ne[1] = ne1;
    v.ne[2] = ne2;
    v.ne[3] = ne3;
    const size_t elem_sz = dtype_elem_bytes(dtype);
    v.nb[0] = elem_sz;
    v.nb[1] = static_cast<size_t>(std::max<int64_t>(0, ne0)) * v.nb[0] + row_pad_bytes;
    v.nb[2] = static_cast<size_t>(std::max<int64_t>(0, ne1)) * v.nb[1] + plane_pad_bytes;
    v.nb[3] = static_cast<size_t>(std::max<int64_t>(0, ne2)) * v.nb[2];
    v.data = data;
    return v;
}

p2_status_t ggml_extract_kv_block(
    const GgmlTensorView &tensor,
    uint32_t n_heads_kv,
    uint32_t head_dim,
    uint32_t cell_offset,
    uint32_t n_tokens,
    uint32_t stream_idx,
    KvTensorLayout layout,
    std::vector<float> *out_fp32
) {
    if (!out_fp32 || !validate_kv_tensor(tensor, n_heads_kv, head_dim, cell_offset, n_tokens,
                                         stream_idx, layout)) {
        return P2_ERR_INVALID_ARG;
    }

    const size_t total_elems =
        static_cast<size_t>(n_heads_kv) * static_cast<size_t>(n_tokens) * static_cast<size_t>(head_dim);
    out_fp32->resize(total_elems);

    const auto *base = static_cast<const uint8_t *>(tensor.data);
    for (uint32_t h = 0; h < n_heads_kv; ++h) {
        for (uint32_t t = 0; t < n_tokens; ++t) {
            const uint32_t cell = cell_offset + t;
            float *dst_row = out_fp32->data() +
                             (static_cast<size_t>(h) * n_tokens + t) * head_dim;
            for (uint32_t d = 0; d < head_dim; ++d) {
                const size_t off =
                    kv_element_byte_offset(tensor, head_dim, stream_idx, h, cell, d, layout);
                dst_row[d] = read_scalar_at(base + off, tensor.dtype);
            }
        }
    }
    return P2_OK;
}

p2_status_t ggml_write_kv_slots(
    const GgmlTensorView &tensor,
    uint32_t n_heads_kv,
    uint32_t head_dim,
    uint32_t dst_cell_offset,
    uint32_t n_slots,
    uint32_t stream_idx,
    KvTensorLayout layout,
    const float *src_fp32
) {
    if (!src_fp32 || !validate_kv_tensor(tensor, n_heads_kv, head_dim, dst_cell_offset, n_slots,
                                         stream_idx, layout)) {
        return P2_ERR_INVALID_ARG;
    }

    auto *base = static_cast<uint8_t *>(tensor.data);
    for (uint32_t h = 0; h < n_heads_kv; ++h) {
        for (uint32_t s = 0; s < n_slots; ++s) {
            const uint32_t cell = dst_cell_offset + s;
            const float *src_row =
                src_fp32 + (static_cast<size_t>(h) * n_slots + s) * head_dim;
            for (uint32_t d = 0; d < head_dim; ++d) {
                const size_t off =
                    kv_element_byte_offset(tensor, head_dim, stream_idx, h, cell, d, layout);
                write_scalar_at(base + off, tensor.dtype, src_row[d]);
            }
        }
    }
    return P2_OK;
}

p2_status_t apply_kq_mask_log_mass_bias(
    const GgmlTensorView &kq_mask,
    uint32_t n_queries,
    uint32_t kv_cell_offset,
    const std::vector<float> &attn_log_mass_bias,
    uint32_t query_row_offset
) {
    if (!kq_mask.data || kq_mask.nb[0] < dtype_elem_bytes(kq_mask.dtype)) {
        return P2_ERR_INVALID_ARG;
    }
    if (n_queries == 0u || attn_log_mass_bias.empty()) {
        return P2_OK;
    }
    const int64_t end_kv =
        static_cast<int64_t>(kv_cell_offset) + static_cast<int64_t>(attn_log_mass_bias.size());
    const int64_t end_q = static_cast<int64_t>(query_row_offset) + static_cast<int64_t>(n_queries);
    if (kq_mask.ne[0] < end_kv || kq_mask.ne[1] < end_q) {
        return P2_ERR_INVALID_ARG;
    }

    auto *base = static_cast<uint8_t *>(kq_mask.data);
    const size_t n_slots = attn_log_mass_bias.size();
    for (uint32_t q = 0; q < n_queries; ++q) {
        const size_t row_off = static_cast<size_t>(query_row_offset + q) * kq_mask.nb[1];
        for (size_t s = 0; s < n_slots; ++s) {
            const float bias = attn_log_mass_bias[s];
            if (bias == 0.0f) {
                continue;
            }
            uint8_t *cell_ptr = base + row_off +
                                (static_cast<size_t>(kv_cell_offset) + s) * kq_mask.nb[0];
            const float cur = read_scalar_at(cell_ptr, kq_mask.dtype);
            /* Never unmask `-INFINITY` / FP16 causal-padding sentinel cells */
            if (!std::isfinite(cur) || cur <= -1e4f) {
                continue;
            }
            write_scalar_at(cell_ptr, kq_mask.dtype, cur + bias);
        }
    }
    return P2_OK;
}

/* ---------- Zero-Python C++17 64-bit Byte-Engram Scorer ---------- */

void ByteEngramScorer::clear() {
    block_terms_.clear();
    block_engrams_.clear();
    term_postings_.clear();
    engram_postings_.clear();
    rare_boost_hashes_.clear();
}

size_t ByteEngramScorer::num_blocks() const noexcept {
    return block_terms_.size();
}

void ByteEngramScorer::index_block_text(uint32_t block_index, const std::string &text) {
    auto &terms_set = block_terms_[block_index];
    auto &engrams_set = block_engrams_[block_index];
    const auto extracted = extract_text_terms(text);
    for (const auto &et : extracted) {
        terms_set.insert(et.term_hash);
        term_postings_[et.term_hash].insert(block_index);
        if (et.has_digit) {
            rare_boost_hashes_.insert(et.term_hash);
        }
        engrams_set.insert(et.term_hash);
        engram_postings_[et.term_hash].insert(block_index);
        for (uint64_t sh : et.shingles) {
            engrams_set.insert(sh);
            engram_postings_[sh].insert(block_index);
        }
    }
}

void ByteEngramScorer::index_block_tokens(
    uint32_t block_index,
    const int32_t *token_ids,
    uint32_t n_tokens
) {
    if (!token_ids || n_tokens == 0u) return;
    auto &terms_set = block_terms_[block_index];
    auto &engrams_set = block_engrams_[block_index];
    for (uint32_t i = 0; i < n_tokens; ++i) {
        const uint64_t h1 = hash_token_id_unigram(token_ids[i]);
        terms_set.insert(h1);
        term_postings_[h1].insert(block_index);
        if (i + 1u < n_tokens) {
            const uint64_t h2 = hash_token_id_bigram(token_ids[i], token_ids[i + 1u]);
            engrams_set.insert(h2);
            engram_postings_[h2].insert(block_index);
        }
    }
}

std::vector<EngramHit> ByteEngramScorer::score_blocks(
    const std::string &query_text,
    const int32_t *query_tokens,
    uint32_t n_query_tokens,
    uint32_t max_block_exclusive,
    const EvidenceSelectionOptions &opts
) const {
    const size_t total_blocks = std::min<size_t>(block_terms_.size(), max_block_exclusive);
    if (total_blocks == 0u || opts.top_k == 0u) {
        return {};
    }

    /* Deduplicated query term hashes and byte-engram hashes */
    std::vector<uint64_t> query_terms;
    std::unordered_set<uint64_t> query_term_set;
    std::unordered_set<uint64_t> query_digit_terms;
    std::unordered_set<uint64_t> query_engrams;

    if (!query_text.empty()) {
        const auto extracted = extract_text_terms(query_text);
        for (const auto &et : extracted) {
            if (query_term_set.insert(et.term_hash).second) {
                query_terms.push_back(et.term_hash);
            }
            if (et.has_digit) {
                query_digit_terms.insert(et.term_hash);
            }
            query_engrams.insert(et.term_hash);
            for (uint64_t sh : et.shingles) {
                query_engrams.insert(sh);
            }
        }
    }
    if (query_tokens && n_query_tokens > 0u) {
        for (uint32_t i = 0; i < n_query_tokens; ++i) {
            const uint64_t h1 = hash_token_id_unigram(query_tokens[i]);
            if (query_term_set.insert(h1).second) {
                query_terms.push_back(h1);
            }
            if (i + 1u < n_query_tokens) {
                query_engrams.insert(hash_token_id_bigram(query_tokens[i], query_tokens[i + 1u]));
            }
        }
    }

    if (query_terms.empty() && query_engrams.empty()) {
        return {};
    }

    const size_t eff_df_cap = std::min<size_t>(
        opts.df_cap,
        std::max<size_t>(2u, static_cast<size_t>(std::ceil(0.45 * static_cast<double>(total_blocks)))));

    auto filter_range = [&](const std::unordered_set<uint32_t> &raw) {
        std::vector<uint32_t> out;
        out.reserve(raw.size());
        for (uint32_t b : raw) {
            if (b < max_block_exclusive) {
                out.push_back(b);
            }
        }
        return out;
    };

    /* Stage 1: IDF lexical/token + 64-bit Byte-Engram scoring */
    std::unordered_map<uint32_t, double> stage1;
    std::unordered_map<uint64_t, std::unordered_set<uint32_t>> term_blocks_map;

    for (uint64_t th : query_terms) {
        auto it = term_postings_.find(th);
        if (it == term_postings_.end()) continue;
        const auto postings = filter_range(it->second);
        if (postings.empty()) continue;

        auto &dst_set = term_blocks_map[th];
        dst_set.insert(postings.begin(), postings.end());
        const double idf = compute_idf(postings.size(), total_blocks);
        const bool is_rare_or_digit =
            (query_digit_terms.find(th) != query_digit_terms.end()) ||
            (rare_boost_hashes_.find(th) != rare_boost_hashes_.end()) ||
            (postings.size() <= 3u);
        const double w = idf * (is_rare_or_digit ? 1.35 : 1.0);
        for (uint32_t b : postings) {
            stage1[b] += w;
        }
    }

    for (uint64_t eh : query_engrams) {
        auto it = engram_postings_.find(eh);
        if (it == engram_postings_.end()) continue;
        const auto postings = filter_range(it->second);
        if (postings.empty() || postings.size() > eff_df_cap) continue;
        const double w = 0.20 * compute_idf(postings.size(), total_blocks);
        for (uint32_t b : postings) {
            stage1[b] += w;
        }
    }

    if (stage1.empty()) {
        return {};
    }

    /* Stage 2: 2-Hop Bridge Expansion from top seed blocks */
    std::vector<std::pair<uint32_t, double>> seeds(stage1.begin(), stage1.end());
    std::sort(seeds.begin(), seeds.end(), [](const auto &a, const auto &b) {
        if (a.second != b.second) return a.second > b.second;
        return a.first < b.first;
    });
    const size_t seed_count =
        std::min<size_t>(std::max<size_t>(2u, opts.top_k / 2u), seeds.size());

    std::unordered_map<uint32_t, double> bridge_scores;
    for (size_t s_idx = 0; s_idx < seed_count; ++s_idx) {
        const uint32_t seed_b = seeds[s_idx].first;
        auto bt_it = block_terms_.find(seed_b);
        if (bt_it == block_terms_.end()) continue;

        struct BridgeCand {
            double idf;
            uint64_t hash;
            std::vector<uint32_t> postings;
        };
        std::vector<BridgeCand> salient;
        for (uint64_t cand_h : bt_it->second) {
            if (query_term_set.find(cand_h) != query_term_set.end()) continue;
            auto tp_it = term_postings_.find(cand_h);
            if (tp_it == term_postings_.end()) continue;
            auto postings = filter_range(tp_it->second);
            const size_t df = postings.size();
            if (df < 2u || df > eff_df_cap) continue;
            salient.push_back(
                BridgeCand{compute_idf(df, total_blocks), cand_h, std::move(postings)});
        }
        std::sort(salient.begin(), salient.end(), [](const BridgeCand &a, const BridgeCand &b) {
            if (a.idf != b.idf) return a.idf > b.idf;
            return a.hash < b.hash;
        });
        const size_t cap = std::min<size_t>(8u, salient.size());
        for (size_t k = 0; k < cap; ++k) {
            for (uint32_t target_b : salient[k].postings) {
                if (target_b != seed_b) {
                    bridge_scores[target_b] += opts.bridge_discount * salient[k].idf;
                }
            }
        }
    }

    /* Stage 3: Post-2Hop Multi-Term Proximity Synergy (±prox_radius blocks, bounded df_cap) */
    std::unordered_set<uint32_t> candidate_blocks;
    for (const auto &kv : stage1) candidate_blocks.insert(kv.first);
    for (const auto &kv : bridge_scores) candidate_blocks.insert(kv.first);

    std::vector<uint64_t> eligible_terms;
    for (uint64_t th : query_terms) {
        auto it = term_blocks_map.find(th);
        if (it != term_blocks_map.end() && it->second.size() <= eff_df_cap) {
            eligible_terms.push_back(th);
        }
    }

    std::unordered_map<uint32_t, double> synergy_scores;
    if (eligible_terms.size() >= 2u && opts.prox_radius >= 0) {
        for (uint32_t b : candidate_blocks) {
            size_t distinct_near = 0u;
            for (uint64_t th : eligible_terms) {
                const auto &postings = term_blocks_map.at(th);
                bool found_near = false;
                for (int32_t delta = -opts.prox_radius; delta <= opts.prox_radius; ++delta) {
                    const int64_t nb = static_cast<int64_t>(b) + delta;
                    if (nb >= 0 && postings.find(static_cast<uint32_t>(nb)) != postings.end()) {
                        found_near = true;
                        break;
                    }
                }
                if (found_near) {
                    ++distinct_near;
                }
            }
            if (distinct_near >= 2u) {
                synergy_scores[b] = opts.synergy_weight * static_cast<double>(distinct_near - 1u);
            }
        }
    }

    std::unordered_map<uint32_t, double> combined;
    std::vector<uint32_t> ranked;
    ranked.reserve(candidate_blocks.size());
    for (uint32_t b : candidate_blocks) {
        const double s1 = stage1.count(b) ? stage1[b] : 0.0;
        const double s2 = bridge_scores.count(b) ? bridge_scores[b] : 0.0;
        const double s3 = synergy_scores.count(b) ? synergy_scores[b] : 0.0;
        combined[b] = s1 + s2 + s3;
        ranked.push_back(b);
    }
    std::sort(ranked.begin(), ranked.end(), [&](uint32_t a, uint32_t b) {
        if (combined[a] != combined[b]) return combined[a] > combined[b];
        return a < b;
    });

    const size_t k_take = std::min<size_t>(opts.top_k, ranked.size());
    std::vector<uint32_t> selected(ranked.begin(), ranked.begin() + static_cast<std::ptrdiff_t>(k_take));
    std::unordered_set<uint32_t> selected_set(selected.begin(), selected.end());
    std::unordered_set<uint32_t> rescued_set;

    /* Stage 4: Zero-Regression Uncovered-Term Proximity Rescue (<=16 query terms) */
    if (query_terms.size() <= 16u && !selected.empty()) {
        std::unordered_set<uint64_t> covered_terms;
        for (uint32_t b : selected) {
            auto bt_it = block_terms_.find(b);
            if (bt_it != block_terms_.end()) {
                covered_terms.insert(bt_it->second.begin(), bt_it->second.end());
            }
        }
        const size_t rare_cap = std::max<size_t>(8u, eff_df_cap / 4u);
        std::vector<uint64_t> uncovered;
        for (uint64_t th : eligible_terms) {
            if (covered_terms.find(th) == covered_terms.end() &&
                term_blocks_map.at(th).size() <= rare_cap) {
                uncovered.push_back(th);
            }
        }
        if (!uncovered.empty()) {
            const size_t anchor_n = std::max<size_t>(1u, selected.size() / 2u);
            std::vector<uint32_t> anchors(
                selected.begin(), selected.begin() + static_cast<std::ptrdiff_t>(anchor_n));
            for (uint64_t th : uncovered) {
                std::vector<uint32_t> cands;
                for (uint32_t b : term_blocks_map.at(th)) {
                    if (selected_set.find(b) == selected_set.end()) {
                        cands.push_back(b);
                    }
                }
                if (cands.empty()) continue;

                auto min_dist = [&](uint32_t c) {
                    uint32_t best = std::numeric_limits<uint32_t>::max();
                    for (uint32_t a : anchors) {
                        const uint32_t dist = (c >= a) ? (c - a) : (a - c);
                        best = std::min(best, dist);
                    }
                    return best;
                };
                uint32_t best_cand = *std::min_element(
                    cands.begin(), cands.end(), [&](uint32_t a, uint32_t b) {
                        const uint32_t da = min_dist(a);
                        const uint32_t db = min_dist(b);
                        if (da != db) return da < db;
                        const double sa = combined.count(a) ? combined[a] : 0.0;
                        const double sb = combined.count(b) ? combined[b] : 0.0;
                        if (sa != sb) return sa > sb;
                        return a < b;
                    });

                if (selected.size() >= opts.top_k) {
                    for (size_t idx = selected.size(); idx-- > 1u;) {
                        if (rescued_set.find(selected[idx]) == rescued_set.end()) {
                            selected_set.erase(selected[idx]);
                            selected.erase(selected.begin() + static_cast<std::ptrdiff_t>(idx));
                            break;
                        }
                    }
                }
                selected.push_back(best_cand);
                selected_set.insert(best_cand);
                rescued_set.insert(best_cand);
            }
        }
    }

    std::vector<EngramHit> hits;
    hits.reserve(selected.size());
    for (uint32_t b : selected) {
        EngramHit h{};
        h.block_index = b;
        h.score = combined.count(b) ? combined[b] : 0.0;
        h.stage1_score = stage1.count(b) ? stage1[b] : 0.0;
        h.bridge_score = bridge_scores.count(b) ? bridge_scores[b] : 0.0;
        h.synergy_score = synergy_scores.count(b) ? synergy_scores[b] : 0.0;
        h.rescued = (rescued_set.find(b) != rescued_set.end());
        hits.push_back(h);
    }
    std::sort(hits.begin(), hits.end(), [](const EngramHit &a, const EngramHit &b) {
        if (a.score != b.score) return a.score > b.score;
        return a.block_index < b.block_index;
    });
    return hits;
}

void ByteEngramScorer::select_evidence_blocks(
    const std::string &query_text,
    const int32_t *query_tokens,
    uint32_t n_query_tokens,
    uint32_t max_block_exclusive,
    const EvidenceSelectionOptions &opts,
    std::vector<uint32_t> *out_full_blocks,
    std::vector<uint32_t> *out_light_blocks,
    std::vector<EngramHit> *out_hits
) const {
    std::vector<EngramHit> hits =
        score_blocks(query_text, query_tokens, n_query_tokens, max_block_exclusive, opts);

    std::set<uint32_t> full_set;
    std::set<uint32_t> light_set;

    /* Block 0 sink pinning */
    if (opts.pin_sink_block && max_block_exclusive > 0u) {
        full_set.insert(0u);
        light_set.insert(0u);
    }

    /* Top-K evidence + right-neighbor continuation guard */
    for (size_t i = 0; i < hits.size(); ++i) {
        const uint32_t b = hits[i].block_index;
        if (b >= max_block_exclusive) continue;
        full_set.insert(b);
        if (opts.expand_right_neighbor && (b + 1u) < max_block_exclusive) {
            full_set.insert(b + 1u);
        }
        /* Non-critical light tier: sink + top-1 scored block */
        if (i == 0u) {
            light_set.insert(b);
        }
    }

    if (out_full_blocks) {
        out_full_blocks->assign(full_set.begin(), full_set.end());
    }
    if (out_light_blocks) {
        out_light_blocks->assign(light_set.begin(), light_set.end());
    }
    if (out_hits) {
        *out_hits = std::move(hits);
    }
}

/* ---------- `ValueBlockIndex` Implementation ---------- */

void ValueBlockIndex::clear() {
    block_size_ = 0u;
    row_dim_ = 0u;
    n_rows_ = 0u;
    rows_.clear();
    mean_.clear();
    inv_sd_.clear();
}

uint32_t ValueBlockIndex::num_blocks() const noexcept {
    return block_size_ > 0u ? n_rows_ / block_size_ : 0u;
}

size_t ValueBlockIndex::memory_bytes() const noexcept {
    size_t n = 0u;
    for (const auto &r : rows_) n += r.size() * sizeof(uint16_t);
    for (const auto &m : mean_) n += m.size() * sizeof(float);
    for (const auto &v : inv_sd_) n += v.size() * sizeof(float);
    return n;
}

void ValueBlockIndex::set_blocks(
    uint32_t block_size,
    uint32_t row_dim,
    uint32_t n_blocks,
    const std::vector<std::vector<float>> &values_per_layer
) {
    const size_t n_new_rows = static_cast<size_t>(n_blocks) * block_size;
    if (block_size == 0u || row_dim == 0u || n_blocks == 0u || values_per_layer.empty()) {
        return;
    }
    for (const auto &v : values_per_layer) {
        if (v.size() < n_new_rows * row_dim) {
            return;
        }
    }
    if (block_size != block_size_ || row_dim != row_dim_ || values_per_layer.size() != rows_.size()) {
        clear();
        block_size_ = block_size;
        row_dim_ = row_dim;
        rows_.resize(values_per_layer.size());
    }
    if (n_new_rows <= n_rows_) {
        return; /* no block the index does not hold yet */
    }

    /* the blocks past the ones the index holds are appended */
    const size_t first_row = n_rows_;
    n_rows_ = static_cast<uint32_t>(n_new_rows);
    mean_.assign(rows_.size(), std::vector<float>(row_dim, 0.0f));
    inv_sd_.assign(rows_.size(), std::vector<float>(row_dim, 0.0f));
    for (size_t l = 0; l < rows_.size(); ++l) {
        std::vector<uint16_t> &rows = rows_[l];
        rows.resize(static_cast<size_t>(n_rows_) * row_dim);
        fp32_to_fp16_buffer(values_per_layer[l].data() + first_row * row_dim, rows.data() + first_row * row_dim,
                            (n_new_rows - first_row) * row_dim);

        /* per-dimension mean and spread over every token the index holds */
        std::vector<double> sum(row_dim, 0.0);
        std::vector<double> sum_sq(row_dim, 0.0);
        for (size_t t = 0; t < n_rows_; ++t) {
            const uint16_t *row = rows.data() + t * row_dim;
            for (uint32_t d = 0; d < row_dim; ++d) {
                const double x = fp16_to_fp32(row[d]);
                sum[d] += x;
                sum_sq[d] += x * x;
            }
        }
        for (uint32_t d = 0; d < row_dim; ++d) {
            const double mean = sum[d] / n_rows_;
            const double var = std::max(0.0, sum_sq[d] / n_rows_ - mean * mean);
            mean_[l][d] = static_cast<float>(mean);
            inv_sd_[l][d] = static_cast<float>(1.0 / (std::sqrt(var) + 1e-6));
        }
    }
}

namespace {

/* F16 -> F32 without branches, so that loops over it vectorize; exact for zero, subnormal and
   normal values (values are never Inf or NaN here) */
inline float half_to_float(uint16_t h) noexcept {
    const uint32_t magnitude = static_cast<uint32_t>(h & 0x7FFFu) << 13;
    float f = 0.0f;
    std::memcpy(&f, &magnitude, sizeof(f));
    f *= 5.192296858534828e+33f; /* 2^112 moves the F16 exponent bias (15) to the F32 one (127) */
    uint32_t bits = 0u;
    std::memcpy(&bits, &f, sizeof(bits));
    bits |= static_cast<uint32_t>(h & 0x8000u) << 16;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

}  // namespace

std::vector<double> ValueBlockIndex::score_blocks(
    const QueryValues &query,
    uint32_t max_block_exclusive
) const {
    const uint32_t n_blocks = std::min(num_blocks(), max_block_exclusive);
    const size_t n_layers = rows_.size();
    if (n_blocks == 0u || n_layers == 0u || query.per_layer.size() != n_layers ||
        query.per_layer[0].empty() || query.per_layer[0].size() % row_dim_ != 0u) {
        return {};
    }
    const size_t n_q = query.per_layer[0].size() / row_dim_;
    for (const auto &q : query.per_layer) {
        if (q.size() != n_q * row_dim_) {
            return {};
        }
    }
    const size_t n_tok = static_cast<size_t>(n_blocks) * block_size_;
    const uint32_t dim = row_dim_;

    /* sim[i * n_tok + t]: cosine of query token i and prefix token t, summed over the layers */
    std::vector<float> sim(n_q * n_tok, 0.0f);
    std::vector<float> qn(n_q * dim);
    constexpr size_t chunk = 256u;              /* prefix tokens per step, kept in cache */
    std::vector<float> dt(static_cast<size_t>(dim) * chunk);  /* [dim][chunk] unit rows, transposed */
    std::vector<float> row(dim);
    for (size_t l = 0; l < n_layers; ++l) {
        const float *mean = mean_[l].data();
        const float *inv_sd = inv_sd_[l].data();
        const std::vector<float> &qv = query.per_layer[l];

        /* the query, centred by its own mean (by the prefix mean if it has one token) */
        std::vector<float> q_mean(mean, mean + dim);
        if (n_q >= 2u) {
            std::fill(q_mean.begin(), q_mean.end(), 0.0f);
            for (size_t i = 0; i < n_q; ++i) {
                for (uint32_t d = 0; d < dim; ++d) q_mean[d] += qv[i * dim + d];
            }
            for (uint32_t d = 0; d < dim; ++d) q_mean[d] /= static_cast<float>(n_q);
        }
        for (size_t i = 0; i < n_q; ++i) {
            float *q = qn.data() + i * dim;
            double norm = 0.0;
            for (uint32_t d = 0; d < dim; ++d) {
                q[d] = (qv[i * dim + d] - q_mean[d]) * inv_sd[d];
                norm += static_cast<double>(q[d]) * q[d];
            }
            const float inv = norm > 1e-24 ? static_cast<float>(1.0 / std::sqrt(norm)) : 0.0f;
            for (uint32_t d = 0; d < dim; ++d) q[d] *= inv;
        }

        const uint16_t *rows = rows_[l].data();
        for (size_t t0 = 0; t0 < n_tok; t0 += chunk) {
            const size_t n_c = std::min(chunk, n_tok - t0);
            /* the prefix tokens of this step: scaled, centred and normalised, one column each */
            for (size_t c = 0; c < n_c; ++c) {
                const uint16_t *src = rows + (t0 + c) * dim;
                float norm = 0.0f;
                for (uint32_t d = 0; d < dim; ++d) {
                    row[d] = (half_to_float(src[d]) - mean[d]) * inv_sd[d];
                }
                for (uint32_t d = 0; d < dim; ++d) norm += row[d] * row[d];
                const float inv = norm > 1e-24f ? 1.0f / std::sqrt(norm) : 0.0f;
                for (uint32_t d = 0; d < dim; ++d) dt[d * chunk + c] = row[d] * inv;
            }
            /* sim[i][t0 .. t0 + n_c) += sum_d q_i[d] * column_d: an axpy per dimension */
            for (size_t i = 0; i < n_q; ++i) {
                const float *q = qn.data() + i * dim;
                float *out = sim.data() + i * n_tok + t0;
                for (uint32_t d = 0; d < dim; ++d) {
                    const float w = q[d];
                    const float *col = dt.data() + static_cast<size_t>(d) * chunk;
                    for (size_t c = 0; c < n_c; ++c) out[c] += w * col[c];
                }
            }
        }
    }

    /* per query token: best match in each block, as a z-score over the blocks, positive part */
    std::vector<double> scores(n_blocks, 0.0);
    std::vector<double> best(n_blocks);
    for (size_t i = 0; i < n_q; ++i) {
        const float *s = sim.data() + i * n_tok;
        double sum = 0.0;
        double sum_sq = 0.0;
        for (uint32_t b = 0; b < n_blocks; ++b) {
            const float *blk = s + static_cast<size_t>(b) * block_size_;
            best[b] = *std::max_element(blk, blk + block_size_) / static_cast<double>(n_layers);
            sum += best[b];
            sum_sq += best[b] * best[b];
        }
        const double mean = sum / n_blocks;
        const double sd = std::sqrt(std::max(0.0, sum_sq / n_blocks - mean * mean));
        if (sd < 1e-9) continue;
        for (uint32_t b = 0; b < n_blocks; ++b) {
            scores[b] += std::max(0.0, (best[b] - mean) / sd);
        }
    }
    return scores;
}

/* ---------- `LlamaPhoton2Hook` Implementation ---------- */

LlamaPhoton2Hook::LlamaPhoton2Hook(const LlamaHookConfig &config)
    : cfg_(config),
      critical_layer_set_(config.critical_layers.begin(), config.critical_layers.end()),
      bridge_(config.cache_cfg, config.shape, config.kv_codec) {
    const uint32_t stride = config.value_layer_stride;
    const uint32_t n_layers = config.shape.n_layers;
    if (stride > 0u && n_layers > 0u) {
        for (uint32_t l = stride / 2u; l < n_layers; l += stride) {
            value_layers_.push_back(l);
        }
        if (value_layers_.empty()) {
            value_layers_.push_back(n_layers / 2u);
        }
    }
    staged_values_.resize(value_layers_.size());
}

int32_t LlamaPhoton2Hook::value_layer_slot(uint32_t layer_idx) const noexcept {
    for (size_t i = 0; i < value_layers_.size(); ++i) {
        if (value_layers_[i] == layer_idx) {
            return static_cast<int32_t>(i);
        }
    }
    return -1;
}

void LlamaPhoton2Hook::clear_staged_blocks() {
    bridge_.clear_staged_blocks();
    std::lock_guard<std::mutex> lock(staged_mu_);
    for (auto &m : staged_values_) {
        m.clear();
    }
}

p2_status_t LlamaPhoton2Hook::capture_query_values(
    uint32_t layer_idx,
    const GgmlTensorView &v_tensor,
    uint32_t cell_offset,
    uint32_t n_tokens,
    uint32_t stream_idx,
    QueryValues *query
) const {
    const int32_t slot = value_layer_slot(layer_idx);
    if (slot < 0 || !query || n_tokens == 0u) {
        return P2_ERR_INVALID_ARG;
    }
    std::vector<float> v_fp32;
    const p2_status_t st = ggml_extract_kv_block(
        v_tensor, cfg_.shape.n_heads_kv, cfg_.shape.head_dim,
        cell_offset, n_tokens, stream_idx, cfg_.v_layout, &v_fp32);
    if (st != P2_OK) {
        return st;
    }
    /* [head][token][dim] -> one row per token, heads one after the other */
    const uint32_t n_heads = cfg_.shape.n_heads_kv;
    const uint32_t head_dim = cfg_.shape.head_dim;
    query->per_layer.resize(value_layers_.size());
    std::vector<float> &dst = query->per_layer[static_cast<size_t>(slot)];
    const size_t base = dst.size();
    dst.resize(base + static_cast<size_t>(n_tokens) * n_heads * head_dim);
    for (uint32_t h = 0; h < n_heads; ++h) {
        for (uint32_t t = 0; t < n_tokens; ++t) {
            std::memcpy(dst.data() + base + (static_cast<size_t>(t) * n_heads + h) * head_dim,
                        v_fp32.data() + (static_cast<size_t>(h) * n_tokens + t) * head_dim,
                        head_dim * sizeof(float));
        }
    }
    return P2_OK;
}

bool LlamaPhoton2Hook::has_value_index(const Hash128 &namespace_hash) const {
    const Hash128 eff_ns = effective_namespace_hash(namespace_hash);
    std::lock_guard<std::mutex> lock(index_mu_);
    const auto it = value_index_by_ns_.find(eff_ns);
    return it != value_index_by_ns_.end() && it->second.num_blocks() > 0u;
}

size_t LlamaPhoton2Hook::value_index_bytes() const {
    std::lock_guard<std::mutex> lock(index_mu_);
    size_t n = 0u;
    for (const auto &kv : value_index_by_ns_) {
        n += kv.second.memory_bytes();
    }
    return n;
}

bool LlamaPhoton2Hook::is_critical_layer(uint32_t layer_idx) const noexcept {
    if (critical_layer_set_.empty()) {
        return true; /* Uniform full restoration when no tier mask is configured */
    }
    return critical_layer_set_.find(layer_idx) != critical_layer_set_.end();
}

void LlamaPhoton2Hook::set_retrieval_options(const EvidenceSelectionOptions &opts) {
    /* `plan_prefix_restore` reads the options under the same lock */
    std::lock_guard<std::mutex> lock(index_mu_);
    cfg_.retrieval = opts;
}

Hash128 LlamaPhoton2Hook::effective_namespace_hash(const Hash128 &base_namespace_hash) const {
    if (cfg_.runtime_profile_id.empty()) {
        return base_namespace_hash;
    }
    std::string base_hex;
    base_hex.reserve(32u);
    static constexpr char kHex[] = "0123456789abcdef";
    for (uint8_t b : base_namespace_hash) {
        base_hex.push_back(kHex[(b >> 4u) & 0x0Fu]);
        base_hex.push_back(kHex[b & 0x0Fu]);
    }
    return make_namespace_hash(base_hex, "runtime_profile:" + cfg_.runtime_profile_id);
}

p2_status_t LlamaPhoton2Hook::capture_kv_cache_block(
    uint32_t layer_idx,
    uint32_t block_index,
    const GgmlTensorView &k_tensor,
    const GgmlTensorView &v_tensor,
    uint32_t cell_offset,
    uint32_t n_tokens,
    uint32_t stream_idx
) {
    if (!bridge_.is_open() || layer_idx >= cfg_.shape.n_layers) {
        return P2_ERR_INVALID_ARG;
    }

    std::vector<float> k_fp32;
    std::vector<float> v_fp32;
    const p2_status_t ks = ggml_extract_kv_block(
        k_tensor, cfg_.shape.n_heads_kv, cfg_.shape.head_dim,
        cell_offset, n_tokens, stream_idx, cfg_.k_layout, &k_fp32);
    if (ks != P2_OK) {
        return ks;
    }
    const p2_status_t vs = ggml_extract_kv_block(
        v_tensor, cfg_.shape.n_heads_kv, cfg_.shape.head_dim,
        cell_offset, n_tokens, stream_idx, cfg_.v_layout, &v_fp32);
    if (vs != P2_OK) {
        return vs;
    }

    const p2_status_t cs =
        bridge_.capture_ggml_block(layer_idx, block_index, k_fp32.data(), v_fp32.data(), n_tokens);
    if (cs != P2_OK) {
        return cs;
    }

    const int32_t slot = value_layer_slot(layer_idx);
    if (slot >= 0) {
        /* [head][token][dim] -> one row per token, heads one after the other */
        const uint32_t n_heads = cfg_.shape.n_heads_kv;
        const uint32_t head_dim = cfg_.shape.head_dim;
        std::vector<float> rows(static_cast<size_t>(n_tokens) * n_heads * head_dim);
        for (uint32_t h = 0; h < n_heads; ++h) {
            for (uint32_t t = 0; t < n_tokens; ++t) {
                std::memcpy(rows.data() + (static_cast<size_t>(t) * n_heads + h) * head_dim,
                            v_fp32.data() + (static_cast<size_t>(h) * n_tokens + t) * head_dim,
                            head_dim * sizeof(float));
            }
        }
        std::lock_guard<std::mutex> lock(staged_mu_);
        staged_values_[static_cast<size_t>(slot)][block_index] = std::move(rows);
        staged_block_tokens_ = n_tokens;
    }
    return P2_OK;
}

p2_status_t LlamaPhoton2Hook::commit_evaluated_prefix(
    const Hash128 &namespace_hash,
    const int32_t *token_ids,
    uint32_t n_tokens,
    const std::vector<std::string> *block_texts,
    const p2_radix_node_t **out_tip_node
) {
    const Hash128 eff_ns = effective_namespace_hash(namespace_hash);

    /* the values staged for the index by value similarity, which every commit consumes */
    std::vector<std::map<uint32_t, std::vector<float>>> staged;
    uint32_t staged_tokens = 0u;
    {
        std::lock_guard<std::mutex> lock(staged_mu_);
        staged.swap(staged_values_);
        staged_values_.resize(value_layers_.size());
        staged_tokens = staged_block_tokens_;
    }

    const p2_status_t st = bridge_.commit_prefix(eff_ns, token_ids, n_tokens, out_tip_node);
    if (st != P2_OK) {
        return st;
    }

    const uint32_t block_size = bridge_.config().leaf_block_tokens;
    const uint32_t n_blocks = n_tokens / block_size;
    if (n_blocks == 0u || n_tokens < bridge_.config().min_prefix_tokens) {
        return P2_OK;
    }

    /* the leading blocks whose values were captured in every kept layer */
    uint32_t n_value_blocks = 0u;
    if (!staged.empty() && staged_tokens == block_size) {
        while (n_value_blocks < n_blocks) {
            bool all = true;
            for (const auto &m : staged) {
                all = all && m.find(n_value_blocks) != m.end();
            }
            if (!all) break;
            ++n_value_blocks;
        }
    }
    std::vector<std::vector<float>> values;
    const uint32_t row_dim = cfg_.shape.n_heads_kv * cfg_.shape.head_dim;
    if (n_value_blocks > 0u) {
        values.resize(staged.size());
        for (size_t l = 0; l < staged.size(); ++l) {
            values[l].reserve(static_cast<size_t>(n_value_blocks) * block_size * row_dim);
            for (uint32_t b = 0; b < n_value_blocks; ++b) {
                const std::vector<float> &rows = staged[l].at(b);
                values[l].insert(values[l].end(), rows.begin(), rows.end());
            }
        }
        staged.clear();
    }

    std::lock_guard<std::mutex> lock(index_mu_);
    ByteEngramScorer &scorer = engram_by_ns_[eff_ns];
    for (uint32_t b = 0; b < n_blocks; ++b) {
        scorer.index_block_tokens(b, token_ids + static_cast<size_t>(b) * block_size, block_size);
        if (block_texts && b < block_texts->size() && !(*block_texts)[b].empty()) {
            scorer.index_block_text(b, (*block_texts)[b]);
        }
    }
    if (n_value_blocks > 0u) {
        value_index_by_ns_[eff_ns].set_blocks(block_size, row_dim, n_value_blocks, values);
    }
    return P2_OK;
}

p2_status_t LlamaPhoton2Hook::plan_prefix_restore(
    const Hash128 &namespace_hash,
    const int32_t *prompt_tokens,
    uint32_t n_prompt_tokens,
    const std::string &query_text,
    const int32_t *query_tokens,
    uint32_t n_query_tokens,
    SlotRestoreResult *out_result,
    const QueryValues *query_values
) {
    if (!bridge_.is_open() || !out_result) {
        return P2_ERR_INVALID_ARG;
    }

    *out_result = SlotRestoreResult{};
    const Hash128 eff_ns = effective_namespace_hash(namespace_hash);

    /* 1. Left-aligned radix lookup */
    p2_match_result_t match{};
    const p2_status_t m_st = bridge_.match_prefix(eff_ns, prompt_tokens, n_prompt_tokens, &match);
    if (m_st != P2_OK) {
        return m_st;
    }
    out_result->match = match;
    if (match.node == nullptr || match.matched_tokens == 0u) {
        out_result->hit = false;
        out_result->telemetry.total_input_tokens = n_prompt_tokens;
        out_result->telemetry.uncached_input_tokens = n_prompt_tokens;
        out_result->telemetry.cache_tier = P2_TIER_MISS;
        return P2_OK;
    }

    const uint32_t block_size = bridge_.config().leaf_block_tokens;
    const uint32_t matched_blocks = match.matched_tokens / block_size;

    /* 2. Zero-Python C++17 Byte-Engram evidence discovery + sink + right-neighbor */
    std::vector<uint32_t> full_blocks;
    std::vector<uint32_t> light_blocks;
    std::vector<EngramHit> hits;
    {
        std::lock_guard<std::mutex> lock(index_mu_);
        auto it = engram_by_ns_.find(eff_ns);
        if (it != engram_by_ns_.end()) {
            it->second.select_evidence_blocks(
                query_text,
                query_tokens,
                n_query_tokens,
                matched_blocks,
                cfg_.retrieval,
                &full_blocks,
                &light_blocks,
                &hits);
        } else if (cfg_.retrieval.pin_sink_block && matched_blocks > 0u) {
            full_blocks = {0u};
            light_blocks = {0u};
        }

        /* 2b. Blocks picked by value similarity, added with their right neighbours */
        const auto vit = value_index_by_ns_.find(eff_ns);
        if (query_values && cfg_.retrieval.value_top_k > 0u && vit != value_index_by_ns_.end()) {
            const std::vector<double> scores = vit->second.score_blocks(*query_values, matched_blocks);
            std::vector<uint32_t> order;
            for (uint32_t b = 0; b < scores.size(); ++b) {
                /* the pinned sink block is restored anyway */
                if (scores[b] > 0.0 && !(b == 0u && cfg_.retrieval.pin_sink_block)) {
                    order.push_back(b);
                }
            }
            std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
                if (scores[a] != scores[b]) return scores[a] > scores[b];
                return a < b;
            });
            if (order.size() > cfg_.retrieval.value_top_k) {
                order.resize(cfg_.retrieval.value_top_k);
            }
            std::set<uint32_t> full_set(full_blocks.begin(), full_blocks.end());
            for (uint32_t b : order) {
                EngramHit h{};
                h.block_index = b;
                h.score = scores[b];
                h.stage1_score = scores[b];
                out_result->value_hits.push_back(h);
                full_set.insert(b);
                if (cfg_.retrieval.expand_right_neighbor && b + 1u < matched_blocks) {
                    full_set.insert(b + 1u);
                }
            }
            full_blocks.assign(full_set.begin(), full_set.end());
            /* the light tier gets the best value hit if no block was picked by shared terms */
            const size_t n_sink = (cfg_.retrieval.pin_sink_block && matched_blocks > 0u) ? 1u : 0u;
            if (!order.empty() && light_blocks.size() <= n_sink) {
                std::set<uint32_t> light_set(light_blocks.begin(), light_blocks.end());
                light_set.insert(order[0]);
                light_blocks.assign(light_set.begin(), light_set.end());
            }
        }
    }

    /* 3. Layer-Selective Retrieval Tiering schedule */
    const uint32_t n_layers = cfg_.shape.n_layers;
    std::vector<std::vector<uint32_t>> per_layer_promote(n_layers);
    for (uint32_t l = 0; l < n_layers; ++l) {
        per_layer_promote[l] = is_critical_layer(l) ? full_blocks : light_blocks;
    }

    /* 4. Fork-on-Query tiered restore (single NVMe pass + exact per-layer inclusion-exclusion) */
    RestoredAttentionContext restored{};
    const p2_status_t r_st = bridge_.fork_and_restore_tiered(
        eff_ns,
        prompt_tokens,
        n_prompt_tokens,
        per_layer_promote,
        &restored,
        cfg_.kv_dtype);
    if (r_st != P2_OK) {
        return r_st;
    }
    if (restored.match.node == nullptr || restored.layers.size() != n_layers) {
        /* The prefix was evicted between the two lookups: report a miss */
        out_result->hit = false;
        out_result->match = restored.match;
        out_result->telemetry = restored.telemetry;
        return P2_OK;
    }

    out_result->per_layer_kv_slots.resize(n_layers, 0u);
    out_result->per_layer_conserved_mass.resize(n_layers, 0.0);

    uint64_t total_slots_used = 0u;
    uint32_t max_layer_slots = 0u;

    for (uint32_t l = 0; l < n_layers; ++l) {
        const LayerRestoredKv &layer_kv = restored.layers[l];

        double layer_mass = static_cast<double>(layer_kv.n_promoted_tokens);
        for (const SemigroupSlot &slot : layer_kv.background_slots) {
            layer_mass += static_cast<double>(slot.mass);
        }

        out_result->per_layer_kv_slots[l] = layer_kv.total_kv_slots;
        out_result->per_layer_conserved_mass[l] = layer_mass;
        total_slots_used += layer_kv.total_kv_slots;
        max_layer_slots = std::max(max_layer_slots, layer_kv.total_kv_slots);
    }

    const uint64_t uniform_full = static_cast<uint64_t>(max_layer_slots) * n_layers;
    out_result->hit = true;
    out_result->match = restored.match;
    out_result->telemetry = restored.telemetry;
    out_result->evidence_hits = std::move(hits);
    out_result->full_promoted_blocks = std::move(full_blocks);
    out_result->light_promoted_blocks = std::move(light_blocks);
    out_result->total_kv_slots_used = total_slots_used;
    out_result->uniform_full_kv_slots = uniform_full;
    out_result->kv_slot_reduction_ratio =
        (uniform_full > 0u)
            ? (1.0 - static_cast<double>(total_slots_used) / static_cast<double>(uniform_full))
            : 0.0;
    out_result->restored_ctx = std::move(restored);
    return P2_OK;
}

p2_status_t LlamaPhoton2Hook::restored_cell_layout(
    const SlotRestoreResult &result,
    const int32_t *prompt_tokens,
    uint32_t n_prompt_tokens,
    std::vector<RestoredCell> *out_cells
) const {
    if (!out_cells || !prompt_tokens || !result.hit || result.restored_ctx.layers.empty()) {
        return P2_ERR_INVALID_ARG;
    }
    out_cells->clear();

    const uint32_t block_size = bridge_.config().leaf_block_tokens;
    const uint32_t matched_tokens = result.match.matched_tokens;
    if (block_size == 0u || matched_tokens == 0u || matched_tokens > n_prompt_tokens ||
        (matched_tokens % block_size) != 0u) {
        return P2_ERR_INVALID_ARG;
    }

    /* One set of cells serves all layers, so they have to restore the same slots */
    const LayerRestoredKv &ref = result.restored_ctx.layers.front();
    for (const LayerRestoredKv &layer_kv : result.restored_ctx.layers) {
        if (layer_kv.n_background_slots != ref.n_background_slots ||
            layer_kv.promoted_block_indices != ref.promoted_block_indices ||
            layer_kv.background_slots.size() != ref.background_slots.size()) {
            return P2_ERR_INVALID_ARG;
        }
        for (size_t s = 0; s < ref.background_slots.size(); ++s) {
            if (layer_kv.background_slots[s].block_indices != ref.background_slots[s].block_indices) {
                return P2_ERR_INVALID_ARG;
            }
        }
    }
    if (ref.attn_log_mass_bias.size() != ref.total_kv_slots ||
        ref.background_slots.size() != ref.n_background_slots) {
        return P2_ERR_INTEGRITY;
    }

    out_cells->reserve(ref.total_kv_slots);
    uint64_t covered_tokens = 0u;
    int64_t max_pos = -1;

    /* Pooled background slots: the last position of the highest block they stand for */
    for (uint32_t s = 0; s < ref.n_background_slots; ++s) {
        const SemigroupSlot &slot = ref.background_slots[s];
        if (slot.block_indices.empty()) {
            return P2_ERR_INTEGRITY;
        }
        const uint32_t last_block =
            *std::max_element(slot.block_indices.begin(), slot.block_indices.end());
        const uint64_t end_token = (static_cast<uint64_t>(last_block) + 1u) * block_size;
        if (end_token > matched_tokens) {
            return P2_ERR_INTEGRITY;
        }
        RestoredCell cell{};
        cell.pos = static_cast<int32_t>(end_token - 1u);
        cell.token = -1;
        cell.log_mass_bias = ref.attn_log_mass_bias[s];
        cell.n_tokens = static_cast<uint32_t>(slot.block_indices.size()) * block_size;
        covered_tokens += cell.n_tokens;
        max_pos = std::max<int64_t>(max_pos, cell.pos);
        out_cells->push_back(cell);
    }

    /* Promoted raw tokens: the position they were captured at */
    for (uint32_t blk : ref.promoted_block_indices) {
        const uint64_t start_token = static_cast<uint64_t>(blk) * block_size;
        if (start_token + block_size > matched_tokens) {
            return P2_ERR_INTEGRITY;
        }
        for (uint32_t t = 0; t < block_size; ++t) {
            RestoredCell cell{};
            cell.pos = static_cast<int32_t>(start_token + t);
            cell.token = prompt_tokens[start_token + t];
            cell.log_mass_bias = 0.0f;
            cell.n_tokens = 1u;
            max_pos = std::max<int64_t>(max_pos, cell.pos);
            out_cells->push_back(cell);
        }
        covered_tokens += block_size;
    }

    /* Every matched token is in exactly one cell, and the prefix ends at matched_tokens - 1 */
    if (out_cells->size() != ref.total_kv_slots || covered_tokens != matched_tokens ||
        max_pos != static_cast<int64_t>(matched_tokens) - 1) {
        out_cells->clear();
        return P2_ERR_INTEGRITY;
    }
    return P2_OK;
}

p2_status_t LlamaPhoton2Hook::write_restored_kv(
    const SlotRestoreResult &result,
    const std::vector<GgmlTensorView> &k_tensors_per_layer,
    const std::vector<GgmlTensorView> &v_tensors_per_layer,
    uint32_t dst_cell_offset,
    uint32_t stream_idx
) const {
    const uint32_t n_layers = cfg_.shape.n_layers;
    if (!result.hit || result.restored_ctx.layers.size() != n_layers ||
        k_tensors_per_layer.size() != n_layers || v_tensors_per_layer.size() != n_layers) {
        return P2_ERR_INVALID_ARG;
    }

    for (uint32_t l = 0; l < n_layers; ++l) {
        const LayerRestoredKv &layer_kv = result.restored_ctx.layers[l];
        const p2_status_t kw_st = ggml_write_kv_slots(
            k_tensors_per_layer[l],
            cfg_.shape.n_heads_kv,
            cfg_.shape.head_dim,
            dst_cell_offset,
            layer_kv.total_kv_slots,
            stream_idx,
            cfg_.k_layout,
            layer_kv.k_fp32.data());
        if (kw_st != P2_OK) {
            return kw_st;
        }
        const p2_status_t vw_st = ggml_write_kv_slots(
            v_tensors_per_layer[l],
            cfg_.shape.n_heads_kv,
            cfg_.shape.head_dim,
            dst_cell_offset,
            layer_kv.total_kv_slots,
            stream_idx,
            cfg_.v_layout,
            layer_kv.v_fp32.data());
        if (vw_st != P2_OK) {
            return vw_st;
        }
    }
    return P2_OK;
}

p2_status_t LlamaPhoton2Hook::restore_prefix_for_slot(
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
    const QueryValues *query_values
) {
    if (!bridge_.is_open() || !out_result ||
        k_tensors_per_layer.size() != cfg_.shape.n_layers ||
        v_tensors_per_layer.size() != cfg_.shape.n_layers) {
        return P2_ERR_INVALID_ARG;
    }

    /* 1-3. Radix match, evidence discovery and tiered restore into host buffers */
    const p2_status_t p_st = plan_prefix_restore(
        namespace_hash, prompt_tokens, n_prompt_tokens,
        query_text, query_tokens, n_query_tokens, out_result, query_values);
    if (p_st != P2_OK || !out_result->hit) {
        return p_st;
    }

    /* 4. Write restored Semigroup background + promoted raw KV into strided GGML tensors */
    const p2_status_t w_st = write_restored_kv(
        *out_result, k_tensors_per_layer, v_tensors_per_layer, dst_cell_offset, stream_idx);
    if (w_st != P2_OK) {
        out_result->hit = false;
        return w_st;
    }

    /* 5. Register per-slot `log(m)` bias table for `inject_kq_mask_bias` */
    ActiveSlotBias slot_bias{};
    slot_bias.cell_offset = dst_cell_offset;
    slot_bias.bias_per_layer.reserve(cfg_.shape.n_layers);
    for (const LayerRestoredKv &layer_kv : out_result->restored_ctx.layers) {
        slot_bias.bias_per_layer.push_back(layer_kv.attn_log_mass_bias);
    }
    {
        std::lock_guard<std::mutex> lock(slot_mu_);
        active_slot_biases_[seq_id] = std::move(slot_bias);
    }
    return P2_OK;
}

p2_status_t LlamaPhoton2Hook::inject_kq_mask_bias(
    int32_t seq_id,
    uint32_t layer_idx,
    const GgmlTensorView &kq_mask,
    uint32_t n_queries,
    uint32_t query_row_offset
) const {
    uint32_t cell_offset = 0u;
    std::vector<float> bias_copy;
    {
        std::lock_guard<std::mutex> lock(slot_mu_);
        auto it = active_slot_biases_.find(seq_id);
        if (it == active_slot_biases_.end()) {
            return P2_OK; /* No active Photon2 prefix for this sequence */
        }
        if (layer_idx >= it->second.bias_per_layer.size()) {
            return P2_ERR_INVALID_ARG;
        }
        cell_offset = it->second.cell_offset;
        bias_copy = it->second.bias_per_layer[layer_idx];
    }
    return apply_kq_mask_log_mass_bias(
        kq_mask, n_queries, cell_offset, bias_copy, query_row_offset);
}

uint32_t LlamaPhoton2Hook::active_slot_kv_count(int32_t seq_id, uint32_t layer_idx) const {
    std::lock_guard<std::mutex> lock(slot_mu_);
    auto it = active_slot_biases_.find(seq_id);
    if (it == active_slot_biases_.end() || layer_idx >= it->second.bias_per_layer.size()) {
        return 0u;
    }
    return static_cast<uint32_t>(it->second.bias_per_layer[layer_idx].size());
}

void LlamaPhoton2Hook::release_slot(int32_t seq_id) {
    std::lock_guard<std::mutex> lock(slot_mu_);
    active_slot_biases_.erase(seq_id);
}

}  // namespace photon2
