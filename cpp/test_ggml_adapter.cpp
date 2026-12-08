/*
 * Copyright 2026 photon2 Contributors
 * Licensed under the Apache License, Version 2.0 (Apache-2.0)
 *
 * Standalone zero-dependency C++17 verification suite for the IPC-PHOTON v1
 * llama.cpp / GGML ABI bridge (`photon2_ggml_adapter.hpp/.cpp` + `photon2_core.c`).
 *
 * Test coverage:
 *   1. Left-aligned radix prefix matching & trailing recompute window enforcement
 *   2. GGML FP16 -> k8v4 NVMe spill -> reload -> dequantize parity (K > 0.9999, V > 0.995)
 *   3. Pre-RoPE order-independent document block reuse at shifted positions (cosine > 0.9999)
 *   4. Semigroup compaction, merge, Zero-Breaker audit (0 violations), and exact
 *      inclusion-exclusion residual subtraction
 *   5. Concurrent multi-threaded p2_scratchpad_fork + p2_scratchpad_promote_k8v4 +
 *      p2_scratchpad_release safety across 4 threads
 */

#include "photon2_ggml_adapter.hpp"

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace {

int g_failures = 0;

#define CHECK_TRUE(cond, msg)                                                           \
    do {                                                                                \
        if (!(cond)) {                                                                  \
            std::cerr << "[FAIL] " << __func__ << ":" << __LINE__ << " (" << (msg)      \
                      << ")\n";                                                         \
            ++g_failures;                                                               \
            return false;                                                               \
        }                                                                               \
    } while (0)

struct TempDirGuard {
    std::filesystem::path path;

    explicit TempDirGuard(const std::string &tag) {
        std::random_device rd;
        std::ostringstream oss;
        oss << "photon2_cpp_test_" << tag << "_" << std::hex << rd() << "_" << rd();
        path = std::filesystem::temp_directory_path() / oss.str();
        std::filesystem::create_directories(path);
    }

    ~TempDirGuard() {
        std::error_code ec;
        std::filesystem::remove_all(path, ec);
    }
};

double cosine_similarity(const std::vector<float> &a, const std::vector<float> &b) {
    if (a.size() != b.size() || a.empty()) return 0.0;
    double dot = 0.0;
    double na = 0.0;
    double nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double x = static_cast<double>(a[i]);
        const double y = static_cast<double>(b[i]);
        dot += x * y;
        na += x * x;
        nb += y * y;
    }
    const double denom = std::sqrt(na) * std::sqrt(nb);
    return (denom > 1e-12) ? (dot / denom) : 0.0;
}

std::vector<float> make_synthetic_tensor(size_t count, uint32_t seed, float scale = 1.0f) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(0.0f, scale);
    std::vector<float> out(count);
    for (size_t i = 0; i < count; ++i) {
        out[i] = dist(rng);
    }
    return out;
}

std::vector<int32_t> make_token_sequence(uint32_t n_tokens, int32_t base_id = 1000) {
    std::vector<int32_t> tokens(n_tokens);
    for (uint32_t i = 0; i < n_tokens; ++i) {
        tokens[i] = base_id + static_cast<int32_t>(i);
    }
    return tokens;
}

/* ---------- Test 1: Left-Aligned Radix Prefix Matching & Trailing Window ---------- */

bool test_radix_matching_and_trailing_window() {
    TempDirGuard tmp("radix");
    const std::string ssd_dir = tmp.path.string();

    p2_cache_config_t cfg = photon2::default_cache_config();
    cfg.min_prefix_tokens = 64u;
    cfg.trailing_window = 64u;
    cfg.leaf_block_tokens = 32u;
    cfg.super_block_tokens = 128u;
    cfg.k8v4_group_size = 32u;
    cfg.rope_layout = P2_ROPE_POST;
    cfg.ssd_cache_dir = ssd_dir.c_str();

    photon2::GgmlModelShape shape{2u, 4u, 64u, 10000.0f};
    photon2::GgmlKvBridge bridge(cfg, shape);
    CHECK_TRUE(bridge.is_open(), "bridge should open cleanly");

    const photon2::Hash128 ns = photon2::make_namespace_hash("llama3-8b-q4", "zone1:thinking=off");
    const photon2::Hash128 ns_other =
        photon2::make_namespace_hash("llama3-8b-q4", "zone1:thinking=high");

    /* Commit a 256-token left-aligned prefix (8 leaf blocks of 32 tokens, 2 layers) */
    const uint32_t n_prefix = 256u;
    const uint32_t n_blocks = n_prefix / cfg.leaf_block_tokens;
    const auto prefix_tokens = make_token_sequence(n_prefix, 10000);
    const size_t block_elems =
        static_cast<size_t>(shape.n_heads_kv) * cfg.leaf_block_tokens * shape.head_dim;

    for (uint32_t b = 0; b < n_blocks; ++b) {
        for (uint32_t l = 0; l < shape.n_layers; ++l) {
            auto k = make_synthetic_tensor(block_elems, 100u + b * 17u + l * 3u);
            auto v = make_synthetic_tensor(block_elems, 500u + b * 19u + l * 5u);
            CHECK_TRUE(bridge.capture_ggml_block(l, b, k.data(), v.data(),
                                                 cfg.leaf_block_tokens) == P2_OK,
                       "capture_ggml_block failed");
        }
    }
    const p2_radix_node_t *tip = nullptr;
    CHECK_TRUE(bridge.commit_prefix(ns, prefix_tokens, &tip) == P2_OK, "commit_prefix failed");
    CHECK_TRUE(tip != nullptr, "expected non-null committed tip node");

    /* Case A: 300-token follow-up sharing all 256 tokens -> max_cacheable = 300 - 64 = 236
       Left-aligned floor to multiple of 32 -> 224 matched, 76 recomputed, milestone = 128. */
    auto query_300 = prefix_tokens;
    for (uint32_t i = 0; i < 44u; ++i) {
        query_300.push_back(90000 + static_cast<int32_t>(i));
    }
    p2_match_result_t m{};
    CHECK_TRUE(bridge.match_prefix(ns, query_300, &m) == P2_OK, "match_prefix(300) failed");
    CHECK_TRUE(m.node != nullptr, "expected radix hit on 300-token follow-up");
    CHECK_TRUE(m.matched_tokens == 224u, "expected left-aligned snap-back to 224 tokens");
    CHECK_TRUE(m.recompute_tokens == 76u, "expected 76 trailing recompute tokens");
    CHECK_TRUE(m.milestone_offset == 128u, "expected nearest superblock milestone at 128");
    CHECK_TRUE(m.tier == P2_TIER_VRAM, "expected hot Tier 0 VRAM hit");

    /* Case B: Exact 256-token query -> trailing window snaps back to 192 matched, 64 recomputed */
    CHECK_TRUE(bridge.match_prefix(ns, prefix_tokens, &m) == P2_OK, "match_prefix(256) failed");
    CHECK_TRUE(m.matched_tokens == 192u, "expected trailing window enforcement to 192");
    CHECK_TRUE(m.recompute_tokens == 64u, "expected 64 trailing tokens");

    /* Case C: Mid-prefix divergence at token 96 (block 3) -> stops strictly at 96 tokens */
    auto query_div = query_300;
    query_div[96] = -424242;
    CHECK_TRUE(bridge.match_prefix(ns, query_div, &m) == P2_OK, "match_prefix(div) failed");
    CHECK_TRUE(m.matched_tokens == 96u, "expected exact prefix match stop at 96");
    CHECK_TRUE(m.recompute_tokens == 204u, "expected 204 recompute tokens on divergence");

    /* Case D: Below min_prefix_tokens floor (divergence at token 32 -> only 32 < 64) -> MISS */
    auto query_floor = query_300;
    query_floor[32] = -999999;
    CHECK_TRUE(bridge.match_prefix(ns, query_floor, &m) == P2_OK, "match_prefix(floor) failed");
    CHECK_TRUE(m.node == nullptr && m.tier == P2_TIER_MISS, "below floor must be MISS");
    CHECK_TRUE(m.matched_tokens == 0u && m.recompute_tokens == 300u, "miss recomputes all");

    /* Case E: Short prompt <= trailing_window -> MISS */
    auto query_short = make_token_sequence(64u, 10000);
    CHECK_TRUE(bridge.match_prefix(ns, query_short, &m) == P2_OK, "match_prefix(short) failed");
    CHECK_TRUE(m.node == nullptr && m.tier == P2_TIER_MISS, "prompt <= trailing_window must MISS");

    /* Case F: Namespace isolation (Zone 1 config change invalidates 100% of prefix) */
    CHECK_TRUE(bridge.match_prefix(ns_other, query_300, &m) == P2_OK, "match_prefix(ns2) failed");
    CHECK_TRUE(m.node == nullptr && m.tier == P2_TIER_MISS, "different namespace must MISS");

    std::cout << "[PASS] Test 1: Left-aligned radix match & trailing window "
              << "(300 tok -> 224 cached / 76 recompute, milestone=128, ns-isolated)\n";
    return true;
}

/* ---------- Test 2: GGML FP16 -> k8v4 NVMe Spill -> Reload -> Parity ---------- */

bool test_ggml_fp16_k8v4_nvme_roundtrip() {
    TempDirGuard tmp("nvme_fp16");
    const std::string ssd_dir = tmp.path.string();

    p2_cache_config_t cfg = photon2::default_cache_config();
    cfg.min_prefix_tokens = 32u;
    cfg.trailing_window = 0u;
    cfg.leaf_block_tokens = 32u;
    cfg.super_block_tokens = 128u;
    cfg.k8v4_group_size = 32u;
    cfg.rope_layout = P2_ROPE_POST;
    cfg.ssd_cache_dir = ssd_dir.c_str();

    /* Exercise authenticated encryption at rest as well as plaintext round-trip */
    const uint8_t enc_key[32] = {
        0x10, 0x21, 0x32, 0x43, 0x54, 0x65, 0x76, 0x87,
        0x98, 0xA9, 0xBA, 0xCB, 0xDC, 0xED, 0xFE, 0x0F,
        0x01, 0x23, 0x45, 0x67, 0x89, 0xAB, 0xCD, 0xEF,
        0xFE, 0xDC, 0xBA, 0x98, 0x76, 0x54, 0x32, 0x10,
    };
    cfg.enable_ssd_encryption = 1u;
    cfg.encryption_key = enc_key;

    photon2::GgmlModelShape shape{2u, 4u, 64u, 10000.0f};
    photon2::GgmlKvBridge bridge(cfg, shape);
    CHECK_TRUE(bridge.is_open(), "encrypted NVMe bridge should open cleanly");

    const photon2::Hash128 ns = photon2::make_namespace_hash("qwen2.5-7b-f16", "default");
    const uint32_t n_blocks = 4u;
    const uint32_t n_tokens = n_blocks * cfg.leaf_block_tokens;
    const auto tokens = make_token_sequence(n_tokens, 2000);
    const size_t block_elems =
        static_cast<size_t>(shape.n_heads_kv) * cfg.leaf_block_tokens * shape.head_dim;

    /* Store original FP16-rounded ground truth for block 2 across both layers */
    std::vector<std::vector<float>> orig_k_b2(shape.n_layers);
    std::vector<std::vector<float>> orig_v_b2(shape.n_layers);

    for (uint32_t b = 0; b < n_blocks; ++b) {
        for (uint32_t l = 0; l < shape.n_layers; ++l) {
            auto k_f32 = make_synthetic_tensor(block_elems, 1000u + b * 31u + l * 7u, 1.5f);
            auto v_f32 = make_synthetic_tensor(block_elems, 2000u + b * 37u + l * 11u, 1.2f);
            std::vector<uint16_t> k_f16(block_elems);
            std::vector<uint16_t> v_f16(block_elems);
            photon2::fp32_to_fp16_buffer(k_f32.data(), k_f16.data(), block_elems);
            photon2::fp32_to_fp16_buffer(v_f32.data(), v_f16.data(), block_elems);

            if (b == 2u) {
                orig_k_b2[l].resize(block_elems);
                orig_v_b2[l].resize(block_elems);
                photon2::fp16_to_fp32_buffer(k_f16.data(), orig_k_b2[l].data(), block_elems);
                photon2::fp16_to_fp32_buffer(v_f16.data(), orig_v_b2[l].data(), block_elems);
            }

            /* Capture directly from GGML_TYPE_F16 buffers! */
            CHECK_TRUE(bridge.capture_ggml_block(l, b, k_f16.data(), v_f16.data(),
                                                 cfg.leaf_block_tokens) == P2_OK,
                       "capture_ggml_block(F16) failed");
        }
    }

    CHECK_TRUE(bridge.commit_prefix(ns, tokens) == P2_OK, "commit_prefix failed");
    const auto st_after_commit = bridge.stats();
    CHECK_TRUE(st_after_commit.ssd_writes == n_blocks, "expected 4 NVMe .pk8v4 writes");

    /* Verify .pk8v4 files exist on disk */
    size_t pk8v4_count = 0u;
    std::filesystem::path sample_file;
    for (const auto &entry : std::filesystem::recursive_directory_iterator(tmp.path)) {
        if (entry.is_regular_file() && entry.path().extension() == ".pk8v4") {
            ++pk8v4_count;
            sample_file = entry.path();
        }
    }
    CHECK_TRUE(pk8v4_count == n_blocks, "expected 4 .pk8v4 files spilled on disk");

    /* Fork + promote block 2 from NVMe, requesting GGML_TYPE_F16 output buffers */
    photon2::RestoredAttentionContext ctx{};
    CHECK_TRUE(bridge.fork_and_restore(ns, tokens.data(), n_tokens, {2u}, &ctx,
                                       photon2::GgmlKvDtype::F16) == P2_OK,
               "fork_and_restore(F16) failed");
    CHECK_TRUE(bridge.stats().ssd_reads == 1u, "expected 1 NVMe .pk8v4 read on promote");
    CHECK_TRUE(ctx.layers.size() == shape.n_layers, "expected all layers materialized");
    CHECK_TRUE(std::fabs(ctx.total_mass_conserved - static_cast<double>(n_tokens)) < 1e-4,
               "expected exact mass conservation across background + promoted raw");

    double min_k_cos = 1.0;
    double min_v_cos = 1.0;
    for (uint32_t l = 0; l < shape.n_layers; ++l) {
        const auto &layer = ctx.layers[l];
        CHECK_TRUE(layer.n_background_slots == 1u, "expected 1 residual superblock slot");
        CHECK_TRUE(layer.n_promoted_tokens == cfg.leaf_block_tokens, "expected 32 raw tokens");
        CHECK_TRUE(layer.total_kv_slots == 33u, "expected 1 bg + 32 raw = 33 slots");
        CHECK_TRUE(layer.k_fp16.size() == layer.k_fp32.size(), "FP16 output should be populated");
        CHECK_TRUE(std::fabs(layer.attn_log_mass_bias[0] - std::log(96.0f)) < 1e-5f,
                   "background slot bias should equal log(96)");
        CHECK_TRUE(layer.attn_log_mass_bias[1] == 0.0f, "raw token bias must be 0.0");

        /* Extract restored raw tokens (slots 1..32) from the FP16 output buffer */
        std::vector<float> restored_k(block_elems);
        std::vector<float> restored_v(block_elems);
        for (uint32_t h = 0; h < shape.n_heads_kv; ++h) {
            for (uint32_t t = 0; t < cfg.leaf_block_tokens; ++t) {
                for (uint32_t d = 0; d < shape.head_dim; ++d) {
                    const size_t src_idx =
                        (static_cast<size_t>(h) * layer.total_kv_slots + (1u + t)) * shape.head_dim + d;
                    const size_t dst_idx =
                        (static_cast<size_t>(h) * cfg.leaf_block_tokens + t) * shape.head_dim + d;
                    restored_k[dst_idx] = photon2::fp16_to_fp32(layer.k_fp16[src_idx]);
                    restored_v[dst_idx] = photon2::fp16_to_fp32(layer.v_fp16[src_idx]);
                }
            }
        }
        const double k_cos = cosine_similarity(orig_k_b2[l], restored_k);
        const double v_cos = cosine_similarity(orig_v_b2[l], restored_v);
        min_k_cos = std::min(min_k_cos, k_cos);
        min_v_cos = std::min(min_v_cos, v_cos);
        CHECK_TRUE(k_cos > 0.9999, "K cosine similarity must exceed 0.9999");
        CHECK_TRUE(v_cos > 0.995, "V cosine similarity must exceed 0.995");
    }

    /* Verify tamper detection on `.pk8v4` file returns P2_ERR_INTEGRITY */
    {
        std::fstream fs(sample_file, std::ios::in | std::ios::out | std::ios::binary);
        CHECK_TRUE(fs.is_open(), "could not open .pk8v4 for tamper test");
        fs.seekg(-1, std::ios::end);
        char byte = 0;
        fs.read(&byte, 1);
        byte ^= 0x5A;
        fs.seekp(-1, std::ios::end);
        fs.write(&byte, 1);
        fs.close();

        std::vector<photon2::K8V4LayerBlock> tampered;
        CHECK_TRUE(photon2::load_pk8v4_file(sample_file.string(), &tampered, enc_key) ==
                       P2_ERR_INTEGRITY,
                   "tampered .pk8v4 file must fail integrity check");
    }

    std::cout << std::fixed << std::setprecision(6)
              << "[PASS] Test 2: GGML FP16 -> k8v4 NVMe spill/reload parity "
              << "(K_cos=" << min_k_cos << " > 0.9999, V_cos=" << min_v_cos
              << " > 0.995, tamper-checked)\n";
    return true;
}

/* ---------- Test 3: Pre-RoPE Order-Independent Reuse at Shifted Positions ---------- */

bool test_pre_rope_order_independent_reuse() {
    TempDirGuard tmp("prerope");
    const std::string ssd_dir = tmp.path.string();

    p2_cache_config_t cfg = photon2::default_cache_config();
    cfg.min_prefix_tokens = 32u;
    cfg.trailing_window = 0u;
    cfg.leaf_block_tokens = 32u;
    cfg.super_block_tokens = 64u;
    cfg.k8v4_group_size = 32u;
    cfg.rope_layout = P2_ROPE_PRE;
    cfg.ssd_cache_dir = ssd_dir.c_str();

    photon2::GgmlModelShape shape{1u, 4u, 64u, 10000.0f};
    photon2::GgmlKvBridge bridge(cfg, shape);
    CHECK_TRUE(bridge.is_open(), "Pre-RoPE bridge should open cleanly");

    const photon2::Hash128 ns = photon2::make_namespace_hash("doc-reuse-model", "prerope");
    const uint32_t block_len = cfg.leaf_block_tokens;
    const size_t block_elems = static_cast<size_t>(shape.n_heads_kv) * block_len * shape.head_dim;

    const auto doc_a_tokens = make_token_sequence(block_len, 100);
    const auto doc_b_tokens = make_token_sequence(block_len, 500);
    std::vector<int32_t> combined_tokens = doc_a_tokens;
    combined_tokens.insert(combined_tokens.end(), doc_b_tokens.begin(), doc_b_tokens.end());

    const auto k_doc_a_pre = make_synthetic_tensor(block_elems, 301u, 1.0f);
    const auto v_doc_a = make_synthetic_tensor(block_elems, 302u, 1.0f);
    const auto k_doc_b_pre = make_synthetic_tensor(block_elems, 401u, 1.0f);
    const auto v_doc_b = make_synthetic_tensor(block_elems, 402u, 1.0f);

    CHECK_TRUE(bridge.capture_ggml_block(0u, 0u, k_doc_a_pre.data(), v_doc_a.data(), block_len) ==
                   P2_OK,
               "capture doc A failed");
    CHECK_TRUE(bridge.capture_ggml_block(0u, 1u, k_doc_b_pre.data(), v_doc_b.data(), block_len) ==
                   P2_OK,
               "capture doc B failed");
    CHECK_TRUE(bridge.commit_prefix(ns, combined_tokens) == P2_OK, "commit Pre-RoPE failed");

    /* Reuse Doc B (originally at pos 32..63) at a completely new shifted offset 384..415! */
    const uint32_t shifted_pos_b = 384u;
    std::vector<float> reused_k_b, reused_v_b;
    CHECK_TRUE(bridge.reuse_pre_rope_block(0u, doc_b_tokens.data(), block_len, shifted_pos_b,
                                           &reused_k_b, &reused_v_b) == P2_OK,
               "reuse_pre_rope_block failed");

    /* Compute exact analytical reference: apply RoPE directly at shifted_pos_b */
    std::vector<float> ref_k_b = k_doc_b_pre;
    CHECK_TRUE(p2_apply_rope_inplace(ref_k_b.data(), shape.n_heads_kv, block_len, shape.head_dim,
                                     static_cast<int32_t>(shifted_pos_b), shape.rope_theta) == P2_OK,
               "reference RoPE failed");

    const double cos_shifted = cosine_similarity(ref_k_b, reused_k_b);
    const double cos_unrotated = cosine_similarity(k_doc_b_pre, reused_k_b);
    CHECK_TRUE(cos_shifted > 0.9999, "Pre-RoPE shifted reuse K cosine must exceed 0.9999");
    CHECK_TRUE(cos_unrotated < 0.95, "shifted RoPE keys should differ from unrotated Pre-RoPE keys");

    /* Also test shifted Pre-RoPE promotion via C ABI `p2_scratchpad_promote_k8v4`! */
    p2_match_result_t m{};
    CHECK_TRUE(bridge.match_prefix(ns, combined_tokens, &m) == P2_OK && m.node != nullptr,
               "match_prefix failed");
    p2_scratchpad_t *sp = nullptr;
    CHECK_TRUE(p2_scratchpad_fork(bridge.raw_cache(), m.node, &sp) == P2_OK,
               "p2_scratchpad_fork failed");
    const uint32_t blk_a = 0u;
    const uint32_t shifted_pos_a = 512u;
    CHECK_TRUE(p2_scratchpad_promote_k8v4(sp, &blk_a, 1u, shifted_pos_a) == P2_OK,
               "p2_scratchpad_promote_k8v4 shifted failed");

    std::vector<photon2::LayerRestoredKv> layers;
    CHECK_TRUE(photon2::scratchpad_materialize_layers(sp, photon2::GgmlKvDtype::F32, &layers) ==
                   P2_OK,
               "materialize failed");
    p2_scratchpad_release(sp);

    std::vector<float> promoted_k_a(block_elems);
    const auto &l0 = layers[0];
    for (uint32_t h = 0; h < shape.n_heads_kv; ++h) {
        for (uint32_t t = 0; t < block_len; ++t) {
            const float *src = l0.k_fp32.data() +
                               (static_cast<size_t>(h) * l0.total_kv_slots +
                                (l0.n_background_slots + t)) *
                                   shape.head_dim;
            float *dst = promoted_k_a.data() +
                         (static_cast<size_t>(h) * block_len + t) * shape.head_dim;
            std::copy(src, src + shape.head_dim, dst);
        }
    }
    std::vector<float> ref_k_a = k_doc_a_pre;
    CHECK_TRUE(p2_apply_rope_inplace(ref_k_a.data(), shape.n_heads_kv, block_len, shape.head_dim,
                                     static_cast<int32_t>(shifted_pos_a), shape.rope_theta) == P2_OK,
               "reference RoPE A failed");
    const double cos_a = cosine_similarity(ref_k_a, promoted_k_a);
    CHECK_TRUE(cos_a > 0.9999, "C ABI shifted Pre-RoPE promotion K cosine must exceed 0.9999");

    std::cout << std::fixed << std::setprecision(6)
              << "[PASS] Test 3: Pre-RoPE order-independent reuse "
              << "(content-reuse@384 K_cos=" << cos_shifted
              << ", scratchpad-promote@512 K_cos=" << cos_a << " > 0.9999)\n";
    return true;
}

/* ---------- Test 4: Semigroup, Zero-Breaker Audit & Inclusion-Exclusion ---------- */

bool test_semigroup_zero_breaker_and_inclusion_exclusion() {
    const uint32_t h_kv = 4u;
    const uint32_t blk_t = 32u;
    const uint32_t n_blocks = 4u;
    const uint32_t total_t = blk_t * n_blocks;
    const uint32_t d = 64u;
    const uint32_t n_queries = 256u;
    const size_t blk_elems = static_cast<size_t>(h_kv) * blk_t * d;

    std::vector<std::vector<float>> raw_k(n_blocks);
    std::vector<std::vector<float>> raw_v(n_blocks);
    std::vector<photon2::SemigroupSlot> leaves(n_blocks);

    for (uint32_t b = 0; b < n_blocks; ++b) {
        raw_k[b] = make_synthetic_tensor(blk_elems, 700u + b * 23u, 1.3f);
        raw_v[b] = make_synthetic_tensor(blk_elems, 800u + b * 29u, 1.1f);
        CHECK_TRUE(photon2::semigroup_compact_layer(raw_k[b].data(), raw_v[b].data(), h_kv, blk_t,
                                                    d, b, &leaves[b]) == P2_OK,
                   "semigroup_compact_layer failed");
        CHECK_TRUE(std::fabs(leaves[b].mass - static_cast<float>(blk_t)) < 1e-6f,
                   "leaf mass must equal block token count");
    }

    /* Fold all 4 leaves into one parent superblock via associative p2_semigroup_merge */
    photon2::SemigroupSlot super = leaves[0];
    for (uint32_t b = 1; b < n_blocks; ++b) {
        photon2::SemigroupSlot next{};
        CHECK_TRUE(photon2::semigroup_merge_slots(super, leaves[b], &next) == P2_OK,
                   "semigroup_merge_slots failed");
        super = std::move(next);
    }
    CHECK_TRUE(std::fabs(super.mass - static_cast<float>(total_t)) < 1e-5f,
               "superblock mass must equal 128");
    CHECK_TRUE(std::fabs(super.log_mass_bias - std::log(static_cast<float>(total_t))) < 1e-5f,
               "superblock log_mass_bias must equal log(128)");

    /* Concatenate all 128 raw keys in [h_kv, total_t, d] layout for Zero-Breaker audit */
    std::vector<float> all_raw_k(static_cast<size_t>(h_kv) * total_t * d);
    for (uint32_t b = 0; b < n_blocks; ++b) {
        for (uint32_t h = 0; h < h_kv; ++h) {
            const float *src = raw_k[b].data() + static_cast<size_t>(h) * blk_t * d;
            float *dst = all_raw_k.data() +
                         (static_cast<size_t>(h) * total_t + static_cast<size_t>(b) * blk_t) * d;
            std::copy(src, src + static_cast<size_t>(blk_t) * d, dst);
        }
    }
    const auto queries = make_synthetic_tensor(static_cast<size_t>(h_kv) * n_queries * d, 999u, 1.0f);

    uint64_t violations = 999u;
    uint64_t total_checks = 0u;
    for (uint32_t b = 0; b < n_blocks; ++b) {
        CHECK_TRUE(photon2::audit_zero_breaker(leaves[b], raw_k[b].data(), queries.data(), blk_t,
                                               n_queries, 1e-4f, &violations, &total_checks) ==
                       P2_OK,
                   "leaf zero-breaker audit failed");
        CHECK_TRUE(violations == 0u && total_checks == static_cast<uint64_t>(h_kv) * n_queries,
                   "leaf summary had Zero-Breaker violations");
    }

    CHECK_TRUE(photon2::audit_zero_breaker(super, all_raw_k.data(), queries.data(), total_t,
                                           n_queries, 1e-4f, &violations, &total_checks) == P2_OK,
               "superblock zero-breaker audit failed");
    CHECK_TRUE(violations == 0u && total_checks == static_cast<uint64_t>(h_kv) * n_queries,
               "superblock summary had Zero-Breaker violations");

    /* Exact inclusion-exclusion subtraction: remove leaves 1 and 2, compare to merge(0, 3) */
    auto res_minus_1 = photon2::semigroup_subtract_leaf(super, leaves[1]);
    CHECK_TRUE(res_minus_1.has_value(), "residual after subtracting leaf 1 must exist");
    CHECK_TRUE(std::fabs(res_minus_1->mass - 96.0f) < 1e-5f, "residual mass should be 96");

    auto res_minus_12 = photon2::semigroup_subtract_leaf(*res_minus_1, leaves[2]);
    CHECK_TRUE(res_minus_12.has_value(), "residual after subtracting leaves 1 & 2 must exist");
    CHECK_TRUE(std::fabs(res_minus_12->mass - 64.0f) < 1e-5f, "residual mass should be 64");
    CHECK_TRUE(res_minus_12->block_indices.size() == 2u &&
                   res_minus_12->block_indices[0] == 0u &&
                   res_minus_12->block_indices[1] == 3u,
               "residual block_indices must be {0, 3}");

    photon2::SemigroupSlot direct_03{};
    CHECK_TRUE(photon2::semigroup_merge_slots(leaves[0], leaves[3], &direct_03) == P2_OK,
               "direct merge(0, 3) failed");

    float max_abs_diff = 0.0f;
    for (size_t i = 0; i < direct_03.k_summary.size(); ++i) {
        max_abs_diff = std::max(max_abs_diff,
                                std::fabs(res_minus_12->k_summary[i] - direct_03.k_summary[i]));
        max_abs_diff = std::max(max_abs_diff,
                                std::fabs(res_minus_12->v_summary[i] - direct_03.v_summary[i]));
    }
    CHECK_TRUE(max_abs_diff < 1e-5f, "inclusion-exclusion residual must match exact merge(0, 3)");

    /* Audit Zero-Breaker on the residual summary against ONLY remaining raw keys {0, 3} */
    std::vector<float> rem_raw_k(static_cast<size_t>(h_kv) * (2u * blk_t) * d);
    for (uint32_t h = 0; h < h_kv; ++h) {
        const float *s0 = raw_k[0].data() + static_cast<size_t>(h) * blk_t * d;
        const float *s3 = raw_k[3].data() + static_cast<size_t>(h) * blk_t * d;
        float *dst = rem_raw_k.data() + static_cast<size_t>(h) * (2u * blk_t) * d;
        std::copy(s0, s0 + static_cast<size_t>(blk_t) * d, dst);
        std::copy(s3, s3 + static_cast<size_t>(blk_t) * d, dst + static_cast<size_t>(blk_t) * d);
    }
    CHECK_TRUE(photon2::audit_zero_breaker(*res_minus_12, rem_raw_k.data(), queries.data(),
                                           2u * blk_t, n_queries, 1e-4f, &violations,
                                           &total_checks) == P2_OK,
               "residual zero-breaker audit failed");
    CHECK_TRUE(violations == 0u, "residual summary had Zero-Breaker violations");

    /* Exhausting all remaining leaves returns std::nullopt */
    auto res_minus_012 = photon2::semigroup_subtract_leaf(*res_minus_12, leaves[0]);
    CHECK_TRUE(res_minus_012.has_value() && std::fabs(res_minus_012->mass - 32.0f) < 1e-5f,
               "residual with only leaf 3 should have mass 32");
    auto exhausted = photon2::semigroup_subtract_leaf(*res_minus_012, leaves[3]);
    CHECK_TRUE(!exhausted.has_value(), "exhausting all leaves must yield std::nullopt");

    std::cout << std::scientific << std::setprecision(2)
              << "[PASS] Test 4: Semigroup merge, Zero-Breaker audit (0/" << total_checks
              << " violations), & inclusion-exclusion (max_diff=" << max_abs_diff << ")\n"
              << std::fixed;
    return true;
}

/* ---------- Test 5: Concurrent Multi-Threaded Scratchpad Safety (4 Threads) ---------- */

bool test_concurrent_scratchpad_fork_promote_release() {
    TempDirGuard tmp("mt_scratchpad");
    const std::string ssd_dir = tmp.path.string();

    p2_cache_config_t cfg = photon2::default_cache_config();
    cfg.min_prefix_tokens = 64u;
    cfg.trailing_window = 0u;
    cfg.leaf_block_tokens = 32u;
    cfg.super_block_tokens = 128u;
    cfg.k8v4_group_size = 32u;
    cfg.rope_layout = P2_ROPE_POST;
    cfg.ssd_cache_dir = ssd_dir.c_str();

    photon2::GgmlModelShape shape{2u, 4u, 64u, 10000.0f};
    photon2::GgmlKvBridge bridge(cfg, shape);
    CHECK_TRUE(bridge.is_open(), "MT bridge should open cleanly");

    const photon2::Hash128 ns = photon2::make_namespace_hash("shared-repo-prefix", "mt");
    const uint32_t n_blocks = 8u;
    const uint32_t n_tokens = n_blocks * cfg.leaf_block_tokens; /* 256 tokens */
    const auto tokens = make_token_sequence(n_tokens, 40000);
    const size_t block_elems =
        static_cast<size_t>(shape.n_heads_kv) * cfg.leaf_block_tokens * shape.head_dim;

    std::vector<std::vector<float>> orig_k_layer0(n_blocks);
    for (uint32_t b = 0; b < n_blocks; ++b) {
        for (uint32_t l = 0; l < shape.n_layers; ++l) {
            auto k = make_synthetic_tensor(block_elems, 6000u + b * 41u + l * 13u, 1.0f);
            auto v = make_synthetic_tensor(block_elems, 7000u + b * 43u + l * 17u, 1.0f);
            if (l == 0u) orig_k_layer0[b] = k;
            CHECK_TRUE(bridge.capture_ggml_block(l, b, k.data(), v.data(),
                                                 cfg.leaf_block_tokens) == P2_OK,
                       "capture block failed");
        }
    }
    CHECK_TRUE(bridge.commit_prefix(ns, tokens) == P2_OK, "commit_prefix failed");

    constexpr uint32_t kThreads = 4u;
    constexpr uint32_t kItersPerThread = 40u;
    std::atomic<uint32_t> thread_errors{0u};
    std::atomic<uint32_t> total_ops{0u};

    auto worker = [&](uint32_t tid) {
        p2_cache_t *raw_cache = bridge.raw_cache();
        const uint32_t b0 = tid;
        const uint32_t b1 = tid + 4u; /* Disjoint pair across the 2 superblocks */
        const uint32_t promote_ids[2] = {b0, b1};

        for (uint32_t iter = 0; iter < kItersPerThread; ++iter) {
            p2_match_result_t m{};
            if (p2_radix_match(raw_cache, ns.data(), tokens.data(), n_tokens, &m) != P2_OK ||
                m.node == nullptr || m.matched_tokens != n_tokens) {
                thread_errors.fetch_add(1u);
                return;
            }

            p2_scratchpad_t *sp = nullptr;
            if (p2_scratchpad_fork(raw_cache, m.node, &sp) != P2_OK || sp == nullptr) {
                thread_errors.fetch_add(1u);
                return;
            }

            if (p2_scratchpad_promote_k8v4(sp, promote_ids, 2u, photon2::kPosKeepOriginal) !=
                P2_OK) {
                p2_scratchpad_release(sp);
                thread_errors.fetch_add(1u);
                return;
            }

            std::vector<photon2::LayerRestoredKv> layers;
            double mass = 0.0;
            const p2_status_t st = photon2::scratchpad_materialize_layers(
                sp, photon2::GgmlKvDtype::F32, &layers, &mass);
            const uint32_t promoted_cnt = photon2::scratchpad_promoted_block_count(sp);
            p2_scratchpad_release(sp);

            if (st != P2_OK || promoted_cnt != 2u || layers.size() != shape.n_layers ||
                std::fabs(mass - static_cast<double>(n_tokens)) > 1e-4) {
                thread_errors.fetch_add(1u);
                return;
            }

            /* Verify thread isolation: only `{b0, b1}` promoted, 2 residual superblocks (96+96) */
            const auto &l0 = layers[0];
            if (l0.promoted_block_indices.size() != 2u ||
                l0.promoted_block_indices[0] != b0 ||
                l0.promoted_block_indices[1] != b1 ||
                l0.n_background_slots != 2u ||
                l0.n_promoted_tokens != 64u) {
                thread_errors.fetch_add(1u);
                return;
            }

            /* Spot-check dequantized K parity for `b0` on layer 0 */
            std::vector<float> restored_b0(block_elems);
            for (uint32_t h = 0; h < shape.n_heads_kv; ++h) {
                for (uint32_t t = 0; t < cfg.leaf_block_tokens; ++t) {
                    const float *src =
                        l0.k_fp32.data() +
                        (static_cast<size_t>(h) * l0.total_kv_slots + (l0.n_background_slots + t)) *
                            shape.head_dim;
                    float *dst =
                        restored_b0.data() +
                        (static_cast<size_t>(h) * cfg.leaf_block_tokens + t) * shape.head_dim;
                    std::copy(src, src + shape.head_dim, dst);
                }
            }
            if (cosine_similarity(orig_k_layer0[b0], restored_b0) <= 0.9999) {
                thread_errors.fetch_add(1u);
                return;
            }
            total_ops.fetch_add(1u, std::memory_order_relaxed);
        }
    };

    std::vector<std::thread> threads;
    threads.reserve(kThreads);
    for (uint32_t t = 0; t < kThreads; ++t) {
        threads.emplace_back(worker, t);
    }
    for (auto &th : threads) {
        th.join();
    }

    CHECK_TRUE(thread_errors.load() == 0u, "concurrent scratchpad operations encountered errors");
    CHECK_TRUE(total_ops.load() == kThreads * kItersPerThread, "all thread iterations must complete");
    const auto st = bridge.stats();
    CHECK_TRUE(st.active_scratchpads == 0u, "all scratchpads must be released cleanly");
    CHECK_TRUE(st.ssd_reads == static_cast<uint64_t>(kThreads) * kItersPerThread * 2u,
               "expected exact concurrent NVMe promotion read count");

    std::cout << "[PASS] Test 5: Concurrent 4-thread fork/promote/release safety "
              << "(" << total_ops.load() << " isolated scratchpad cycles, active="
              << st.active_scratchpads << ", ssd_reads=" << st.ssd_reads << ")\n";
    return true;
}

bool test_v2_kv_codecs_fwht_and_kvlinc_pk8v4_roundtrip() {
    TempDirGuard tmp("codec_v2");
    const std::array<uint8_t, 32> enc_key = {
        0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88,
        0x99, 0xAA, 0xBB, 0xCC, 0xDD, 0xEE, 0xFF, 0x10,
        0x21, 0x32, 0x43, 0x54, 0x65, 0x76, 0x87, 0x98,
        0xA9, 0xBA, 0xCB, 0xDC, 0xED, 0xFE, 0x0F, 0x1E};

    photon2::GgmlModelShape shape{};
    shape.n_layers = 2u;
    shape.n_heads_kv = 4u;
    shape.head_dim = 128u;
    shape.rope_theta = 10000.0f;

    const uint32_t T = 64u;
    const size_t elems = static_cast<size_t>(shape.n_heads_kv) * T * shape.head_dim;

    /* Synthetic K with persistent DC-shifted outlier channels + heavy-tailed V outliers */
    std::mt19937 rng(20261208u);
    std::normal_distribution<float> norm(0.0f, 1.0f);
    std::vector<std::vector<float>> k_orig(shape.n_layers, std::vector<float>(elems));
    std::vector<std::vector<float>> v_orig(shape.n_layers, std::vector<float>(elems));
    for (uint32_t l = 0; l < shape.n_layers; ++l) {
        for (uint32_t h = 0; h < shape.n_heads_kv; ++h) {
            for (uint32_t t = 0; t < T; ++t) {
                for (uint32_t d = 0; d < shape.head_dim; ++d) {
                    const size_t idx = (static_cast<size_t>(h) * T + t) * shape.head_dim + d;
                    float kv = norm(rng);
                    if (d == 5u) kv = -14.0f + 0.35f * norm(rng);
                    if (d == 73u) kv = 17.5f + 0.40f * norm(rng);
                    float vv = norm(rng);
                    if (d == 11u) vv += ((t & 1u) ? 14.0f : -14.0f);
                    if (d == 99u) vv += ((t & 2u) ? -12.0f : 12.0f);
                    k_orig[l][idx] = kv;
                    v_orig[l][idx] = vv;
                }
            }
        }
    }

    auto calc_mse = [](const std::vector<float> &a, const std::vector<float> &b) -> double {
        double acc = 0.0;
        for (size_t i = 0; i < a.size(); ++i) {
            const double diff = static_cast<double>(a[i]) - static_cast<double>(b[i]);
            acc += diff * diff;
        }
        return acc / static_cast<double>(a.size());
    };

    const std::vector<int32_t> tokens(128u, 42);
    const photon2::Hash128 ns = photon2::make_namespace_hash("codec-v2-model", "test");

    uint64_t ssd_bytes[4] = {};
    double k_mse[4] = {};
    double v_mse[4] = {};
    double k_cos[4] = {};
    double v_cos[4] = {};

    const photon2::KvCodec codecs[4] = {
        photon2::KvCodec::K8V4,
        photon2::KvCodec::K8V4_FWHT_V,
        photon2::KvCodec::K4V4_FWHT_LUT,
        photon2::KvCodec::K4V4_KVLINC,
    };

    for (int ci = 0; ci < 4; ++ci) {
        const std::string sub = (tmp.path / ("c_" + std::to_string(ci))).string();
        std::filesystem::create_directories(sub);

        p2_cache_config_t cfg = photon2::default_cache_config();
        cfg.min_prefix_tokens = 64u;
        cfg.trailing_window = 64u;
        cfg.leaf_block_tokens = T;
        cfg.super_block_tokens = 128u;
        cfg.k8v4_group_size = 32u;
        cfg.rope_layout = P2_ROPE_PRE;
        cfg.enable_ssd_encryption = 1u;
        cfg.ssd_cache_dir = sub.c_str();
        cfg.encryption_key = enc_key.data();

        photon2::GgmlKvBridge bridge(cfg, shape, codecs[ci]);
        CHECK_TRUE(bridge.is_open(), "bridge must open for v2 codec");
        CHECK_TRUE(bridge.kv_codec() == codecs[ci], "kv_codec getter mismatch");

        for (uint32_t l = 0; l < shape.n_layers; ++l) {
            CHECK_TRUE(bridge.capture_ggml_block(l, 0u, k_orig[l].data(), v_orig[l].data(), T) == P2_OK,
                       "capture block 0 failed");
            CHECK_TRUE(bridge.capture_ggml_block(l, 1u, k_orig[l].data(), v_orig[l].data(), T) == P2_OK,
                       "capture block 1 failed");
        }
        CHECK_TRUE(bridge.commit_prefix(ns, tokens) == P2_OK, "commit_prefix failed for v2 codec");
        ssd_bytes[ci] = bridge.stats().ssd_used_bytes;

        /* Pre-RoPE order-independent reload at offset 1024 */
        std::vector<float> k_rec;
        std::vector<float> v_rec;
        CHECK_TRUE(
            bridge.reuse_pre_rope_block(0u, tokens.data(), T, 1024u, &k_rec, &v_rec) == P2_OK,
            "reuse_pre_rope_block failed for v2 codec");

        std::vector<float> k_ref = k_orig[0];
        CHECK_TRUE(
            p2_apply_rope_inplace(
                k_ref.data(), shape.n_heads_kv, T, shape.head_dim, 1024, shape.rope_theta) == P2_OK,
            "reference RoPE failed");

        k_mse[ci] = calc_mse(k_ref, k_rec);
        v_mse[ci] = calc_mse(v_orig[0], v_rec);
        k_cos[ci] = cosine_similarity(k_ref, k_rec);
        v_cos[ci] = cosine_similarity(v_orig[0], v_rec);
        CHECK_TRUE(k_cos[ci] > 0.992, "restored K cosine too low");
        CHECK_TRUE(v_cos[ci] > (ci == 0 ? 0.980 : 0.994), "restored V cosine too low");
    }

    /* Verify exact v2 compression & accuracy invariants */
    CHECK_TRUE(ssd_bytes[1] < ssd_bytes[0], "K8V4_FWHT_V must be smaller on disk than K8V4");
    CHECK_TRUE(ssd_bytes[3] < (ssd_bytes[0] * 70u) / 100u,
               "K4V4_KVLINC must save >30% SSD bytes vs K8V4");
    CHECK_TRUE(v_mse[1] < v_mse[0] * 0.65,
               "K8V4_FWHT_V must crush heavy-tailed V MSE vs uniform K8V4");
    CHECK_TRUE(k_mse[3] < k_mse[2] * 0.20 && k_cos[3] > 0.999,
               "K4V4_KVLINC must crush DC-shifted outlier K MSE vs Hadamard-K K4V4_FWHT_LUT");

    /* Verify encrypted v2 .pk8v4 tamper rejection */
    std::vector<photon2::K8V4LayerBlock> layers(1);
    CHECK_TRUE(
        photon2::quantize_layer_block(
            k_orig[0].data(),
            v_orig[0].data(),
            shape.n_heads_kv,
            T,
            shape.head_dim,
            32u,
            P2_ROPE_POST,
            photon2::KvCodec::K4V4_KVLINC,
            &layers[0]) == P2_OK,
        "quantize_layer_block(K4V4_KVLINC) failed");
    const std::string tpath = (tmp.path / "tamper_v2.pk8v4").string();
    CHECK_TRUE(photon2::save_pk8v4_file(tpath, layers, enc_key.data()) == P2_OK,
               "save_pk8v4_file v2 failed");
    {
        std::fstream fs(tpath, std::ios::in | std::ios::out | std::ios::binary);
        fs.seekg(-1, std::ios::end);
        char b = 0;
        fs.get(b);
        fs.seekp(-1, std::ios::end);
        b ^= 0x55;
        fs.put(b);
    }
    std::vector<photon2::K8V4LayerBlock> bad_out;
    CHECK_TRUE(
        photon2::load_pk8v4_file(tpath, &bad_out, enc_key.data()) == P2_ERR_INTEGRITY,
        "tampered v2 .pk8v4 file must be rejected");

    std::cout << "[PASS] Test 6: C++17 Tier 2 v2 codecs (K8V4_FWHT_V V_MSE "
              << std::fixed << std::setprecision(4) << v_mse[0] << "->" << v_mse[1]
              << ", K4V4_KVLINC K_cos=" << std::setprecision(5) << k_cos[3]
              << ", SSD=" << ssd_bytes[3] << "B vs K8V4=" << ssd_bytes[0]
              << "B, Pre-RoPE + tamper-checked)\n";
    return true;
}

}  // namespace

int main() {
    std::cout << "=== IPC-PHOTON v1 C++17 llama.cpp / GGML ABI Adapter Tests ===\n";
    bool ok = true;
    if (!test_radix_matching_and_trailing_window()) ok = false;
    if (!test_ggml_fp16_k8v4_nvme_roundtrip()) ok = false;
    if (!test_pre_rope_order_independent_reuse()) ok = false;
    if (!test_semigroup_zero_breaker_and_inclusion_exclusion()) ok = false;
    if (!test_concurrent_scratchpad_fork_promote_release()) ok = false;
    if (!test_v2_kv_codecs_fwht_and_kvlinc_pk8v4_roundtrip()) ok = false;

    if (!ok || g_failures > 0) {
        std::cerr << "FAILED with " << g_failures << " assertion failure(s).\n";
        return 1;
    }
    std::cout << "ALL 6 C++17 GGML ADAPTER TEST SUITES PASSED (0 warnings, 0 failures).\n";
    return 0;
}
