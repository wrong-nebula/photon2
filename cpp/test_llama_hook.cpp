/*
 * Copyright 2026 photon2 Contributors
 * Licensed under the Apache License, Version 2.0 (Apache-2.0)
 *
 * End-to-end C++17 integration test for the upstream `llama.cpp` / GGML hook
 * (`llama_photon2_hook.hpp/.cpp` + `photon2_ggml_adapter.hpp/.cpp` + `photon2_core.c`).
 *
 * Verifies:
 *   1. Real strided GGML-layout (`nb[0..3]` padded, F16/F32, row-major K & transposed V)
 *      capture -> k8v4 NVMe spill -> write-back parity + canary padding integrity
 *   2. Zero-Python C++17 64-bit Byte-Engram (`p2_hash_bytes_64`) needle discovery,
 *      2-hop bridge expansion, Block 0 sink pinning, & right-neighbor continuation guard
 *   3. `kq_mask` additive `log(m)` bias injection (F16 & F32, preserving -INFINITY)
 *   4. Exact per-layer inclusion-exclusion mass conservation + Layer-Selective Retrieval
 *      Tiering (`critical_layers`) KV slot reduction & single-pass NVMe reads
 *   5. Concurrent multi-slot (`llama_seq_id` x 4 streams) thread safety under 4 threads
 *   6. Cell metadata of a restored prefix (`restored_cell_layout`): positions, tokens,
 *      `log(m)` bias and token mass, as the `llama.cpp` patch registers them
 */

#include "llama_photon2_hook.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <limits>
#include <random>
#include <set>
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
        oss << "photon2_llama_hook_test_" << tag << "_" << std::hex << rd() << "_" << rd();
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

std::vector<float> make_synthetic(size_t count, uint32_t seed, float scale = 1.0f) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(0.0f, scale);
    std::vector<float> out(count);
    for (size_t i = 0; i < count; ++i) {
        out[i] = dist(rng);
    }
    return out;
}

/** Allocate a strided GGML tensor filled with a `0xA5` canary in all padding bytes. */
struct PaddedGgmlBuffer {
    std::vector<uint8_t> raw;
    photon2::GgmlTensorView view{};
    size_t row_pad = 0u;
    size_t plane_pad = 0u;

    PaddedGgmlBuffer(
        photon2::GgmlKvDtype dtype,
        int64_t ne0,
        int64_t ne1,
        int64_t ne2,
        size_t row_pad_bytes,
        size_t plane_pad_bytes
    )
        : row_pad(row_pad_bytes), plane_pad(plane_pad_bytes) {
        view = photon2::make_ggml_tensor_view(
            dtype, ne0, ne1, ne2, 1, nullptr, row_pad_bytes, plane_pad_bytes);
        raw.assign(view.nb[3], 0xA5u);
        view.data = raw.data();
    }

    bool verify_canary_intact() const {
        const size_t elem_sz = (view.dtype == photon2::GgmlKvDtype::F16) ? 2u : 4u;
        const size_t active_row_bytes = static_cast<size_t>(view.ne[0]) * elem_sz;
        const size_t active_plane_bytes = static_cast<size_t>(view.ne[1]) * view.nb[1];
        for (int64_t p = 0; p < view.ne[2]; ++p) {
            const size_t p_off = static_cast<size_t>(p) * view.nb[2];
            for (int64_t r = 0; r < view.ne[1]; ++r) {
                const size_t r_off = p_off + static_cast<size_t>(r) * view.nb[1];
                for (size_t k = active_row_bytes; k < view.nb[1]; ++k) {
                    if (raw[r_off + k] != 0xA5u) return false;
                }
            }
            for (size_t k = active_plane_bytes; k < view.nb[2]; ++k) {
                if (raw[p_off + k] != 0xA5u) return false;
            }
        }
        return true;
    }
};

/* ---------- Test 1: Strided GGML F16/F32 Capture, Transposed V, & Write-Back ---------- */

bool test_strided_ggml_capture_and_writeback() {
    TempDirGuard tmp("strided_ggml");
    const std::string ssd_dir = tmp.path.string();

    constexpr uint32_t n_layers = 2u;
    constexpr uint32_t h_kv = 4u;
    constexpr uint32_t head_dim = 64u;
    constexpr uint32_t gqa_dim = h_kv * head_dim;
    constexpr uint32_t leaf_tok = 32u;
    constexpr uint32_t n_blocks = 4u;
    constexpr uint32_t kv_size = 160u;

    photon2::LlamaHookConfig hcfg{};
    hcfg.cache_cfg = photon2::default_cache_config();
    hcfg.cache_cfg.min_prefix_tokens = 32u;
    hcfg.cache_cfg.trailing_window = 0u;
    hcfg.cache_cfg.leaf_block_tokens = leaf_tok;
    hcfg.cache_cfg.super_block_tokens = 128u;
    hcfg.cache_cfg.k8v4_group_size = 32u;
    hcfg.cache_cfg.ssd_cache_dir = ssd_dir.c_str();
    hcfg.shape = {n_layers, h_kv, head_dim, 10000.0f};
    hcfg.kv_dtype = photon2::GgmlKvDtype::F16;
    hcfg.k_layout = photon2::KvTensorLayout::LlamaRowMajor;
    hcfg.v_layout = photon2::KvTensorLayout::LlamaTransposedV; /* Non-FA transposed V layout */
    hcfg.retrieval.top_k = 1u;
    hcfg.retrieval.pin_sink_block = true;
    hcfg.retrieval.expand_right_neighbor = false;

    photon2::LlamaPhoton2Hook hook(hcfg);
    CHECK_TRUE(hook.is_ready(), "hook should initialize cleanly");

    /* Allocate padded 3D GGML tensors (2 streams, 64B row pad, 256B plane pad, 0xA5 canaries) */
    std::vector<PaddedGgmlBuffer> src_k;
    std::vector<PaddedGgmlBuffer> src_v;
    for (uint32_t l = 0; l < n_layers; ++l) {
        src_k.emplace_back(photon2::GgmlKvDtype::F16, gqa_dim, kv_size, 2, 64u, 256u);
        src_v.emplace_back(photon2::GgmlKvDtype::F16, kv_size, gqa_dim, 2, 64u, 256u);
    }

    const size_t blk_elems = static_cast<size_t>(h_kv) * leaf_tok * head_dim;
    std::vector<std::vector<float>> orig_k_b2(n_layers), orig_v_b2(n_layers);

    /* Populate stream 1 of the strided GGML K/V buffers and capture all 4 leaf blocks */
    for (uint32_t b = 0; b < n_blocks; ++b) {
        for (uint32_t l = 0; l < n_layers; ++l) {
            auto k = make_synthetic(blk_elems, 101u + b * 23u + l * 7u, 1.4f);
            auto v = make_synthetic(blk_elems, 202u + b * 29u + l * 11u, 1.1f);
            CHECK_TRUE(photon2::ggml_write_kv_slots(src_k[l].view, h_kv, head_dim, b * leaf_tok,
                                                    leaf_tok, /*stream=*/1u, hcfg.k_layout,
                                                    k.data()) == P2_OK,
                       "write synthetic strided K failed");
            CHECK_TRUE(photon2::ggml_write_kv_slots(src_v[l].view, h_kv, head_dim, b * leaf_tok,
                                                    leaf_tok, /*stream=*/1u, hcfg.v_layout,
                                                    v.data()) == P2_OK,
                       "write synthetic strided transposed V failed");
            if (b == 2u) {
                /* Extract FP16-rounded ground truth directly from strided buffers */
                CHECK_TRUE(photon2::ggml_extract_kv_block(src_k[l].view, h_kv, head_dim,
                                                          b * leaf_tok, leaf_tok, 1u,
                                                          hcfg.k_layout, &orig_k_b2[l]) == P2_OK,
                           "extract K ground truth failed");
                CHECK_TRUE(photon2::ggml_extract_kv_block(src_v[l].view, h_kv, head_dim,
                                                          b * leaf_tok, leaf_tok, 1u,
                                                          hcfg.v_layout, &orig_v_b2[l]) == P2_OK,
                           "extract V ground truth failed");
            }
            CHECK_TRUE(hook.capture_kv_cache_block(l, b, src_k[l].view, src_v[l].view,
                                                   b * leaf_tok, leaf_tok, /*stream=*/1u) == P2_OK,
                       "capture_kv_cache_block failed");
        }
    }

    std::vector<int32_t> tokens(n_blocks * leaf_tok);
    for (size_t i = 0; i < tokens.size(); ++i) tokens[i] = 5000 + static_cast<int32_t>(i);
    const std::vector<std::string> texts = {
        "System sink instruction block zero.",
        "Unrelated boilerplate chapter one.",
        "Satellite Orbit-9914 calibration constant is 88421-KAPPA.",
        "Closing appendix remarks.",
    };
    const photon2::Hash128 ns = photon2::make_namespace_hash("llama-strided-test", "f16");
    CHECK_TRUE(hook.commit_evaluated_prefix(ns, tokens.data(), static_cast<uint32_t>(tokens.size()),
                                            &texts) == P2_OK,
               "commit_evaluated_prefix failed");

    /* Allocate fresh strided destination KV tensors (with 0xA5 canaries) and restore into stream 0 */
    std::vector<PaddedGgmlBuffer> dst_k, dst_v;
    std::vector<photon2::GgmlTensorView> dst_k_views, dst_v_views;
    for (uint32_t l = 0; l < n_layers; ++l) {
        dst_k.emplace_back(photon2::GgmlKvDtype::F16, gqa_dim, kv_size, 2, 64u, 256u);
        dst_v.emplace_back(photon2::GgmlKvDtype::F16, kv_size, gqa_dim, 2, 64u, 256u);
        dst_k_views.push_back(dst_k.back().view);
        dst_v_views.push_back(dst_v.back().view);
    }

    photon2::SlotRestoreResult res{};
    CHECK_TRUE(hook.restore_prefix_for_slot(
                   /*seq_id=*/7, ns, tokens.data(), static_cast<uint32_t>(tokens.size()),
                   "What is the Satellite Orbit-9914 calibration constant?", nullptr, 0u,
                   dst_k_views, dst_v_views, /*dst_cell_offset=*/8u, /*stream_idx=*/0u, &res) ==
                   P2_OK,
               "restore_prefix_for_slot failed");
    CHECK_TRUE(res.hit, "expected radix hit");
    CHECK_TRUE(!res.evidence_hits.empty() && res.evidence_hits[0].block_index == 2u,
               "Byte-Engram should select needle block 2 as top-1");
    /* Full promoted blocks = {0 (sink), 2 (needle)} -> 1 residual bg slot + 64 raw tokens */
    CHECK_TRUE(res.full_promoted_blocks.size() == 2u && res.full_promoted_blocks[0] == 0u &&
                   res.full_promoted_blocks[1] == 2u,
               "expected sink block 0 + needle block 2");

    double min_k_cos = 1.0, min_v_cos = 1.0;
    for (uint32_t l = 0; l < n_layers; ++l) {
        CHECK_TRUE(src_k[l].verify_canary_intact() && src_v[l].verify_canary_intact(),
                   "source tensor padding canary was clobbered");
        CHECK_TRUE(dst_k[l].verify_canary_intact() && dst_v[l].verify_canary_intact(),
                   "destination tensor padding canary was clobbered");

        /* Block 2 raw tokens live at offset: dst_cell_offset(8) + n_bg(1) + block0(32) = 41 */
        const uint32_t blk2_cell = 8u + res.restored_ctx.layers[l].n_background_slots + leaf_tok;
        std::vector<float> restored_k, restored_v;
        CHECK_TRUE(photon2::ggml_extract_kv_block(dst_k[l].view, h_kv, head_dim, blk2_cell,
                                                  leaf_tok, 0u, hcfg.k_layout, &restored_k) == P2_OK,
                   "extract restored K from strided dst failed");
        CHECK_TRUE(photon2::ggml_extract_kv_block(dst_v[l].view, h_kv, head_dim, blk2_cell,
                                                  leaf_tok, 0u, hcfg.v_layout, &restored_v) == P2_OK,
                   "extract restored transposed V from strided dst failed");

        const double k_cos = cosine_similarity(orig_k_b2[l], restored_k);
        const double v_cos = cosine_similarity(orig_v_b2[l], restored_v);
        min_k_cos = std::min(min_k_cos, k_cos);
        min_v_cos = std::min(min_v_cos, v_cos);
        CHECK_TRUE(k_cos > 0.9999, "strided GGML F16 K parity must exceed 0.9999");
        CHECK_TRUE(v_cos > 0.995, "strided GGML transposed-V F16 parity must exceed 0.995");
    }

    std::cout << std::fixed << std::setprecision(6)
              << "[PASS] Test 1: Strided GGML F16 row-major K & transposed V capture/writeback "
              << "(K_cos=" << min_k_cos << " > 0.9999, V_cos=" << min_v_cos
              << " > 0.995, 0xA5 padding canaries intact)\n";
    return true;
}

/* ---------- Test 2: Zero-Python Byte-Engram, 2-Hop Bridge, Sink & Right-Neighbor ---------- */

bool test_zero_python_byte_engram_scorer() {
    photon2::ByteEngramScorer scorer;

    const std::vector<std::string> docs = {
        "System prompt control plane and tool schemas pinned at block zero.",
        "Quarterly finance overview discussing general revenue trends.",
        "Hardware inventory table listing standard servers and racks.",
        "Office logistics notes about building access badges.",
        "Network maintenance window scheduled for Sunday morning.",
        "Helios Reactor cooling loop depends directly on CryoValve-7 assembly.",
        "Cafeteria menu rotation and supplier notes.",
        "Standard software release checklist for minor bug fixes.",
        "Archive log entry with routine heartbeat timestamps.",
        "Project Aurora telemetry audit confirmed vault key ZETA-94812 continues on",
        "final confirmation checksum 77419-OMEGA stored in sector delta.",
        "General employee handbook holiday schedule.",
        "CryoValve-7 safety spec enforces pressure threshold 418 bar strictly.",
        "Routine backup verification completed without warnings.",
        "Parking permit renewal instructions for Q4.",
        "Trailing summary footer with boilerplate notes.",
    };

    for (uint32_t b = 0; b < docs.size(); ++b) {
        scorer.index_block_text(b, docs[b]);
        /* Also index distinct rare token IDs in block 13 to test token-only scoring */
        std::vector<int32_t> blk_toks(32, 100 + static_cast<int32_t>(b));
        if (b == 13u) {
            blk_toks[5] = 991234;
            blk_toks[6] = 991235;
        }
        scorer.index_block_tokens(b, blk_toks.data(), static_cast<uint32_t>(blk_toks.size()));
    }

    /* Case A: Boundary-spanning needle across blocks 9 -> 10 */
    photon2::EvidenceSelectionOptions opts{};
    opts.top_k = 2u;
    opts.pin_sink_block = true;
    opts.expand_right_neighbor = true;

    std::vector<uint32_t> full_blocks, light_blocks;
    std::vector<photon2::EngramHit> hits;
    scorer.select_evidence_blocks(
        "What is the Project Aurora vault key ZETA-94812?",
        nullptr, 0u, static_cast<uint32_t>(docs.size()), opts,
        &full_blocks, &light_blocks, &hits);

    CHECK_TRUE(!hits.empty() && hits[0].block_index == 9u,
               "needle block 9 must be ranked #1");
    const std::set<uint32_t> full_set(full_blocks.begin(), full_blocks.end());
    CHECK_TRUE(full_set.count(0u) == 1u, "Block 0 sink must be pinned");
    CHECK_TRUE(full_set.count(9u) == 1u, "Needle block 9 must be selected");
    CHECK_TRUE(full_set.count(10u) == 1u, "Right-neighbor continuation block 10 must be guarded");
    CHECK_TRUE(light_blocks.size() == 2u && light_blocks[0] == 0u && light_blocks[1] == 9u,
               "Light tier must contain strictly {0 (sink), 9 (top-1)}");

    /* Case B: 2-Hop Bridge query (Helios Reactor -> CryoValve-7 -> Block 12 pressure threshold) */
    std::vector<uint32_t> hop_full;
    std::vector<photon2::EngramHit> hop_hits;
    opts.top_k = 3u;
    scorer.select_evidence_blocks(
        "What is the Helios Reactor pressure threshold?",
        nullptr, 0u, static_cast<uint32_t>(docs.size()), opts,
        &hop_full, nullptr, &hop_hits);
    const std::set<uint32_t> hop_set(hop_full.begin(), hop_full.end());
    CHECK_TRUE(hop_set.count(5u) == 1u && hop_set.count(12u) == 1u,
               "2-hop bridge must retrieve both seed block 5 and bridged block 12");

    /* Case C: Pure token-ID retrieval (zero UTF-8 text!) */
    const int32_t rare_query_toks[2] = {991234, 991235};
    std::vector<photon2::EngramHit> tok_hits;
    scorer.select_evidence_blocks("", rare_query_toks, 2u, static_cast<uint32_t>(docs.size()),
                                  opts, nullptr, nullptr, &tok_hits);
    CHECK_TRUE(!tok_hits.empty() && tok_hits[0].block_index == 13u,
               "Token-ID-only Byte-Engram scorer must retrieve block 13");

    std::cout << "[PASS] Test 2: Zero-Python C++17 Byte-Engram (needle=#9, right-neighbor=#10, "
              << "sink=#0, 2-hop #5->#12, token-ID=#13)\n";
    return true;
}

/* ---------- Test 3: kq_mask log(m) Injection + Layer-Selective Retrieval Tiering ---------- */

bool test_layer_selective_tiering_and_kq_mask() {
    TempDirGuard tmp("tiered_mask");
    const std::string ssd_dir = tmp.path.string();

    constexpr uint32_t n_layers = 8u;
    constexpr uint32_t h_kv = 4u;
    constexpr uint32_t head_dim = 64u;
    constexpr uint32_t gqa_dim = h_kv * head_dim;
    constexpr uint32_t leaf_tok = 32u;
    constexpr uint32_t n_blocks = 16u; /* 512 tokens = 4 superblocks of 128 tokens */
    constexpr uint32_t n_tokens = n_blocks * leaf_tok;
    constexpr uint32_t kv_size = 640u;

    photon2::LlamaHookConfig hcfg{};
    hcfg.cache_cfg = photon2::default_cache_config();
    hcfg.cache_cfg.min_prefix_tokens = 64u;
    hcfg.cache_cfg.trailing_window = 0u;
    hcfg.cache_cfg.leaf_block_tokens = leaf_tok;
    hcfg.cache_cfg.super_block_tokens = 128u;
    hcfg.cache_cfg.k8v4_group_size = 32u;
    hcfg.cache_cfg.ssd_cache_dir = ssd_dir.c_str();
    hcfg.shape = {n_layers, h_kv, head_dim, 10000.0f};
    hcfg.kv_dtype = photon2::GgmlKvDtype::F32;
    hcfg.k_layout = photon2::KvTensorLayout::LlamaRowMajor;
    hcfg.v_layout = photon2::KvTensorLayout::LlamaRowMajor;
    hcfg.retrieval.top_k = 3u;
    hcfg.retrieval.pin_sink_block = true;
    hcfg.retrieval.expand_right_neighbor = true;
    /* Layer-Selective Retrieval Tiering: only layers 4 & 5 are critical retrieval layers */
    hcfg.critical_layers = {4u, 5u};

    photon2::LlamaPhoton2Hook hook(hcfg);
    CHECK_TRUE(hook.is_ready(), "tiered hook should initialize cleanly");
    CHECK_TRUE(hook.is_critical_layer(4u) && hook.is_critical_layer(5u),
               "layers 4 & 5 must be critical");
    CHECK_TRUE(!hook.is_critical_layer(0u) && !hook.is_critical_layer(7u),
               "layers 0 & 7 must be non-critical");

    /* Capture 16 blocks across all 8 layers from strided F32 GGML buffers */
    std::vector<PaddedGgmlBuffer> k_bufs, v_bufs;
    std::vector<photon2::GgmlTensorView> k_views, v_views;
    for (uint32_t l = 0; l < n_layers; ++l) {
        k_bufs.emplace_back(photon2::GgmlKvDtype::F32, gqa_dim, kv_size, 1, 32u, 0u);
        v_bufs.emplace_back(photon2::GgmlKvDtype::F32, gqa_dim, kv_size, 1, 32u, 0u);
        k_views.push_back(k_bufs.back().view);
        v_views.push_back(v_bufs.back().view);
    }

    const size_t blk_elems = static_cast<size_t>(h_kv) * leaf_tok * head_dim;
    for (uint32_t b = 0; b < n_blocks; ++b) {
        for (uint32_t l = 0; l < n_layers; ++l) {
            auto k = make_synthetic(blk_elems, 3000u + b * 37u + l * 13u, 1.0f);
            auto v = make_synthetic(blk_elems, 4000u + b * 41u + l * 17u, 1.0f);
            CHECK_TRUE(photon2::ggml_write_kv_slots(k_bufs[l].view, h_kv, head_dim, b * leaf_tok,
                                                    leaf_tok, 0u, hcfg.k_layout, k.data()) == P2_OK,
                       "write K failed");
            CHECK_TRUE(photon2::ggml_write_kv_slots(v_bufs[l].view, h_kv, head_dim, b * leaf_tok,
                                                    leaf_tok, 0u, hcfg.v_layout, v.data()) == P2_OK,
                       "write V failed");
            CHECK_TRUE(hook.capture_kv_cache_block(l, b, k_bufs[l].view, v_bufs[l].view,
                                                   b * leaf_tok, leaf_tok, 0u) == P2_OK,
                       "capture block failed");
        }
    }

    std::vector<int32_t> tokens(n_tokens);
    for (uint32_t i = 0; i < n_tokens; ++i) tokens[i] = 20000 + static_cast<int32_t>(i);
    std::vector<std::string> block_texts(n_blocks, "Routine telemetry log entry without alerts.");
    block_texts[0] = "System control plane sink block.";
    block_texts[5] = "Helios Reactor uses CryoValve-7 thermal regulator.";
    block_texts[9] = "Project Aurora vault key ZETA-94812 continues in next block.";
    block_texts[10] = "Vault confirmation checksum 77419-OMEGA verified.";
    block_texts[12] = "CryoValve-7 pressure limit calibrated to 418 bar.";

    const photon2::Hash128 ns = photon2::make_namespace_hash("tiered-8layer", "v1");
    CHECK_TRUE(hook.commit_evaluated_prefix(ns, tokens.data(), n_tokens, &block_texts) == P2_OK,
               "commit_evaluated_prefix failed");

    const uint64_t reads_before = hook.cache_stats().ssd_reads;
    photon2::SlotRestoreResult res{};
    CHECK_TRUE(hook.restore_prefix_for_slot(
                   /*seq_id=*/1, ns, tokens.data(), n_tokens,
                   "What are the Project Aurora vault key ZETA-94812 and CryoValve-7 specs?",
                   nullptr, 0u, k_views, v_views, /*dst_cell_offset=*/0u, /*stream_idx=*/0u,
                   &res) == P2_OK,
               "tiered restore_prefix_for_slot failed");
    CHECK_TRUE(res.hit, "expected hit");

    /* Single-pass NVMe check: each unique block in full_promoted_blocks read ONCE, not 8x! */
    const uint64_t reads_delta = hook.cache_stats().ssd_reads - reads_before;
    CHECK_TRUE(reads_delta == res.full_promoted_blocks.size(),
               "single-pass NVMe must read each unique promoted block exactly once");

    /* Exact mass conservation across EVERY layer + strict KV reduction on non-critical layers */
    const uint32_t crit_slots = res.per_layer_kv_slots[4];
    const uint32_t noncrit_slots = res.per_layer_kv_slots[0];
    CHECK_TRUE(noncrit_slots < crit_slots,
               "non-critical layers must restore strictly fewer KV slots than critical layers");
    CHECK_TRUE(res.kv_slot_reduction_ratio > 0.35,
               "Layer-Selective Tiering must achieve >35% KV slot reduction across 8 layers");
    for (uint32_t l = 0; l < n_layers; ++l) {
        CHECK_TRUE(std::fabs(res.per_layer_conserved_mass[l] - static_cast<double>(n_tokens)) <
                       1e-4,
                   "every layer must conserve exact token mass (512.0)");
        const uint32_t expected_slots = hook.is_critical_layer(l) ? crit_slots : noncrit_slots;
        CHECK_TRUE(res.per_layer_kv_slots[l] == expected_slots,
                   "layer KV slot count must match critical/non-critical tier");
    }

    /* Verify `kq_mask` additive `log(m)` injection on BOTH F32 and F16 strided mask tensors */
    constexpr uint32_t n_queries = 4u;
    constexpr uint32_t mask_cols = 320u;
    for (photon2::GgmlKvDtype mdtype : {photon2::GgmlKvDtype::F32, photon2::GgmlKvDtype::F16}) {
        PaddedGgmlBuffer mask_buf(mdtype, mask_cols, n_queries, 1, 32u, 0u);
        auto *mbase = mask_buf.raw.data();
        const float neg_inf = -std::numeric_limits<float>::infinity();

        /* Initialize causal mask: cells [0..crit_slots-1] visible (0.0f), rest -INFINITY */
        for (uint32_t q = 0; q < n_queries; ++q) {
            for (uint32_t c = 0; c < mask_cols; ++c) {
                const float val = (c < crit_slots) ? 0.0f : neg_inf;
                uint8_t *p = mbase + q * mask_buf.view.nb[1] + c * mask_buf.view.nb[0];
                if (mdtype == photon2::GgmlKvDtype::F16) {
                    const uint16_t h = photon2::fp32_to_fp16(val);
                    std::memcpy(p, &h, 2u);
                } else {
                    std::memcpy(p, &val, 4u);
                }
            }
        }

        CHECK_TRUE(hook.inject_kq_mask_bias(/*seq_id=*/1, /*layer_idx=*/4u, mask_buf.view,
                                            n_queries) == P2_OK,
                   "inject_kq_mask_bias failed");
        CHECK_TRUE(mask_buf.verify_canary_intact(), "kq_mask padding canary clobbered");

        const auto &layer4 = res.restored_ctx.layers[4];
        const float tol = (mdtype == photon2::GgmlKvDtype::F16) ? 1e-2f : 1e-5f;
        for (uint32_t q = 0; q < n_queries; ++q) {
            for (uint32_t c = 0; c < mask_cols; ++c) {
                const uint8_t *p = mbase + q * mask_buf.view.nb[1] + c * mask_buf.view.nb[0];
                float got = 0.0f;
                if (mdtype == photon2::GgmlKvDtype::F16) {
                    uint16_t h = 0u;
                    std::memcpy(&h, p, 2u);
                    got = photon2::fp16_to_fp32(h);
                } else {
                    std::memcpy(&got, p, 4u);
                }

                if (c < layer4.n_background_slots) {
                    const float expected = std::log(layer4.background_slots[c].mass);
                    CHECK_TRUE(std::fabs(got - expected) < tol,
                               "background slot in kq_mask must carry exact log(mass)");
                } else if (c < crit_slots) {
                    CHECK_TRUE(std::fabs(got) < 1e-6f,
                               "promoted raw slot in kq_mask must stay 0.0f");
                } else {
                    CHECK_TRUE(std::isinf(got) && got < 0.0f,
                               "masked future cell in kq_mask must remain -INFINITY");
                }
            }
        }
    }

    hook.release_slot(1);
    CHECK_TRUE(hook.active_slot_kv_count(1, 4u) == 0u, "release_slot must clear active bias");

    std::cout << std::fixed << std::setprecision(1)
              << "[PASS] Test 3: Layer-Selective Tiering & kq_mask log(m) bias "
              << "(crit=" << crit_slots << " slots, non-crit=" << noncrit_slots
              << " slots, reduction=" << (res.kv_slot_reduction_ratio * 100.0)
              << "%, mass=512.0/512.0 on all 8 layers, single-pass ssd_reads=" << reads_delta
              << ")\n";
    return true;
}

/* ---------- Test 4: Concurrent Multi-Slot (4 Threads x 4 Streams) Thread Safety ---------- */

bool test_concurrent_multislot_hook_safety() {
    TempDirGuard tmp("mt_llama_hook");
    const std::string ssd_dir = tmp.path.string();

    constexpr uint32_t n_layers = 4u;
    constexpr uint32_t h_kv = 4u;
    constexpr uint32_t head_dim = 64u;
    constexpr uint32_t gqa_dim = h_kv * head_dim;
    constexpr uint32_t leaf_tok = 32u;
    constexpr uint32_t n_blocks = 12u; /* 384 tokens = 3 superblocks of 128 tokens */
    constexpr uint32_t n_tokens = n_blocks * leaf_tok;
    constexpr uint32_t kv_size = 448u;
    constexpr uint32_t kThreads = 4u;
    constexpr uint32_t kIters = 25u;

    photon2::LlamaHookConfig hcfg{};
    hcfg.cache_cfg = photon2::default_cache_config();
    hcfg.cache_cfg.min_prefix_tokens = 64u;
    hcfg.cache_cfg.trailing_window = 0u;
    hcfg.cache_cfg.leaf_block_tokens = leaf_tok;
    hcfg.cache_cfg.super_block_tokens = 128u;
    hcfg.cache_cfg.k8v4_group_size = 32u;
    hcfg.cache_cfg.ssd_cache_dir = ssd_dir.c_str();
    hcfg.shape = {n_layers, h_kv, head_dim, 10000.0f};
    hcfg.kv_dtype = photon2::GgmlKvDtype::F16;
    hcfg.k_layout = photon2::KvTensorLayout::LlamaRowMajor;
    hcfg.v_layout = photon2::KvTensorLayout::LlamaRowMajor;
    hcfg.retrieval.top_k = 1u;
    hcfg.retrieval.pin_sink_block = true;
    hcfg.retrieval.expand_right_neighbor = true;
    hcfg.critical_layers = {2u, 3u};

    photon2::LlamaPhoton2Hook hook(hcfg);
    CHECK_TRUE(hook.is_ready(), "MT hook should open cleanly");

    /* Shared 4-stream strided GGML KV pool (1 stream per concurrent thread/seq_id) */
    std::vector<PaddedGgmlBuffer> shared_k, shared_v;
    std::vector<photon2::GgmlTensorView> k_views, v_views;
    for (uint32_t l = 0; l < n_layers; ++l) {
        shared_k.emplace_back(photon2::GgmlKvDtype::F16, gqa_dim, kv_size, kThreads, 32u, 128u);
        shared_v.emplace_back(photon2::GgmlKvDtype::F16, gqa_dim, kv_size, kThreads, 32u, 128u);
        k_views.push_back(shared_k.back().view);
        v_views.push_back(shared_v.back().view);
    }

    const size_t blk_elems = static_cast<size_t>(h_kv) * leaf_tok * head_dim;
    std::vector<std::vector<float>> orig_k_l2(n_blocks);
    for (uint32_t b = 0; b < n_blocks; ++b) {
        for (uint32_t l = 0; l < n_layers; ++l) {
            auto k = make_synthetic(blk_elems, 8000u + b * 53u + l * 19u, 1.0f);
            auto v = make_synthetic(blk_elems, 9000u + b * 59u + l * 23u, 1.0f);
            CHECK_TRUE(photon2::ggml_write_kv_slots(shared_k[l].view, h_kv, head_dim, b * leaf_tok,
                                                    leaf_tok, 0u, hcfg.k_layout, k.data()) == P2_OK,
                       "seed K failed");
            CHECK_TRUE(photon2::ggml_write_kv_slots(shared_v[l].view, h_kv, head_dim, b * leaf_tok,
                                                    leaf_tok, 0u, hcfg.v_layout, v.data()) == P2_OK,
                       "seed V failed");
            if (l == 2u) {
                CHECK_TRUE(photon2::ggml_extract_kv_block(shared_k[l].view, h_kv, head_dim,
                                                          b * leaf_tok, leaf_tok, 0u, hcfg.k_layout,
                                                          &orig_k_l2[b]) == P2_OK,
                           "extract seed K failed");
            }
            CHECK_TRUE(hook.capture_kv_cache_block(l, b, shared_k[l].view, shared_v[l].view,
                                                   b * leaf_tok, leaf_tok, 0u) == P2_OK,
                       "capture block failed");
        }
    }

    std::vector<int32_t> tokens(n_tokens);
    for (uint32_t i = 0; i < n_tokens; ++i) tokens[i] = 30000 + static_cast<int32_t>(i);
    std::vector<std::string> texts(n_blocks, "Common background filler text.");
    texts[0] = "System prompt sink block.";
    texts[2] = "Alpha beacon code QUARTZ-1002 registered.";
    texts[4] = "Beta beacon code COBALT-2004 registered.";
    texts[6] = "Gamma beacon code TOPAZ-3006 registered.";
    texts[8] = "Delta beacon code OBSIDIAN-4008 registered.";

    const photon2::Hash128 ns = photon2::make_namespace_hash("mt-llama-server", "parallel4");
    CHECK_TRUE(hook.commit_evaluated_prefix(ns, tokens.data(), n_tokens, &texts) == P2_OK,
               "commit shared prefix failed");

    const std::string queries[kThreads] = {
        "Locate Alpha beacon QUARTZ-1002",
        "Locate Beta beacon COBALT-2004",
        "Locate Gamma beacon TOPAZ-3006",
        "Locate Delta beacon OBSIDIAN-4008",
    };
    const uint32_t expected_needle[kThreads] = {2u, 4u, 6u, 8u};

    std::atomic<uint32_t> errors{0u};
    std::atomic<uint32_t> completed{0u};

    auto worker = [&](uint32_t tid) {
        const int32_t seq_id = static_cast<int32_t>(100u + tid);
        for (uint32_t iter = 0; iter < kIters; ++iter) {
            photon2::SlotRestoreResult res{};
            if (hook.restore_prefix_for_slot(
                    seq_id, ns, tokens.data(), n_tokens, queries[tid], nullptr, 0u,
                    k_views, v_views, /*dst_cell_offset=*/0u, /*stream_idx=*/tid, &res) != P2_OK ||
                !res.hit) {
                errors.fetch_add(1u);
                return;
            }
            if (res.evidence_hits.empty() ||
                res.evidence_hits[0].block_index != expected_needle[tid]) {
                errors.fetch_add(1u);
                return;
            }

            /* Verify exact mass conservation & critical-layer needle parity in stream `tid` */
            for (uint32_t l = 0; l < n_layers; ++l) {
                if (std::fabs(res.per_layer_conserved_mass[l] - static_cast<double>(n_tokens)) >
                    1e-4) {
                    errors.fetch_add(1u);
                    return;
                }
            }

            const auto &l2 = res.restored_ctx.layers[2];
            uint32_t needle_pos = 0u;
            bool found_needle = false;
            for (size_t idx = 0; idx < l2.promoted_block_indices.size(); ++idx) {
                if (l2.promoted_block_indices[idx] == expected_needle[tid]) {
                    needle_pos = l2.n_background_slots + static_cast<uint32_t>(idx) * leaf_tok;
                    found_needle = true;
                    break;
                }
            }
            if (!found_needle) {
                errors.fetch_add(1u);
                return;
            }

            std::vector<float> restored_k;
            if (photon2::ggml_extract_kv_block(k_views[2], h_kv, head_dim, needle_pos, leaf_tok,
                                               tid, hcfg.k_layout, &restored_k) != P2_OK ||
                cosine_similarity(orig_k_l2[expected_needle[tid]], restored_k) <= 0.9999) {
                errors.fetch_add(1u);
                return;
            }

            /* Exercise thread-local kq_mask injection & slot release */
            PaddedGgmlBuffer local_mask(photon2::GgmlKvDtype::F32, 256, 2, 1, 16u, 0u);
            for (uint32_t q = 0; q < 2u; ++q) {
                for (uint32_t c = 0; c < 256u; ++c) {
                    const float z = 0.0f;
                    std::memcpy(local_mask.raw.data() + q * local_mask.view.nb[1] + c * 4u, &z, 4u);
                }
            }
            if (hook.inject_kq_mask_bias(seq_id, 2u, local_mask.view, 2u) != P2_OK ||
                !local_mask.verify_canary_intact()) {
                errors.fetch_add(1u);
                return;
            }
            hook.release_slot(seq_id);
            completed.fetch_add(1u, std::memory_order_relaxed);
        }
    };

    std::vector<std::thread> threads;
    for (uint32_t t = 0; t < kThreads; ++t) {
        threads.emplace_back(worker, t);
    }
    for (auto &th : threads) {
        th.join();
    }

    CHECK_TRUE(errors.load() == 0u, "concurrent multi-slot threads encountered errors");
    CHECK_TRUE(completed.load() == kThreads * kIters, "all 100 multi-slot cycles must succeed");
    for (uint32_t l = 0; l < n_layers; ++l) {
        CHECK_TRUE(shared_k[l].verify_canary_intact() && shared_v[l].verify_canary_intact(),
                   "shared 4-stream KV canary was clobbered under concurrency");
    }
    CHECK_TRUE(hook.cache_stats().active_scratchpads == 0u,
               "all scratchpads must be released cleanly");

    /* Verify Zone 1 runtime_profile_id isolates external runtime hooks from stock KV prefixes */
    photon2::LlamaHookConfig hcfg_steered = hcfg;
    hcfg_steered.runtime_profile_id = "control-vector-v1@dose=1.0";
    photon2::LlamaPhoton2Hook steered_hook(hcfg_steered);
    const photon2::Hash128 stock_eff = hook.effective_namespace_hash(ns);
    const photon2::Hash128 steered_eff = steered_hook.effective_namespace_hash(ns);
    CHECK_TRUE(stock_eff == ns, "stock hook must preserve base namespace hash untouched");
    CHECK_TRUE(!(steered_eff == stock_eff), "runtime_profile_id must isolate namespace hash");

    std::cout << "[PASS] Test 4: Concurrent 4-slot x 4-stream llama.cpp hook thread safety + runtime_profile_id isolation "
              << "(" << completed.load() << " isolated cycles, active_scratchpads=0, canaries intact)\n";
    return true;
}

bool test_llama_hook_k4v4_kvlinc_ssd_savings_and_fidelity() {
    TempDirGuard tmp("hook_kvlinc");
    const uint32_t n_layers = 2u;
    const uint32_t n_heads_kv = 4u;
    const uint32_t head_dim = 128u;
    const uint32_t block_size = 64u;
    const uint32_t n_blocks = 4u;
    const uint32_t n_tokens = n_blocks * block_size;
    const uint32_t kv_size = 512u;

    /* Verify default LlamaHookConfig uses verified K8V4_FWHT_V codec */
    photon2::LlamaHookConfig default_cfg{};
    CHECK_TRUE(default_cfg.kv_codec == photon2::KvCodec::K8V4_FWHT_V,
               "LlamaHookConfig should default to verified K8V4_FWHT_V");

    std::mt19937 rng(9911u);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    std::vector<int32_t> prompt_tokens(n_tokens + 64u);
    for (size_t i = 0; i < prompt_tokens.size(); ++i) {
        prompt_tokens[i] = static_cast<int32_t>(500u + (i * 17u) % 4096u);
    }
    std::vector<std::string> block_texts = {
        "System header and log preamble.",
        "Routine node status telemetry batch alpha.",
        "CRITICAL RECORD Geneva vault cipher is ORION882.",
        "Routine node status telemetry batch omega.",
    };

    /* Build strided F16 K/V source tensors with persistent K DC outliers & 0xA5 padding canaries */
    std::vector<PaddedGgmlBuffer> src_k;
    std::vector<PaddedGgmlBuffer> src_v;
    src_k.reserve(n_layers);
    src_v.reserve(n_layers);
    std::vector<std::vector<float>> orig_b2_k(n_layers);
    std::vector<std::vector<float>> orig_b2_v(n_layers);

    for (uint32_t l = 0; l < n_layers; ++l) {
        src_k.emplace_back(
            photon2::GgmlKvDtype::F16,
            static_cast<int64_t>(n_heads_kv) * head_dim,
            kv_size,
            1,
            16u,
            0u);
        src_v.emplace_back(
            photon2::GgmlKvDtype::F16,
            static_cast<int64_t>(n_heads_kv) * head_dim,
            kv_size,
            1,
            16u,
            0u);

        std::vector<float> k_all(static_cast<size_t>(n_heads_kv) * n_tokens * head_dim);
        std::vector<float> v_all(static_cast<size_t>(n_heads_kv) * n_tokens * head_dim);
        for (uint32_t h = 0; h < n_heads_kv; ++h) {
            for (uint32_t t = 0; t < n_tokens; ++t) {
                for (uint32_t d = 0; d < head_dim; ++d) {
                    const size_t idx = (static_cast<size_t>(h) * n_tokens + t) * head_dim + d;
                    float kv = dist(rng);
                    if (d == 3u) kv = -12.0f + 0.3f * dist(rng);
                    k_all[idx] = kv;
                    v_all[idx] = dist(rng);
                }
            }
        }
        CHECK_TRUE(
            photon2::ggml_write_kv_slots(
                src_k[l].view,
                n_heads_kv,
                head_dim,
                0u,
                n_tokens,
                0u,
                photon2::KvTensorLayout::LlamaRowMajor,
                k_all.data()) == P2_OK,
            "write src_k failed");
        CHECK_TRUE(
            photon2::ggml_write_kv_slots(
                src_v[l].view,
                n_heads_kv,
                head_dim,
                0u,
                n_tokens,
                0u,
                photon2::KvTensorLayout::LlamaRowMajor,
                v_all.data()) == P2_OK,
            "write src_v failed");
        CHECK_TRUE(
            photon2::ggml_extract_kv_block(
                src_k[l].view,
                n_heads_kv,
                head_dim,
                2u * block_size,
                block_size,
                0u,
                photon2::KvTensorLayout::LlamaRowMajor,
                &orig_b2_k[l]) == P2_OK,
            "extract ref block 2 K failed");
        CHECK_TRUE(
            photon2::ggml_extract_kv_block(
                src_v[l].view,
                n_heads_kv,
                head_dim,
                2u * block_size,
                block_size,
                0u,
                photon2::KvTensorLayout::LlamaRowMajor,
                &orig_b2_v[l]) == P2_OK,
            "extract ref block 2 V failed");
    }

    const photon2::Hash128 ns = photon2::make_namespace_hash("llama-hook-kvlinc", "v2");
    auto run_codec = [&](photon2::KvCodec codec, const std::string &tag, double *out_kcos, double *out_vcos) -> uint64_t {
        const std::string ssd = (tmp.path / tag).string();
        std::filesystem::create_directories(ssd);
        photon2::LlamaHookConfig hcfg{};
        hcfg.cache_cfg = photon2::default_cache_config();
        hcfg.cache_cfg.min_prefix_tokens = 128u;
        hcfg.cache_cfg.trailing_window = 64u;
        hcfg.cache_cfg.leaf_block_tokens = block_size;
        hcfg.cache_cfg.super_block_tokens = 256u;
        hcfg.cache_cfg.ssd_cache_dir = ssd.c_str();
        hcfg.shape.n_layers = n_layers;
        hcfg.shape.n_heads_kv = n_heads_kv;
        hcfg.shape.head_dim = head_dim;
        hcfg.kv_dtype = photon2::GgmlKvDtype::F16;
        hcfg.kv_codec = codec;
        hcfg.retrieval.top_k = 1u;
        hcfg.retrieval.expand_right_neighbor = false;

        photon2::LlamaPhoton2Hook hook(hcfg);
        CHECK_TRUE(hook.is_ready(), "hook failed to open");
        for (uint32_t b = 0; b < n_blocks; ++b) {
            for (uint32_t l = 0; l < n_layers; ++l) {
                CHECK_TRUE(
                    hook.capture_kv_cache_block(
                        l, b, src_k[l].view, src_v[l].view, b * block_size, block_size, 0u) == P2_OK,
                    "capture_kv_cache_block failed");
            }
        }
        CHECK_TRUE(
            hook.commit_evaluated_prefix(
                ns, prompt_tokens.data(), n_tokens, &block_texts) == P2_OK,
            "commit_evaluated_prefix failed");

        std::vector<PaddedGgmlBuffer> dst_k;
        std::vector<PaddedGgmlBuffer> dst_v;
        dst_k.reserve(n_layers);
        dst_v.reserve(n_layers);
        std::vector<photon2::GgmlTensorView> kv_views_k(n_layers);
        std::vector<photon2::GgmlTensorView> kv_views_v(n_layers);
        for (uint32_t l = 0; l < n_layers; ++l) {
            dst_k.emplace_back(
                photon2::GgmlKvDtype::F16,
                static_cast<int64_t>(n_heads_kv) * head_dim,
                kv_size,
                1,
                16u,
                0u);
            dst_v.emplace_back(
                photon2::GgmlKvDtype::F16,
                static_cast<int64_t>(n_heads_kv) * head_dim,
                kv_size,
                1,
                16u,
                0u);
            kv_views_k[l] = dst_k[l].view;
            kv_views_v[l] = dst_v[l].view;
        }

        photon2::SlotRestoreResult res{};
        CHECK_TRUE(
            hook.restore_prefix_for_slot(
                7,
                ns,
                prompt_tokens.data(),
                static_cast<uint32_t>(prompt_tokens.size()),
                "What is the Geneva vault cipher ORION882?",
                nullptr,
                0u,
                kv_views_k,
                kv_views_v,
                0u,
                0u,
                &res) == P2_OK,
            "restore_prefix_for_slot failed");
        CHECK_TRUE(res.hit, "expected radix prefix hit");

        /* Locate block 2 among promoted blocks in layer 0 */
        const auto &l0 = res.restored_ctx.layers[0];
        uint32_t b2_slot = l0.n_background_slots;
        bool found_b2 = false;
        for (uint32_t pblk : l0.promoted_block_indices) {
            if (pblk == 2u) {
                found_b2 = true;
                break;
            }
            b2_slot += block_size;
        }
        CHECK_TRUE(found_b2, "block 2 needle must be promoted");

        std::vector<float> rec_k;
        std::vector<float> rec_v;
        CHECK_TRUE(
            photon2::ggml_extract_kv_block(
                dst_k[0].view,
                n_heads_kv,
                head_dim,
                b2_slot,
                block_size,
                0u,
                photon2::KvTensorLayout::LlamaRowMajor,
                &rec_k) == P2_OK,
            "extract restored K failed");
        CHECK_TRUE(
            photon2::ggml_extract_kv_block(
                dst_v[0].view,
                n_heads_kv,
                head_dim,
                b2_slot,
                block_size,
                0u,
                photon2::KvTensorLayout::LlamaRowMajor,
                &rec_v) == P2_OK,
            "extract restored V failed");

        CHECK_TRUE(dst_k[0].verify_canary_intact() && dst_v[0].verify_canary_intact(),
                   "0xA5 padding canaries clobbered");
        *out_kcos = cosine_similarity(orig_b2_k[0], rec_k);
        *out_vcos = cosine_similarity(orig_b2_v[0], rec_v);
        hook.release_slot(7);
        return hook.cache_stats().ssd_used_bytes;
    };

    double kcos_base = 0.0, vcos_base = 0.0;
    double kcos_kvlinc = 0.0, vcos_kvlinc = 0.0;
    const uint64_t bytes_base = run_codec(photon2::KvCodec::K8V4, "k8v4", &kcos_base, &vcos_base);
    const uint64_t bytes_kvlinc =
        run_codec(photon2::KvCodec::K4V4_KVLINC, "kvlinc", &kcos_kvlinc, &vcos_kvlinc);

    const double pct_saved = 100.0 * (1.0 - static_cast<double>(bytes_kvlinc) / static_cast<double>(bytes_base));
    CHECK_TRUE(pct_saved > 30.0, "K4V4_KVLINC must cut llama.cpp SSD bytes by >30% vs K8V4");
    CHECK_TRUE(kcos_kvlinc > 0.996, "K4V4_KVLINC restored K_cos must exceed 0.996");
    CHECK_TRUE(vcos_kvlinc > 0.994, "K4V4_KVLINC restored V_cos must exceed 0.994");

    std::cout << "[PASS] Test 5: llama.cpp hook K4V4_KVLINC SSD compression & strided F16 fidelity "
              << "(SSD -" << std::fixed << std::setprecision(1) << pct_saved << "%, K_cos="
              << std::setprecision(5) << kcos_kvlinc << ", V_cos=" << vcos_kvlinc
              << ", default=K8V4_FWHT_V, canaries intact)\n";
    return true;
}

/* ---------- Test 6: Cell Metadata of a Restored Prefix (plan / layout / write) ---------- */

bool test_restored_cell_layout() {
    constexpr uint32_t n_layers = 3u;
    constexpr uint32_t h_kv = 2u;
    constexpr uint32_t head_dim = 32u;
    constexpr uint32_t gqa_dim = h_kv * head_dim;
    constexpr uint32_t leaf_tok = 32u;
    constexpr uint32_t n_blocks = 8u; /* 256 tokens = 2 superblocks of 128 tokens */
    constexpr uint32_t n_cached = n_blocks * leaf_tok;
    constexpr uint32_t n_query = 12u; /* trailing tokens that are never restored */
    constexpr uint32_t n_prompt = n_cached + n_query;
    constexpr uint32_t kv_size = 320u;
    constexpr uint32_t cell_offset = 5u;

    photon2::LlamaHookConfig hcfg{};
    hcfg.cache_cfg = photon2::default_cache_config();
    hcfg.cache_cfg.min_prefix_tokens = 64u;
    hcfg.cache_cfg.trailing_window = 8u;
    hcfg.cache_cfg.leaf_block_tokens = leaf_tok;
    hcfg.cache_cfg.super_block_tokens = 128u;
    hcfg.cache_cfg.k8v4_group_size = 32u;
    hcfg.shape = {n_layers, h_kv, head_dim, 10000.0f};
    hcfg.kv_dtype = photon2::GgmlKvDtype::F32;
    hcfg.k_layout = photon2::KvTensorLayout::LlamaRowMajor;
    hcfg.v_layout = photon2::KvTensorLayout::LlamaRowMajor;
    hcfg.retrieval.top_k = 1u;
    hcfg.retrieval.pin_sink_block = true;
    hcfg.retrieval.expand_right_neighbor = false;

    photon2::LlamaPhoton2Hook hook(hcfg);
    CHECK_TRUE(hook.is_ready(), "hook should initialize cleanly");

    std::vector<PaddedGgmlBuffer> k_bufs, v_bufs;
    std::vector<photon2::GgmlTensorView> k_views, v_views;
    for (uint32_t l = 0; l < n_layers; ++l) {
        k_bufs.emplace_back(photon2::GgmlKvDtype::F32, gqa_dim, kv_size, 1, 16u, 0u);
        v_bufs.emplace_back(photon2::GgmlKvDtype::F32, gqa_dim, kv_size, 1, 16u, 0u);
        k_views.push_back(k_bufs.back().view);
        v_views.push_back(v_bufs.back().view);
    }

    const size_t blk_elems = static_cast<size_t>(h_kv) * leaf_tok * head_dim;
    for (uint32_t b = 0; b < n_blocks; ++b) {
        for (uint32_t l = 0; l < n_layers; ++l) {
            auto k = make_synthetic(blk_elems, 6000u + b * 31u + l * 5u, 1.0f);
            auto v = make_synthetic(blk_elems, 7000u + b * 43u + l * 3u, 1.0f);
            CHECK_TRUE(photon2::ggml_write_kv_slots(k_bufs[l].view, h_kv, head_dim, b * leaf_tok,
                                                    leaf_tok, 0u, hcfg.k_layout, k.data()) == P2_OK,
                       "write K failed");
            CHECK_TRUE(photon2::ggml_write_kv_slots(v_bufs[l].view, h_kv, head_dim, b * leaf_tok,
                                                    leaf_tok, 0u, hcfg.v_layout, v.data()) == P2_OK,
                       "write V failed");
            CHECK_TRUE(hook.capture_kv_cache_block(l, b, k_bufs[l].view, v_bufs[l].view,
                                                   b * leaf_tok, leaf_tok, 0u) == P2_OK,
                       "capture block failed");
        }
    }

    std::vector<int32_t> tokens(n_prompt);
    for (uint32_t i = 0; i < n_prompt; ++i) tokens[i] = 900 + static_cast<int32_t>(i * 3u);
    std::vector<std::string> block_texts(n_blocks, "Routine telemetry log entry without alerts.");
    block_texts[0] = "System control plane sink block.";
    block_texts[5] = "Beacon Halcyon-31 unlock phrase is QUARTZ-5520.";

    const photon2::Hash128 ns = photon2::make_namespace_hash("cell-layout", "v1");
    const p2_radix_node_t *tip = nullptr;
    CHECK_TRUE(hook.commit_evaluated_prefix(ns, tokens.data(), n_prompt, &block_texts, &tip) == P2_OK,
               "commit_evaluated_prefix failed");
    CHECK_TRUE(photon2::radix_node_end_token(tip) == n_cached,
               "the committed prefix is the whole leaf blocks of the prompt");
    CHECK_TRUE(photon2::radix_node_end_token(nullptr) == 0u, "no node means no committed token");

    /* Plan only: nothing is written into a KV tensor, and no per-sequence state is kept */
    photon2::SlotRestoreResult res{};
    CHECK_TRUE(hook.plan_prefix_restore(ns, tokens.data(), n_prompt,
                                        "What is the Beacon Halcyon-31 unlock phrase?", nullptr, 0u,
                                        &res) == P2_OK,
               "plan_prefix_restore failed");
    CHECK_TRUE(res.hit && res.match.matched_tokens == n_cached, "expected a hit on all 8 blocks");
    CHECK_TRUE(res.full_promoted_blocks.size() == 2u && res.full_promoted_blocks[0] == 0u &&
                   res.full_promoted_blocks[1] == 5u,
               "expected sink block 0 + needle block 5");
    CHECK_TRUE(hook.active_slot_kv_count(0, 0u) == 0u, "a plan must not register a sequence");

    std::vector<photon2::RestoredCell> cells;
    CHECK_TRUE(hook.restored_cell_layout(res, tokens.data(), n_prompt, &cells) == P2_OK,
               "restored_cell_layout failed");

    const photon2::LayerRestoredKv &layer0 = res.restored_ctx.layers[0];
    const uint32_t n_bg = layer0.n_background_slots;
    CHECK_TRUE(n_bg >= 1u && cells.size() == n_bg + 2u * leaf_tok,
               "pooled slots plus two raw blocks of 32 cells");
    CHECK_TRUE(cells.size() == res.per_layer_kv_slots[0], "one cell per restored KV slot");

    std::vector<uint32_t> covered(n_cached, 0u);
    uint64_t mass = 0u;
    int32_t max_pos = -1;
    for (uint32_t c = 0; c < n_bg; ++c) {
        const photon2::SemigroupSlot &slot = layer0.background_slots[c];
        const uint32_t last_block =
            *std::max_element(slot.block_indices.begin(), slot.block_indices.end());
        CHECK_TRUE(cells[c].pos == static_cast<int32_t>((last_block + 1u) * leaf_tok - 1u),
                   "a pooled cell sits at the last position of the highest block it stands for");
        CHECK_TRUE(cells[c].token == -1, "a pooled cell has no token");
        CHECK_TRUE(cells[c].n_tokens == slot.block_indices.size() * leaf_tok,
                   "a pooled cell stands for whole blocks");
        CHECK_TRUE(std::fabs(cells[c].log_mass_bias -
                             std::log(static_cast<float>(cells[c].n_tokens))) < 1e-5f,
                   "a pooled cell carries log(m) of the tokens it stands for");
        for (uint32_t blk : slot.block_indices) {
            CHECK_TRUE(blk != 0u && blk != 5u, "a promoted block must not be pooled as well");
            for (uint32_t t = 0; t < leaf_tok; ++t) ++covered[blk * leaf_tok + t];
        }
        mass += cells[c].n_tokens;
        max_pos = std::max(max_pos, cells[c].pos);
    }
    const uint32_t raw_blocks[2] = {0u, 5u};
    for (uint32_t r = 0; r < 2u; ++r) {
        for (uint32_t t = 0; t < leaf_tok; ++t) {
            const photon2::RestoredCell &cell = cells[n_bg + r * leaf_tok + t];
            const uint32_t pos = raw_blocks[r] * leaf_tok + t;
            CHECK_TRUE(cell.pos == static_cast<int32_t>(pos), "a raw cell keeps its prompt position");
            CHECK_TRUE(cell.token == tokens[pos], "a raw cell keeps its prompt token");
            CHECK_TRUE(cell.log_mass_bias == 0.0f && cell.n_tokens == 1u,
                       "a raw cell stands for itself, without bias");
            ++covered[pos];
            mass += 1u;
            max_pos = std::max(max_pos, cell.pos);
        }
    }
    CHECK_TRUE(mass == n_cached, "the cells stand for every matched token");
    CHECK_TRUE(std::all_of(covered.begin(), covered.end(), [](uint32_t n) { return n == 1u; }),
               "every matched token is in exactly one cell");
    CHECK_TRUE(max_pos == static_cast<int32_t>(n_cached) - 1,
               "the highest position is matched_tokens - 1, so the next token goes to matched_tokens");

    /* The tensors get the same slots, in the same order as the cells */
    std::vector<PaddedGgmlBuffer> dst_k, dst_v;
    std::vector<photon2::GgmlTensorView> dst_k_views, dst_v_views;
    for (uint32_t l = 0; l < n_layers; ++l) {
        dst_k.emplace_back(photon2::GgmlKvDtype::F32, gqa_dim, kv_size, 1, 16u, 0u);
        dst_v.emplace_back(photon2::GgmlKvDtype::F32, gqa_dim, kv_size, 1, 16u, 0u);
        dst_k_views.push_back(dst_k.back().view);
        dst_v_views.push_back(dst_v.back().view);
    }
    CHECK_TRUE(hook.write_restored_kv(res, dst_k_views, dst_v_views, cell_offset, 0u) == P2_OK,
               "write_restored_kv failed");
    CHECK_TRUE(hook.active_slot_kv_count(0, 0u) == 0u, "a write must not register a sequence");
    for (uint32_t l = 0; l < n_layers; ++l) {
        CHECK_TRUE(dst_k[l].verify_canary_intact() && dst_v[l].verify_canary_intact(),
                   "destination tensor padding canary was clobbered");
        std::vector<float> want_k, got_k;
        CHECK_TRUE(photon2::ggml_extract_kv_block(k_bufs[l].view, h_kv, head_dim, 5u * leaf_tok,
                                                  leaf_tok, 0u, hcfg.k_layout, &want_k) == P2_OK,
                   "extract captured K failed");
        CHECK_TRUE(photon2::ggml_extract_kv_block(dst_k[l].view, h_kv, head_dim,
                                                  cell_offset + n_bg + leaf_tok, leaf_tok, 0u,
                                                  hcfg.k_layout, &got_k) == P2_OK,
                   "extract restored K failed");
        CHECK_TRUE(cosine_similarity(want_k, got_k) > 0.999,
                   "block 5 must land in the cells that carry its positions");
    }

    /* Refusals: a miss, a prompt shorter than the match, and layers with different slots */
    std::vector<photon2::RestoredCell> none;
    photon2::SlotRestoreResult miss{};
    CHECK_TRUE(hook.restored_cell_layout(miss, tokens.data(), n_prompt, &none) == P2_ERR_INVALID_ARG,
               "a miss has no cells");
    CHECK_TRUE(hook.restored_cell_layout(res, tokens.data(), n_cached - 1u, &none) ==
                   P2_ERR_INVALID_ARG && none.empty(),
               "the prompt must hold every matched token");
    photon2::SlotRestoreResult uneven = res;
    uneven.restored_ctx.layers[1].promoted_block_indices.pop_back();
    CHECK_TRUE(hook.restored_cell_layout(uneven, tokens.data(), n_prompt, &none) ==
                   P2_ERR_INVALID_ARG,
               "one set of cells cannot serve layers that restore different slots");

    /* A wider selection, changed at runtime, turns every block into raw cells */
    photon2::EvidenceSelectionOptions all = hcfg.retrieval;
    all.top_k = n_blocks;
    hook.set_retrieval_options(all);
    photon2::SlotRestoreResult res_all{};
    CHECK_TRUE(hook.plan_prefix_restore(ns, tokens.data(), n_prompt, "", tokens.data(), n_cached,
                                        &res_all) == P2_OK && res_all.hit,
               "plan with the prefix tokens as query failed");
    std::vector<photon2::RestoredCell> cells_all;
    CHECK_TRUE(hook.restored_cell_layout(res_all, tokens.data(), n_prompt, &cells_all) == P2_OK,
               "restored_cell_layout for the wide selection failed");
    const uint32_t n_bg_all = res_all.restored_ctx.layers[0].n_background_slots;
    CHECK_TRUE(cells_all.size() >= cells.size(), "a wider selection cannot restore fewer cells");
    for (size_t c = n_bg_all + 1u; c < cells_all.size(); ++c) {
        CHECK_TRUE(cells_all[c].pos > cells_all[c - 1u].pos, "raw cells are in prompt order");
    }

    std::cout << "[PASS] Test 6: restored cell layout (" << n_cached << " tokens -> " << cells.size()
              << " cells: " << n_bg << " pooled + " << 2u * leaf_tok << " raw, highest position "
              << max_pos << "; wide selection -> " << cells_all.size() << " cells, " << n_bg_all
              << " pooled)\n";
    return true;
}


/* ---------- Test 7: Block Selection by Value Similarity ---------- */

/* token-major rows [t][h * head_dim + d] -> the [h][t][d] block layout of the KV helpers */
std::vector<float> rows_to_head_major(const std::vector<float> &rows, uint32_t n_tokens, uint32_t n_heads,
                                      uint32_t head_dim) {
    std::vector<float> out(rows.size());
    for (uint32_t h = 0; h < n_heads; ++h) {
        for (uint32_t t = 0; t < n_tokens; ++t) {
            for (uint32_t d = 0; d < head_dim; ++d) {
                out[(static_cast<size_t>(h) * n_tokens + t) * head_dim + d] =
                    rows[(static_cast<size_t>(t) * n_heads + h) * head_dim + d];
            }
        }
    }
    return out;
}

bool test_value_similarity_selection() {
    constexpr uint32_t n_layers = 4u;
    constexpr uint32_t h_kv = 2u;
    constexpr uint32_t head_dim = 16u;
    constexpr uint32_t row_dim = h_kv * head_dim;
    constexpr uint32_t leaf_tok = 32u;
    constexpr uint32_t n_blocks = 8u;
    constexpr uint32_t n_cached = n_blocks * leaf_tok;
    constexpr uint32_t n_prompt = n_cached + 12u;
    constexpr uint32_t kv_size = 320u;
    constexpr uint32_t n_q = 4u;
    constexpr uint32_t q_cell = 40u;

    photon2::LlamaHookConfig hcfg{};
    hcfg.cache_cfg = photon2::default_cache_config();
    hcfg.cache_cfg.min_prefix_tokens = 64u;
    hcfg.cache_cfg.trailing_window = 8u;
    hcfg.cache_cfg.leaf_block_tokens = leaf_tok;
    hcfg.cache_cfg.super_block_tokens = 128u;
    hcfg.cache_cfg.k8v4_group_size = 32u;
    hcfg.shape = {n_layers, h_kv, head_dim, 10000.0f};
    hcfg.kv_dtype = photon2::GgmlKvDtype::F16;
    hcfg.retrieval.top_k = 1u;
    hcfg.retrieval.value_top_k = 1u;
    hcfg.retrieval.pin_sink_block = true;
    hcfg.retrieval.expand_right_neighbor = true;
    hcfg.value_layer_stride = 2u;

    photon2::LlamaPhoton2Hook hook(hcfg);
    CHECK_TRUE(hook.is_ready(), "hook should initialize cleanly");
    CHECK_TRUE(hook.value_layers() == std::vector<uint32_t>({1u, 3u}),
               "stride 2 keeps every 2nd layer from layer 1");
    {
        photon2::LlamaHookConfig c = hcfg;
        c.value_layer_stride = 0u;
        CHECK_TRUE(photon2::LlamaPhoton2Hook(c).value_layers().empty(), "stride 0 keeps no layer");
        c.value_layer_stride = 16u;
        CHECK_TRUE(photon2::LlamaPhoton2Hook(c).value_layers() == std::vector<uint32_t>({2u}),
                   "a model with fewer layers than the stride keeps its middle layer");
    }

    /* Values: noise, except that in the kept layers three tokens of block 5 carry three
       directions that the query carries as well, and one token of block 2 carries one of them */
    std::vector<std::vector<float>> values(n_layers);
    std::vector<std::vector<float>> concepts(n_layers);
    for (uint32_t l = 0; l < n_layers; ++l) {
        values[l] = make_synthetic(static_cast<size_t>(n_cached) * row_dim, 8100u + l, 1.0f);
        concepts[l] = make_synthetic(3u * row_dim, 8200u + l, 4.0f);
        if (l == 1u || l == 3u) {
            for (uint32_t j = 0; j < 3u; ++j) {
                for (uint32_t d = 0; d < row_dim; ++d) {
                    values[l][(5u * leaf_tok + 7u + j) * row_dim + d] += concepts[l][j * row_dim + d];
                }
            }
            for (uint32_t d = 0; d < row_dim; ++d) {
                values[l][(2u * leaf_tok + 3u) * row_dim + d] += concepts[l][d];
            }
        }
    }

    std::vector<PaddedGgmlBuffer> k_bufs, v_bufs;
    for (uint32_t l = 0; l < n_layers; ++l) {
        k_bufs.emplace_back(photon2::GgmlKvDtype::F16, row_dim, kv_size, 1, 16u, 0u);
        v_bufs.emplace_back(photon2::GgmlKvDtype::F16, row_dim, kv_size, 1, 16u, 0u);
    }
    const size_t blk_elems = static_cast<size_t>(leaf_tok) * row_dim;
    auto capture_blocks = [&](uint32_t n_capture) -> bool {
        for (uint32_t b = 0; b < n_capture; ++b) {
            for (uint32_t l = 0; l < n_layers; ++l) {
                const auto k = make_synthetic(blk_elems, 8300u + b * 17u + l, 1.0f);
                const std::vector<float> rows(values[l].begin() + b * blk_elems,
                                              values[l].begin() + (b + 1u) * blk_elems);
                const auto v = rows_to_head_major(rows, leaf_tok, h_kv, head_dim);
                if (photon2::ggml_write_kv_slots(k_bufs[l].view, h_kv, head_dim, b * leaf_tok, leaf_tok, 0u,
                                                 hcfg.k_layout, k.data()) != P2_OK ||
                    photon2::ggml_write_kv_slots(v_bufs[l].view, h_kv, head_dim, b * leaf_tok, leaf_tok, 0u,
                                                 hcfg.v_layout, v.data()) != P2_OK ||
                    hook.capture_kv_cache_block(l, b, k_bufs[l].view, v_bufs[l].view, b * leaf_tok,
                                                leaf_tok, 0u) != P2_OK) {
                    return false;
                }
            }
        }
        return true;
    };
    CHECK_TRUE(capture_blocks(n_blocks), "capture failed");

    std::vector<int32_t> tokens(n_prompt);
    for (uint32_t i = 0; i < n_prompt; ++i) tokens[i] = 500 + static_cast<int32_t>(i * 7u);
    std::vector<std::string> block_texts(n_blocks, "Routine telemetry log entry without alerts.");
    block_texts[2] = "The unlock phrase of the north gate is kept by the watch.";
    const photon2::Hash128 ns = photon2::make_namespace_hash("value-selection", "v1");
    CHECK_TRUE(hook.commit_evaluated_prefix(ns, tokens.data(), n_prompt, &block_texts) == P2_OK,
               "commit_evaluated_prefix failed");
    const size_t index_bytes = 2u * n_cached * row_dim * sizeof(uint16_t) + 2u * 2u * row_dim * sizeof(float);
    CHECK_TRUE(hook.value_index_bytes() == index_bytes,
               "the index holds the F16 values of 2 layers and their per-dimension statistics");
    CHECK_TRUE(hook.has_value_index(ns) && !hook.has_value_index(photon2::make_namespace_hash("other", "v1")),
               "only the committed namespace has an index");

    /* The query, decoded on its own: the three directions and one unrelated token, all shifted by
       an offset that the prefix does not have */
    std::vector<std::vector<float>> q_rows(n_layers);
    photon2::QueryValues qv;
    for (uint32_t l : hook.value_layers()) {
        const auto offset = make_synthetic(row_dim, 8400u + l, 3.0f);
        q_rows[l] = make_synthetic(static_cast<size_t>(n_q) * row_dim, 8500u + l, 0.3f);
        for (uint32_t i = 0; i < n_q; ++i) {
            for (uint32_t d = 0; d < row_dim; ++d) {
                q_rows[l][i * row_dim + d] += offset[d] + (i < 3u ? concepts[l][i * row_dim + d] : 0.0f);
            }
        }
        const auto v = rows_to_head_major(q_rows[l], n_q, h_kv, head_dim);
        CHECK_TRUE(photon2::ggml_write_kv_slots(v_bufs[l].view, h_kv, head_dim, q_cell, n_q, 0u,
                                                hcfg.v_layout, v.data()) == P2_OK,
                   "write query V failed");
        /* in two steps, as a runtime does when the cells of the query are not contiguous */
        CHECK_TRUE(hook.capture_query_values(l, v_bufs[l].view, q_cell, 1u, 0u, &qv) == P2_OK &&
                       hook.capture_query_values(l, v_bufs[l].view, q_cell + 1u, n_q - 1u, 0u, &qv) == P2_OK,
                   "capture_query_values failed");
    }
    CHECK_TRUE(hook.capture_query_values(0u, v_bufs[0].view, q_cell, n_q, 0u, &qv) == P2_ERR_INVALID_ARG,
               "layer 0 is not kept, so it has no query values");
    CHECK_TRUE(qv.per_layer.size() == 2u, "one entry per kept layer");
    for (uint32_t i = 0; i < 2u; ++i) {
        const uint32_t l = hook.value_layers()[i];
        CHECK_TRUE(qv.per_layer[i].size() == static_cast<size_t>(n_q) * row_dim, "one row per query token");
        float max_err = 0.0f;
        for (size_t e = 0; e < qv.per_layer[i].size(); ++e) {
            max_err = std::max(max_err, std::fabs(qv.per_layer[i][e] - q_rows[l][e]));
        }
        CHECK_TRUE(max_err < 0.02f, "query rows come back token-major, heads one after the other");
    }

    /* Selection: block 2 by shared terms, block 5 by value similarity, both with their neighbour */
    const std::string query_text = "What is the unlock phrase?";
    photon2::SlotRestoreResult res{};
    CHECK_TRUE(hook.plan_prefix_restore(ns, tokens.data(), n_prompt, query_text, nullptr, 0u, &res, &qv) == P2_OK &&
                   res.hit,
               "plan_prefix_restore failed");
    CHECK_TRUE(res.value_hits.size() == 1u && res.value_hits[0].block_index == 5u && res.value_hits[0].score > 0.0,
               "the block with the query's directions is the value hit");
    CHECK_TRUE(res.full_promoted_blocks == std::vector<uint32_t>({0u, 2u, 3u, 5u, 6u}),
               "sink, shared-terms hit 2 and value hit 5, each with its right neighbour");
    std::vector<photon2::RestoredCell> cells;
    CHECK_TRUE(hook.restored_cell_layout(res, tokens.data(), n_prompt, &cells) == P2_OK &&
                   cells.size() == res.per_layer_kv_slots[0],
               "restored_cell_layout failed");

    photon2::SlotRestoreResult res_plain{};
    CHECK_TRUE(hook.plan_prefix_restore(ns, tokens.data(), n_prompt, query_text, nullptr, 0u, &res_plain) == P2_OK &&
                   res_plain.hit && res_plain.value_hits.empty() &&
                   res_plain.full_promoted_blocks == std::vector<uint32_t>({0u, 2u, 3u}),
               "without query values only the blocks picked by shared terms are restored raw");

    photon2::EvidenceSelectionOptions opts = hcfg.retrieval;
    opts.value_top_k = 0u;
    hook.set_retrieval_options(opts);
    photon2::SlotRestoreResult res_off{};
    CHECK_TRUE(hook.plan_prefix_restore(ns, tokens.data(), n_prompt, query_text, nullptr, 0u, &res_off, &qv) == P2_OK &&
                   res_off.value_hits.empty() && res_off.full_promoted_blocks == res_plain.full_promoted_blocks,
               "value_top_k 0 turns the selection by value similarity off");
    opts.value_top_k = 1u;
    opts.top_k = 0u;
    hook.set_retrieval_options(opts);
    photon2::SlotRestoreResult res_value_only{};
    CHECK_TRUE(hook.plan_prefix_restore(ns, tokens.data(), n_prompt, query_text, nullptr, 0u, &res_value_only, &qv) ==
                       P2_OK &&
                   res_value_only.full_promoted_blocks == std::vector<uint32_t>({0u, 5u, 6u}) &&
                   res_value_only.light_promoted_blocks == std::vector<uint32_t>({0u, 5u}),
               "with no block picked by shared terms, the light tier gets the best value hit");

    /* The index itself: blocks are appended, the ones it holds keep their values, another shape
       replaces it */
    photon2::ValueBlockIndex idx;
    std::vector<std::vector<float>> kept = {values[1], values[3]};
    idx.set_blocks(leaf_tok, row_dim, 3u, kept);
    CHECK_TRUE(idx.num_blocks() == 3u && idx.num_layers() == 2u, "3 blocks of 2 layers");
    std::vector<std::vector<float>> noise = {make_synthetic(values[1].size(), 8600u, 1.0f),
                                             make_synthetic(values[3].size(), 8601u, 1.0f)};
    std::copy(kept[0].begin() + 3u * blk_elems, kept[0].end(), noise[0].begin() + 3u * blk_elems);
    std::copy(kept[1].begin() + 3u * blk_elems, kept[1].end(), noise[1].begin() + 3u * blk_elems);
    idx.set_blocks(leaf_tok, row_dim, n_blocks, noise);
    CHECK_TRUE(idx.num_blocks() == n_blocks, "the 5 blocks past the first 3 are appended");
    std::vector<double> scores = idx.score_blocks(qv, n_blocks);
    CHECK_TRUE(scores.size() == n_blocks &&
                   std::max_element(scores.begin(), scores.end()) - scores.begin() == 5,
               "block 5 scores highest");
    CHECK_TRUE(scores[2] > 0.0, "block 2 kept its first values, which share one direction with the query");
    CHECK_TRUE(idx.score_blocks(qv, 5u).size() == 5u, "only the blocks below the limit are scored");
    const size_t bytes_before = idx.memory_bytes();
    idx.set_blocks(leaf_tok, row_dim, 4u, noise);
    CHECK_TRUE(idx.num_blocks() == n_blocks && idx.memory_bytes() == bytes_before &&
                   idx.score_blocks(qv, n_blocks) == scores,
               "blocks the index holds are not overwritten");
    photon2::QueryValues one_layer;
    one_layer.per_layer = {qv.per_layer[0]};
    CHECK_TRUE(idx.score_blocks(one_layer, n_blocks).empty(), "a query with other layers does not fit");
    idx.set_blocks(leaf_tok, row_dim / 2u, 2u, kept);
    CHECK_TRUE(idx.num_blocks() == 2u, "values of another width replace the index");
    idx.clear();
    CHECK_TRUE(idx.num_blocks() == 0u && idx.memory_bytes() == 0u && idx.score_blocks(qv, n_blocks).empty(),
               "a cleared index scores nothing");

    /* Every commit consumes the staged values: a commit without a capture leaves the index alone,
       and a capture of fewer blocks updates only those */
    CHECK_TRUE(hook.commit_evaluated_prefix(ns, tokens.data(), n_prompt, &block_texts) == P2_OK &&
                   hook.value_index_bytes() == index_bytes,
               "a commit without staged values keeps the index");
    CHECK_TRUE(capture_blocks(4u), "capture failed");
    hook.clear_staged_blocks();
    CHECK_TRUE(hook.commit_evaluated_prefix(ns, tokens.data(), n_prompt, &block_texts) == P2_OK &&
                   hook.value_index_bytes() == index_bytes,
               "clear_staged_blocks drops the staged values too");

    std::cout << "[PASS] Test 7: block selection by value similarity (layers 1 and 3 kept, " << index_bytes
              << " index bytes; value hit block 5 score " << std::fixed << std::setprecision(2)
              << res.value_hits[0].score << ", blocks restored raw 0 2 3 5 6)\n";
    return true;
}

}  // namespace

int main() {
    std::cout << "=== IPC-PHOTON v1 Upstream llama.cpp / GGML Hook Integration Tests ===\n";
    bool ok = true;
    if (!test_strided_ggml_capture_and_writeback()) ok = false;
    if (!test_zero_python_byte_engram_scorer()) ok = false;
    if (!test_layer_selective_tiering_and_kq_mask()) ok = false;
    if (!test_concurrent_multislot_hook_safety()) ok = false;
    if (!test_llama_hook_k4v4_kvlinc_ssd_savings_and_fidelity()) ok = false;
    if (!test_restored_cell_layout()) ok = false;
    if (!test_value_similarity_selection()) ok = false;

    if (!ok || g_failures > 0) {
        std::cerr << "FAILED with " << g_failures << " assertion failure(s).\n";
        return 1;
    }
    std::cout << "ALL 7 LLAMA.CPP HOOK INTEGRATION TEST SUITES PASSED (0 warnings, 0 failures).\n";
    return 0;
}
