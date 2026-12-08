/*
 * Copyright 2026 photon2 Contributors
 * Licensed under the Apache License, Version 2.0 (Apache-2.0)
 *
 * End-to-end check of the IPC-PHOTON v1 llama.cpp patch against a real GGUF model.
 *
 * It decodes a prompt, commits its prefix to the photon2 cache, clears the KV cache,
 * restores the prefix, decodes only the trailing tokens and compares their logits with
 * the full decode. Built from inside a patched llama.cpp tree only (see ../patches and
 * CMakeLists.txt next to this file): it calls the C++ members the patch adds to
 * `llama_context`, for which there is no public C API.
 *
 * Exit code 0 if every check passed.
 */

#include "llama.h"

#include "llama-context.h"
#include "llama-kv-cache.h"

#include "llama_photon2_hook.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

struct Options {
    std::string model_path;
    std::string ssd_dir;          /* empty = RAM-only cache */
    std::string codec = "k8v4_fwht_v";
    std::string flash = "auto";   /* auto | on | off */
    std::string kv_type = "f16";  /* f16 | f32 */
    bool kv_unified = false;      /* unified KV cache, which enables the kv_rows attention */
    int32_t n_gpu_layers = -2;    /* -2 = the default of llama.cpp (all layers if a GPU backend is built) */
    uint32_t n_ctx = 1024;
    uint32_t n_doc = 456;         /* document tokens before the query */
    uint32_t leaf = 32;
    uint32_t super = 128;
    uint32_t window = 16;
    uint32_t min_prefix = 64;
    uint32_t top_k = 2;
    int32_t threads = 4;
    double max_kl_raw = 0.05;     /* mean KL bound when every block is restored raw */
};

struct Metrics {
    double kl_mean = 0.0;
    double kl_max = 0.0;
    double max_abs = 0.0;
    double top1 = 0.0;
};

int g_failures = 0;

void check(bool ok, const char *what) {
    std::printf("  [%s] %s\n", ok ? "ok" : "FAIL", what);
    if (!ok) {
        ++g_failures;
    }
}

void log_callback(enum ggml_log_level level, const char *text, void * /*user*/) {
    if (level == GGML_LOG_LEVEL_WARN || level == GGML_LOG_LEVEL_ERROR) {
        std::fputs(text, stderr);
    }
}

double now_ms() {
    using clock = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(clock::now().time_since_epoch()).count();
}

/* log-softmax in double precision */
void log_softmax(const float *logits, int n, std::vector<double> &out) {
    out.resize(static_cast<size_t>(n));
    double mx = logits[0];
    for (int i = 1; i < n; ++i) {
        mx = std::max<double>(mx, logits[i]);
    }
    double sum = 0.0;
    for (int i = 0; i < n; ++i) {
        sum += std::exp(static_cast<double>(logits[i]) - mx);
    }
    const double lse = mx + std::log(sum);
    for (int i = 0; i < n; ++i) {
        out[static_cast<size_t>(i)] = static_cast<double>(logits[i]) - lse;
    }
}

/* ref and test hold n_rows rows of n_vocab logits */
Metrics compare(const std::vector<float> &ref, const std::vector<float> &test, int n_vocab) {
    Metrics m{};
    const size_t n_rows = ref.size() / static_cast<size_t>(n_vocab);
    std::vector<double> lp;
    std::vector<double> lq;
    size_t agree = 0;
    for (size_t r = 0; r < n_rows; ++r) {
        const float *a = ref.data() + r * static_cast<size_t>(n_vocab);
        const float *b = test.data() + r * static_cast<size_t>(n_vocab);
        log_softmax(a, n_vocab, lp);
        log_softmax(b, n_vocab, lq);
        double kl = 0.0;
        int arg_a = 0;
        int arg_b = 0;
        for (int i = 0; i < n_vocab; ++i) {
            kl += std::exp(lp[static_cast<size_t>(i)]) *
                  (lp[static_cast<size_t>(i)] - lq[static_cast<size_t>(i)]);
            m.max_abs = std::max(m.max_abs, std::fabs(static_cast<double>(a[i]) - b[i]));
            if (a[i] > a[arg_a]) arg_a = i;
            if (b[i] > b[arg_b]) arg_b = i;
        }
        kl = std::max(kl, 0.0);
        m.kl_mean += kl;
        m.kl_max = std::max(m.kl_max, kl);
        agree += (arg_a == arg_b) ? 1u : 0u;
    }
    if (n_rows > 0) {
        m.kl_mean /= static_cast<double>(n_rows);
        m.top1 = static_cast<double>(agree) / static_cast<double>(n_rows);
    }
    return m;
}

void print_metrics(const char *name, const Metrics &m) {
    std::printf("  %-34s mean KL %.6f | max KL %.6f | top-1 agreement %5.1f%% | max |dlogit| %.4f\n",
                name, m.kl_mean, m.kl_max, 100.0 * m.top1, m.max_abs);
}

/* decode tokens[first, last) of sequence 0 at positions first .. last - 1, return their logits */
bool decode_range(llama_context *ctx, const std::vector<llama_token> &tokens,
                  uint32_t first, uint32_t last, int n_vocab, std::vector<float> *out_logits) {
    llama_batch_ext *batch = llama_batch_ext_init(ctx);
    if (!batch) {
        return false;
    }
    bool ok = true;
    for (uint32_t i = first; i < last && ok; ++i) {
        const int32_t idx = llama_batch_ext_add_token(batch, 0, tokens[i]);
        const llama_pos pos = static_cast<llama_pos>(i);
        ok = idx >= 0 && llama_batch_ext_set_pos(batch, idx, &pos) &&
             llama_batch_ext_set_output_logits(batch, idx, true);
    }
    ok = ok && llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) == 0;
    if (ok && out_logits) {
        out_logits->resize(static_cast<size_t>(last - first) * static_cast<size_t>(n_vocab));
        for (uint32_t i = first; i < last && ok; ++i) {
            const float *row = llama_get_logits_ith(ctx, static_cast<int32_t>(i - first));
            ok = row != nullptr;
            if (ok) {
                std::memcpy(out_logits->data() + static_cast<size_t>(i - first) * static_cast<size_t>(n_vocab),
                            row, static_cast<size_t>(n_vocab) * sizeof(float));
            }
        }
    }
    llama_batch_ext_free(batch);
    return ok;
}

std::vector<llama_token> tokenize(const llama_vocab *vocab, const std::string &text, bool add_special) {
    std::vector<llama_token> out(text.size() + 16u);
    const int32_t n = llama_tokenize(vocab, text.c_str(), static_cast<int32_t>(text.size()),
                                     out.data(), static_cast<int32_t>(out.size()), add_special, false);
    out.resize(n > 0 ? static_cast<size_t>(n) : 0u);
    return out;
}

/* a document of short varied sentences with one fact the query asks for */
std::string make_document(size_t n_sentences) {
    static const char *names[] = {"Lily", "Tom", "Mia", "Ben", "Sara", "Max", "Anna", "Leo"};
    static const char *animals[] = {"cat", "dog", "bird", "rabbit", "bear", "fox", "frog", "mouse"};
    static const char *things[] = {"ball", "book", "hat", "kite", "boat", "cake", "drum", "lamp"};
    static const char *colors[] = {"red", "green", "yellow", "purple", "orange", "white", "pink"};
    static const char *places[] = {"park", "forest", "garden", "beach", "kitchen", "river", "school"};
    std::string doc;
    for (size_t i = 0; i < n_sentences; ++i) {
        if (i == n_sentences / 3) {
            doc += "The blue dragon told everyone that his secret word was pineapple. ";
        }
        doc += std::string("One day ") + names[i % 8] + " the " + animals[(i * 3 + 1) % 8] +
               " found a " + colors[(i * 5 + 2) % 7] + " " + things[(i * 7 + 3) % 8] +
               " in the " + places[(i * 2 + i / 7) % 7] + " and was very happy. ";
    }
    return doc;
}

bool parse_args(int argc, char **argv, Options *opt) {
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> const char * { return (i + 1 < argc) ? argv[++i] : nullptr; };
        const char *v = nullptr;
        if (a == "-m" || a == "--model") { if (!(v = next())) return false; opt->model_path = v; }
        else if (a == "--ssd-dir") { if (!(v = next())) return false; opt->ssd_dir = v; }
        else if (a == "--codec") { if (!(v = next())) return false; opt->codec = v; }
        else if (a == "--flash") { if (!(v = next())) return false; opt->flash = v; }
        else if (a == "--kv-type") { if (!(v = next())) return false; opt->kv_type = v; }
        else if (a == "--kv-unified") { opt->kv_unified = true; }
        else if (a == "--n-gpu-layers") { if (!(v = next())) return false; opt->n_gpu_layers = std::atoi(v); }
        else if (a == "--n-ctx") { if (!(v = next())) return false; opt->n_ctx = static_cast<uint32_t>(std::atoi(v)); }
        else if (a == "--n-doc") { if (!(v = next())) return false; opt->n_doc = static_cast<uint32_t>(std::atoi(v)); }
        else if (a == "--leaf") { if (!(v = next())) return false; opt->leaf = static_cast<uint32_t>(std::atoi(v)); }
        else if (a == "--super") { if (!(v = next())) return false; opt->super = static_cast<uint32_t>(std::atoi(v)); }
        else if (a == "--window") { if (!(v = next())) return false; opt->window = static_cast<uint32_t>(std::atoi(v)); }
        else if (a == "--top-k") { if (!(v = next())) return false; opt->top_k = static_cast<uint32_t>(std::atoi(v)); }
        else if (a == "--threads") { if (!(v = next())) return false; opt->threads = std::atoi(v); }
        else if (a == "--max-kl-raw") { if (!(v = next())) return false; opt->max_kl_raw = std::atof(v); }
        else return false;
    }
    return !opt->model_path.empty();
}

bool parse_codec(const std::string &name, photon2::KvCodec *out) {
    if (name == "k8v4") { *out = photon2::KvCodec::K8V4; return true; }
    if (name == "k8v4_fwht_v") { *out = photon2::KvCodec::K8V4_FWHT_V; return true; }
    if (name == "k4v4_fwht_lut") { *out = photon2::KvCodec::K4V4_FWHT_LUT; return true; }
    if (name == "k4v4_kvlinc") { *out = photon2::KvCodec::K4V4_KVLINC; return true; }
    return false;
}

}  // namespace

int main(int argc, char **argv) {
    Options opt;
    photon2::KvCodec codec = photon2::KvCodec::K8V4_FWHT_V;
    if (!parse_args(argc, argv, &opt) || !parse_codec(opt.codec, &codec) ||
        (opt.flash != "auto" && opt.flash != "on" && opt.flash != "off") ||
        (opt.kv_type != "f16" && opt.kv_type != "f32")) {
        std::fprintf(stderr,
            "usage: %s -m model.gguf [--codec k8v4|k8v4_fwht_v|k4v4_fwht_lut|k4v4_kvlinc]\n"
            "          [--flash auto|on|off] [--kv-type f16|f32] [--kv-unified] [--n-ctx N] [--n-doc N]\n"
            "          [--leaf N] [--super N] [--window N] [--top-k N] [--threads N]\n"
            "          [--ssd-dir DIR] [--max-kl-raw X] [--n-gpu-layers N]\n", argv[0]);
        return 2;
    }

    llama_log_set(log_callback, nullptr);
    llama_backend_init();

    llama_model_params mparams = llama_model_default_params();
    if (opt.n_gpu_layers != -2) {
        mparams.n_gpu_layers = opt.n_gpu_layers;
    }
    llama_model *model = llama_model_load_from_file(opt.model_path.c_str(), mparams);
    if (!model) {
        std::fprintf(stderr, "failed to load %s\n", opt.model_path.c_str());
        return 2;
    }
    const llama_vocab *vocab = llama_model_get_vocab(model);
    const int n_vocab = llama_vocab_n_tokens(vocab);

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx = opt.n_ctx;
    cparams.n_batch = opt.n_ctx;
    cparams.n_ubatch = opt.n_ctx;
    cparams.n_seq_max = 1;
    cparams.n_threads = opt.threads;
    cparams.n_threads_batch = opt.threads;
    cparams.no_perf = true;
    cparams.flash_attn_type = opt.flash == "on" ? LLAMA_FLASH_ATTN_TYPE_ENABLED
                            : opt.flash == "off" ? LLAMA_FLASH_ATTN_TYPE_DISABLED
                            : LLAMA_FLASH_ATTN_TYPE_AUTO;
    cparams.type_k = opt.kv_type == "f32" ? GGML_TYPE_F32 : GGML_TYPE_F16;
    cparams.type_v = cparams.type_k;
    cparams.kv_unified = opt.kv_unified;

    llama_context *ctx = llama_init_from_model(model, cparams);
    if (!ctx) {
        std::fprintf(stderr, "failed to create the context\n");
        return 2;
    }
    llama_memory_t mem = llama_get_memory(ctx);
    auto *kv = dynamic_cast<llama_kv_cache *>(mem);

    /* ---- prompt: document + query ---- */
    const std::string query_text = "What was the secret word of the blue dragon? His secret word was";
    std::vector<llama_token> tokens = tokenize(vocab, make_document(64), true);
    const std::vector<llama_token> query = tokenize(vocab, " " + query_text, false);
    if (tokens.size() < opt.n_doc || query.empty()) {
        std::fprintf(stderr, "the document has %zu tokens, need %u\n", tokens.size(), opt.n_doc);
        return 2;
    }
    tokens.resize(opt.n_doc);
    tokens.insert(tokens.end(), query.begin(), query.end());
    const uint32_t n_tokens = static_cast<uint32_t>(tokens.size());
    if (n_tokens + 1u > opt.n_ctx || n_tokens <= opt.window) {
        std::fprintf(stderr, "the prompt has %u tokens, the context %u\n", n_tokens, opt.n_ctx);
        return 2;
    }
    const uint32_t n_blocks = n_tokens / opt.leaf;
    const uint32_t expect_committed = n_blocks * opt.leaf;
    const uint32_t expect_matched = ((n_tokens - opt.window) / opt.leaf) * opt.leaf;

    /* ---- attach photon2 ---- */
    photon2::LlamaHookConfig hcfg{};
    hcfg.cache_cfg = photon2::default_cache_config();
    hcfg.cache_cfg.leaf_block_tokens = opt.leaf;
    hcfg.cache_cfg.super_block_tokens = opt.super;
    hcfg.cache_cfg.trailing_window = opt.window;
    hcfg.cache_cfg.min_prefix_tokens = opt.min_prefix;
    hcfg.cache_cfg.ssd_cache_dir = opt.ssd_dir.empty() ? nullptr : opt.ssd_dir.c_str();
    hcfg.kv_codec = codec;
    hcfg.retrieval.top_k = opt.top_k;

    char desc[256] = {0};
    llama_model_desc(model, desc, sizeof(desc));
    const photon2::Hash128 ns = photon2::make_namespace_hash(desc, "photon2-llama-e2e");

    std::printf("=== IPC-PHOTON v1 llama.cpp end-to-end check ===\n");
    std::printf("model: %s\n", desc);
    std::printf("prompt: %u tokens (%u document + %zu query), leaf %u, super %u, window %u, top_k %u, "
                "codec %s, kv %s, flash %s\n",
                n_tokens, opt.n_doc, query.size(), opt.leaf, opt.super, opt.window, opt.top_k,
                opt.codec.c_str(), opt.kv_type.c_str(), opt.flash.c_str());

    std::printf("[1] attach\n");
    const bool attached = kv != nullptr && ctx->init_photon2_cache(hcfg);
    check(attached, "llama_context::init_photon2_cache");
    if (!attached) {
        return 1;
    }
    {
        /* where the K/V tensors live says which backend runs the attention */
        const ggml_backend_buffer_t kv_buf = kv->get_k_storage(0)->buffer;
        std::printf("  flash_attn %d, kv_rows %d, v_trans %d, kv buffer %s (%s)\n",
                    ctx->get_cparams().flash_attn ? 1 : 0, ctx->get_cparams().fused_kv_rows ? 1 : 0,
                    kv->get_v_trans() ? 1 : 0, ggml_backend_buffer_name(kv_buf),
                    ggml_backend_buffer_is_host(kv_buf) ? "host memory" : "not host memory");
    }

    /* ---- [2] reference: full decode, then commit ---- */
    std::printf("[2] full decode and commit\n");
    std::vector<float> ref_all;
    double t0 = now_ms();
    check(decode_range(ctx, tokens, 0, n_tokens, n_vocab, &ref_all), "decode the whole prompt");
    const double ms_full = now_ms() - t0;

    uint32_t n_committed = 0;
    t0 = now_ms();
    int32_t st = ctx->photon2_commit_prefix(0, ns, tokens.data(), n_tokens, &n_committed);
    const double ms_commit = now_ms() - t0;
    std::printf("  commit status %d, committed %u of %u tokens (expected %u)\n",
                st, n_committed, n_tokens, expect_committed);
    check(st == P2_OK && n_committed == expect_committed, "every complete leaf block is committed");

    const uint32_t matched = expect_matched;
    const uint32_t n_trail = n_tokens - matched;

    /* ---- [3] reference: the exact prefix kept, the trailing tokens decoded as their own batch ---- */
    /* Every restore below decodes the trailing tokens the same way. The logits of the single
       batch are not the reference: a backend may take another code path for a batch of this
       size (BLAS for large matrices on CPU), which alone moves the logits a little. */
    std::printf("[3] reference and controls (trailing %u tokens at positions %u .. %u)\n",
                n_trail, matched, n_tokens - 1);
    std::vector<float> ref;
    check(llama_memory_seq_rm(mem, 0, static_cast<llama_pos>(matched), -1) &&
          decode_range(ctx, tokens, matched, n_tokens, n_vocab, &ref), "decode after the exact prefix");
    std::vector<float> out;
    {
        const std::vector<float> single(ref_all.begin() + static_cast<std::ptrdiff_t>(matched) * n_vocab,
                                        ref_all.end());
        const Metrics m_single = compare(ref, single, n_vocab);
        print_metrics("single batch (batch-size noise)", m_single);
        check(m_single.kl_mean < 1e-3, "single batch and split decode agree");
    }

    /* ---- no prefix at all: what a restore that nothing attends to looks like ---- */
    llama_memory_clear(mem, true);
    check(decode_range(ctx, tokens, matched, n_tokens, n_vocab, &out), "decode without any prefix");
    const Metrics m_none = compare(ref, out, n_vocab);
    print_metrics("no prefix (lower bound)", m_none);

    /* ---- [4] restore with every block raw ---- */
    std::printf("[4] restore, every block raw\n");
    {
        /* the whole prompt as the query and no top-k limit select every block */
        photon2::LlamaPhoton2Hook *hook = ctx->get_photon2_hook();
        const photon2::EvidenceSelectionOptions saved = hook->config().retrieval;
        photon2::EvidenceSelectionOptions all = saved;
        all.top_k = n_blocks;
        hook->set_retrieval_options(all);

        llama_memory_clear(mem, true);
        photon2::SlotRestoreResult res{};
        t0 = now_ms();
        st = ctx->photon2_restore_prefix(0, ns, tokens.data(), n_tokens, "", tokens.data(), n_tokens, &res);
        const double ms_restore = now_ms() - t0;
        hook->set_retrieval_options(saved);

        const uint32_t n_cells = kv->get_cells(0).seq_n_cells(0);
        std::printf("  status %d, hit %d, matched %u, cells %u, raw blocks %zu, tier %d\n",
                    st, res.hit ? 1 : 0, res.match.matched_tokens, n_cells,
                    res.full_promoted_blocks.size(), static_cast<int>(res.match.tier));
        check(st == P2_OK && res.hit && res.match.matched_tokens == matched, "the committed prefix is matched");
        check(n_cells == matched, "one cell per prefix token");
        check(llama_memory_seq_pos_min(mem, 0) == 0 &&
              llama_memory_seq_pos_max(mem, 0) == static_cast<llama_pos>(matched) - 1,
              "the sequence holds positions 0 .. matched - 1");

        t0 = now_ms();
        check(decode_range(ctx, tokens, matched, n_tokens, n_vocab, &out), "decode the trailing tokens");
        const double ms_trail = now_ms() - t0;
        const Metrics m_raw = compare(ref, out, n_vocab);
        print_metrics("restored, all raw", m_raw);
        check(m_raw.kl_mean < opt.max_kl_raw, "raw restore stays close to the full decode (--max-kl-raw)");
        check(m_raw.kl_mean < m_none.kl_mean, "raw restore is closer to the full decode than no prefix");
        std::printf("  timing (not a benchmark): full decode %.1f ms, commit %.1f ms, restore %.1f ms, "
                    "trailing decode %.1f ms\n", ms_full, ms_commit, ms_restore, ms_trail);

        check(llama_state_seq_get_size(ctx, 0) > 0, "a sequence without pooled cells can be saved");
    }

    /* ---- [5] restore with pooled background cells ---- */
    std::printf("[5] restore, top-%u blocks raw and the rest pooled\n", opt.top_k);
    {
        photon2::SlotRestoreResult res{};

        /* 5a. the same cells with the log(m) bias taken off again */
        llama_memory_clear(mem, true);
        st = ctx->photon2_restore_prefix(0, ns, tokens.data(), n_tokens, query_text,
                                         query.data(), static_cast<uint32_t>(query.size()), &res);
        std::vector<photon2::RestoredCell> layout;
        const bool have_layout = st == P2_OK && res.hit &&
            ctx->get_photon2_hook()->restored_cell_layout(res, tokens.data(), n_tokens, &layout) == P2_OK;
        check(have_layout, "restore with pooled cells");
        if (!have_layout) {
            return 1;
        }

        uint32_t n_pooled = 0;
        uint32_t n_pooled_tokens = 0;
        uint32_t first_cell = kv->get_cells(0).size();
        for (const auto &c : layout) {
            if (c.token < 0) {
                ++n_pooled;
                n_pooled_tokens += c.n_tokens;
            }
        }
        for (const auto &pc : kv->get_cells(0).seq_pos_get(0)) {
            first_cell = std::min(first_cell, pc.second);
        }
        std::printf("  matched %u tokens -> %zu cells: %u pooled (standing for %u tokens) + %zu raw; raw blocks:",
                    res.match.matched_tokens, layout.size(), n_pooled, n_pooled_tokens,
                    layout.size() - n_pooled);
        for (uint32_t b : res.full_promoted_blocks) {
            std::printf(" %u", b);
        }
        std::printf("\n");
        check(res.match.matched_tokens == matched, "the committed prefix is matched");
        check(n_pooled > 0, "some blocks are pooled");
        check(kv->get_cells(0).seq_n_cells(0) == layout.size(), "one cell per restored slot");
        check(llama_memory_seq_pos_max(mem, 0) == static_cast<llama_pos>(matched) - 1,
              "the last position of the sequence is matched - 1");

        Metrics m_nobias{};
        {
            std::vector<llama_kv_cache::photon2_cell> cells;
            for (const auto &c : layout) {
                cells.push_back({c.pos, c.token, 0.0f});
            }
            /* the cells are found again at the same place, so their K and V stay as restored */
            const int32_t head = kv->photon2_set_cells(0, cells);
            check(head == static_cast<int32_t>(first_cell), "cells re-registered in place without the bias");
            check(decode_range(ctx, tokens, matched, n_tokens, n_vocab, &out), "decode the trailing tokens");
            m_nobias = compare(ref, out, n_vocab);
        }

        /* 5b. the real thing */
        llama_memory_clear(mem, true);
        st = ctx->photon2_restore_prefix(0, ns, tokens.data(), n_tokens, query_text,
                                         query.data(), static_cast<uint32_t>(query.size()), &res);
        check(st == P2_OK && res.hit, "restore with pooled cells again");
        check(decode_range(ctx, tokens, matched, n_tokens, n_vocab, &out), "decode the trailing tokens");
        const Metrics m_pooled = compare(ref, out, n_vocab);
        print_metrics("restored, pooled, log(m) bias", m_pooled);
        print_metrics("restored, pooled, bias removed", m_nobias);
        check(m_pooled.kl_mean < m_none.kl_mean, "pooled restore is closer to the full decode than no prefix");
        check(std::fabs(m_pooled.kl_mean - m_nobias.kl_mean) > 1e-9, "the log(m) bias reaches the attention");

        /* a pooled cell cannot be written to a state file, the save has to fail instead of dropping the bias */
        std::fprintf(stderr, "(an error about pooled photon2 cells is expected here)\n");
        check(llama_state_seq_get_size(ctx, 0) == 0, "saving a sequence with pooled cells is refused");

        /* the sequence continues at position n_tokens */
        std::vector<llama_token> more = tokens;
        more.push_back(tokens.back());
        check(decode_range(ctx, more, n_tokens, n_tokens + 1u, n_vocab, nullptr), "the next token decodes");

        /* committing again must neither fail nor take the pooled cells for tokens */
        uint32_t n_again = 0;
        st = ctx->photon2_commit_prefix(0, ns, tokens.data(), n_tokens, &n_again);
        check(st == P2_OK && n_again == expect_committed, "commit after a restore keeps the committed prefix");
    }

    /* ---- [6] the bias goes away with the cells ---- */
    std::printf("[6] after the restore\n");
    check(llama_memory_seq_rm(mem, 0, -1, -1) &&
          decode_range(ctx, tokens, 0, n_tokens, n_vocab, &out), "remove the sequence and decode the whole prompt");
    {
        const Metrics m_again = compare(ref_all, out, n_vocab);
        print_metrics("full decode after a restore", m_again);
        check(m_again.max_abs < 1e-3, "no bias is left on reused cells");
    }

    const photon2::CacheStats stats = ctx->get_photon2_hook()->cache_stats();
    std::printf("cache: %llu blocks committed, %llu lookups, %llu ssd writes, %llu ssd reads, %llu ssd bytes\n",
                static_cast<unsigned long long>(stats.committed_blocks),
                static_cast<unsigned long long>(stats.radix_lookups),
                static_cast<unsigned long long>(stats.ssd_writes),
                static_cast<unsigned long long>(stats.ssd_reads),
                static_cast<unsigned long long>(stats.ssd_used_bytes));

    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();

    if (g_failures != 0) {
        std::printf("FAILED: %d check(s)\n", g_failures);
        return 1;
    }
    std::printf("ALL CHECKS PASSED\n");
    return 0;
}
