/*
 * Copyright 2026 photon2 Contributors
 * Licensed under the Apache License, Version 2.0 (Apache-2.0)
 *
 * Needle question answering through the IPC-PHOTON v1 llama.cpp patch, on a chat model.
 *
 * A long document is decoded once together with a first question and committed to the
 * photon2 cache. Every further question about the same document is then answered five
 * ways, and each answer is compared with the one after the exact prefix:
 *
 *   - restored, the blocks picked for the question raw and the rest pooled (the real thing)
 *   - the same cells without the log(m) bias
 *   - the same cells with the pooled ones hidden (what the picked blocks do alone)
 *   - restored with every block raw (the loss of the Tier 2 codec alone)
 *   - without any prefix (the question alone)
 *
 * It reports the KL divergence of the answer tokens, whether the block that holds the
 * answer was picked, and whether the generated answer contains the expected text.
 * This is a measurement, not a check: the exit code only says whether it ran.
 *
 * Built from inside a patched llama.cpp tree only, like photon2_llama_e2e.cpp.
 */

#include "llama.h"

#include "llama-context.h"
#include "llama-kv-cache.h"

#include "llama_photon2_hook.hpp"

#include "e2e_common.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <set>
#include <sstream>
#include <string>
#include <vector>

namespace {

using namespace photon2_e2e;

constexpr llama_seq_id SEQ_TEST = 0; /* restored prefixes */
constexpr llama_seq_id SEQ_REF = 1;  /* the exact prefix, decoded once */

struct Options {
    std::string model_path;
    std::string doc_file;
    std::string qa_file;
    std::string system = "You are a careful assistant. Answer the question with the exact value from the document.";
    std::string warm_question = "What is this document about? Answer in one sentence.";
    std::string ssd_dir;
    std::string codec = "k8v4_fwht_v";
    std::string flash = "auto";
    std::string kv_type = "f16";
    int32_t n_gpu_layers = -2;   /* -2 = the default of llama.cpp */
    uint32_t n_ctx = 8192;       /* per sequence */
    uint32_t n_batch = 512;
    uint32_t n_answer = 24;      /* answer tokens to generate and compare */
    uint32_t leaf = 32;
    uint32_t super = 512;
    uint32_t window = 32;
    uint32_t min_prefix = 64;
    uint32_t top_k = 4;          /* blocks picked by shared terms */
    uint32_t value_top_k = 4;    /* blocks picked by value similarity */
    uint32_t value_stride = 4;   /* the value index keeps every value_stride-th layer, 0 = none */
    bool neighbor = true;        /* also restore the block after each picked one */
    bool sink = true;            /* always restore block 0 */
    int32_t threads = 4;
};

struct Qa {
    std::string question;
    std::string expect; /* the answer has to contain this */
    std::string needle; /* the text in the document that holds the fact (default: expect) */
};

struct Generated {
    std::vector<llama_token> tokens; /* tokens[j] is the argmax of row j */
    std::vector<float> rows;         /* one row of n_vocab logits per token */
};

struct ModeResult {
    bool ran = false;
    Metrics m{};
    std::string answer;
    bool correct = false;
    uint32_t cells = 0;
    double ms_setup = 0.0;
    double ms_tail = 0.0;
};

struct ModeTotal {
    const char *name;
    uint32_t n = 0;
    double kl = 0.0;
    double kl_first = 0.0;
    double top1 = 0.0;
    uint32_t correct = 0;
    uint64_t cells = 0;
    double ms = 0.0;
};

bool read_file(const std::string &path, std::string *out) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        return false;
    }
    std::ostringstream ss;
    ss << f.rdbuf();
    *out = ss.str();
    while (!out->empty() && (out->back() == '\n' || out->back() == '\r' || out->back() == ' ')) {
        out->pop_back();
    }
    return true;
}

/* one question per line: question <TAB> expected answer [<TAB> needle text]; '#' starts a comment */
bool read_qa(const std::string &path, std::vector<Qa> *out) {
    std::ifstream f(path);
    if (!f) {
        return false;
    }
    std::string line;
    while (std::getline(f, line)) {
        if (!line.empty() && line.back() == '\r') {
            line.pop_back();
        }
        if (line.empty() || line[0] == '#') {
            continue;
        }
        std::vector<std::string> cols;
        size_t start = 0;
        while (true) {
            const size_t tab = line.find('\t', start);
            cols.push_back(line.substr(start, tab == std::string::npos ? std::string::npos : tab - start));
            if (tab == std::string::npos) {
                break;
            }
            start = tab + 1u;
        }
        if (cols.size() < 2u || cols[0].empty() || cols[1].empty()) {
            return false;
        }
        Qa qa;
        qa.question = cols[0];
        qa.expect = cols[1];
        qa.needle = (cols.size() > 2u && !cols[2].empty()) ? cols[2] : cols[1];
        out->push_back(qa);
    }
    return !out->empty();
}

std::string lower(std::string s) {
    for (char &c : s) {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    return s;
}

std::string one_line(std::string s) {
    for (char &c : s) {
        if (c == '\n' || c == '\r' || c == '\t') {
            c = ' ';
        }
    }
    while (!s.empty() && s.front() == ' ') {
        s.erase(s.begin());
    }
    return s;
}

/* the prompt of one question: the document comes first, so that every question shares it as a prefix */
bool chat_prompt(const llama_model *model, const std::string &system, const std::string &doc,
                 const std::string &question, std::string *out) {
    const char *tmpl = llama_model_chat_template(model, nullptr);
    if (!tmpl) {
        return false;
    }
    const std::string user = doc + "\n\nQuestion: " + question;
    const llama_chat_message msgs[2] = {{"system", system.c_str()}, {"user", user.c_str()}};
    std::vector<char> buf(2u * (system.size() + user.size()) + 1024u);
    int32_t n = llama_chat_apply_template(tmpl, msgs, 2, true, buf.data(), static_cast<int32_t>(buf.size()));
    if (n > static_cast<int32_t>(buf.size())) {
        buf.resize(static_cast<size_t>(n) + 1u);
        n = llama_chat_apply_template(tmpl, msgs, 2, true, buf.data(), static_cast<int32_t>(buf.size()));
    }
    if (n <= 0) {
        return false;
    }
    out->assign(buf.data(), static_cast<size_t>(n));
    return true;
}

std::string piece(const llama_vocab *vocab, llama_token tok, bool special) {
    char buf[256];
    const int32_t n = llama_token_to_piece(vocab, tok, buf, sizeof(buf), 0, special);
    return n > 0 ? std::string(buf, static_cast<size_t>(n)) : std::string();
}

std::string detokenize(const llama_vocab *vocab, const std::vector<llama_token> &tokens) {
    std::string out;
    for (llama_token tok : tokens) {
        if (!llama_vocab_is_eog(vocab, tok)) {
            out += piece(vocab, tok, false);
        }
    }
    return out;
}

int argmax(const float *row, int n) {
    int best = 0;
    for (int i = 1; i < n; ++i) {
        if (row[i] > row[best]) {
            best = i;
        }
    }
    return best;
}

/* decode tokens[0, n) of a sequence at positions pos0 .. pos0 + n - 1, optionally keep the last logits */
bool decode_seq(llama_context *ctx, llama_seq_id seq, const llama_token *tokens, uint32_t n, uint32_t pos0,
                uint32_t n_batch, int n_vocab, std::vector<float> *last_logits) {
    for (uint32_t done = 0; done < n;) {
        const uint32_t n_chunk = std::min(n_batch, n - done);
        llama_batch_ext *batch = llama_batch_ext_init(ctx);
        if (!batch) {
            return false;
        }
        bool ok = true;
        for (uint32_t i = 0; i < n_chunk && ok; ++i) {
            const int32_t idx = llama_batch_ext_add_token(batch, seq, tokens[done + i]);
            const llama_pos pos = static_cast<llama_pos>(pos0 + done + i);
            const bool want = last_logits != nullptr && done + i + 1u == n;
            ok = idx >= 0 && llama_batch_ext_set_pos(batch, idx, &pos) &&
                 llama_batch_ext_set_output_logits(batch, idx, want);
        }
        ok = ok && llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) == 0;
        if (ok && last_logits != nullptr && done + n_chunk == n) {
            const float *row = llama_get_logits_ith(ctx, -1);
            ok = row != nullptr;
            if (ok) {
                last_logits->assign(row, row + n_vocab);
            }
        }
        llama_batch_ext_free(batch);
        if (!ok) {
            return false;
        }
        done += n_chunk;
    }
    return true;
}

/*
 * Continue a sequence after its prompt, starting from the logits of the last prompt token.
 *   - forced == nullptr: greedy, up to n_max tokens or the end of the turn
 *   - forced != nullptr: feed these tokens instead of the own choice (teacher forcing),
 *     which gives one row per forced token to compare with the rows that produced them
 */
bool continue_seq(llama_context *ctx, llama_seq_id seq, uint32_t pos0, const std::vector<float> &first_row,
                  uint32_t n_max, const std::vector<llama_token> *forced, const llama_vocab *vocab,
                  int n_vocab, Generated *out) {
    out->tokens.clear();
    out->rows.clear();
    std::vector<float> row = first_row;
    const uint32_t n = forced ? static_cast<uint32_t>(forced->size()) : n_max;
    for (uint32_t j = 0; j < n; ++j) {
        const llama_token own = argmax(row.data(), n_vocab);
        out->tokens.push_back(own);
        out->rows.insert(out->rows.end(), row.begin(), row.end());
        const llama_token next = forced ? (*forced)[j] : own;
        if (j + 1u == n || (!forced && llama_vocab_is_eog(vocab, own))) {
            break;
        }
        if (!decode_seq(ctx, seq, &next, 1u, pos0 + j, 1u, n_vocab, &row)) {
            return false;
        }
    }
    return true;
}

bool parse_args(int argc, char **argv, Options *opt) {
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> const char * { return (i + 1 < argc) ? argv[++i] : nullptr; };
        auto u32 = [&](uint32_t *dst) { const char *v = next(); if (!v) return false; *dst = static_cast<uint32_t>(std::atoi(v)); return true; };
        auto str = [&](std::string *dst) { const char *v = next(); if (!v) return false; *dst = v; return true; };
        bool ok = true;
        if (a == "-m" || a == "--model") ok = str(&opt->model_path);
        else if (a == "--doc-file") ok = str(&opt->doc_file);
        else if (a == "--qa-file") ok = str(&opt->qa_file);
        else if (a == "--system") ok = str(&opt->system);
        else if (a == "--warm-question") ok = str(&opt->warm_question);
        else if (a == "--ssd-dir") ok = str(&opt->ssd_dir);
        else if (a == "--codec") ok = str(&opt->codec);
        else if (a == "--flash") ok = str(&opt->flash);
        else if (a == "--kv-type") ok = str(&opt->kv_type);
        else if (a == "--n-gpu-layers") { const char *v = next(); ok = v != nullptr; if (ok) opt->n_gpu_layers = std::atoi(v); }
        else if (a == "--threads") { const char *v = next(); ok = v != nullptr; if (ok) opt->threads = std::atoi(v); }
        else if (a == "--n-ctx") ok = u32(&opt->n_ctx);
        else if (a == "--n-batch") ok = u32(&opt->n_batch);
        else if (a == "--n-answer") ok = u32(&opt->n_answer);
        else if (a == "--leaf") ok = u32(&opt->leaf);
        else if (a == "--super") ok = u32(&opt->super);
        else if (a == "--window") ok = u32(&opt->window);
        else if (a == "--top-k") ok = u32(&opt->top_k);
        else if (a == "--value-top-k") ok = u32(&opt->value_top_k);
        else if (a == "--value-stride") ok = u32(&opt->value_stride);
        else if (a == "--no-neighbor") opt->neighbor = false;
        else if (a == "--no-sink") opt->sink = false;
        else ok = false;
        if (!ok) {
            return false;
        }
    }
    return !opt->model_path.empty() && !opt->doc_file.empty() && !opt->qa_file.empty() &&
           opt->n_answer > 0u && opt->n_batch > 0u && opt->leaf > 0u;
}

void add_total(ModeTotal *t, const ModeResult &r, int n_vocab, const Generated &ref, const Generated &own) {
    if (!r.ran) {
        return;
    }
    t->n += 1u;
    t->kl += r.m.kl_mean;
    t->top1 += r.m.top1;
    t->correct += r.correct ? 1u : 0u;
    t->cells += r.cells;
    t->ms += r.ms_setup + r.ms_tail;
    /* the first answer token alone: nothing of the reference answer has been fed yet */
    const std::vector<float> a(ref.rows.begin(), ref.rows.begin() + n_vocab);
    const std::vector<float> b(own.rows.begin(), own.rows.begin() + n_vocab);
    t->kl_first += compare(a, b, n_vocab).kl_mean;
}

}  // namespace

int main(int argc, char **argv) {
    Options opt;
    photon2::KvCodec codec = photon2::KvCodec::K8V4_FWHT_V;
    if (!parse_args(argc, argv, &opt) || !parse_codec(opt.codec, &codec) ||
        (opt.flash != "auto" && opt.flash != "on" && opt.flash != "off") ||
        (opt.kv_type != "f16" && opt.kv_type != "f32")) {
        std::fprintf(stderr,
            "usage: %s -m model.gguf --doc-file document.txt --qa-file questions.tsv\n"
            "          [--system TEXT] [--warm-question TEXT] [--n-answer N] [--n-ctx N] [--n-batch N]\n"
            "          [--leaf N] [--super N] [--window N] [--top-k N] [--value-top-k N] [--value-stride N]\n"
            "          [--no-neighbor] [--no-sink]\n"
            "          [--codec k8v4|k8v4_fwht_v|k4v4_fwht_lut|k4v4_kvlinc] [--flash auto|on|off]\n"
            "          [--kv-type f16|f32] [--threads N] [--n-gpu-layers N] [--ssd-dir DIR]\n"
            "questions.tsv: question <TAB> expected answer [<TAB> text in the document that holds it]\n",
            argv[0]);
        return 2;
    }

    std::string doc;
    std::vector<Qa> qas;
    if (!read_file(opt.doc_file, &doc) || doc.empty() || !read_qa(opt.qa_file, &qas)) {
        std::fprintf(stderr, "cannot read %s or %s\n", opt.doc_file.c_str(), opt.qa_file.c_str());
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

    /* two sequences, each with its own cells: the exact prefix stays in one of them */
    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx = 2u * opt.n_ctx;
    cparams.n_batch = opt.n_batch;
    cparams.n_ubatch = opt.n_batch;
    cparams.n_seq_max = 2;
    cparams.kv_unified = false;
    cparams.n_threads = opt.threads;
    cparams.n_threads_batch = opt.threads;
    cparams.no_perf = true;
    cparams.flash_attn_type = opt.flash == "on" ? LLAMA_FLASH_ATTN_TYPE_ENABLED
                            : opt.flash == "off" ? LLAMA_FLASH_ATTN_TYPE_DISABLED
                            : LLAMA_FLASH_ATTN_TYPE_AUTO;
    cparams.type_k = opt.kv_type == "f32" ? GGML_TYPE_F32 : GGML_TYPE_F16;
    cparams.type_v = cparams.type_k;

    llama_context *ctx = llama_init_from_model(model, cparams);
    if (!ctx) {
        std::fprintf(stderr, "failed to create the context\n");
        return 2;
    }
    llama_memory_t mem = llama_get_memory(ctx);
    auto *kv = dynamic_cast<llama_kv_cache *>(mem);

    photon2::LlamaHookConfig hcfg{};
    hcfg.cache_cfg = photon2::default_cache_config();
    hcfg.cache_cfg.leaf_block_tokens = opt.leaf;
    hcfg.cache_cfg.super_block_tokens = opt.super;
    hcfg.cache_cfg.trailing_window = opt.window;
    hcfg.cache_cfg.min_prefix_tokens = opt.min_prefix;
    hcfg.cache_cfg.ssd_cache_dir = opt.ssd_dir.empty() ? nullptr : opt.ssd_dir.c_str();
    hcfg.kv_codec = codec;
    hcfg.retrieval.top_k = opt.top_k;
    hcfg.retrieval.value_top_k = opt.value_top_k;
    hcfg.value_layer_stride = opt.value_stride;
    hcfg.retrieval.expand_right_neighbor = opt.neighbor;
    hcfg.retrieval.pin_sink_block = opt.sink;

    char desc[256] = {0};
    llama_model_desc(model, desc, sizeof(desc));
    const photon2::Hash128 ns = photon2::make_namespace_hash(desc, "photon2-llama-needle");

    if (!kv || !ctx->init_photon2_cache(hcfg)) {
        std::fprintf(stderr, "this context cannot use photon2\n");
        return 2;
    }
    photon2::LlamaPhoton2Hook *hook = ctx->get_photon2_hook();

    /* ---- the first turn: the document with a first question, decoded once and committed ---- */
    std::string text_warm;
    if (!chat_prompt(model, opt.system, doc, opt.warm_question, &text_warm)) {
        std::fprintf(stderr, "the model has no chat template that llama_chat_apply_template() knows\n");
        return 2;
    }
    const std::vector<llama_token> tokens_warm = tokenize(vocab, text_warm, true, true);
    const uint32_t n_warm = static_cast<uint32_t>(tokens_warm.size());
    if (n_warm + opt.n_answer + 64u > llama_n_ctx_seq(ctx)) {
        std::fprintf(stderr, "the prompt has %u tokens, a sequence holds %u\n", n_warm, llama_n_ctx_seq(ctx));
        return 2;
    }

    {
        const ggml_backend_buffer_t kv_buf = kv->get_k_storage(0)->buffer;
        std::printf("=== IPC-PHOTON v1 llama.cpp needle question answering ===\n");
        std::printf("model: %s (n_ctx_train %d), kv buffer %s, flash_attn %d, kv %s\n", desc,
                    llama_model_n_ctx_train(model), ggml_backend_buffer_name(kv_buf),
                    ctx->get_cparams().flash_attn ? 1 : 0, opt.kv_type.c_str());
        std::printf("photon2: leaf %u, super %u, window %u, top_k %u, value_top_k %u, neighbor %d, sink %d, codec %s\n",
                    opt.leaf, opt.super, opt.window, opt.top_k, opt.value_top_k, opt.neighbor ? 1 : 0,
                    opt.sink ? 1 : 0, opt.codec.c_str());
        std::printf("value index layers:");
        for (uint32_t l : hook->value_layers()) {
            std::printf(" %u", l);
        }
        std::printf("%s\n", hook->value_layers().empty() ? " none" : "");
    }

    /* warm the backend up before anything is timed */
    if (!decode_seq(ctx, SEQ_TEST, tokens_warm.data(), std::min(16u, n_warm), 0u, opt.n_batch, n_vocab, nullptr)) {
        std::fprintf(stderr, "decode failed\n");
        return 2;
    }
    llama_memory_clear(mem, true);

    double t0 = now_ms();
    if (!decode_seq(ctx, SEQ_REF, tokens_warm.data(), n_warm, 0u, opt.n_batch, n_vocab, nullptr)) {
        std::fprintf(stderr, "decode of the first turn failed\n");
        return 2;
    }
    const double ms_cold = now_ms() - t0;

    uint32_t n_committed = 0;
    t0 = now_ms();
    const int32_t st_commit = ctx->photon2_commit_prefix(SEQ_REF, ns, tokens_warm.data(), n_warm, &n_committed);
    const double ms_commit = now_ms() - t0;
    std::printf("first turn: %u tokens decoded in %.0f ms, commit status %d, %u tokens committed in %.0f ms\n",
                n_warm, ms_cold, st_commit, n_committed, ms_commit);
    std::printf("value index: %zu bytes (%.0f per committed token)\n", hook->value_index_bytes(),
                n_committed > 0u ? static_cast<double>(hook->value_index_bytes()) / n_committed : 0.0);
    if (st_commit != P2_OK || n_committed == 0u) {
        return 2;
    }

    std::vector<llama_token> ref_content = tokens_warm; /* what SEQ_REF holds */

    constexpr int N_MODES = 5;
    ModeTotal totals[N_MODES] = {{"restored, picked raw + pooled, log(m)"},
                                 {"same cells, bias removed"},
                                 {"same cells, pooled ones hidden"},
                                 {"restored, every block raw"},
                                 {"no prefix"}};
    uint32_t n_ref_correct = 0;
    double ms_ref_tail = 0.0;
    uint32_t n_needle_in_prefix = 0;
    uint32_t n_needle_picked = 0;
    double sum_ms_query = 0.0;        /* decoding the question alone, part of the restore */
    uint32_t n_needle_by_terms = 0;   /* picked by shared terms (or the sink) */
    uint32_t n_needle_by_values = 0;  /* picked by value similarity */
    uint64_t sum_matched = 0;

    for (size_t qi = 0; qi < qas.size(); ++qi) {
        const Qa &qa = qas[qi];
        std::string text_q;
        chat_prompt(model, opt.system, doc, qa.question, &text_q);
        const std::vector<llama_token> tokens = tokenize(vocab, text_q, true, true);
        const uint32_t n_tokens = static_cast<uint32_t>(tokens.size());
        const std::vector<llama_token> q_tokens = tokenize(vocab, qa.question, false, false);
        if (n_tokens + opt.n_answer + 8u > llama_n_ctx_seq(ctx)) {
            std::fprintf(stderr, "question %zu does not fit\n", qi + 1u);
            return 2;
        }

        std::printf("\n[Q%zu] %s\n", qi + 1u, qa.question.c_str());

        /* where the fact is: token range of the needle text in the prompt */
        int64_t needle_first = -1;
        int64_t needle_last = -1;
        {
            std::string text;
            std::vector<size_t> start(tokens.size() + 1u, 0u);
            for (size_t i = 0; i < tokens.size(); ++i) {
                start[i] = text.size();
                text += piece(vocab, tokens[i], true);
            }
            start[tokens.size()] = text.size();
            const size_t at = text.find(qa.needle);
            if (at != std::string::npos) {
                for (size_t i = 0; i < tokens.size(); ++i) {
                    if (start[i + 1u] > at && start[i] < at + qa.needle.size()) {
                        if (needle_first < 0) {
                            needle_first = static_cast<int64_t>(i);
                        }
                        needle_last = static_cast<int64_t>(i);
                    }
                }
            }
        }

        /* ---- reference: the exact prefix, then the rest of this prompt ---- */
        uint32_t common = 0;
        while (common < n_tokens - 1u && common < ref_content.size() && ref_content[common] == tokens[common]) {
            ++common;
        }
        std::vector<float> row0;
        Generated ref;
        t0 = now_ms();
        const bool ref_tail_ok =
            llama_memory_seq_rm(mem, SEQ_REF, static_cast<llama_pos>(common), -1) &&
            decode_seq(ctx, SEQ_REF, tokens.data() + common, n_tokens - common, common, opt.n_batch, n_vocab, &row0);
        ms_ref_tail += now_ms() - t0;
        if (!ref_tail_ok ||
            !continue_seq(ctx, SEQ_REF, n_tokens, row0, opt.n_answer, nullptr, vocab, n_vocab, &ref)) {
            std::fprintf(stderr, "reference decode failed\n");
            return 2;
        }
        ref_content = tokens;
        ref_content.insert(ref_content.end(), ref.tokens.begin(), ref.tokens.end() - 1);

        const std::string ref_answer = one_line(detokenize(vocab, ref.tokens));
        const bool ref_correct = lower(ref_answer).find(lower(qa.expect)) != std::string::npos;
        n_ref_correct += ref_correct ? 1u : 0u;
        std::printf("  expected \"%s\"; exact prefix answers \"%s\" [%s]\n", qa.expect.c_str(),
                    ref_answer.c_str(), ref_correct ? "correct" : "WRONG");

        /* decode the rest of the prompt after whatever SEQ_TEST holds, then the answer */
        auto answer_from = [&](uint32_t start, ModeResult *r, Generated *forced_out) -> bool {
            std::vector<float> first;
            const double t_tail = now_ms();
            if (!decode_seq(ctx, SEQ_TEST, tokens.data() + start, n_tokens - start, start, opt.n_batch, n_vocab, &first)) {
                return false;
            }
            r->ms_tail = now_ms() - t_tail;
            /* the answer tokens of the reference are fed, so every row has the same history */
            if (!continue_seq(ctx, SEQ_TEST, n_tokens, first, 0u, &ref.tokens, vocab, n_vocab, forced_out)) {
                return false;
            }
            r->m = compare(ref.rows, forced_out->rows, n_vocab);
            /* the answer this prefix gives on its own */
            if (forced_out->tokens == ref.tokens) {
                r->answer = ref_answer;
            } else {
                Generated own;
                if (!llama_memory_seq_rm(mem, SEQ_TEST, static_cast<llama_pos>(n_tokens), -1) ||
                    !continue_seq(ctx, SEQ_TEST, n_tokens, first, opt.n_answer, nullptr, vocab, n_vocab, &own)) {
                    return false;
                }
                r->answer = one_line(detokenize(vocab, own.tokens));
            }
            r->correct = lower(r->answer).find(lower(qa.expect)) != std::string::npos;
            r->ran = true;
            return true;
        };

        ModeResult results[N_MODES];
        Generated forced[N_MODES];

        /* ---- the part of the restore that decodes the question alone, timed on its own ---- */
        double ms_query = 0.0;
        if (opt.value_top_k > 0u && !hook->value_layers().empty()) {
            photon2::QueryValues qv;
            t0 = now_ms();
            if (ctx->photon2_query_values(SEQ_TEST, q_tokens.data(), static_cast<uint32_t>(q_tokens.size()), &qv)) {
                ms_query = now_ms() - t0;
            }
        }
        sum_ms_query += ms_query;

        /* ---- restored: the blocks picked for the question raw, the rest pooled ---- */
        photon2::SlotRestoreResult res{};
        std::vector<photon2::RestoredCell> layout;
        llama_memory_seq_rm(mem, SEQ_TEST, -1, -1);
        t0 = now_ms();
        int32_t st = ctx->photon2_restore_prefix(SEQ_TEST, ns, tokens.data(), n_tokens, qa.question,
                                                 q_tokens.data(), static_cast<uint32_t>(q_tokens.size()), &res);
        results[0].ms_setup = now_ms() - t0;
        if (st != P2_OK || !res.hit ||
            hook->restored_cell_layout(res, tokens.data(), n_tokens, &layout) != P2_OK) {
            std::printf("  no restore: status %d, hit %d\n", st, res.hit ? 1 : 0);
            continue;
        }
        const uint32_t matched = res.match.matched_tokens;
        sum_matched += matched;

        uint32_t n_pooled = 0;
        for (const auto &c : layout) {
            n_pooled += c.token < 0 ? 1u : 0u;
        }
        uint32_t first_cell = kv->get_cells(SEQ_TEST).size();
        for (const auto &pc : kv->get_cells(SEQ_TEST).seq_pos_get(SEQ_TEST)) {
            first_cell = std::min(first_cell, pc.second);
        }

        /* the blocks each way of picking restores raw: the hits and their right neighbours */
        const uint32_t matched_blocks = matched / opt.leaf;
        auto with_neighbours = [&](const std::vector<photon2::EngramHit> &hits, bool sink) {
            std::set<uint32_t> out;
            if (sink && opt.sink && matched_blocks > 0u) {
                out.insert(0u);
            }
            for (const auto &h : hits) {
                out.insert(h.block_index);
                if (opt.neighbor && h.block_index + 1u < matched_blocks) {
                    out.insert(h.block_index + 1u);
                }
            }
            return out;
        };
        const std::set<uint32_t> by_terms = with_neighbours(res.evidence_hits, true);
        const std::set<uint32_t> by_values = with_neighbours(res.value_hits, false);

        const bool needle_in_prefix = needle_first >= 0 && needle_last < static_cast<int64_t>(matched);
        bool needle_picked = needle_in_prefix;
        bool needle_terms = needle_in_prefix;
        bool needle_values = needle_in_prefix;
        if (needle_in_prefix) {
            for (int64_t b = needle_first / opt.leaf; b <= needle_last / opt.leaf; ++b) {
                const uint32_t ub = static_cast<uint32_t>(b);
                needle_picked = needle_picked &&
                    std::find(res.full_promoted_blocks.begin(), res.full_promoted_blocks.end(), ub) !=
                        res.full_promoted_blocks.end();
                needle_terms = needle_terms && by_terms.count(ub) > 0u;
                needle_values = needle_values && by_values.count(ub) > 0u;
            }
        }
        n_needle_in_prefix += needle_in_prefix ? 1u : 0u;
        n_needle_picked += needle_picked ? 1u : 0u;
        n_needle_by_terms += needle_terms ? 1u : 0u;
        n_needle_by_values += needle_values ? 1u : 0u;

        std::printf("  matched %u of %u tokens -> %zu cells (%u pooled + %zu raw); raw blocks:", matched,
                    n_tokens, layout.size(), n_pooled, layout.size() - n_pooled);
        for (uint32_t b : res.full_promoted_blocks) {
            std::printf(" %u", b);
        }
        std::printf("\n  picked by shared terms:");
        for (const auto &h : res.evidence_hits) {
            std::printf(" %u", h.block_index);
        }
        std::printf("; by value similarity:");
        for (const auto &h : res.value_hits) {
            std::printf(" %u (%.1f)", h.block_index, h.score);
        }
        if (needle_first < 0) {
            std::printf("\n  needle text not found in the prompt\n");
        } else {
            std::printf("\n  needle at tokens %lld..%lld (block %lld%s): %s\n",
                        static_cast<long long>(needle_first), static_cast<long long>(needle_last),
                        static_cast<long long>(needle_first / opt.leaf),
                        needle_first / opt.leaf != needle_last / opt.leaf ? " and the next" : "",
                        !needle_in_prefix ? "after the restored prefix, decoded again"
                        : !needle_picked ? "NOT picked, pooled"
                        : needle_terms && needle_values ? "picked by shared terms and by values, restored raw"
                        : needle_terms ? "picked by shared terms, restored raw"
                        : "picked by values only, restored raw");
        }

        results[0].cells = static_cast<uint32_t>(layout.size());
        if (!answer_from(matched, &results[0], &forced[0])) {
            std::fprintf(stderr, "decode after the restore failed\n");
            return 2;
        }

        /* ---- the same cells without the bias ---- */
        llama_memory_seq_rm(mem, SEQ_TEST, -1, -1);
        photon2::SlotRestoreResult res2{};
        st = ctx->photon2_restore_prefix(SEQ_TEST, ns, tokens.data(), n_tokens, qa.question,
                                         q_tokens.data(), static_cast<uint32_t>(q_tokens.size()), &res2);
        if (st == P2_OK && res2.hit && res2.full_promoted_blocks == res.full_promoted_blocks) {
            std::vector<llama_kv_cache::photon2_cell> cells;
            for (const auto &c : layout) {
                cells.push_back({c.pos, c.token, 0.0f});
            }
            /* the restore decodes the question first, which can move where the cells go */
            first_cell = kv->get_cells(SEQ_TEST).size();
            for (const auto &pc : kv->get_cells(SEQ_TEST).seq_pos_get(SEQ_TEST)) {
                first_cell = std::min(first_cell, pc.second);
            }
            /* the cells are found again at the same place, so their K and V stay as restored */
            if (kv->photon2_set_cells(SEQ_TEST, cells) == static_cast<int32_t>(first_cell)) {
                results[1].cells = static_cast<uint32_t>(layout.size());
                if (!answer_from(matched, &results[1], &forced[1])) {
                    return 2;
                }
            }

            /* ---- and with the pooled cells masked out: a bias of -inf hides a cell ---- */
            for (size_t i = 0; i < layout.size(); ++i) {
                cells[i].bias = layout[i].token < 0 ? -INFINITY : 0.0f;
            }
            if (kv->photon2_set_cells(SEQ_TEST, cells) == static_cast<int32_t>(first_cell)) {
                results[2].cells = static_cast<uint32_t>(layout.size()) - n_pooled;
                if (!answer_from(matched, &results[2], &forced[2])) {
                    return 2;
                }
            }
        }

        /* ---- every block raw: the whole prefix as the query, and no limit on the blocks ---- */
        {
            const photon2::EvidenceSelectionOptions saved = hook->config().retrieval;
            photon2::EvidenceSelectionOptions all = saved;
            all.top_k = n_tokens / opt.leaf + 1u;
            all.value_top_k = 0u; /* every block is picked anyway, and the query is the whole prefix */
            hook->set_retrieval_options(all);
            llama_memory_seq_rm(mem, SEQ_TEST, -1, -1);
            photon2::SlotRestoreResult res3{};
            t0 = now_ms();
            st = ctx->photon2_restore_prefix(SEQ_TEST, ns, tokens.data(), n_tokens, "", tokens.data(), matched, &res3);
            results[3].ms_setup = now_ms() - t0;
            hook->set_retrieval_options(saved);
            if (st == P2_OK && res3.hit && res3.match.matched_tokens == matched) {
                results[3].cells = kv->get_cells(SEQ_TEST).seq_n_cells(SEQ_TEST);
                if (!answer_from(matched, &results[3], &forced[3])) {
                    return 2;
                }
            }
        }

        /* ---- nothing before the rest of the prompt ---- */
        llama_memory_seq_rm(mem, SEQ_TEST, -1, -1);
        if (!answer_from(matched, &results[4], &forced[4])) {
            return 2;
        }

        for (int k = 0; k < N_MODES; ++k) {
            const ModeResult &r = results[k];
            if (!r.ran) {
                std::printf("  %-38s did not run\n", totals[k].name);
                continue;
            }
            std::printf("  %-38s cells %5u | mean KL %.4f | top-1 %5.1f%% | \"%s\" [%s]\n", totals[k].name,
                        r.cells, r.m.kl_mean, 100.0 * r.m.top1, r.answer.c_str(), r.correct ? "correct" : "wrong");
            add_total(&totals[k], r, n_vocab, ref, forced[k]);
        }
        std::printf("  time to the first answer token: restore %.0f ms (question decoded alone %.0f ms) + "
                    "rest of the prompt %.0f ms\n", results[0].ms_setup, ms_query, results[0].ms_tail);
    }

    const size_t n_q = qas.size();
    std::printf("\n=== summary over %zu questions ===\n", n_q);
    std::printf("exact prefix: %u of %zu answers correct\n", n_ref_correct, n_q);
    std::printf("needle block picked: %u of %u needles that lie in the restored prefix "
                "(by shared terms %u, by value similarity %u)\n",
                n_needle_picked, n_needle_in_prefix, n_needle_by_terms, n_needle_by_values);
    std::printf("%-38s %8s %9s %12s %8s %9s\n", "prefix", "cells", "mean KL", "KL 1st tok", "top-1", "correct");
    for (const ModeTotal &t : totals) {
        if (t.n == 0u) {
            continue;
        }
        const double n = static_cast<double>(t.n);
        std::printf("%-38s %8.0f %9.4f %12.4f %7.1f%% %5u/%u\n", t.name, static_cast<double>(t.cells) / n,
                    t.kl / n, t.kl_first / n, 100.0 * t.top1 / n, t.correct, t.n);
    }
    if (totals[0].n > 0u) {
        std::printf("prefix tokens restored per question: %.0f on average, in %.0f cells\n",
                    static_cast<double>(sum_matched) / totals[0].n,
                    static_cast<double>(totals[0].cells) / totals[0].n);
        std::printf("time to the first answer token, single run, not a benchmark:\n"
                    "  whole prompt decoded (first turn, %u tokens)        %7.0f ms\n"
                    "  photon2 restore + rest of the prompt (%.0f cells)   %7.0f ms\n"
                    "    of which the question decoded alone            %7.0f ms\n"
                    "  exact prefix kept in the KV cache (%.0f cells)     %7.0f ms\n",
                    n_warm, ms_cold, static_cast<double>(totals[0].cells) / totals[0].n,
                    totals[0].ms / totals[0].n, sum_ms_query / static_cast<double>(n_q),
                    static_cast<double>(sum_matched) / totals[0].n,
                    ms_ref_tail / static_cast<double>(n_q));
    }
    const photon2::CacheStats stats = hook->cache_stats();
    std::printf("cache: %llu blocks committed, %llu lookups, %llu ssd writes, %llu ssd reads, %llu ssd bytes\n",
                static_cast<unsigned long long>(stats.committed_blocks),
                static_cast<unsigned long long>(stats.radix_lookups),
                static_cast<unsigned long long>(stats.ssd_writes),
                static_cast<unsigned long long>(stats.ssd_reads),
                static_cast<unsigned long long>(stats.ssd_used_bytes));

    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
