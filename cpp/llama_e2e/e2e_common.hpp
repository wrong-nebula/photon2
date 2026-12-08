/*
 * Copyright 2026 photon2 Contributors
 * Licensed under the Apache License, Version 2.0 (Apache-2.0)
 *
 * Helpers shared by the programs in this directory.
 */

#ifndef PHOTON2_LLAMA_E2E_COMMON_HPP
#define PHOTON2_LLAMA_E2E_COMMON_HPP

#include "llama.h"

#include "llama_photon2_hook.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

namespace photon2_e2e {

struct Metrics {
    double kl_mean = 0.0;
    double kl_max = 0.0;
    double max_abs = 0.0;
    double top1 = 0.0;
};

inline void log_callback(enum ggml_log_level level, const char *text, void * /*user*/) {
    if (level == GGML_LOG_LEVEL_WARN || level == GGML_LOG_LEVEL_ERROR) {
        std::fputs(text, stderr);
    }
}

inline double now_ms() {
    using clock = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(clock::now().time_since_epoch()).count();
}

/* log-softmax in double precision */
inline void log_softmax(const float *logits, int n, std::vector<double> &out) {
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
inline Metrics compare(const std::vector<float> &ref, const std::vector<float> &test, int n_vocab) {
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

inline void print_metrics(const char *name, const Metrics &m) {
    std::printf("  %-34s mean KL %.6f | max KL %.6f | top-1 agreement %5.1f%% | max |dlogit| %.4f\n",
                name, m.kl_mean, m.kl_max, 100.0 * m.top1, m.max_abs);
}

inline std::vector<llama_token> tokenize(const llama_vocab *vocab, const std::string &text, bool add_special,
                                         bool parse_special = false) {
    std::vector<llama_token> out(text.size() + 16u);
    const int32_t n = llama_tokenize(vocab, text.c_str(), static_cast<int32_t>(text.size()),
                                     out.data(), static_cast<int32_t>(out.size()), add_special, parse_special);
    out.resize(n > 0 ? static_cast<size_t>(n) : 0u);
    return out;
}

inline bool parse_codec(const std::string &name, photon2::KvCodec *out) {
    if (name == "k8v4") { *out = photon2::KvCodec::K8V4; return true; }
    if (name == "k8v4_fwht_v") { *out = photon2::KvCodec::K8V4_FWHT_V; return true; }
    if (name == "k4v4_fwht_lut") { *out = photon2::KvCodec::K4V4_FWHT_LUT; return true; }
    if (name == "k4v4_kvlinc") { *out = photon2::KvCodec::K4V4_KVLINC; return true; }
    return false;
}

}  // namespace photon2_e2e

#endif  /* PHOTON2_LLAMA_E2E_COMMON_HPP */
