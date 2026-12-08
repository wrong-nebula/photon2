/*
 * Copyright 2026 photon2 Contributors
 * Licensed under the Apache License, Version 2.0 (Apache-2.0)
 *
 * Zero-dependency C++17 implementation of the IPC-PHOTON v1 C ABI lifecycle
 * (`include/photon2_cache_abi.h`) and the `photon2::GgmlKvBridge` adapter for
 * llama.cpp / GGML KV caches.
 */

#include "photon2_ggml_adapter.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <map>
#include <memory>
#include <mutex>
#include <random>
#include <set>
#include <sstream>
#include <unordered_map>
#include <utility>

#if defined(__linux__) || defined(__APPLE__)
#include <fcntl.h>
#include <unistd.h>
#endif

namespace {

using photon2::Hash128;
using photon2::K8V4LayerBlock;
using photon2::KvCodec;
using photon2::SemigroupSlot;

constexpr uint8_t kPk8v4Magic[8] = {'P', 'K', '8', 'V', '4', 0x01, 0x00, 0x00};
constexpr uint32_t kPk8v4FlagEncrypted = 1u;
constexpr uint32_t kPk8v4CodecShift = 8u;
constexpr uint32_t kPk8v4CodecMask = 0xFFu << kPk8v4CodecShift;

bool pk8v4_layer_layout(
    KvCodec codec,
    uint32_t n_heads_kv,
    uint32_t n_tokens,
    uint32_t head_dim,
    uint32_t group_size,
    size_t *out_k_bytes,
    size_t *out_k_scale_count,
    size_t *out_v_bytes,
    size_t *out_v_scale_count
) noexcept {
    if (n_heads_kv == 0u || n_tokens == 0u || head_dim == 0u || (head_dim % 2u) != 0u ||
        group_size == 0u || (head_dim % group_size) != 0u) {
        return false;
    }
    const size_t n_rows = static_cast<size_t>(n_heads_kv) * static_cast<size_t>(n_tokens);
    const size_t n_groups = static_cast<size_t>(head_dim / group_size);
    const size_t half_d = static_cast<size_t>(head_dim / 2u);
    *out_v_bytes = n_rows * half_d;

    switch (codec) {
        case KvCodec::K8V4:
            *out_k_bytes = n_rows * head_dim;
            *out_k_scale_count = n_rows * n_groups;
            *out_v_scale_count = n_rows * n_groups;
            return true;
        case KvCodec::K8V4_FWHT_V:
            *out_k_bytes = n_rows * head_dim;
            *out_k_scale_count = n_rows * n_groups;
            *out_v_scale_count = n_rows;
            return true;
        case KvCodec::K4V4_FWHT_LUT:
            *out_k_bytes = n_rows * half_d;
            *out_k_scale_count = n_rows;
            *out_v_scale_count = n_rows;
            return true;
        case KvCodec::K4V4_KVLINC:
            *out_k_bytes = n_rows * half_d;
            *out_k_scale_count = static_cast<size_t>(n_heads_kv) * 2u * static_cast<size_t>(head_dim);
            *out_v_scale_count = n_rows;
            return true;
        default:
            return false;
    }
}

std::atomic<uint64_t> g_tmp_file_seq{0};

double now_epoch_seconds() noexcept {
    using clock = std::chrono::system_clock;
    const auto dur = clock::now().time_since_epoch();
    return std::chrono::duration<double>(dur).count();
}

void advise_file_dontneed(FILE *fp) noexcept {
    if (!fp) {
        return;
    }
#if defined(__linux__)
    const int fd = ::fileno(fp);
    if (fd >= 0) {
        (void)::posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
    }
#elif defined(__APPLE__)
    const int fd = ::fileno(fp);
    if (fd >= 0) {
        (void)::fcntl(fd, F_NOCACHE, 1);
    }
#else
    (void)fp;
#endif
}

uint32_t effective_group_size(uint32_t head_dim, uint32_t requested) noexcept {
    if (head_dim == 0u) return 1u;
    uint32_t g = std::min(requested == 0u ? 32u : requested, head_dim);
    while (g > 2u && (head_dim % g) != 0u) {
        g /= 2u;
    }
    if (g == 0u || (head_dim % g) != 0u) {
        return head_dim;
    }
    return g;
}

/* ---------- Little-Endian Binary Helpers ---------- */

void append_u32_le(std::vector<uint8_t> &buf, uint32_t v) {
    buf.push_back(static_cast<uint8_t>(v & 0xFFu));
    buf.push_back(static_cast<uint8_t>((v >> 8) & 0xFFu));
    buf.push_back(static_cast<uint8_t>((v >> 16) & 0xFFu));
    buf.push_back(static_cast<uint8_t>((v >> 24) & 0xFFu));
}

void append_u64_le(std::vector<uint8_t> &buf, uint64_t v) {
    for (int i = 0; i < 8; ++i) {
        buf.push_back(static_cast<uint8_t>((v >> (i * 8)) & 0xFFu));
    }
}

void append_u16_le(std::vector<uint8_t> &buf, uint16_t v) {
    buf.push_back(static_cast<uint8_t>(v & 0xFFu));
    buf.push_back(static_cast<uint8_t>((v >> 8) & 0xFFu));
}

bool read_u16_le(const uint8_t *data, size_t len, size_t &pos, uint16_t *out) noexcept {
    if (pos + 2u > len) return false;
    *out = static_cast<uint16_t>(data[pos]) |
           static_cast<uint16_t>(static_cast<uint16_t>(data[pos + 1u]) << 8);
    pos += 2u;
    return true;
}

bool read_u32_le(const uint8_t *data, size_t len, size_t &pos, uint32_t *out) noexcept {
    if (pos + 4u > len) return false;
    *out = static_cast<uint32_t>(data[pos]) |
           (static_cast<uint32_t>(data[pos + 1u]) << 8) |
           (static_cast<uint32_t>(data[pos + 2u]) << 16) |
           (static_cast<uint32_t>(data[pos + 3u]) << 24);
    pos += 4u;
    return true;
}

bool read_u64_le(const uint8_t *data, size_t len, size_t &pos, uint64_t *out) noexcept {
    if (pos + 8u > len) return false;
    uint64_t v = 0u;
    for (int i = 0; i < 8; ++i) {
        v |= (static_cast<uint64_t>(data[pos + static_cast<size_t>(i)]) << (i * 8));
    }
    pos += 8u;
    *out = v;
    return true;
}

/* ---------- Portable RFC 8439 ChaCha20 Stream Cipher (Zero-Dependency) ---------- */

inline uint32_t rotl32(uint32_t v, int n) noexcept {
    return (v << n) | (v >> (32 - n));
}

inline void chacha20_quarter_round(uint32_t &a, uint32_t &b, uint32_t &c, uint32_t &d) noexcept {
    a += b; d ^= a; d = rotl32(d, 16);
    c += d; b ^= c; b = rotl32(b, 12);
    a += b; d ^= a; d = rotl32(d, 8);
    c += d; b ^= c; b = rotl32(b, 7);
}

uint32_t load_u32_le_raw(const uint8_t *p) noexcept {
    return static_cast<uint32_t>(p[0]) |
           (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) |
           (static_cast<uint32_t>(p[3]) << 24);
}

void chacha20_xor_inplace(uint8_t *buf, size_t len,
                          const uint8_t key[32],
                          const uint8_t nonce[12]) noexcept {
    uint32_t state[16];
    state[0] = 0x61707865u;
    state[1] = 0x3320646eu;
    state[2] = 0x79622d32u;
    state[3] = 0x6b206574u;
    for (int i = 0; i < 8; ++i) {
        state[4 + i] = load_u32_le_raw(key + i * 4);
    }
    state[12] = 1u; /* initial block counter */
    state[13] = load_u32_le_raw(nonce + 0);
    state[14] = load_u32_le_raw(nonce + 4);
    state[15] = load_u32_le_raw(nonce + 8);

    uint32_t working[16];
    uint8_t keystream[64];
    size_t offset = 0u;
    while (offset < len) {
        std::memcpy(working, state, sizeof(working));
        for (int r = 0; r < 10; ++r) {
            chacha20_quarter_round(working[0], working[4], working[8], working[12]);
            chacha20_quarter_round(working[1], working[5], working[9], working[13]);
            chacha20_quarter_round(working[2], working[6], working[10], working[14]);
            chacha20_quarter_round(working[3], working[7], working[11], working[15]);
            chacha20_quarter_round(working[0], working[5], working[10], working[15]);
            chacha20_quarter_round(working[1], working[6], working[11], working[12]);
            chacha20_quarter_round(working[2], working[7], working[8], working[13]);
            chacha20_quarter_round(working[3], working[4], working[9], working[14]);
        }
        for (int i = 0; i < 16; ++i) {
            const uint32_t w = working[i] + state[i];
            keystream[i * 4 + 0] = static_cast<uint8_t>(w & 0xFFu);
            keystream[i * 4 + 1] = static_cast<uint8_t>((w >> 8) & 0xFFu);
            keystream[i * 4 + 2] = static_cast<uint8_t>((w >> 16) & 0xFFu);
            keystream[i * 4 + 3] = static_cast<uint8_t>((w >> 24) & 0xFFu);
        }
        const size_t chunk = std::min<size_t>(64u, len - offset);
        for (size_t i = 0; i < chunk; ++i) {
            buf[offset + i] ^= keystream[i];
        }
        offset += chunk;
        state[12] += 1u;
    }
}

uint64_t keyed_integrity_mac64(const uint8_t key[32],
                               const uint8_t nonce[12],
                               const uint8_t *data,
                               size_t len) {
    std::vector<uint8_t> mac_in;
    mac_in.reserve(32u + 12u + len);
    mac_in.insert(mac_in.end(), key, key + 32);
    mac_in.insert(mac_in.end(), nonce, nonce + 12);
    mac_in.insert(mac_in.end(), data, data + len);
    return p2_hash_bytes_64(mac_in.data(), mac_in.size());
}

/* ---------- 128-bit Deterministic Rolling & Content Hashing ---------- */

struct Hash128Hasher {
    size_t operator()(const Hash128 &h) const noexcept {
        uint64_t lo = 0u;
        uint64_t hi = 0u;
        std::memcpy(&lo, h.data(), 8u);
        std::memcpy(&hi, h.data() + 8u, 8u);
        return static_cast<size_t>(lo ^ (hi * 0x9E3779B97F4A7C15ULL));
    }
};

Hash128 hash128_from_bytes(const uint8_t *data, size_t len, uint32_t domain_tag) {
    std::vector<uint8_t> buf;
    buf.reserve(len + 8u);
    append_u32_le(buf, domain_tag);
    append_u32_le(buf, 0x50324C4Fu); /* "P2LO" */
    buf.insert(buf.end(), data, data + len);
    const uint64_t lo = p2_hash_bytes_64(buf.data(), buf.size());

    buf[4] = 0x49u;
    buf[5] = 0x48u;
    buf[6] = 0x32u;
    buf[7] = 0x50u; /* "P2HI" */
    const uint64_t hi = p2_hash_bytes_64(buf.data(), buf.size());

    Hash128 out{};
    std::memcpy(out.data(), &lo, 8u);
    std::memcpy(out.data() + 8u, &hi, 8u);
    return out;
}

Hash128 hash128_rolling_step(const Hash128 &prev,
                             const int32_t *tokens,
                             uint32_t n_tokens) {
    std::vector<uint8_t> buf;
    buf.reserve(16u + static_cast<size_t>(n_tokens) * 4u);
    buf.insert(buf.end(), prev.begin(), prev.end());
    for (uint32_t i = 0; i < n_tokens; ++i) {
        append_u32_le(buf, static_cast<uint32_t>(tokens[i]));
    }
    return hash128_from_bytes(buf.data(), buf.size(), 0x52414458u /* "RADX" */);
}

std::string hash128_to_hex(const Hash128 &h) {
    static constexpr char kHex[] = "0123456789abcdef";
    std::string s(32u, '0');
    for (size_t i = 0; i < 16u; ++i) {
        s[2u * i] = kHex[(h[i] >> 4) & 0x0Fu];
        s[2u * i + 1u] = kHex[h[i] & 0x0Fu];
    }
    return s;
}

/* ---------- NVMe Tier 2 Index Entry ---------- */

struct SsdEntry {
    std::string key;
    std::string file_path;
    uint64_t size_bytes = 0u;
    double created_at = 0.0;
    uint64_t last_access_tick = 0u;
};

struct StagedKvBlock {
    uint32_t n_tokens = 0u;
    std::vector<float> k_fp32;
    std::vector<float> v_fp32;
};

struct LayerBlockKey {
    uint32_t layer_idx = 0u;
    uint32_t block_index = 0u;

    bool operator<(const LayerBlockKey &o) const noexcept {
        if (layer_idx != o.layer_idx) return layer_idx < o.layer_idx;
        return block_index < o.block_index;
    }
};

struct PromotedBlockData {
    uint32_t block_index = 0u;
    uint32_t n_tokens = 0u;
    uint32_t applied_position_offset = 0u;
    /* Indexed by layer_idx [0 .. n_layers - 1] */
    std::vector<std::vector<float>> k_fp32_per_layer;
    std::vector<std::vector<float>> v_fp32_per_layer;
};

}  // namespace

/* ---------- C ABI Opaque Struct Definitions ---------- */

struct p2_radix_node {
    Hash128 namespace_hash{};
    Hash128 rolling_hash{};
    Hash128 content_hash{};
    uint32_t block_index = 0u;
    uint32_t start_token = 0u;
    uint32_t end_token = 0u;
    uint32_t n_tokens = 0u;
    p2_rope_layout_t rope_layout = P2_ROPE_POST;
    std::string k8v4_key;
    bool is_milestone = false;
    double created_at = 0.0;

    const p2_radix_node *parent = nullptr;

    /* Immutable Tier 0 Semigroup leaf summaries (one per transformer layer). */
    std::vector<SemigroupSlot> leaf_summaries;

    /* ZDR / RAM-only fallback when `ssd_cache_dir` is empty. */
    std::vector<K8V4LayerBlock> ram_k8v4_fallback;

    /* Guarded by owning `p2_cache::mu`: */
    p2_cache_tier_t tier = P2_TIER_VRAM;
    uint64_t vram_bytes = 0u;
    uint64_t ram_bytes = 0u;
    uint64_t lru_tick = 0u;
    std::unordered_map<Hash128, std::unique_ptr<p2_radix_node>, Hash128Hasher> children;
};

struct p2_cache {
    p2_cache_config_t cfg{};
    photon2::GgmlModelShape shape{};
    photon2::KvCodec kv_codec = photon2::KvCodec::K8V4;
    std::string ssd_dir;
    bool has_encryption_key = false;
    std::array<uint8_t, 32> encryption_key{};

    mutable std::mutex mu;
    uint64_t tick = 0u;

    /* Per-namespace left-aligned radix roots (keyed by first block rolling_hash). */
    std::unordered_map<
        Hash128,
        std::unordered_map<Hash128, std::unique_ptr<p2_radix_node>, Hash128Hasher>,
        Hash128Hasher>
        roots;

    /* Pre-RoPE / NoPE content-addressed index: content_hash -> k8v4_key (or RAM block). */
    std::unordered_map<Hash128, std::string, Hash128Hasher> content_to_ssd_key;
    std::unordered_map<Hash128, std::vector<K8V4LayerBlock>, Hash128Hasher> content_ram_fallback;

    /* Tier 0 / Tier 1 residency tracking. */
    std::vector<p2_radix_node *> all_nodes;
    uint64_t vram_used_bytes = 0u;
    uint64_t ram_used_bytes = 0u;

    /* Tier 2 NVMe `.pk8v4` index. */
    std::unordered_map<std::string, SsdEntry> ssd_entries;
    uint64_t ssd_used_bytes = 0u;

    /* Staging buffer populated by `GgmlKvBridge::capture_ggml_block`. */
    std::map<LayerBlockKey, StagedKvBlock> staged_blocks;

    /* Telemetry counters. */
    photon2::CacheStats stats{};

    std::string make_ssd_path_locked(const std::string &key) const {
        const std::string shard = key.size() >= 2u ? key.substr(0u, 2u) : std::string("00");
        std::filesystem::path dir = std::filesystem::path(ssd_dir) / shard;
        std::error_code ec;
        std::filesystem::create_directories(dir, ec);
        return (dir / (key + ".pk8v4")).string();
    }

    void evict_ssd_if_needed_locked(uint64_t incoming_bytes, double now_ts) {
        if (ssd_dir.empty()) return;

        /* Evict expired entries first (skip unlinking while scratchpads are active). */
        if (stats.active_scratchpads == 0u && cfg.ssd_ttl_seconds > 0u) {
            std::vector<std::string> expired;
            for (const auto &kv : ssd_entries) {
                if ((now_ts - kv.second.created_at) > static_cast<double>(cfg.ssd_ttl_seconds)) {
                    expired.push_back(kv.first);
                }
            }
            for (const auto &k : expired) {
                auto it = ssd_entries.find(k);
                if (it != ssd_entries.end()) {
                    std::error_code ec;
                    std::filesystem::remove(it->second.file_path, ec);
                    ssd_used_bytes = (ssd_used_bytes >= it->second.size_bytes)
                                         ? (ssd_used_bytes - it->second.size_bytes)
                                         : 0u;
                    ssd_entries.erase(it);
                    stats.ssd_evictions += 1u;
                }
            }
        }

        /* Bounded LRU eviction under `ssd_budget_bytes`. */
        while (stats.active_scratchpads == 0u &&
               !ssd_entries.empty() &&
               (ssd_used_bytes + incoming_bytes) > cfg.ssd_budget_bytes) {
            auto victim = ssd_entries.begin();
            for (auto it = ssd_entries.begin(); it != ssd_entries.end(); ++it) {
                if (it->second.last_access_tick < victim->second.last_access_tick) {
                    victim = it;
                }
            }
            std::error_code ec;
            std::filesystem::remove(victim->second.file_path, ec);
            ssd_used_bytes = (ssd_used_bytes >= victim->second.size_bytes)
                                 ? (ssd_used_bytes - victim->second.size_bytes)
                                 : 0u;
            ssd_entries.erase(victim);
            stats.ssd_evictions += 1u;
        }
        stats.ssd_used_bytes = ssd_used_bytes;
    }

    bool ssd_contains_locked(const std::string &key, double now_ts) {
        if (ssd_dir.empty()) return false;
        auto it = ssd_entries.find(key);
        if (it == ssd_entries.end()) return false;
        if (cfg.ssd_ttl_seconds > 0u &&
            (now_ts - it->second.created_at) > static_cast<double>(cfg.ssd_ttl_seconds)) {
            return false;
        }
        std::error_code ec;
        return std::filesystem::is_regular_file(it->second.file_path, ec);
    }

    void admit_vram_locked(p2_radix_node *node) {
        if (!node) return;
        node->lru_tick = ++tick;
        if (node->tier == P2_TIER_VRAM) {
            return;
        }
        if (node->tier == P2_TIER_RAM) {
            ram_used_bytes = (ram_used_bytes >= node->ram_bytes)
                                 ? (ram_used_bytes - node->ram_bytes)
                                 : 0u;
        }
        if (node->vram_bytes <= cfg.vram_budget_bytes) {
            while ((vram_used_bytes + node->vram_bytes) > cfg.vram_budget_bytes) {
                p2_radix_node *victim = nullptr;
                for (p2_radix_node *cand : all_nodes) {
                    if (cand != node && cand->tier == P2_TIER_VRAM) {
                        if (!victim || cand->lru_tick < victim->lru_tick) {
                            victim = cand;
                        }
                    }
                }
                if (!victim) break;
                vram_used_bytes = (vram_used_bytes >= victim->vram_bytes)
                                      ? (vram_used_bytes - victim->vram_bytes)
                                      : 0u;
                victim->tier = P2_TIER_RAM;
                admit_ram_locked(victim);
            }
            node->tier = P2_TIER_VRAM;
            vram_used_bytes += node->vram_bytes;
        } else {
            node->tier = P2_TIER_RAM;
            admit_ram_locked(node);
        }
    }

    void admit_ram_locked(p2_radix_node *node) {
        if (!node) return;
        while ((ram_used_bytes + node->ram_bytes) > cfg.ram_budget_bytes) {
            p2_radix_node *victim = nullptr;
            for (p2_radix_node *cand : all_nodes) {
                if (cand != node && cand->tier == P2_TIER_RAM) {
                    if (!victim || cand->lru_tick < victim->lru_tick) {
                        victim = cand;
                    }
                }
            }
            if (!victim) break;
            ram_used_bytes = (ram_used_bytes >= victim->ram_bytes)
                                 ? (ram_used_bytes - victim->ram_bytes)
                                 : 0u;
            if (!ssd_dir.empty()) {
                victim->tier = P2_TIER_SSD;
            }
        }
        if (node->ram_bytes <= cfg.ram_budget_bytes) {
            ram_used_bytes += node->ram_bytes;
        } else if (!ssd_dir.empty()) {
            node->tier = P2_TIER_SSD;
        }
    }
};

struct p2_scratchpad {
    p2_cache_t *cache = nullptr;
    const p2_radix_node_t *base_node = nullptr;
    p2_cache_config_t cfg_snapshot{};
    photon2::GgmlModelShape shape_snapshot{};

    /* Immutable root->leaf prefix chain captured at fork time. */
    std::vector<const p2_radix_node_t *> prefix_chain;
    std::unordered_map<uint32_t, const p2_radix_node_t *> block_lookup;

    /* Per-layer superblock summaries before promotion [layer][superblock]. */
    std::vector<std::vector<SemigroupSlot>> base_superblocks;

    /* Guarded by scratchpad-local mutex for safety. */
    mutable std::mutex mu;
    std::map<uint32_t, PromotedBlockData> promoted_blocks;
    std::vector<std::vector<SemigroupSlot>> residual_background;

    void rebuild_residual_background_locked() {
        const uint32_t n_layers = shape_snapshot.n_layers;
        residual_background.assign(n_layers, {});

        for (uint32_t l = 0; l < n_layers; ++l) {
            for (const SemigroupSlot &super_slot : base_superblocks[l]) {
                std::optional<SemigroupSlot> cur = super_slot;
                for (uint32_t blk_idx : super_slot.block_indices) {
                    if (promoted_blocks.find(blk_idx) == promoted_blocks.end()) {
                        continue;
                    }
                    auto it_node = block_lookup.find(blk_idx);
                    if (it_node == block_lookup.end()) {
                        continue;
                    }
                    const p2_radix_node_t *leaf_node = it_node->second;
                    if (l >= leaf_node->leaf_summaries.size()) {
                        continue;
                    }
                    cur = photon2::semigroup_subtract_leaf(*cur, leaf_node->leaf_summaries[l]);
                    if (!cur.has_value()) {
                        break;
                    }
                }
                if (cur.has_value()) {
                    residual_background[l].push_back(std::move(*cur));
                }
            }
        }
    }
};

/* ---------- C ABI Lifecycle Implementations ---------- */

extern "C" {

p2_status_t p2_cache_open(const p2_cache_config_t *cfg, p2_cache_t **out_cache) {
    if (!cfg || !out_cache) {
        return P2_ERR_INVALID_ARG;
    }
    if (cfg->enable_ssd_encryption && !cfg->encryption_key) {
        return P2_ERR_INVALID_ARG;
    }

    auto cache = std::make_unique<p2_cache>();
    cache->cfg = *cfg;
    if (cache->cfg.leaf_block_tokens == 0u) {
        cache->cfg.leaf_block_tokens = 32u;
    }
    if (cache->cfg.super_block_tokens == 0u) {
        cache->cfg.super_block_tokens = 512u;
    }
    if (cache->cfg.super_block_tokens < cache->cfg.leaf_block_tokens) {
        cache->cfg.super_block_tokens = cache->cfg.leaf_block_tokens;
    }
    if (cache->cfg.k8v4_group_size == 0u) {
        cache->cfg.k8v4_group_size = 32u;
    }
    if (cache->cfg.vram_budget_bytes == 0u) {
        cache->cfg.vram_budget_bytes = 512ULL * 1024ULL * 1024ULL;
    }
    if (cache->cfg.ram_budget_bytes == 0u) {
        cache->cfg.ram_budget_bytes = 4ULL * 1024ULL * 1024ULL * 1024ULL;
    }
    if (cache->cfg.ssd_budget_bytes == 0u) {
        cache->cfg.ssd_budget_bytes = 16ULL * 1024ULL * 1024ULL * 1024ULL;
    }
    if (cache->cfg.ram_ttl_seconds == 0u) {
        cache->cfg.ram_ttl_seconds = 86400u;
    }
    if (cache->cfg.ssd_ttl_seconds == 0u) {
        cache->cfg.ssd_ttl_seconds = 43200u;
    }

    if (cfg->ssd_cache_dir && cfg->ssd_cache_dir[0] != '\0') {
        cache->ssd_dir = cfg->ssd_cache_dir;
        cache->cfg.ssd_cache_dir = cache->ssd_dir.c_str();
        std::error_code ec;
        std::filesystem::create_directories(cache->ssd_dir, ec);
        if (ec) {
            return P2_ERR_IO;
        }
    } else {
        cache->ssd_dir.clear();
        cache->cfg.ssd_cache_dir = nullptr;
    }

    if (cfg->enable_ssd_encryption && cfg->encryption_key) {
        std::memcpy(cache->encryption_key.data(), cfg->encryption_key, 32u);
        cache->has_encryption_key = true;
        cache->cfg.encryption_key = cache->encryption_key.data();
    } else {
        cache->has_encryption_key = false;
        cache->cfg.encryption_key = nullptr;
    }

    *out_cache = cache.release();
    return P2_OK;
}

void p2_cache_close(p2_cache_t *cache) {
    if (!cache) return;
    if (cache->has_encryption_key) {
        volatile uint8_t *p = cache->encryption_key.data();
        for (size_t i = 0; i < 32u; ++i) {
            p[i] = 0u;
        }
    }
    delete cache;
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

    std::memset(out_match, 0, sizeof(*out_match));
    out_match->node = nullptr;
    out_match->matched_tokens = 0u;
    out_match->recompute_tokens = n_tokens;
    out_match->milestone_offset = 0u;
    out_match->tier = P2_TIER_MISS;
    std::memcpy(out_match->prefix_hash, namespace_hash, 16u);

    Hash128 ns{};
    std::memcpy(ns.data(), namespace_hash, 16u);

    std::lock_guard<std::mutex> lock(cache->mu);
    cache->stats.radix_lookups += 1u;

    const uint32_t block_size = cache->cfg.leaf_block_tokens;
    if (n_tokens <= cache->cfg.trailing_window) {
        cache->stats.misses += 1u;
        return P2_OK;
    }
    const uint32_t max_cacheable = n_tokens - cache->cfg.trailing_window;
    const uint32_t max_blocks = max_cacheable / block_size;
    if (max_blocks == 0u) {
        cache->stats.misses += 1u;
        return P2_OK;
    }

    auto ns_it = cache->roots.find(ns);
    if (ns_it == cache->roots.end()) {
        cache->stats.misses += 1u;
        return P2_OK;
    }

    const double ts = now_epoch_seconds();
    Hash128 cur_hash = ns;
    p2_radix_node *cur = nullptr;
    p2_cache_tier_t worst_tier = P2_TIER_VRAM;
    uint32_t nearest_milestone = 0u;

    for (uint32_t b = 0; b < max_blocks; ++b) {
        cur_hash = hash128_rolling_step(cur_hash, token_ids + static_cast<size_t>(b) * block_size,
                                        block_size);
        auto &table = (cur == nullptr) ? ns_it->second : cur->children;
        auto it = table.find(cur_hash);
        if (it == table.end()) {
            break;
        }
        p2_radix_node *nxt = it->second.get();

        /* Enforce RAM TTL and SSD liveness */
        if ((nxt->tier == P2_TIER_VRAM || nxt->tier == P2_TIER_RAM) &&
            cache->cfg.ram_ttl_seconds > 0u &&
            (ts - nxt->created_at) > static_cast<double>(cache->cfg.ram_ttl_seconds)) {
            if (!cache->ssd_dir.empty()) {
                nxt->tier = P2_TIER_SSD;
            }
        }
        if (nxt->tier == P2_TIER_SSD) {
            if (!cache->ssd_contains_locked(nxt->k8v4_key, ts)) {
                break;
            }
        }

        if (static_cast<int>(nxt->tier) > static_cast<int>(worst_tier)) {
            worst_tier = nxt->tier;
        }
        if (nxt->is_milestone) {
            nearest_milestone = nxt->end_token;
        }
        cur = nxt;
    }

    if (!cur || cur->end_token < cache->cfg.min_prefix_tokens) {
        cache->stats.misses += 1u;
        return P2_OK;
    }

    /* Promote matched chain into Tier 0 VRAM LRU */
    std::vector<p2_radix_node *> chain;
    for (p2_radix_node *p = cur; p != nullptr; p = const_cast<p2_radix_node *>(p->parent)) {
        chain.push_back(p);
    }
    for (auto it = chain.rbegin(); it != chain.rend(); ++it) {
        cache->admit_vram_locked(*it);
    }

    if (worst_tier == P2_TIER_VRAM) {
        cache->stats.vram_hits += 1u;
    } else if (worst_tier == P2_TIER_RAM) {
        cache->stats.ram_hits += 1u;
    } else {
        cache->stats.ssd_hits += 1u;
    }

    out_match->node = cur;
    out_match->matched_tokens = cur->end_token;
    out_match->recompute_tokens = n_tokens - cur->end_token;
    out_match->milestone_offset = nearest_milestone;
    out_match->tier = worst_tier;
    std::memcpy(out_match->prefix_hash, cur->rolling_hash.data(), 16u);
    return P2_OK;
}

p2_status_t p2_scratchpad_fork(
    p2_cache_t *cache,
    const p2_radix_node_t *base_node,
    p2_scratchpad_t **out_scratchpad
) {
    if (!cache || !out_scratchpad) {
        return P2_ERR_INVALID_ARG;
    }

    auto sp = std::make_unique<p2_scratchpad>();
    sp->cache = cache;
    sp->base_node = base_node;

    {
        std::lock_guard<std::mutex> lock(cache->mu);
        sp->cfg_snapshot = cache->cfg;
        sp->shape_snapshot = cache->shape;
        cache->stats.active_scratchpads += 1u;

        if (base_node) {
            for (const p2_radix_node_t *cur = base_node; cur != nullptr; cur = cur->parent) {
                sp->prefix_chain.push_back(cur);
            }
            std::reverse(sp->prefix_chain.begin(), sp->prefix_chain.end());
            for (const p2_radix_node_t *node : sp->prefix_chain) {
                sp->block_lookup[node->block_index] = node;
            }
        }
    }

    /* Fold left-aligned leaf Semigroup summaries into parent superblocks via p2_semigroup_merge */
    const uint32_t n_layers = sp->shape_snapshot.n_layers;
    const uint32_t fanout = std::max<uint32_t>(
        1u, sp->cfg_snapshot.super_block_tokens / sp->cfg_snapshot.leaf_block_tokens);

    sp->base_superblocks.assign(n_layers, {});
    const size_t n_blocks = sp->prefix_chain.size();
    for (uint32_t l = 0; l < n_layers; ++l) {
        for (size_t start = 0; start < n_blocks; start += fanout) {
            const size_t end = std::min<size_t>(n_blocks, start + fanout);
            const p2_radix_node_t *first_node = sp->prefix_chain[start];
            if (l >= first_node->leaf_summaries.size()) {
                continue;
            }
            SemigroupSlot acc = first_node->leaf_summaries[l];
            for (size_t idx = start + 1u; idx < end; ++idx) {
                const p2_radix_node_t *nxt_node = sp->prefix_chain[idx];
                if (l >= nxt_node->leaf_summaries.size()) {
                    continue;
                }
                SemigroupSlot merged{};
                const p2_status_t st =
                    photon2::semigroup_merge_slots(acc, nxt_node->leaf_summaries[l], &merged);
                if (st != P2_OK) {
                    std::lock_guard<std::mutex> lock(cache->mu);
                    if (cache->stats.active_scratchpads > 0u) {
                        cache->stats.active_scratchpads -= 1u;
                    }
                    return st;
                }
                acc = std::move(merged);
            }
            sp->base_superblocks[l].push_back(std::move(acc));
        }
    }

    sp->rebuild_residual_background_locked();
    *out_scratchpad = sp.release();
    return P2_OK;
}

p2_status_t p2_scratchpad_promote_k8v4(
    p2_scratchpad_t *scratchpad,
    const uint32_t *block_indices,
    uint32_t n_blocks,
    uint32_t target_position_offset
) {
    if (!scratchpad || (!block_indices && n_blocks > 0u)) {
        return P2_ERR_INVALID_ARG;
    }
    if (n_blocks == 0u) {
        return P2_OK;
    }

    std::lock_guard<std::mutex> sp_lock(scratchpad->mu);

    const uint32_t n_layers = scratchpad->shape_snapshot.n_layers;
    const float rope_theta = scratchpad->shape_snapshot.rope_theta;

    for (uint32_t i = 0; i < n_blocks; ++i) {
        const uint32_t blk_idx = block_indices[i];
        auto it_node = scratchpad->block_lookup.find(blk_idx);
        if (it_node == scratchpad->block_lookup.end()) {
            return P2_ERR_NOT_FOUND;
        }
        const p2_radix_node_t *node = it_node->second;

        /* Fetch k8v4 backing (from NVMe `.pk8v4` file or RAM fallback under ZDR) */
        std::vector<K8V4LayerBlock> quantized_layers;
        std::string ssd_path;
        bool use_enc = false;
        std::array<uint8_t, 32> key_copy{};
        bool found_on_ssd = false;

        {
            std::lock_guard<std::mutex> c_lock(scratchpad->cache->mu);
            auto it_ssd = scratchpad->cache->ssd_entries.find(node->k8v4_key);
            if (it_ssd != scratchpad->cache->ssd_entries.end()) {
                ssd_path = it_ssd->second.file_path;
                it_ssd->second.last_access_tick = ++scratchpad->cache->tick;
                use_enc = scratchpad->cache->has_encryption_key;
                if (use_enc) {
                    key_copy = scratchpad->cache->encryption_key;
                }
                found_on_ssd = true;
            } else if (!node->ram_k8v4_fallback.empty()) {
                quantized_layers = node->ram_k8v4_fallback;
            } else {
                return P2_ERR_NOT_FOUND;
            }
        }

        if (found_on_ssd) {
            const p2_status_t io_st = photon2::load_pk8v4_file(
                ssd_path, &quantized_layers, use_enc ? key_copy.data() : nullptr);
            if (io_st != P2_OK) {
                return io_st;
            }
            std::lock_guard<std::mutex> c_lock(scratchpad->cache->mu);
            scratchpad->cache->stats.ssd_reads += 1u;
        }

        if (quantized_layers.size() < n_layers) {
            return P2_ERR_INTEGRITY;
        }

        uint32_t apply_pos = node->start_token;
        if (target_position_offset != photon2::kPosKeepOriginal) {
            if (n_blocks == 1u) {
                apply_pos = target_position_offset;
            } else {
                apply_pos = target_position_offset + i * node->n_tokens;
            }
        }

        PromotedBlockData promoted{};
        promoted.block_index = blk_idx;
        promoted.n_tokens = node->n_tokens;
        promoted.applied_position_offset = apply_pos;
        promoted.k_fp32_per_layer.resize(n_layers);
        promoted.v_fp32_per_layer.resize(n_layers);

        for (uint32_t l = 0; l < n_layers; ++l) {
            const K8V4LayerBlock &qblk = quantized_layers[l];
            const size_t elems = static_cast<size_t>(qblk.n_heads_kv) *
                                 static_cast<size_t>(qblk.n_tokens) *
                                 static_cast<size_t>(qblk.head_dim);
            promoted.k_fp32_per_layer[l].resize(elems);
            promoted.v_fp32_per_layer[l].resize(elems);

            const p2_status_t dq_st = photon2::dequantize_layer_block(
                qblk,
                promoted.k_fp32_per_layer[l].data(),
                promoted.v_fp32_per_layer[l].data());
            if (dq_st != P2_OK) {
                return dq_st;
            }

            if (qblk.rope_layout == P2_ROPE_PRE) {
                const p2_status_t rope_st = p2_apply_rope_inplace(
                    promoted.k_fp32_per_layer[l].data(),
                    qblk.n_heads_kv,
                    qblk.n_tokens,
                    qblk.head_dim,
                    static_cast<int32_t>(apply_pos),
                    rope_theta);
                if (rope_st != P2_OK) {
                    return rope_st;
                }
            }
        }

        scratchpad->promoted_blocks[blk_idx] = std::move(promoted);
    }

    scratchpad->rebuild_residual_background_locked();
    return P2_OK;
}

void p2_scratchpad_release(p2_scratchpad_t *scratchpad) {
    if (!scratchpad) return;
    if (scratchpad->cache) {
        std::lock_guard<std::mutex> lock(scratchpad->cache->mu);
        if (scratchpad->cache->stats.active_scratchpads > 0u) {
            scratchpad->cache->stats.active_scratchpads -= 1u;
        }
    }
    delete scratchpad;
}

}  // extern "C"

/* ---------- C++17 Helpers & `photon2::GgmlKvBridge` Implementation ---------- */

namespace photon2 {

p2_k8v4_block_t K8V4LayerBlock::view_mut() noexcept {
    p2_k8v4_block_t blk{};
    blk.n_heads_kv = n_heads_kv;
    blk.n_tokens = n_tokens;
    blk.head_dim = head_dim;
    blk.group_size = group_size;
    blk.rope_layout = rope_layout;
    blk.k_int8 = k_int8.data();
    blk.k_scales_fp16 = k_scales_fp16.data();
    blk.v_packed_int4 = v_packed_int4.data();
    blk.v_scales_fp16 = v_scales_fp16.data();
    return blk;
}

p2_k8v4_block_t K8V4LayerBlock::view() const noexcept {
    p2_k8v4_block_t blk{};
    blk.n_heads_kv = n_heads_kv;
    blk.n_tokens = n_tokens;
    blk.head_dim = head_dim;
    blk.group_size = group_size;
    blk.rope_layout = rope_layout;
    blk.k_int8 = const_cast<int8_t *>(k_int8.data());
    blk.k_scales_fp16 = const_cast<uint16_t *>(k_scales_fp16.data());
    blk.v_packed_int4 = const_cast<uint8_t *>(v_packed_int4.data());
    blk.v_scales_fp16 = const_cast<uint16_t *>(v_scales_fp16.data());
    return blk;
}

size_t K8V4LayerBlock::payload_bytes() const noexcept {
    return k_int8.size() +
           k_scales_fp16.size() * sizeof(uint16_t) +
           v_packed_int4.size() +
           v_scales_fp16.size() * sizeof(uint16_t);
}

/* ---------- IEEE-754 FP32 <-> FP16 Conversion (Round-to-Nearest-Even) ---------- */

uint16_t fp32_to_fp16(float value) noexcept {
    uint32_t bits = 0u;
    std::memcpy(&bits, &value, sizeof(bits));
    const uint32_t sign = (bits >> 16) & 0x8000u;
    int32_t exp = static_cast<int32_t>((bits >> 23) & 0xFFu) - 127 + 15;
    uint32_t frac = bits & 0x007FFFFFu;

    if (exp <= 0) {
        if (exp < -10) {
            return static_cast<uint16_t>(sign);
        }
        frac |= 0x00800000u;
        const uint32_t shift = static_cast<uint32_t>(14 - exp);
        const uint32_t half_lsb = (1u << (shift - 1u));
        const uint32_t rounded = (frac + half_lsb + ((frac >> shift) & 1u)) >> shift;
        return static_cast<uint16_t>(sign | rounded);
    }
    if (exp >= 31) {
        if (((bits >> 23) & 0xFFu) == 0xFFu && frac != 0u) {
            return static_cast<uint16_t>(sign | 0x7E00u | (frac >> 13));
        }
        return static_cast<uint16_t>(sign | 0x7C00u);
    }
    uint32_t mant = frac + 0x00000FFFu + ((frac >> 13) & 1u);
    if ((mant & 0x00800000u) != 0u) {
        mant = 0u;
        exp += 1;
        if (exp >= 31) {
            return static_cast<uint16_t>(sign | 0x7C00u);
        }
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | (mant >> 13));
}

float fp16_to_fp32(uint16_t h) noexcept {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    uint32_t exp = static_cast<uint32_t>((h >> 10) & 0x1Fu);
    uint32_t frac = static_cast<uint32_t>(h & 0x03FFu);
    uint32_t bits = 0u;

    if (exp == 0u) {
        if (frac == 0u) {
            bits = sign;
        } else {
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
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

void fp32_to_fp16_buffer(const float *src, uint16_t *dst, size_t count) noexcept {
    for (size_t i = 0; i < count; ++i) {
        dst[i] = fp32_to_fp16(src[i]);
    }
}

void fp16_to_fp32_buffer(const uint16_t *src, float *dst, size_t count) noexcept {
    for (size_t i = 0; i < count; ++i) {
        dst[i] = fp16_to_fp32(src[i]);
    }
}

/* ---------- Configuration & Hash Helpers ---------- */

p2_cache_config_t default_cache_config() noexcept {
    p2_cache_config_t cfg{};
    cfg.min_prefix_tokens = 4096u;
    cfg.trailing_window = 2050u;
    cfg.leaf_block_tokens = 32u;
    cfg.super_block_tokens = 512u;
    cfg.k8v4_group_size = 32u;
    cfg.vram_budget_bytes = 512ULL * 1024ULL * 1024ULL;
    cfg.ram_budget_bytes = 4ULL * 1024ULL * 1024ULL * 1024ULL;
    cfg.ssd_budget_bytes = 16ULL * 1024ULL * 1024ULL * 1024ULL;
    cfg.ram_ttl_seconds = 86400u;
    cfg.ssd_ttl_seconds = 43200u;
    cfg.rope_layout = P2_ROPE_POST;
    cfg.enable_ssd_encryption = 0u;
    cfg.ssd_cache_dir = nullptr;
    cfg.encryption_key = nullptr;
    return cfg;
}

Hash128 make_namespace_hash(const std::string &model_signature,
                            const std::string &zone1_config) {
    const std::string combined = model_signature + "\x1f" + zone1_config;
    return hash128_from_bytes(reinterpret_cast<const uint8_t *>(combined.data()),
                              combined.size(),
                              0x4E535043u /* "NSPC" */);
}

Hash128 hash_block_content(const int32_t *token_ids, uint32_t n_tokens) {
    std::vector<uint8_t> buf;
    buf.reserve(static_cast<size_t>(n_tokens) * 4u);
    for (uint32_t i = 0; i < n_tokens; ++i) {
        append_u32_le(buf, static_cast<uint32_t>(token_ids[i]));
    }
    return hash128_from_bytes(buf.data(), buf.size(), 0x434E544Eu /* "CNTN" */);
}

/* ---------- Semigroup Algebra Helpers ---------- */

p2_status_t semigroup_compact_layer(
    const float *k_fp32,
    const float *v_fp32,
    uint32_t n_heads_kv,
    uint32_t n_tokens,
    uint32_t head_dim,
    uint32_t block_index,
    SemigroupSlot *out_slot
) {
    if (!k_fp32 || !v_fp32 || !out_slot || n_heads_kv == 0u || n_tokens == 0u || head_dim == 0u) {
        return P2_ERR_INVALID_ARG;
    }
    const size_t n = static_cast<size_t>(n_heads_kv) * static_cast<size_t>(head_dim);
    out_slot->n_heads_kv = n_heads_kv;
    out_slot->head_dim = head_dim;
    out_slot->k_summary.assign(n, 0.0f);
    out_slot->v_summary.assign(n, 0.0f);
    float mass = 0.0f;
    const p2_status_t st = p2_semigroup_compact_heads(
        k_fp32,
        v_fp32,
        n_heads_kv,
        n_tokens,
        head_dim,
        out_slot->k_summary.data(),
        out_slot->v_summary.data(),
        &mass);
    if (st != P2_OK) {
        return st;
    }
    out_slot->mass = mass;
    out_slot->log_mass_bias = std::log(std::max(mass, 1e-12f));
    out_slot->block_indices = {block_index};
    return P2_OK;
}

p2_status_t semigroup_merge_slots(
    const SemigroupSlot &a,
    const SemigroupSlot &b,
    SemigroupSlot *out_merged
) {
    if (!out_merged || a.n_heads_kv != b.n_heads_kv || a.head_dim != b.head_dim ||
        a.k_summary.size() != b.k_summary.size() || a.v_summary.size() != b.v_summary.size()) {
        return P2_ERR_INVALID_ARG;
    }
    const size_t n = static_cast<size_t>(a.n_heads_kv) * static_cast<size_t>(a.head_dim);
    if (a.k_summary.size() != n || a.v_summary.size() != n) {
        return P2_ERR_INVALID_ARG;
    }

    SemigroupSlot merged{};
    merged.n_heads_kv = a.n_heads_kv;
    merged.head_dim = a.head_dim;
    merged.k_summary.resize(n);
    merged.v_summary.resize(n);
    float total_mass = 0.0f;

    const p2_status_t st = p2_semigroup_merge(
        a.k_summary.data(),
        a.v_summary.data(),
        a.mass,
        b.k_summary.data(),
        b.v_summary.data(),
        b.mass,
        a.n_heads_kv,
        a.head_dim,
        merged.k_summary.data(),
        merged.v_summary.data(),
        &total_mass);
    if (st != P2_OK) {
        return st;
    }

    merged.mass = total_mass;
    merged.log_mass_bias = std::log(std::max(total_mass, 1e-12f));
    std::set<uint32_t> merged_ids(a.block_indices.begin(), a.block_indices.end());
    merged_ids.insert(b.block_indices.begin(), b.block_indices.end());
    merged.block_indices.assign(merged_ids.begin(), merged_ids.end());

    *out_merged = std::move(merged);
    return P2_OK;
}

std::optional<SemigroupSlot> semigroup_subtract_leaf(
    const SemigroupSlot &parent,
    const SemigroupSlot &promoted_leaf
) {
    if (parent.n_heads_kv != promoted_leaf.n_heads_kv ||
        parent.head_dim != promoted_leaf.head_dim ||
        parent.k_summary.size() != promoted_leaf.k_summary.size() ||
        parent.v_summary.size() != promoted_leaf.v_summary.size()) {
        return parent;
    }
    const double rem_mass = static_cast<double>(parent.mass) - static_cast<double>(promoted_leaf.mass);
    if (rem_mass <= 1e-6) {
        return std::nullopt;
    }

    SemigroupSlot res{};
    res.n_heads_kv = parent.n_heads_kv;
    res.head_dim = parent.head_dim;
    const size_t n = parent.k_summary.size();
    res.k_summary.resize(n);
    res.v_summary.resize(n);

    const double mp = static_cast<double>(parent.mass);
    const double ml = static_cast<double>(promoted_leaf.mass);
    for (size_t i = 0; i < n; ++i) {
        res.k_summary[i] = static_cast<float>(
            (mp * static_cast<double>(parent.k_summary[i]) -
             ml * static_cast<double>(promoted_leaf.k_summary[i])) /
            rem_mass);
        res.v_summary[i] = static_cast<float>(
            (mp * static_cast<double>(parent.v_summary[i]) -
             ml * static_cast<double>(promoted_leaf.v_summary[i])) /
            rem_mass);
    }
    res.mass = static_cast<float>(rem_mass);
    res.log_mass_bias = std::log(std::max(res.mass, 1e-12f));

    std::set<uint32_t> removed(promoted_leaf.block_indices.begin(),
                               promoted_leaf.block_indices.end());
    for (uint32_t b : parent.block_indices) {
        if (removed.find(b) == removed.end()) {
            res.block_indices.push_back(b);
        }
    }
    return res;
}

p2_status_t audit_zero_breaker(
    const SemigroupSlot &summary,
    const float *raw_keys_fp32,
    const float *queries_fp32,
    uint32_t n_tokens,
    uint32_t n_queries,
    float atol,
    uint64_t *out_violations,
    uint64_t *out_total_checks
) {
    if (!raw_keys_fp32 || !queries_fp32 || !out_violations || !out_total_checks) {
        return P2_ERR_INVALID_ARG;
    }
    return p2_audit_zero_breaker(
        summary.k_summary.data(),
        raw_keys_fp32,
        queries_fp32,
        summary.n_heads_kv,
        n_tokens,
        n_queries,
        summary.head_dim,
        atol,
        out_violations,
        out_total_checks);
}

/* ---------- Tier 2 Codec Dispatch & Binary `.pk8v4` File Persistence ---------- */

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
) {
    if (!k_fp32 || !v_fp32 || !out_block) {
        return P2_ERR_INVALID_ARG;
    }
    const uint32_t eff_g = effective_group_size(head_dim, group_size);
    size_t k_bytes = 0u, k_s_count = 0u, v_bytes = 0u, v_s_count = 0u;
    if (!pk8v4_layer_layout(
            codec, n_heads_kv, n_tokens, head_dim, eff_g, &k_bytes, &k_s_count, &v_bytes, &v_s_count)) {
        return P2_ERR_ALIGNMENT;
    }

    K8V4LayerBlock blk{};
    blk.n_heads_kv = n_heads_kv;
    blk.n_tokens = n_tokens;
    blk.head_dim = head_dim;
    blk.group_size = eff_g;
    blk.rope_layout = rope_layout;
    blk.codec = codec;
    blk.k_int8.resize(k_bytes);
    blk.k_scales_fp16.resize(k_s_count);
    blk.v_packed_int4.resize(v_bytes);
    blk.v_scales_fp16.resize(v_s_count);

    const size_t n_vecs = static_cast<size_t>(n_heads_kv) * static_cast<size_t>(n_tokens);
    p2_status_t st = P2_OK;
    if (codec == KvCodec::K8V4) {
        p2_k8v4_block_t c_blk = blk.view_mut();
        st = p2_k8v4_quantize(k_fp32, v_fp32, &c_blk);
    } else if (codec == KvCodec::K8V4_FWHT_V) {
        st = p2_k8_quantize(
            k_fp32, n_vecs, head_dim, eff_g, blk.k_int8.data(), blk.k_scales_fp16.data());
        if (st == P2_OK) {
            st = p2_fwht_lut4_quantize(
                v_fp32,
                n_vecs,
                head_dim,
                PHOTON2_FWHT_DEFAULT_SEED,
                blk.v_packed_int4.data(),
                blk.v_scales_fp16.data());
        }
    } else if (codec == KvCodec::K4V4_FWHT_LUT) {
        auto *k_u8 = reinterpret_cast<uint8_t *>(blk.k_int8.data());
        st = p2_fwht_lut4_quantize(
            k_fp32, n_vecs, head_dim, PHOTON2_FWHT_DEFAULT_SEED, k_u8, blk.k_scales_fp16.data());
        if (st == P2_OK) {
            st = p2_fwht_lut4_quantize(
                v_fp32,
                n_vecs,
                head_dim,
                PHOTON2_FWHT_DEFAULT_SEED,
                blk.v_packed_int4.data(),
                blk.v_scales_fp16.data());
        }
    } else if (codec == KvCodec::K4V4_KVLINC) {
        auto *k_u8 = reinterpret_cast<uint8_t *>(blk.k_int8.data());
        st = p2_k4_per_channel_quantize(
            k_fp32, n_heads_kv, n_tokens, head_dim, k_u8, blk.k_scales_fp16.data());
        if (st == P2_OK) {
            st = p2_fwht_lut4_quantize(
                v_fp32,
                n_vecs,
                head_dim,
                PHOTON2_FWHT_DEFAULT_SEED,
                blk.v_packed_int4.data(),
                blk.v_scales_fp16.data());
        }
    } else {
        return P2_ERR_INVALID_ARG;
    }

    if (st != P2_OK) {
        return st;
    }
    *out_block = std::move(blk);
    return P2_OK;
}

p2_status_t dequantize_layer_block(
    const K8V4LayerBlock &block,
    float *out_k_fp32,
    float *out_v_fp32
) {
    if (!out_k_fp32 || !out_v_fp32) {
        return P2_ERR_INVALID_ARG;
    }
    size_t k_bytes = 0u, k_s_count = 0u, v_bytes = 0u, v_s_count = 0u;
    if (!pk8v4_layer_layout(
            block.codec,
            block.n_heads_kv,
            block.n_tokens,
            block.head_dim,
            block.group_size,
            &k_bytes,
            &k_s_count,
            &v_bytes,
            &v_s_count)) {
        return P2_ERR_ALIGNMENT;
    }
    if (block.k_int8.size() != k_bytes || block.k_scales_fp16.size() != k_s_count ||
        block.v_packed_int4.size() != v_bytes || block.v_scales_fp16.size() != v_s_count) {
        return P2_ERR_INTEGRITY;
    }

    const size_t n_vecs = static_cast<size_t>(block.n_heads_kv) * static_cast<size_t>(block.n_tokens);
    if (block.codec == KvCodec::K8V4) {
        const p2_k8v4_block_t c_view = block.view();
        return p2_k8v4_dequantize(&c_view, out_k_fp32, out_v_fp32);
    }
    if (block.codec == KvCodec::K8V4_FWHT_V) {
        const p2_status_t ks = p2_k8_dequantize(
            block.k_int8.data(),
            block.k_scales_fp16.data(),
            n_vecs,
            block.head_dim,
            block.group_size,
            out_k_fp32);
        if (ks != P2_OK) return ks;
        return p2_fwht_lut4_dequantize(
            block.v_packed_int4.data(),
            block.v_scales_fp16.data(),
            n_vecs,
            block.head_dim,
            PHOTON2_FWHT_DEFAULT_SEED,
            out_v_fp32);
    }
    if (block.codec == KvCodec::K4V4_FWHT_LUT) {
        const auto *k_u8 = reinterpret_cast<const uint8_t *>(block.k_int8.data());
        const p2_status_t ks = p2_fwht_lut4_dequantize(
            k_u8,
            block.k_scales_fp16.data(),
            n_vecs,
            block.head_dim,
            PHOTON2_FWHT_DEFAULT_SEED,
            out_k_fp32);
        if (ks != P2_OK) return ks;
        return p2_fwht_lut4_dequantize(
            block.v_packed_int4.data(),
            block.v_scales_fp16.data(),
            n_vecs,
            block.head_dim,
            PHOTON2_FWHT_DEFAULT_SEED,
            out_v_fp32);
    }
    if (block.codec == KvCodec::K4V4_KVLINC) {
        const auto *k_u8 = reinterpret_cast<const uint8_t *>(block.k_int8.data());
        const p2_status_t ks = p2_k4_per_channel_dequantize(
            k_u8,
            block.k_scales_fp16.data(),
            block.n_heads_kv,
            block.n_tokens,
            block.head_dim,
            out_k_fp32);
        if (ks != P2_OK) return ks;
        return p2_fwht_lut4_dequantize(
            block.v_packed_int4.data(),
            block.v_scales_fp16.data(),
            n_vecs,
            block.head_dim,
            PHOTON2_FWHT_DEFAULT_SEED,
            out_v_fp32);
    }
    return P2_ERR_INVALID_ARG;
}

p2_status_t save_pk8v4_file(
    const std::string &path,
    const std::vector<K8V4LayerBlock> &layers,
    const uint8_t *encryption_key_32
) {
    if (path.empty() || layers.empty()) {
        return P2_ERR_INVALID_ARG;
    }
    const K8V4LayerBlock &ref = layers[0];
    size_t expected_k_bytes = 0u, expected_k_scales = 0u, expected_v_bytes = 0u, expected_v_scales = 0u;
    if (!pk8v4_layer_layout(
            ref.codec,
            ref.n_heads_kv,
            ref.n_tokens,
            ref.head_dim,
            ref.group_size,
            &expected_k_bytes,
            &expected_k_scales,
            &expected_v_bytes,
            &expected_v_scales)) {
        return P2_ERR_ALIGNMENT;
    }

    std::vector<uint8_t> payload;
    payload.reserve(layers.size() *
                    (expected_k_bytes + expected_v_bytes +
                     (expected_k_scales + expected_v_scales) * 2u));

    for (const K8V4LayerBlock &blk : layers) {
        if (blk.n_heads_kv != ref.n_heads_kv || blk.n_tokens != ref.n_tokens ||
            blk.head_dim != ref.head_dim || blk.group_size != ref.group_size ||
            blk.rope_layout != ref.rope_layout || blk.codec != ref.codec ||
            blk.k_int8.size() != expected_k_bytes ||
            blk.k_scales_fp16.size() != expected_k_scales ||
            blk.v_packed_int4.size() != expected_v_bytes ||
            blk.v_scales_fp16.size() != expected_v_scales) {
            return P2_ERR_INVALID_ARG;
        }
        const auto *k_raw = reinterpret_cast<const uint8_t *>(blk.k_int8.data());
        payload.insert(payload.end(), k_raw, k_raw + expected_k_bytes);
        for (uint16_t sc : blk.k_scales_fp16) {
            append_u16_le(payload, sc);
        }
        payload.insert(payload.end(), blk.v_packed_int4.begin(), blk.v_packed_int4.end());
        for (uint16_t sc : blk.v_scales_fp16) {
            append_u16_le(payload, sc);
        }
    }

    uint32_t flags = (static_cast<uint32_t>(ref.codec) << kPk8v4CodecShift) & kPk8v4CodecMask;
    uint8_t nonce[12] = {};
    uint64_t checksum64 = 0u;
    if (encryption_key_32 != nullptr) {
        flags |= kPk8v4FlagEncrypted;
        std::random_device rd;
        for (int i = 0; i < 12; ++i) {
            nonce[i] = static_cast<uint8_t>(rd() & 0xFFu);
        }
        chacha20_xor_inplace(payload.data(), payload.size(), encryption_key_32, nonce);
        checksum64 = keyed_integrity_mac64(encryption_key_32, nonce, payload.data(), payload.size());
    } else {
        checksum64 = p2_hash_bytes_64(payload.data(), payload.size());
    }

    std::vector<uint8_t> out;
    out.reserve(8u + 7u * 4u + 2u * 8u + 12u + payload.size());
    out.insert(out.end(), kPk8v4Magic, kPk8v4Magic + 8u);
    append_u32_le(out, flags);
    append_u32_le(out, static_cast<uint32_t>(layers.size()));
    append_u32_le(out, ref.n_heads_kv);
    append_u32_le(out, ref.n_tokens);
    append_u32_le(out, ref.head_dim);
    append_u32_le(out, ref.group_size);
    append_u32_le(out, static_cast<uint32_t>(ref.rope_layout));
    append_u64_le(out, static_cast<uint64_t>(payload.size()));
    append_u64_le(out, checksum64);
    if ((flags & kPk8v4FlagEncrypted) != 0u) {
        out.insert(out.end(), nonce, nonce + 12u);
    }
    out.insert(out.end(), payload.begin(), payload.end());

    const uint64_t seq = g_tmp_file_seq.fetch_add(1u, std::memory_order_relaxed);
    const std::string tmp_path = path + ".tmp." + std::to_string(seq);

    {
        FILE *fp = std::fopen(tmp_path.c_str(), "wb");
        if (!fp) {
            return P2_ERR_IO;
        }
        advise_file_dontneed(fp);
        const size_t written = std::fwrite(out.data(), 1u, out.size(), fp);
        const int flush_rc = std::fflush(fp);
        advise_file_dontneed(fp);
        const int close_rc = std::fclose(fp);
        if (written != out.size() || flush_rc != 0 || close_rc != 0) {
            std::error_code ec;
            std::filesystem::remove(tmp_path, ec);
            return P2_ERR_IO;
        }
    }

    std::error_code ec;
    std::filesystem::rename(tmp_path, path, ec);
    if (ec) {
        std::filesystem::remove(tmp_path, ec);
        return P2_ERR_IO;
    }
    return P2_OK;
}

p2_status_t load_pk8v4_file(
    const std::string &path,
    std::vector<K8V4LayerBlock> *out_layers,
    const uint8_t *encryption_key_32
) {
    if (path.empty() || !out_layers) {
        return P2_ERR_INVALID_ARG;
    }

    FILE *fp = std::fopen(path.c_str(), "rb");
    if (!fp) {
        return P2_ERR_IO;
    }
    if (std::fseek(fp, 0, SEEK_END) != 0) {
        std::fclose(fp);
        return P2_ERR_IO;
    }
    const long sz = std::ftell(fp);
    if (sz < 52L) {
        std::fclose(fp);
        return P2_ERR_INTEGRITY;
    }
    if (std::fseek(fp, 0, SEEK_SET) != 0) {
        std::fclose(fp);
        return P2_ERR_IO;
    }
    std::vector<uint8_t> raw(static_cast<size_t>(sz));
    const size_t n_read = std::fread(raw.data(), 1u, raw.size(), fp);
    std::fclose(fp);
    if (n_read != raw.size()) {
        return P2_ERR_IO;
    }

    if (std::memcmp(raw.data(), kPk8v4Magic, 8u) != 0) {
        return P2_ERR_INTEGRITY;
    }

    size_t pos = 8u;
    uint32_t flags = 0u, n_layers = 0u, n_heads_kv = 0u, n_tokens = 0u;
    uint32_t head_dim = 0u, group_size = 0u, rope_raw = 0u;
    uint64_t payload_bytes = 0u, stored_checksum = 0u;

    if (!read_u32_le(raw.data(), raw.size(), pos, &flags) ||
        !read_u32_le(raw.data(), raw.size(), pos, &n_layers) ||
        !read_u32_le(raw.data(), raw.size(), pos, &n_heads_kv) ||
        !read_u32_le(raw.data(), raw.size(), pos, &n_tokens) ||
        !read_u32_le(raw.data(), raw.size(), pos, &head_dim) ||
        !read_u32_le(raw.data(), raw.size(), pos, &group_size) ||
        !read_u32_le(raw.data(), raw.size(), pos, &rope_raw) ||
        !read_u64_le(raw.data(), raw.size(), pos, &payload_bytes) ||
        !read_u64_le(raw.data(), raw.size(), pos, &stored_checksum)) {
        return P2_ERR_INTEGRITY;
    }

    const uint32_t codec_raw = (flags & kPk8v4CodecMask) >> kPk8v4CodecShift;
    if (n_layers == 0u || codec_raw > static_cast<uint32_t>(KvCodec::K4V4_KVLINC) ||
        rope_raw > static_cast<uint32_t>(P2_ROPE_NONE)) {
        return P2_ERR_INTEGRITY;
    }
    const KvCodec codec = static_cast<KvCodec>(codec_raw);
    size_t k_bytes = 0u, k_s_count = 0u, v_bytes = 0u, v_s_count = 0u;
    if (!pk8v4_layer_layout(
            codec, n_heads_kv, n_tokens, head_dim, group_size, &k_bytes, &k_s_count, &v_bytes, &v_s_count)) {
        return P2_ERR_INTEGRITY;
    }

    uint8_t nonce[12] = {};
    const bool is_enc = (flags & kPk8v4FlagEncrypted) != 0u;
    if (is_enc) {
        if (!encryption_key_32 || pos + 12u > raw.size()) {
            return P2_ERR_INTEGRITY;
        }
        std::memcpy(nonce, raw.data() + pos, 12u);
        pos += 12u;
    }

    if (pos + payload_bytes != raw.size()) {
        return P2_ERR_INTEGRITY;
    }

    std::vector<uint8_t> payload(raw.begin() + static_cast<std::ptrdiff_t>(pos), raw.end());
    if (is_enc) {
        const uint64_t mac =
            keyed_integrity_mac64(encryption_key_32, nonce, payload.data(), payload.size());
        if (mac != stored_checksum) {
            return P2_ERR_INTEGRITY;
        }
        chacha20_xor_inplace(payload.data(), payload.size(), encryption_key_32, nonce);
    } else {
        const uint64_t chk = p2_hash_bytes_64(payload.data(), payload.size());
        if (chk != stored_checksum) {
            return P2_ERR_INTEGRITY;
        }
    }

    const size_t per_layer_bytes = k_bytes + v_bytes + (k_s_count + v_s_count) * 2u;
    if (payload.size() != static_cast<size_t>(n_layers) * per_layer_bytes) {
        return P2_ERR_INTEGRITY;
    }

    std::vector<K8V4LayerBlock> layers(n_layers);
    size_t p = 0u;
    for (uint32_t l = 0; l < n_layers; ++l) {
        K8V4LayerBlock &blk = layers[l];
        blk.n_heads_kv = n_heads_kv;
        blk.n_tokens = n_tokens;
        blk.head_dim = head_dim;
        blk.group_size = group_size;
        blk.rope_layout = static_cast<p2_rope_layout_t>(rope_raw);
        blk.codec = codec;

        blk.k_int8.resize(k_bytes);
        std::memcpy(blk.k_int8.data(), payload.data() + p, k_bytes);
        p += k_bytes;

        blk.k_scales_fp16.resize(k_s_count);
        for (size_t j = 0; j < k_s_count; ++j) {
            if (!read_u16_le(payload.data(), payload.size(), p, &blk.k_scales_fp16[j])) {
                return P2_ERR_INTEGRITY;
            }
        }

        blk.v_packed_int4.resize(v_bytes);
        std::memcpy(blk.v_packed_int4.data(), payload.data() + p, v_bytes);
        p += v_bytes;

        blk.v_scales_fp16.resize(v_s_count);
        for (size_t j = 0; j < v_s_count; ++j) {
            if (!read_u16_le(payload.data(), payload.size(), p, &blk.v_scales_fp16[j])) {
                return P2_ERR_INTEGRITY;
            }
        }
    }

    *out_layers = std::move(layers);
    return P2_OK;
}

/* ---------- Scratchpad Materialization Helpers ---------- */

p2_status_t scratchpad_materialize_layers(
    const p2_scratchpad_t *scratchpad,
    GgmlKvDtype output_dtype,
    std::vector<LayerRestoredKv> *out_layers,
    double *out_total_mass
) {
    if (!scratchpad || !out_layers) {
        return P2_ERR_INVALID_ARG;
    }
    std::lock_guard<std::mutex> lock(scratchpad->mu);

    const uint32_t n_layers = scratchpad->shape_snapshot.n_layers;
    const uint32_t h_kv = scratchpad->shape_snapshot.n_heads_kv;
    const uint32_t d = scratchpad->shape_snapshot.head_dim;

    std::vector<LayerRestoredKv> layers(n_layers);
    double conserved_mass = 0.0;

    for (uint32_t l = 0; l < n_layers; ++l) {
        LayerRestoredKv &dst = layers[l];
        dst.layer_idx = l;
        dst.n_heads_kv = h_kv;
        dst.head_dim = d;

        const auto &bg = scratchpad->residual_background[l];
        dst.background_slots = bg;
        dst.n_background_slots = static_cast<uint32_t>(bg.size());

        uint32_t n_raw_tokens = 0u;
        for (const auto &kv : scratchpad->promoted_blocks) {
            dst.promoted_block_indices.push_back(kv.first);
            n_raw_tokens += kv.second.n_tokens;
        }
        dst.n_promoted_tokens = n_raw_tokens;
        dst.total_kv_slots = dst.n_background_slots + dst.n_promoted_tokens;

        const size_t total_elems =
            static_cast<size_t>(h_kv) * static_cast<size_t>(dst.total_kv_slots) * static_cast<size_t>(d);
        dst.k_fp32.assign(total_elems, 0.0f);
        dst.v_fp32.assign(total_elems, 0.0f);
        dst.attn_log_mass_bias.assign(dst.total_kv_slots, 0.0f);

        double layer_mass = 0.0;

        /* 1. Pack residual Semigroup background slots [0 .. n_background_slots - 1] */
        for (uint32_t s = 0; s < dst.n_background_slots; ++s) {
            const SemigroupSlot &slot = bg[s];
            dst.attn_log_mass_bias[s] = slot.log_mass_bias;
            layer_mass += static_cast<double>(slot.mass);
            for (uint32_t h = 0; h < h_kv; ++h) {
                const float *ks = slot.k_summary.data() + static_cast<size_t>(h) * d;
                const float *vs = slot.v_summary.data() + static_cast<size_t>(h) * d;
                float *kd = dst.k_fp32.data() +
                            (static_cast<size_t>(h) * dst.total_kv_slots + s) * d;
                float *vd = dst.v_fp32.data() +
                            (static_cast<size_t>(h) * dst.total_kv_slots + s) * d;
                std::memcpy(kd, ks, static_cast<size_t>(d) * sizeof(float));
                std::memcpy(vd, vs, static_cast<size_t>(d) * sizeof(float));
            }
        }

        /* 2. Pack promoted raw tokens [n_background_slots .. total_kv_slots - 1] with 0.0 bias */
        uint32_t cursor = dst.n_background_slots;
        for (const auto &kv : scratchpad->promoted_blocks) {
            const PromotedBlockData &pblk = kv.second;
            const uint32_t t_len = pblk.n_tokens;
            const float *k_src = pblk.k_fp32_per_layer[l].data();
            const float *v_src = pblk.v_fp32_per_layer[l].data();
            for (uint32_t h = 0; h < h_kv; ++h) {
                const float *kh = k_src + static_cast<size_t>(h) * t_len * d;
                const float *vh = v_src + static_cast<size_t>(h) * t_len * d;
                float *kd = dst.k_fp32.data() +
                            (static_cast<size_t>(h) * dst.total_kv_slots + cursor) * d;
                float *vd = dst.v_fp32.data() +
                            (static_cast<size_t>(h) * dst.total_kv_slots + cursor) * d;
                std::memcpy(kd, kh, static_cast<size_t>(t_len) * d * sizeof(float));
                std::memcpy(vd, vh, static_cast<size_t>(t_len) * d * sizeof(float));
            }
            for (uint32_t t = 0; t < t_len; ++t) {
                dst.attn_log_mass_bias[cursor + t] = 0.0f;
            }
            cursor += t_len;
            layer_mass += static_cast<double>(t_len);
        }

        if (output_dtype == GgmlKvDtype::F16) {
            dst.k_fp16.resize(total_elems);
            dst.v_fp16.resize(total_elems);
            fp32_to_fp16_buffer(dst.k_fp32.data(), dst.k_fp16.data(), total_elems);
            fp32_to_fp16_buffer(dst.v_fp32.data(), dst.v_fp16.data(), total_elems);
        }

        if (l == 0u) {
            conserved_mass = layer_mass;
        }
    }

    *out_layers = std::move(layers);
    if (out_total_mass) {
        *out_total_mass = conserved_mass;
    }
    return P2_OK;
}

p2_status_t scratchpad_materialize_layers_tiered(
    const p2_scratchpad_t *scratchpad,
    GgmlKvDtype output_dtype,
    const std::vector<std::vector<uint32_t>> &per_layer_promote_blocks,
    std::vector<LayerRestoredKv> *out_layers,
    double *out_total_mass
) {
    if (!scratchpad || !out_layers) {
        return P2_ERR_INVALID_ARG;
    }
    std::lock_guard<std::mutex> lock(scratchpad->mu);

    const uint32_t n_layers = scratchpad->shape_snapshot.n_layers;
    const uint32_t h_kv = scratchpad->shape_snapshot.n_heads_kv;
    const uint32_t d = scratchpad->shape_snapshot.head_dim;
    if (per_layer_promote_blocks.size() != n_layers) {
        return P2_ERR_INVALID_ARG;
    }

    std::vector<LayerRestoredKv> layers(n_layers);
    double conserved_mass = 0.0;

    for (uint32_t l = 0; l < n_layers; ++l) {
        std::set<uint32_t> layer_promoted_set;
        for (uint32_t blk_idx : per_layer_promote_blocks[l]) {
            if (scratchpad->promoted_blocks.find(blk_idx) != scratchpad->promoted_blocks.end()) {
                layer_promoted_set.insert(blk_idx);
            }
        }

        /* Exact per-layer inclusion-exclusion residual background */
        std::vector<SemigroupSlot> bg;
        for (const SemigroupSlot &super_slot : scratchpad->base_superblocks[l]) {
            std::optional<SemigroupSlot> cur = super_slot;
            for (uint32_t blk_idx : super_slot.block_indices) {
                if (layer_promoted_set.find(blk_idx) == layer_promoted_set.end()) {
                    continue;
                }
                auto it_node = scratchpad->block_lookup.find(blk_idx);
                if (it_node == scratchpad->block_lookup.end()) {
                    continue;
                }
                const p2_radix_node_t *leaf_node = it_node->second;
                if (l >= leaf_node->leaf_summaries.size()) {
                    continue;
                }
                cur = semigroup_subtract_leaf(*cur, leaf_node->leaf_summaries[l]);
                if (!cur.has_value()) {
                    break;
                }
            }
            if (cur.has_value()) {
                bg.push_back(std::move(*cur));
            }
        }

        LayerRestoredKv &dst = layers[l];
        dst.layer_idx = l;
        dst.n_heads_kv = h_kv;
        dst.head_dim = d;
        dst.background_slots = std::move(bg);
        dst.n_background_slots = static_cast<uint32_t>(dst.background_slots.size());

        uint32_t n_raw_tokens = 0u;
        for (uint32_t blk_idx : layer_promoted_set) {
            const auto it_p = scratchpad->promoted_blocks.find(blk_idx);
            if (it_p != scratchpad->promoted_blocks.end()) {
                dst.promoted_block_indices.push_back(blk_idx);
                n_raw_tokens += it_p->second.n_tokens;
            }
        }
        dst.n_promoted_tokens = n_raw_tokens;
        dst.total_kv_slots = dst.n_background_slots + dst.n_promoted_tokens;

        const size_t total_elems =
            static_cast<size_t>(h_kv) * static_cast<size_t>(dst.total_kv_slots) * static_cast<size_t>(d);
        dst.k_fp32.assign(total_elems, 0.0f);
        dst.v_fp32.assign(total_elems, 0.0f);
        dst.attn_log_mass_bias.assign(dst.total_kv_slots, 0.0f);

        double layer_mass = 0.0;

        /* 1. Pack residual Semigroup background slots [0 .. n_background_slots - 1] */
        for (uint32_t s = 0; s < dst.n_background_slots; ++s) {
            const SemigroupSlot &slot = dst.background_slots[s];
            dst.attn_log_mass_bias[s] = slot.log_mass_bias;
            layer_mass += static_cast<double>(slot.mass);
            for (uint32_t h = 0; h < h_kv; ++h) {
                const float *ks = slot.k_summary.data() + static_cast<size_t>(h) * d;
                const float *vs = slot.v_summary.data() + static_cast<size_t>(h) * d;
                float *kd = dst.k_fp32.data() +
                            (static_cast<size_t>(h) * dst.total_kv_slots + s) * d;
                float *vd = dst.v_fp32.data() +
                            (static_cast<size_t>(h) * dst.total_kv_slots + s) * d;
                std::memcpy(kd, ks, static_cast<size_t>(d) * sizeof(float));
                std::memcpy(vd, vs, static_cast<size_t>(d) * sizeof(float));
            }
        }

        /* 2. Pack layer-selected promoted raw tokens [n_background_slots .. total_kv_slots - 1] */
        uint32_t cursor = dst.n_background_slots;
        for (uint32_t blk_idx : dst.promoted_block_indices) {
            const PromotedBlockData &pblk = scratchpad->promoted_blocks.at(blk_idx);
            const uint32_t t_len = pblk.n_tokens;
            const float *k_src = pblk.k_fp32_per_layer[l].data();
            const float *v_src = pblk.v_fp32_per_layer[l].data();
            for (uint32_t h = 0; h < h_kv; ++h) {
                const float *kh = k_src + static_cast<size_t>(h) * t_len * d;
                const float *vh = v_src + static_cast<size_t>(h) * t_len * d;
                float *kd = dst.k_fp32.data() +
                            (static_cast<size_t>(h) * dst.total_kv_slots + cursor) * d;
                float *vd = dst.v_fp32.data() +
                            (static_cast<size_t>(h) * dst.total_kv_slots + cursor) * d;
                std::memcpy(kd, kh, static_cast<size_t>(t_len) * d * sizeof(float));
                std::memcpy(vd, vh, static_cast<size_t>(t_len) * d * sizeof(float));
            }
            for (uint32_t t = 0; t < t_len; ++t) {
                dst.attn_log_mass_bias[cursor + t] = 0.0f;
            }
            cursor += t_len;
            layer_mass += static_cast<double>(t_len);
        }

        if (output_dtype == GgmlKvDtype::F16) {
            dst.k_fp16.resize(total_elems);
            dst.v_fp16.resize(total_elems);
            fp32_to_fp16_buffer(dst.k_fp32.data(), dst.k_fp16.data(), total_elems);
            fp32_to_fp16_buffer(dst.v_fp32.data(), dst.v_fp16.data(), total_elems);
        }

        if (l == 0u) {
            conserved_mass = layer_mass;
        }
    }

    *out_layers = std::move(layers);
    if (out_total_mass) {
        *out_total_mass = conserved_mass;
    }
    return P2_OK;
}

uint32_t scratchpad_promoted_block_count(const p2_scratchpad_t *scratchpad) noexcept {
    if (!scratchpad) return 0u;
    std::lock_guard<std::mutex> lock(scratchpad->mu);
    return static_cast<uint32_t>(scratchpad->promoted_blocks.size());
}

uint32_t radix_node_end_token(const p2_radix_node_t *node) noexcept {
    /* `end_token` is immutable once the node is linked into the radix tree */
    return node ? node->end_token : 0u;
}

/* ---------- `photon2::GgmlKvBridge` Implementation ---------- */

GgmlKvBridge::GgmlKvBridge(
    const p2_cache_config_t &cfg,
    const GgmlModelShape &shape,
    KvCodec kv_codec
)
    : cfg_(cfg), shape_(shape) {
    if (cfg.ssd_cache_dir && cfg.ssd_cache_dir[0] != '\0') {
        ssd_dir_storage_ = cfg.ssd_cache_dir;
        cfg_.ssd_cache_dir = ssd_dir_storage_.c_str();
    } else {
        cfg_.ssd_cache_dir = nullptr;
    }
    if (cfg.enable_ssd_encryption && cfg.encryption_key) {
        std::memcpy(key_storage_.data(), cfg.encryption_key, 32u);
        cfg_.encryption_key = key_storage_.data();
    } else {
        cfg_.encryption_key = nullptr;
    }

    if (shape_.n_layers == 0u || shape_.n_heads_kv == 0u ||
        shape_.head_dim == 0u || (shape_.head_dim % 2u) != 0u ||
        shape_.rope_theta <= 0.0f) {
        cache_ = nullptr;
        return;
    }

    p2_cache_t *opened = nullptr;
    if (p2_cache_open(&cfg_, &opened) == P2_OK && opened != nullptr) {
        {
            std::lock_guard<std::mutex> lock(opened->mu);
            opened->shape = shape_;
            opened->kv_codec = kv_codec;
            cfg_ = opened->cfg;
        }
        cache_ = opened;
    }
}

KvCodec GgmlKvBridge::kv_codec() const noexcept {
    if (!cache_) return KvCodec::K8V4;
    std::lock_guard<std::mutex> lock(cache_->mu);
    return cache_->kv_codec;
}

void GgmlKvBridge::set_kv_codec(KvCodec codec) {
    if (!cache_) return;
    std::lock_guard<std::mutex> lock(cache_->mu);
    cache_->kv_codec = codec;
}

GgmlKvBridge::~GgmlKvBridge() {
    if (cache_) {
        p2_cache_close(cache_);
        cache_ = nullptr;
    }
}

GgmlKvBridge::GgmlKvBridge(GgmlKvBridge &&other) noexcept
    : cfg_(other.cfg_),
      shape_(other.shape_),
      cache_(other.cache_),
      ssd_dir_storage_(std::move(other.ssd_dir_storage_)),
      key_storage_(other.key_storage_) {
    other.cache_ = nullptr;
    if (!ssd_dir_storage_.empty()) {
        cfg_.ssd_cache_dir = ssd_dir_storage_.c_str();
    }
    if (cfg_.enable_ssd_encryption) {
        cfg_.encryption_key = key_storage_.data();
    }
}

GgmlKvBridge &GgmlKvBridge::operator=(GgmlKvBridge &&other) noexcept {
    if (this != &other) {
        if (cache_) {
            p2_cache_close(cache_);
        }
        cfg_ = other.cfg_;
        shape_ = other.shape_;
        cache_ = other.cache_;
        ssd_dir_storage_ = std::move(other.ssd_dir_storage_);
        key_storage_ = other.key_storage_;
        other.cache_ = nullptr;
        if (!ssd_dir_storage_.empty()) {
            cfg_.ssd_cache_dir = ssd_dir_storage_.c_str();
        }
        if (cfg_.enable_ssd_encryption) {
            cfg_.encryption_key = key_storage_.data();
        }
    }
    return *this;
}

p2_status_t GgmlKvBridge::capture_ggml_block(
    uint32_t layer_idx,
    uint32_t block_index,
    const void *k_data,
    const void *v_data,
    uint32_t n_tokens,
    GgmlKvDtype dtype
) {
    if (!cache_ || !k_data || !v_data || n_tokens == 0u || layer_idx >= shape_.n_layers) {
        return P2_ERR_INVALID_ARG;
    }
    if (n_tokens != cfg_.leaf_block_tokens) {
        return P2_ERR_ALIGNMENT;
    }

    const size_t elems = static_cast<size_t>(shape_.n_heads_kv) *
                         static_cast<size_t>(n_tokens) *
                         static_cast<size_t>(shape_.head_dim);
    StagedKvBlock blk{};
    blk.n_tokens = n_tokens;
    blk.k_fp32.resize(elems);
    blk.v_fp32.resize(elems);

    if (dtype == GgmlKvDtype::F32) {
        std::memcpy(blk.k_fp32.data(), k_data, elems * sizeof(float));
        std::memcpy(blk.v_fp32.data(), v_data, elems * sizeof(float));
    } else if (dtype == GgmlKvDtype::F16) {
        fp16_to_fp32_buffer(static_cast<const uint16_t *>(k_data), blk.k_fp32.data(), elems);
        fp16_to_fp32_buffer(static_cast<const uint16_t *>(v_data), blk.v_fp32.data(), elems);
    } else {
        return P2_ERR_INVALID_ARG;
    }

    std::lock_guard<std::mutex> lock(cache_->mu);
    cache_->staged_blocks[LayerBlockKey{layer_idx, block_index}] = std::move(blk);
    return P2_OK;
}

p2_status_t GgmlKvBridge::capture_ggml_block(
    uint32_t layer_idx,
    uint32_t block_index,
    const float *k_fp32,
    const float *v_fp32,
    uint32_t n_tokens
) {
    return capture_ggml_block(layer_idx, block_index,
                              static_cast<const void *>(k_fp32),
                              static_cast<const void *>(v_fp32),
                              n_tokens, GgmlKvDtype::F32);
}

p2_status_t GgmlKvBridge::capture_ggml_block(
    uint32_t layer_idx,
    uint32_t block_index,
    const uint16_t *k_fp16,
    const uint16_t *v_fp16,
    uint32_t n_tokens
) {
    return capture_ggml_block(layer_idx, block_index,
                              static_cast<const void *>(k_fp16),
                              static_cast<const void *>(v_fp16),
                              n_tokens, GgmlKvDtype::F16);
}

void GgmlKvBridge::clear_staged_blocks() {
    if (!cache_) return;
    std::lock_guard<std::mutex> lock(cache_->mu);
    cache_->staged_blocks.clear();
}

p2_status_t GgmlKvBridge::commit_prefix(
    const Hash128 &namespace_hash,
    const int32_t *token_ids,
    uint32_t n_tokens,
    const p2_radix_node_t **out_tip_node
) {
    if (!cache_ || (!token_ids && n_tokens > 0u)) {
        return P2_ERR_INVALID_ARG;
    }
    if (out_tip_node) {
        *out_tip_node = nullptr;
    }

    std::lock_guard<std::mutex> lock(cache_->mu);
    if (n_tokens < cache_->cfg.min_prefix_tokens) {
        return P2_OK; /* Respect minimum prefix floor (no radix churn) */
    }

    const uint32_t block_size = cache_->cfg.leaf_block_tokens;
    const uint32_t n_blocks = n_tokens / block_size;
    if (n_blocks == 0u) {
        return P2_OK;
    }

    const uint32_t n_layers = cache_->shape.n_layers;
    const uint32_t h_kv = cache_->shape.n_heads_kv;
    const uint32_t d = cache_->shape.head_dim;
    const uint32_t group_sz = effective_group_size(d, cache_->cfg.k8v4_group_size);
    const double ts = now_epoch_seconds();

    auto &ns_roots = cache_->roots[namespace_hash];
    Hash128 cur_hash = namespace_hash;
    p2_radix_node *cur = nullptr;

    for (uint32_t b = 0; b < n_blocks; ++b) {
        const int32_t *blk_tokens = token_ids + static_cast<size_t>(b) * block_size;
        cur_hash = hash128_rolling_step(cur_hash, blk_tokens, block_size);

        auto &table = (cur == nullptr) ? ns_roots : cur->children;
        auto existing_it = table.find(cur_hash);
        if (existing_it != table.end()) {
            cur = existing_it->second.get();
            cache_->admit_vram_locked(cur);
            for (uint32_t l = 0; l < n_layers; ++l) {
                cache_->staged_blocks.erase(LayerBlockKey{l, b});
            }
            continue;
        }

        /* Ensure all layers for block `b` have been captured before committing */
        bool all_staged = true;
        for (uint32_t l = 0; l < n_layers; ++l) {
            if (cache_->staged_blocks.find(LayerBlockKey{l, b}) == cache_->staged_blocks.end()) {
                all_staged = false;
                break;
            }
        }
        if (!all_staged) {
            break;
        }

        const Hash128 content_h = hash_block_content(blk_tokens, block_size);
        const std::string k8v4_key =
            (cache_->cfg.rope_layout == P2_ROPE_PRE || cache_->cfg.rope_layout == P2_ROPE_NONE)
                ? ("c_" + hash128_to_hex(content_h))
                : ("r_" + hash128_to_hex(cur_hash));

        auto node = std::make_unique<p2_radix_node>();
        node->namespace_hash = namespace_hash;
        node->rolling_hash = cur_hash;
        node->content_hash = content_h;
        node->block_index = b;
        node->start_token = b * block_size;
        node->end_token = (b + 1u) * block_size;
        node->n_tokens = block_size;
        node->rope_layout = cache_->cfg.rope_layout;
        node->k8v4_key = k8v4_key;
        node->is_milestone = (node->end_token % cache_->cfg.super_block_tokens) == 0u;
        node->created_at = ts;
        node->parent = cur;
        node->leaf_summaries.resize(n_layers);

        std::vector<K8V4LayerBlock> quantized_layers(n_layers);
        uint64_t summary_vram_bytes = 0u;

        for (uint32_t l = 0; l < n_layers; ++l) {
            auto stg_it = cache_->staged_blocks.find(LayerBlockKey{l, b});
            const StagedKvBlock &stg = stg_it->second;

            /* Tier 0 Semigroup summary is compacted in Post-RoPE space */
            std::vector<float> k_for_summary = stg.k_fp32;
            if (cache_->cfg.rope_layout == P2_ROPE_PRE) {
                const p2_status_t r_st = p2_apply_rope_inplace(
                    k_for_summary.data(),
                    h_kv,
                    block_size,
                    d,
                    static_cast<int32_t>(node->start_token),
                    cache_->shape.rope_theta);
                if (r_st != P2_OK) {
                    return r_st;
                }
            }

            const p2_status_t cmp_st = semigroup_compact_layer(
                k_for_summary.data(),
                stg.v_fp32.data(),
                h_kv,
                block_size,
                d,
                b,
                &node->leaf_summaries[l]);
            if (cmp_st != P2_OK) {
                return cmp_st;
            }
            summary_vram_bytes += static_cast<uint64_t>(h_kv) * d * 2u * 2u + 16u;

            /* Tier 2 quantized KV cold backing (keeps Pre-RoPE unrotated for reuse!) */
            const p2_status_t q_st = quantize_layer_block(
                stg.k_fp32.data(),
                stg.v_fp32.data(),
                h_kv,
                block_size,
                d,
                group_sz,
                cache_->cfg.rope_layout,
                cache_->kv_codec,
                &quantized_layers[l]);
            if (q_st != P2_OK) {
                return q_st;
            }
        }

        /* Spill quantized k8v4 to Tier 2 NVMe `.pk8v4` file or keep RAM fallback (ZDR) */
        if (!cache_->ssd_dir.empty()) {
            const std::string ssd_path = cache_->make_ssd_path_locked(k8v4_key);
            const p2_status_t w_st = save_pk8v4_file(
                ssd_path,
                quantized_layers,
                cache_->has_encryption_key ? cache_->encryption_key.data() : nullptr);
            if (w_st != P2_OK) {
                return w_st;
            }
            std::error_code ec;
            const uint64_t fsz = std::filesystem::file_size(ssd_path, ec);
            cache_->evict_ssd_if_needed_locked(fsz, ts);

            auto prev_ssd = cache_->ssd_entries.find(k8v4_key);
            if (prev_ssd != cache_->ssd_entries.end()) {
                cache_->ssd_used_bytes = (cache_->ssd_used_bytes >= prev_ssd->second.size_bytes)
                                             ? (cache_->ssd_used_bytes - prev_ssd->second.size_bytes)
                                             : 0u;
            }
            SsdEntry entry{};
            entry.key = k8v4_key;
            entry.file_path = ssd_path;
            entry.size_bytes = fsz;
            entry.created_at = ts;
            entry.last_access_tick = ++cache_->tick;
            cache_->ssd_entries[k8v4_key] = std::move(entry);
            cache_->ssd_used_bytes += fsz;
            cache_->stats.ssd_writes += 1u;
            cache_->stats.ssd_used_bytes = cache_->ssd_used_bytes;

            if (cache_->cfg.rope_layout == P2_ROPE_PRE || cache_->cfg.rope_layout == P2_ROPE_NONE) {
                cache_->content_to_ssd_key[content_h] = k8v4_key;
            }
        } else {
            if (cache_->cfg.rope_layout == P2_ROPE_PRE || cache_->cfg.rope_layout == P2_ROPE_NONE) {
                cache_->content_ram_fallback[content_h] = quantized_layers;
            }
            node->ram_k8v4_fallback = std::move(quantized_layers);
        }

        node->vram_bytes = summary_vram_bytes;
        node->ram_bytes = summary_vram_bytes;
        for (const K8V4LayerBlock &qb : node->ram_k8v4_fallback) {
            node->ram_bytes += qb.payload_bytes();
        }
        node->tier = P2_TIER_RAM; /* Will be promoted to Tier 0 VRAM via admit_vram_locked */

        p2_radix_node *raw_ptr = node.get();
        table[cur_hash] = std::move(node);
        cache_->all_nodes.push_back(raw_ptr);
        cache_->admit_vram_locked(raw_ptr);
        cache_->stats.committed_blocks += 1u;

        for (uint32_t l = 0; l < n_layers; ++l) {
            cache_->staged_blocks.erase(LayerBlockKey{l, b});
        }

        cur = raw_ptr;
    }

    if (out_tip_node) {
        *out_tip_node = cur;
    }
    return P2_OK;
}

p2_status_t GgmlKvBridge::commit_prefix(
    const Hash128 &namespace_hash,
    const std::vector<int32_t> &token_ids,
    const p2_radix_node_t **out_tip_node
) {
    return commit_prefix(namespace_hash, token_ids.data(),
                         static_cast<uint32_t>(token_ids.size()), out_tip_node);
}

p2_status_t GgmlKvBridge::match_prefix(
    const Hash128 &namespace_hash,
    const int32_t *token_ids,
    uint32_t n_tokens,
    p2_match_result_t *out_match
) {
    return p2_radix_match(cache_, namespace_hash.data(), token_ids, n_tokens, out_match);
}

p2_status_t GgmlKvBridge::match_prefix(
    const Hash128 &namespace_hash,
    const std::vector<int32_t> &token_ids,
    p2_match_result_t *out_match
) {
    return match_prefix(namespace_hash, token_ids.data(),
                        static_cast<uint32_t>(token_ids.size()), out_match);
}

p2_status_t GgmlKvBridge::fork_and_restore(
    const Hash128 &namespace_hash,
    const int32_t *token_ids,
    uint32_t n_tokens,
    const std::vector<uint32_t> &promote_block_indices,
    RestoredAttentionContext *out_context,
    GgmlKvDtype output_dtype,
    uint32_t target_position_offset
) {
    if (!cache_ || !out_context) {
        return P2_ERR_INVALID_ARG;
    }

    const auto t0 = std::chrono::steady_clock::now();
    *out_context = RestoredAttentionContext{};

    const p2_status_t m_st = match_prefix(namespace_hash, token_ids, n_tokens, &out_context->match);
    if (m_st != P2_OK) {
        return m_st;
    }

    out_context->telemetry.total_input_tokens = n_tokens;
    out_context->telemetry.total_cached_tokens = out_context->match.matched_tokens;
    out_context->telemetry.uncached_input_tokens = out_context->match.recompute_tokens;
    out_context->telemetry.cache_tier = out_context->match.tier;
    out_context->telemetry.promoted_raw_blocks = 0u;

    if (out_context->match.node == nullptr) {
        const auto t1 = std::chrono::steady_clock::now();
        out_context->telemetry.ttft_ms =
            std::chrono::duration<double, std::milli>(t1 - t0).count();
        return P2_OK;
    }

    p2_scratchpad_t *sp = nullptr;
    const p2_status_t f_st = p2_scratchpad_fork(cache_, out_context->match.node, &sp);
    if (f_st != P2_OK) {
        return f_st;
    }

    struct ScratchpadGuard {
        p2_scratchpad_t *ptr;
        ~ScratchpadGuard() {
            if (ptr) p2_scratchpad_release(ptr);
        }
    } guard{sp};

    if (!promote_block_indices.empty()) {
        const p2_status_t p_st = p2_scratchpad_promote_k8v4(
            sp,
            promote_block_indices.data(),
            static_cast<uint32_t>(promote_block_indices.size()),
            target_position_offset);
        if (p_st != P2_OK) {
            return p_st;
        }
        out_context->telemetry.promoted_raw_blocks = scratchpad_promoted_block_count(sp);
    }

    const p2_status_t mat_st = scratchpad_materialize_layers(
        sp, output_dtype, &out_context->layers, &out_context->total_mass_conserved);
    if (mat_st != P2_OK) {
        return mat_st;
    }

    const auto t1 = std::chrono::steady_clock::now();
    out_context->telemetry.ttft_ms =
        std::chrono::duration<double, std::milli>(t1 - t0).count();
    return P2_OK;
}

p2_status_t GgmlKvBridge::fork_and_restore_tiered(
    const Hash128 &namespace_hash,
    const int32_t *token_ids,
    uint32_t n_tokens,
    const std::vector<std::vector<uint32_t>> &per_layer_promote_blocks,
    RestoredAttentionContext *out_context,
    GgmlKvDtype output_dtype,
    uint32_t target_position_offset
) {
    if (!cache_ || !out_context || per_layer_promote_blocks.size() != shape_.n_layers) {
        return P2_ERR_INVALID_ARG;
    }

    const auto t0 = std::chrono::steady_clock::now();
    *out_context = RestoredAttentionContext{};

    const p2_status_t m_st = match_prefix(namespace_hash, token_ids, n_tokens, &out_context->match);
    if (m_st != P2_OK) {
        return m_st;
    }

    out_context->telemetry.total_input_tokens = n_tokens;
    out_context->telemetry.total_cached_tokens = out_context->match.matched_tokens;
    out_context->telemetry.uncached_input_tokens = out_context->match.recompute_tokens;
    out_context->telemetry.cache_tier = out_context->match.tier;
    out_context->telemetry.promoted_raw_blocks = 0u;

    if (out_context->match.node == nullptr) {
        const auto t1 = std::chrono::steady_clock::now();
        out_context->telemetry.ttft_ms =
            std::chrono::duration<double, std::milli>(t1 - t0).count();
        return P2_OK;
    }

    /* Promote the sorted unique union once from Tier 2 NVMe */
    std::set<uint32_t> union_set;
    for (const auto &layer_blocks : per_layer_promote_blocks) {
        union_set.insert(layer_blocks.begin(), layer_blocks.end());
    }
    std::vector<uint32_t> union_blocks(union_set.begin(), union_set.end());

    p2_scratchpad_t *sp = nullptr;
    const p2_status_t f_st = p2_scratchpad_fork(cache_, out_context->match.node, &sp);
    if (f_st != P2_OK) {
        return f_st;
    }

    struct ScratchpadGuard {
        p2_scratchpad_t *ptr;
        ~ScratchpadGuard() {
            if (ptr) p2_scratchpad_release(ptr);
        }
    } guard{sp};

    if (!union_blocks.empty()) {
        const p2_status_t p_st = p2_scratchpad_promote_k8v4(
            sp,
            union_blocks.data(),
            static_cast<uint32_t>(union_blocks.size()),
            target_position_offset);
        if (p_st != P2_OK) {
            return p_st;
        }
        out_context->telemetry.promoted_raw_blocks = scratchpad_promoted_block_count(sp);
    }

    const p2_status_t mat_st = scratchpad_materialize_layers_tiered(
        sp,
        output_dtype,
        per_layer_promote_blocks,
        &out_context->layers,
        &out_context->total_mass_conserved);
    if (mat_st != P2_OK) {
        return mat_st;
    }

    const auto t1 = std::chrono::steady_clock::now();
    out_context->telemetry.ttft_ms =
        std::chrono::duration<double, std::milli>(t1 - t0).count();
    return P2_OK;
}

p2_status_t GgmlKvBridge::reuse_pre_rope_block(
    uint32_t layer_idx,
    const int32_t *block_tokens,
    uint32_t n_tokens,
    uint32_t target_position_offset,
    std::vector<float> *out_k_fp32,
    std::vector<float> *out_v_fp32
) {
    if (!cache_ || !block_tokens || !out_k_fp32 || !out_v_fp32 ||
        n_tokens == 0u || layer_idx >= shape_.n_layers) {
        return P2_ERR_INVALID_ARG;
    }
    if (cfg_.rope_layout != P2_ROPE_PRE && cfg_.rope_layout != P2_ROPE_NONE) {
        return P2_ERR_INVALID_ARG;
    }

    const Hash128 content_h = hash_block_content(block_tokens, n_tokens);
    std::vector<K8V4LayerBlock> quantized_layers;
    std::string ssd_path;
    bool use_enc = false;
    std::array<uint8_t, 32> key_copy{};
    bool from_ssd = false;

    {
        std::lock_guard<std::mutex> lock(cache_->mu);
        auto it_key = cache_->content_to_ssd_key.find(content_h);
        if (it_key != cache_->content_to_ssd_key.end()) {
            auto it_ssd = cache_->ssd_entries.find(it_key->second);
            if (it_ssd != cache_->ssd_entries.end()) {
                ssd_path = it_ssd->second.file_path;
                it_ssd->second.last_access_tick = ++cache_->tick;
                use_enc = cache_->has_encryption_key;
                if (use_enc) {
                    key_copy = cache_->encryption_key;
                }
                from_ssd = true;
            }
        }
        if (!from_ssd) {
            auto it_ram = cache_->content_ram_fallback.find(content_h);
            if (it_ram != cache_->content_ram_fallback.end()) {
                quantized_layers = it_ram->second;
            } else {
                return P2_ERR_NOT_FOUND;
            }
        }
    }

    if (from_ssd) {
        const p2_status_t io_st =
            load_pk8v4_file(ssd_path, &quantized_layers, use_enc ? key_copy.data() : nullptr);
        if (io_st != P2_OK) {
            return io_st;
        }
        std::lock_guard<std::mutex> lock(cache_->mu);
        cache_->stats.ssd_reads += 1u;
    }

    if (layer_idx >= quantized_layers.size()) {
        return P2_ERR_INTEGRITY;
    }

    const K8V4LayerBlock &qblk = quantized_layers[layer_idx];
    const size_t elems = static_cast<size_t>(qblk.n_heads_kv) *
                         static_cast<size_t>(qblk.n_tokens) *
                         static_cast<size_t>(qblk.head_dim);
    out_k_fp32->resize(elems);
    out_v_fp32->resize(elems);

    const p2_status_t dq_st =
        dequantize_layer_block(qblk, out_k_fp32->data(), out_v_fp32->data());
    if (dq_st != P2_OK) {
        return dq_st;
    }

    if (qblk.rope_layout == P2_ROPE_PRE) {
        const p2_status_t rope_st = p2_apply_rope_inplace(
            out_k_fp32->data(),
            qblk.n_heads_kv,
            qblk.n_tokens,
            qblk.head_dim,
            static_cast<int32_t>(target_position_offset),
            shape_.rope_theta);
        if (rope_st != P2_OK) {
            return rope_st;
        }
    }

    {
        std::lock_guard<std::mutex> lock(cache_->mu);
        cache_->stats.content_reuses += 1u;
    }
    return P2_OK;
}

CacheStats GgmlKvBridge::stats() const {
    if (!cache_) return CacheStats{};
    std::lock_guard<std::mutex> lock(cache_->mu);
    return cache_->stats;
}

}  // namespace photon2
