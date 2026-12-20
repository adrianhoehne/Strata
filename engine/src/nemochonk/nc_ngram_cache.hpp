// engine/src/nemochonk/nc_ngram_cache.hpp - persistent n-gram draft table for NemoChonk decode.
//
// Learns (context -> next token) pairs from every request (prompt + generated tokens) and keeps them
// across runs in a file, so a repeated task keeps its drafts (agent loops, repeated templates, edits).
// Drafts are proposals only: the target model verifies them exactly (lossless).
#pragma once

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace strata::nemochonk {

class NcNgramCache {
public:
    static constexpr int kOrder = 3;   // context = the last 3 tokens before the next one
    static constexpr int kWays = 4;    // set-associative, LRU per set it

    struct Slot {
        uint64_t key = 0;   // 0 = empty
        int32_t tok = -1;
        uint16_t cnt = 0;   // Misra-Gries counter (top-1 candidate per context)
        uint16_t pad = 0;
    };
    struct Rec {
        uint64_t key;
        int32_t tok;
        uint16_t cnt;
        uint16_t pad;
    };

    void init(int mib) {
        size_t bytes = (size_t)(mib > 0 ? mib : 64) << 20;
        size_t n = bytes / sizeof(Slot);
        size_t sets = n / kWays;
        if (sets < 1024) sets = 1024;
        if (sets > (1ull << 24)) sets = 1ull << 24;
        tab_.assign(sets * kWays, Slot{});
        mask_ = sets - 1;
        used_.assign(sets * kWays, 0);
        tick_ = 1;
    }

    size_t entries() const {
        size_t c = 0;
        for (const auto& s : tab_) if (s.key) ++c;
        return c;
    }

    static uint64_t hash_ctx(const int32_t* t, int n) {
        uint64_t h = 0x9E3779B97F4A7C15ull;
        for (int i = 0; i < n; ++i) {
            h ^= (uint64_t)(uint32_t)t[i] + 0x9E3779B97F4A7C15ull + (h << 6) + (h >> 2);
            h *= 0xBF58476D1CE4E5B9ull;
            h ^= h >> 31;
        }
        return h ? h : 1ull;
    }

    // Learn (toks[i-kOrder .. i-1] -> toks[i]) for every i in [from, to).
    void learn_stream(const int32_t* toks, size_t from, size_t to) {
        if (tab_.empty()) return;
        if (from < (size_t)kOrder) from = (size_t)kOrder;
        for (size_t i = from; i < to; ++i) {
            const int32_t t = toks[i];
            if (t < 0) continue;
            bool bad_ctx = false;
            for (int k = 1; k <= kOrder; ++k) if (toks[i - (size_t)k] < 0) { bad_ctx = true; break; }
            if (bad_ctx) continue;
            update(hash_ctx(toks + i - kOrder, kOrder), t);
        }
    }

    void update(uint64_t key, int32_t tok) {
        Slot* set = &tab_[(key & mask_) * kWays];
        for (int w = 0; w < kWays; ++w) {
            if (set[w].key == key) {
                used_[(key & mask_) * kWays + w] = tick_++;
                if (set[w].tok == tok) {
                    if (set[w].cnt < 0xFFFEu) set[w].cnt++;
                } else if (set[w].cnt > 1u) {
                    set[w].cnt--;                 // Misra-Gries: keep the frequent candidate, decay others
                } else {
                    set[w].tok = tok; set[w].cnt = 1;
                }
                return;
            }
        }
        int victim = 0;
        uint32_t oldest = 0xFFFFFFFFu;
        size_t base = (key & mask_) * kWays;
        for (int w = 0; w < kWays; ++w) {
            if (!set[w].key) { victim = w; oldest = 0; break; }
            if (used_[base + (size_t)w] < oldest) { oldest = used_[base + (size_t)w]; victim = w; }
        }
        set[victim].key = key; set[victim].tok = tok; set[victim].cnt = 1; set[victim].pad = 0;
        used_[base + (size_t)victim] = tick_++;
    }

    // ctx holds the last kOrder tokens of the history (ending with the newest token).
    // Proposes up to max_t next tokens by chaining through the table.
    int propose(const int32_t* ctx, int n_ctx, int max_t, int32_t* out, int min_count) const {
        if (tab_.empty() || n_ctx < kOrder || max_t <= 0) return 0;
        int32_t win[8];
        for (int i = 0; i < kOrder; ++i) win[i] = ctx[n_ctx - kOrder + i];
        int n = 0;
        while (n < max_t) {
            uint64_t key = hash_ctx(win, kOrder);
            const Slot* set = &tab_[(key & mask_) * kWays];
            const Slot* hit = nullptr;
            for (int w = 0; w < kWays; ++w) if (set[w].key == key) { hit = &set[w]; break; }
            if (!hit || (int)hit->cnt < min_count || hit->tok < 0) break;
            out[n++] = hit->tok;
            for (int i = 0; i + 1 < kOrder; ++i) win[i] = win[i + 1];
            win[kOrder - 1] = hit->tok;
        }
        return n;
    }

    bool save(const std::string& path) const {
        if (path.empty() || tab_.empty()) return false;
        const std::string tmp = path + ".tmp";
        FILE* f = std::fopen(tmp.c_str(), "wb");
        if (!f) return false;
        struct Hdr { char magic[8]; uint32_t ver; uint32_t order; uint64_t count; } h{};
        std::memcpy(h.magic, "NCNGRAM1", 8);
        h.ver = 1; h.order = (uint32_t)kOrder;
        for (const auto& s : tab_) if (s.key) h.count++;
        bool ok = std::fwrite(&h, sizeof(h), 1, f) == 1;
        for (const auto& s : tab_) {
            if (!s.key || !ok) continue;
            Rec r{s.key, s.tok, s.cnt, 0};
            ok = std::fwrite(&r, sizeof(r), 1, f) == 1;
        }
        if (std::fclose(f) != 0) ok = false;
        if (!ok) { std::remove(tmp.c_str()); return false; }
        return std::rename(tmp.c_str(), path.c_str()) == 0;
    }

    size_t load(const std::string& path) {
        if (path.empty() || tab_.empty()) return 0;
        FILE* f = std::fopen(path.c_str(), "rb");
        if (!f) return 0;
        struct Hdr { char magic[8]; uint32_t ver; uint32_t order; uint64_t count; } h{};
        if (std::fread(&h, sizeof(h), 1, f) != 1 || std::memcmp(h.magic, "NCNGRAM1", 8) != 0 ||
            h.ver != 1 || h.order != (uint32_t)kOrder) { std::fclose(f); return 0; }
        Rec r{};
        size_t n = 0;
        while (std::fread(&r, sizeof(r), 1, f) == 1) {
            if (!r.key || r.tok < 0) continue;
            // insert as-is (no decay): reuse the LRU eviction of update() by writing the counter afterwards
            update(r.key, r.tok);
            Slot* set = &tab_[(r.key & mask_) * kWays];
            for (int w = 0; w < kWays; ++w) if (set[w].key == r.key) { set[w].cnt = r.cnt ? r.cnt : 1; break; }
            ++n;
        }
        std::fclose(f);
        return n;
    }

private:
    std::vector<Slot> tab_;
    std::vector<uint32_t> used_;
    size_t mask_ = 0;
    uint32_t tick_ = 1;
};

}  // namespace strata::nemochonk
