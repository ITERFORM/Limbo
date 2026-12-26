// Copyright (c) 2026 ITERFORM. SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-ITERFORM-Commercial
// src/suffix.cpp — the read-only token corpus for speculation (LSP-01; include/limbo/suffix.hpp).
//
// The loader is the whole safety surface: it refuses a file that is short, misaligned, out of range or internally
// inconsistent, and everything after that is read through one set of checked accessors. Lookup is a binary search over the
// suffix array on the backward-context comparator plus exact-token verification of every candidate — the index hit is a
// candidate, never an answer. The mapping stays in place for the life of the process; nothing here writes.
#include "limbo/suffix.hpp"

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <filesystem>
#include <functional>
#include <system_error>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace limbo::suffix {

namespace {

constexpr uint64_t k_magic = 0x004C534F5842554DLL;  // "LIMBOSFX" little-endian
constexpr uint16_t k_version = 2;        // what the writer emits
constexpr uint16_t k_version_legacy = 1; // what older corpora are: no tokenizer fingerprint
constexpr uint32_t k_endian = 0x04030201u;
constexpr uint16_t k_depth_min = 3;
constexpr uint16_t k_depth_max = 64;
constexpr uint64_t k_max_tokens = (1ULL << 32) - 1;  // positions are uint32

// FNV-1a 32 of the token stream (the file's fingerprint).
uint32_t fnv1a(const int32_t* toks, size_t n) {
    uint32_t h = 0x811C9DC5u;
    const uint8_t* p = reinterpret_cast<const uint8_t*>(toks);
    for (size_t i = 0, m = n * 4; i < m; i++) {
        h ^= p[i];
        h *= 0x01000193u;
    }
    return h;
}

uint64_t rd_u64(const uint8_t* p) {
    uint64_t v;
    std::memcpy(&v, p, 8);
    return v;
}

}  // namespace

uint64_t tokenizer_fingerprint(const std::vector<std::string_view>& tokens) {
    uint64_t h = 0xCBF29CE484222325ULL;
    const auto mix = [&h](const void* d, size_t n) {
        const uint8_t* p = static_cast<const uint8_t*>(d);
        for (size_t i = 0; i < n; i++) {
            h ^= p[i];
            h *= 0x100000001B3ULL;
        }
    };
    const uint64_t n = tokens.size();
    mix(&n, 8);
    for (const auto& t : tokens) {
        const uint64_t len = t.size();
        mix(&len, 8);
        mix(t.data(), len);
    }
    return h;
}

// ---- Corpus ----

Corpus* Corpus::open(const std::string& path, std::string* err) {
    *err = {};
    int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        *err = path + ": " + std::strerror(errno);
        return nullptr;
    }
    struct stat st;
    if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode)) {
        ::close(fd);
        *err = path + ": not a regular file";
        return nullptr;
    }
    uint64_t size = static_cast<uint64_t>(st.st_size);
    if (size < 48) {
        ::close(fd);
        *err = path + ": too short for a header";
        return nullptr;
    }
    void* map = ::mmap(nullptr, size, PROT_READ, MAP_PRIVATE | MAP_POPULATE, fd, 0);
    ::close(fd);
    if (map == MAP_FAILED) {
        *err = path + ": mmap failed: " + std::strerror(errno);
        return nullptr;
    }

    Corpus* c = new Corpus();
    auto fail = [&](const char* what) {
        delete c;
        ::munmap(map, size);
        *err = path + ": " + what;
        return static_cast<Corpus*>(nullptr);
    };

    const uint8_t* h = static_cast<const uint8_t*>(map);
    uint64_t magic = 0;
    std::memcpy(&magic, h, 8);
    if (magic != k_magic) return fail("bad magic (not a suffix corpus)");
    uint16_t version = static_cast<uint16_t>(h[8] | (h[9] << 8));
    if (version != k_version && version != k_version_legacy) return fail("unsupported version");
    // v2 appends the tokenizer fingerprint (8 bytes) after sa_of: its header is 56 bytes, not 48.
    const uint64_t hdr = version == k_version ? 56 : 48;
    if (size < hdr) return fail("too short for the header");
    uint32_t endian = rd_u64(h + 12) & 0xFFFFFFFFu;  // bytes 12..15
    if (endian != k_endian) return fail("endian mismatch");
    uint16_t depth = static_cast<uint16_t>(h[16] | (h[17] << 8));
    if (depth < k_depth_min || depth > k_depth_max) return fail("depth out of range");

    c->meta_.path = path;
    c->meta_.bytes = size;
    c->meta_.version = version;
    c->meta_.flags = static_cast<uint16_t>(h[10] | (h[11] << 8));
    c->meta_.depth = depth;
    // The header is 48 bytes (v1) or 56 (v2): 0..7 magic, 8..9 version, 10..11 flags, 12..15 endian probe,
    // 16..17 depth, 18..19 pad, 20..27 tokens, 28..35 entries, 36..39 sha, 40..47 the suffix array's
    // offset; v2 adds 48..55 the building model's tokenizer fingerprint.
    c->meta_.tokens = rd_u64(h + 20);
    c->meta_.entries = rd_u64(h + 28);
    c->meta_.sha = rd_u64(h + 36) & 0xFFFFFFFFu;
    c->meta_.sa_offset = rd_u64(h + 40);
    if (version == k_version) c->meta_.tok_fp = rd_u64(h + 48);

    if (c->meta_.tokens == 0) {
        if (c->meta_.entries != 0) return fail("empty corpus with entries");
        if (size != hdr || c->meta_.sa_offset != hdr) return fail("size inconsistent with empty corpus");
        c->entries_empty_ = true;
        c->map_ = map;
        c->map_len_ = size;
        c->tokens_ = nullptr;
        c->sa_ = nullptr;
        return c;
    }
    if (c->meta_.tokens > k_max_tokens) return fail("too many tokens");
    if (c->meta_.entries > c->meta_.tokens) return fail("too many entries");

    uint64_t need = hdr + 4 * c->meta_.tokens + 4 * c->meta_.entries;
    if (need != size || c->meta_.sa_offset != hdr + 4 * c->meta_.tokens) return fail("size inconsistent with counts");

    c->tokens_ = reinterpret_cast<const int32_t*>(static_cast<const uint8_t*>(map) + hdr);
    c->sa_ = reinterpret_cast<const uint32_t*>(static_cast<const uint8_t*>(map) + c->meta_.sa_offset);

    // Validate the index: every position in range and unique, no negative token ids, and every position with a valid
    // context present in the array (a corpus whose suffix array misses one is broken even when every id is legal).
    for (uint64_t i = 0; i < c->meta_.tokens; i++) {
        if (c->tokens_[i] < 0) return fail("negative token id");
    }
    std::vector<char> present(c->meta_.tokens, 0);
    for (uint64_t i = 0; i < c->meta_.entries; i++) {
        uint64_t p = c->sa_[i];
        if (p >= c->meta_.tokens) return fail("suffix array position out of range");
        if (present[p]) return fail("duplicate suffix array position");
        present[p] = 1;
    }
    for (uint64_t p = depth - 1; p < c->meta_.tokens; p++) {
        if (!present[p]) return fail("suffix array missing a valid position");
    }
    if (fnv1a(c->tokens_, c->meta_.tokens) != c->meta_.sha) return fail("corpus checksum mismatch");
    for (uint64_t i = 1; i < c->meta_.entries; i++) {
        const uint32_t a = c->sa_[i - 1], b = c->sa_[i];
        bool ordered = a < b;
        for (uint16_t k = 0; k < depth; k++) {
            const int32_t ta = c->tokens_[a - k], tb = c->tokens_[b - k];
            if (ta != tb) { ordered = ta > tb; break; }
        }
        if (!ordered) return fail("suffix array not sorted");
    }

    c->map_ = map;
    c->map_len_ = size;
    return c;
}

Corpus::~Corpus() {
    if (map_) ::munmap(map_, map_len_);
}

std::string Corpus::fingerprint() const {
    char buf[16];
    std::snprintf(buf, sizeof buf, "%08x", meta_.sha);
    return std::string(buf);
}

bool Corpus::in_vocab(int64_t vocab_size, std::string* err) const {
    if (!tokens_) return true;
    for (uint64_t i = 0; i < meta_.tokens; i++) {
        if (tokens_[i] >= vocab_size) {
            if (err) *err = "token " + std::to_string(i) + " (id " + std::to_string(tokens_[i]) +
                   ") is outside this model's vocabulary (0.." + std::to_string(vocab_size - 1) +
                   ") — the corpus belongs to a different tokenizer";
            return false;
        }
    }
    return true;
}

bool Corpus::less(size_t a, size_t b) const {
    const uint16_t d = meta_.depth;
    // Backward context of position a: tokens[a-d+1..a]. Compare, descending on the first difference; tie on a < b.
    for (uint16_t k = 0; k < d; k++) {
        int32_t ta = tokens_[a - k];
        int32_t tb = tokens_[b - k];
        if (ta != tb) return ta > tb;
    }
    return a < b;
}

int Corpus::common(size_t a, size_t b) const {
    const uint16_t d = meta_.depth;
    int n = 0;
    while (n < static_cast<int>(d) && tokens_[a - n] == tokens_[b - n]) n++;
    return n;
}

Result Corpus::lookup(const int32_t* query, int qn, int max) const {
    Result r;
    if (!query || qn <= 0 || max <= 0 || meta_.tokens == 0) return r;
    if (qn > 4096) qn = 4096;
    if (max > 128) max = 128;

    // The index orders by the last `depth` tokens of the context. A query shorter than depth can't hit an entry by its
    // own length; its backward context is the query itself, so compare on the query (the comparator is defined on
    // positions in the stream, and a query shorter than depth is handled by the linear fallback below).
    // Linear fallback for queries shorter than the depth: scan every position (corpora are read-mostly and this is the
    // rare short-query path; the SA covers the long-context case that actually drives speculation).
    if (qn < meta_.depth) {
        int best_len = 0;
        size_t best = static_cast<size_t>(-1);
        int best_support = 0;
        int cand = 0, ties = 0;
        for (uint64_t p = qn - 1; p < meta_.tokens; p++) {
            // Exact verification: the whole query must equal the qn tokens ending at p.
            bool same = true;
            for (int i = 0; i < qn; i++) {
                if (tokens_[p - (qn - 1 - i)] != query[i]) { same = false; break; }
            }
            if (!same) continue;
            cand++;
            if (qn > best_len) {
                best_len = qn;
                best = p;
                ties = 1;
            } else if (qn == best_len) {
                ties++;
            }
            best_support++;
        }
        if (!cand) return r;
        r.found = true;
        r.match = qn;
        r.candidates = cand;
        r.ties = ties;
        r.support = best_support;
        r.src = static_cast<int>(best);
        const uint64_t avail = meta_.tokens - best - 1;
        int take = static_cast<int>(std::min<uint64_t>(uint64_t(max), avail));
        r.n = take;
        for (int i = 0; i < take; i++) r.tok[i] = tokens_[best + 1 + i];
        return r;
    }

    // The index orders suffixes by the backward context, descending, then position ascending: all entries sharing a
    // context form a contiguous range. Binary search for the first entry whose context is <= the query's context;
    // everything from there on that still equals the query's context is a candidate.
    const uint16_t d = meta_.depth;
    const int32_t* qctx = query + qn - d;  // the last d tokens of the query, oldest first
    auto eq_ctx = [&](uint32_t p) {
        for (uint16_t k = 0; k < d; k++) {
            if (tokens_[p - k] != qctx[d - 1 - k]) return false;
        }
        return true;
    };
    auto ctx_le = [&](uint32_t p) {
        for (uint16_t k = 0; k < d; k++) {
            int32_t te = tokens_[p - k];
            int32_t tq = qctx[d - 1 - k];
            if (te != tq) return te > tq;  // context descending
        }
        return true;  // equal contexts
    };
    // Two binary searches bound the equal-context range: [lo, hi) are the entries whose context is <= and <
    // the query's respectively; the equal ones are [lo, hi). The backward walk that used to find the range's
    // start was O(n) in the worst case (a query whose context sorts near the array's start scanned the whole
    // suffix array); both bounds are now logarithmic.
    auto ctx_lt = [&](uint32_t p) {
        for (uint16_t k = 0; k < d; k++) {
            int32_t te = tokens_[p - k];
            int32_t tq = qctx[d - 1 - k];
            if (te != tq) return te > tq;
        }
        return false;  // equal contexts are not "less"
    };
    size_t lo = 0, hi = meta_.entries;
    while (lo < hi) {
        size_t mid = lo + (hi - lo) / 2;
        if (ctx_le(sa_[mid])) lo = mid + 1; else hi = mid;
    }
    size_t first = lo;
    lo = 0; hi = meta_.entries;
    while (lo < hi) {
        size_t mid = lo + (hi - lo) / 2;
        if (ctx_lt(sa_[mid])) lo = mid + 1; else hi = mid;
    }
    if (lo >= first) return r;  // no entry has the query's context

    size_t cnt = 0;
    for (size_t pos = lo; pos < first && cnt < kMaxWalk; pos++) {
        uint32_t p = sa_[pos];
        if (!eq_ctx(p)) continue;  // the range is contiguous, but be exact: verify every entry
        cnt++;
        if (r.ties == 0 && p + 1 < meta_.tokens) {
            r.ties = 1;
            r.src = static_cast<int>(p);
            const uint64_t avail = meta_.tokens - p - 1;
            int take = static_cast<int>(std::min<uint64_t>(uint64_t(max), avail));
            r.n = take;
            for (int i = 0; i < take; i++) r.tok[i] = tokens_[p + 1 + i];
        }
    }
    if (!cnt) return r;
    r.found = true;
    r.match = d;
    r.candidates = static_cast<int>(cnt);
    r.support = static_cast<int>(first - lo);
    return r;
}

// ---- CorpusBuilder ----

bool CorpusBuilder::write(const std::vector<int32_t>& tokens, uint16_t depth, const std::string& out,
                          std::string* err, Stats* stats, uint64_t tok_fp) {
    if (err) *err = {};
    if (depth < k_depth_min || depth > k_depth_max) {
        if (err) *err = "depth out of range";
        return false;
    }
    for (size_t i = 0; i < tokens.size(); i++) {
        if (tokens[i] < 0) {
            if (err) *err = "negative token id at " + std::to_string(i);
            return false;
        }
    }
    if (tokens.size() > k_max_tokens) {
        if (err) *err = "too many tokens";
        return false;
    }

    // Build the suffix array: every position with a valid context (p >= depth-1, token >= 0), sorted by the comparator.
    std::vector<uint32_t> sa;
    sa.reserve(tokens.size());
    for (size_t p = depth - 1; p < tokens.size(); p++) sa.push_back(static_cast<uint32_t>(p));
    const uint16_t d = depth;
    std::sort(sa.begin(), sa.end(), [&](uint32_t a, uint32_t b) {
        for (uint16_t k = 0; k < d; k++) {
            int32_t ta = tokens[a - k];
            int32_t tb = tokens[b - k];
            if (ta != tb) return ta > tb;
        }
        return a < b;
    });

    const uint64_t n = tokens.size();
    const uint64_t sa_of = 56 + 4 * n;  // v2: the header is 56 bytes
    const uint64_t size = sa_of + 4 * sa.size();
    std::vector<uint8_t> buf(size);
    uint8_t* h = buf.data();
    uint64_t magic = k_magic;
    std::memcpy(h, &magic, 8);
    h[8] = k_version & 0xFF;
    h[9] = (k_version >> 8) & 0xFF;
    h[10] = 0;
    h[11] = 0;
    std::memcpy(h + 12, "\x01\x02\x03\x04", 4);
    h[16] = d & 0xFF;
    h[17] = (d >> 8) & 0xFF;
    h[18] = 0;
    h[19] = 0;
    uint64_t tokens_n = n;
    std::memcpy(h + 20, &tokens_n, 8);
    uint64_t entries_n = sa.size();
    std::memcpy(h + 28, &entries_n, 8);
    uint32_t sha = fnv1a(tokens.data(), tokens.size());
    std::memcpy(h + 36, &sha, 4);
    std::memcpy(h + 40, &sa_of, 8);
    std::memcpy(h + 48, &tok_fp, 8);
    std::memcpy(h + 56, tokens.data(), 4 * n);
    if (!sa.empty()) std::memcpy(h + sa_of, sa.data(), 4 * sa.size());

    // Atomic write: unique temp file next to the target, fsync, close-check, rename.
    std::string tmp = out + ".tmp." + std::to_string(::getpid());
    FILE* f = std::fopen(tmp.c_str(), "wb");
    if (!f) {
        if (err) *err = tmp + ": " + std::strerror(errno);
        return false;
    }
    bool wrote = std::fwrite(buf.data(), 1, size, f) == size && std::fflush(f) == 0;
    int fs = ::fileno(f);
    if (wrote) wrote = ::fsync(fs) == 0;
    if (std::fclose(f) != 0) wrote = false;
    if (!wrote) {
        if (err) *err = tmp + ": write failed";
        std::remove(tmp.c_str());
        return false;
    }
    if (std::rename(tmp.c_str(), out.c_str()) != 0) {
        if (err) *err = out + ": rename failed: " + std::strerror(errno);
        std::remove(tmp.c_str());
        return false;
    }
    if (stats) {
        stats->tokens = n;
        stats->entries = sa.size();
        stats->sha = sha;
    }
    return true;
}

CorpusBuilder::Stats CorpusBuilder::build(const std::vector<std::string>& paths, uint16_t depth, uint64_t max_tokens,
                                          uint64_t max_file_bytes,
                                          const std::function<std::vector<int32_t>(const std::string&)>& tokenize,
                                          const std::string& out, std::string* err, uint64_t tok_fp) {
    Stats s;
    if (err) *err = {};
    std::vector<int32_t> toks;
    toks.reserve(std::min<uint64_t>(max_tokens, 1u << 20));
    auto ingest_file = [&](const std::string& f, off_t fsz) {
        if (toks.size() >= max_tokens) return;
        if (fsz < 0 || uint64_t(fsz) > max_file_bytes) {
            s.skipped++;
            return;
        }
        std::vector<int32_t> t;
        try {
            t = tokenize(f);
        } catch (...) {
            s.skipped++;
            return;
        }
        for (int32_t id : t) {
            if (id < 0) continue;
            if (toks.size() >= max_tokens) break;
            toks.push_back(id);
        }
        s.files++;
    };
    for (const std::string& p : paths) {
        if (toks.size() >= max_tokens) break;
        struct stat st;
        if (::stat(p.c_str(), &st) != 0) {
            s.skipped++;
            continue;
        }
        if (S_ISDIR(st.st_mode)) {
            namespace fs = std::filesystem;
            std::error_code ec;
            fs::recursive_directory_iterator it(p, fs::directory_options::skip_permission_denied, ec);
            if (ec) {
                s.skipped++;
                continue;
            }
            for (; !ec && it != fs::recursive_directory_iterator{}; it.increment(ec)) {
                const fs::directory_entry& de = *it;
                if (toks.size() >= max_tokens) break;
                const std::string name = de.path().filename().string();
                if (name.empty() || name[0] == '.' || name == "node_modules" || name.rfind("build", 0) == 0) {
                    if (de.is_directory(ec)) it.disable_recursion_pending();
                    continue;
                }
                if (!de.is_regular_file(ec) || ec) continue;
                const auto fsz = de.file_size(ec);
                if (ec) { s.skipped++; continue; }
                ingest_file(de.path().string(), static_cast<off_t>(fsz));
            }
            continue;
        }
        if (!S_ISREG(st.st_mode)) {
            s.skipped++;
            continue;
        }
        ingest_file(p, st.st_size);
    }
    std::string werr;
    if (!CorpusBuilder::write(toks, depth, out, &werr, &s, tok_fp)) {
        if (err) *err = werr;
        return s;
    }
    return s;
}

}  // namespace limbo::suffix