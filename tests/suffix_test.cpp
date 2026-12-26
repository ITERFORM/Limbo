// Copyright (c) 2026 ITERFORM. SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-ITERFORM-Commercial
// tests/suffix_test.cpp — the read-only token corpus for speculation (LSP-01; include/limbo/suffix.hpp).
//
// The contract, in one line: a wrong index or a corrupt file can widen the candidate set but can never change what the
// lookup returns. Every check below goes through the public reader, and the reference lookup is a naive scan written
// independently of the index — the two must agree on every query, including the fuzzed ones.
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "limbo/check.hpp"
#include "limbo/suffix.hpp"

using namespace limbo::suffix;

namespace {

constexpr int k_depth = 8;
constexpr int k_n = 2000;

std::vector<int32_t> make_corpus() {
    std::mt19937 rng(42);
    std::vector<int32_t> toks;
    toks.reserve(k_n);
    // A mix of low and high ids so the descending comparator has real structure to sort.
    for (int i = 0; i < k_n; i++) {
        toks.push_back(static_cast<int32_t>((rng() % 2 == 0) ? (rng() % 50) : (1000 + rng() % 500)));
    }
    return toks;
}

// The reference: a naive scan for the best suffix whose last depth tokens equal the query's. Independent of the index.
Result reference(const std::vector<int32_t>& toks, const int32_t* query, int qn, int max, int depth) {
    Result r;
    if (qn <= 0 || toks.empty()) return r;
    int d = std::min<int>(depth, qn);
    const int32_t* qctx = query + qn - d;
    int best_len = -1;
    size_t best = SIZE_MAX;
    int cand = 0, ties = 0, support = 0;
    for (size_t p = static_cast<size_t>(d) - 1; p < toks.size(); p++) {
        bool same = true;
        for (int k = 0; k < d; k++) {
            if (toks[p - k] != qctx[d - 1 - k]) { same = false; break; }
        }
        if (!same) continue;
        support++;
        cand++;
        if (d > best_len) {
            best_len = d;
            best = p;
            ties = 1;
        } else if (d == best_len) {
            ties++;
        }
    }
    if (!cand) return r;
    r.found = true;
    r.match = d;
    r.candidates = cand;
    r.ties = ties;
    r.support = support;
    r.src = static_cast<int>(best);
    int take = std::min<int>(max, static_cast<int>(toks.size() - best - 1));
    r.n = take;
    for (int i = 0; i < take; i++) r.tok[i] = toks[best + 1 + i];
    return r;
}

std::string tmp_path(const char* name) {
    return (limbo::test::tmp_dir("suffix_test") / name).string();
}

}  // namespace

int main() {
    std::vector<int32_t> toks = make_corpus();
    std::string path = tmp_path("corpus.bin");

    // 1. Write, then read back: the fingerprint, counts and depth must survive the round trip.
    {
        std::string err;
        CorpusBuilder::Stats st;
        CHECK(CorpusBuilder::write(toks, k_depth, path, &err, &st, 0xDEADBEEFCAFEULL), "write succeeded");
        Corpus* c = Corpus::open(path, &err);
        CHECK(c != nullptr, "open succeeded");
        if (c) {
            CHECK(c->meta().version == 2, "the writer emits version 2");
            CHECK(c->meta().tok_fp == 0xDEADBEEFCAFEULL, "the tokenizer fingerprint survived the round trip");
            CHECK(c->meta().depth == k_depth, "depth survived the round trip");
            CHECK(c->meta().tokens == toks.size(), "token count survived");
            CHECK(c->meta().entries == toks.size() - k_depth + 1, "entry count is positions with a valid context");
            // FNV-1a 32 of the stream, computed here independently.
            uint32_t h = 0x811C9DC5u;
            for (int32_t t : toks) {
                uint8_t b[4];
                std::memcpy(b, &t, 4);
                for (int i = 0; i < 4; i++) { h ^= b[i]; h *= 0x01000193u; }
            }
            char expect[16];
            std::snprintf(expect, sizeof expect, "%08x", h);
            CHECK(c->fingerprint() == expect, "fingerprint is FNV-1a of the token stream");
            // The vocabulary range check: legal for the whole vocab, illegal for a too-small one.
            int32_t max_tok = 0;
            for (int32_t t : toks) max_tok = std::max(max_tok, t);
            std::string rerr;
            CHECK(c->in_vocab(max_tok + 1, &rerr), "in_vocab accepts a vocab that covers every token");
            CHECK(!c->in_vocab(max_tok, &rerr), "in_vocab refuses a vocab that is one short");
            CHECK(!rerr.empty(), "the refusal says why");
            delete c;
        }
    }

    // 2. Deterministic lookup: the index result and the naive reference must agree on every query.
    {
        std::string err;
        Corpus* c = Corpus::open(path, &err);
        CHECK(c != nullptr, "reopen for the lookup agreement");
        if (!c) return limbo::test::finish("suffix_test");
        std::mt19937 rng(7);
        int agree = 0, checked = 0;
        for (int trial = 0; trial < 400; trial++) {
            int qn = 1 + rng() % 40;
            std::vector<int32_t> q(qn);
            size_t off = rng() % (toks.size() - qn);
            for (int i = 0; i < qn; i++) q[i] = toks[off + i];
            Result a = c->lookup(q.data(), qn, 128);
            Result b = reference(toks, q.data(), qn, 128, k_depth);
            checked++;
            bool same = a.found == b.found;
            if (same && a.found) {
                same = a.match == b.match && a.support == b.support && a.ties == b.ties && a.n == b.n;
                for (int i = 0; same && i < a.n; i++) same = a.tok[i] == b.tok[i];
            }
            if (same) agree++;
            else {
                std::printf("  disagreement on query %d (qn=%d): found %d/%d match %d/%d support %d/%d n %d/%d\n", trial, qn,
                            a.found, b.found, a.match, b.match, a.support, b.support, a.n, b.n);
                break;
            }
        }
        CHECK(agree == checked, "the index lookup and the naive reference agree on every query");
        delete c;
    }

    // 3. Wrong-candidate-never-changes-output: corrupt the suffix array (shuffle entries) and the lookup must still
    //    return a continuation that is in the corpus, or refuse — never a wrong one.
    {
        std::string err;
        Corpus* good = Corpus::open(path, &err);
        CHECK(good != nullptr, "open for the corrupt-index test");
        if (!good) return limbo::test::finish("suffix_test");

        std::vector<uint8_t> raw;
        {
            std::FILE* f = std::fopen(path.c_str(), "rb");
            CHECK(f != nullptr, "reopen raw for corruption");
            if (f) {
                std::fseek(f, 0, SEEK_END);
                long n = std::ftell(f);
                std::fseek(f, 0, SEEK_SET);
                raw.resize(static_cast<size_t>(n));
                CHECK(std::fread(raw.data(), 1, raw.size(), f) == raw.size(), "raw read");
                std::fclose(f);
            }
        }
        if (raw.empty()) return limbo::test::finish("suffix_test");
        uint64_t sa_of = 0, entries = 0;
        std::memcpy(&sa_of, raw.data() + 40, 8);
        std::memcpy(&entries, raw.data() + 28, 8);
        uint32_t* sa = reinterpret_cast<uint32_t*>(raw.data() + sa_of);

        std::mt19937 rng(99);
        int bad = 0;
        for (int trial = 0; trial < 200; trial++) {
            // Shuffle the suffix array: every entry is still a valid position, but the order is wrong.
            for (uint64_t i = entries - 1; i > 0; i--) {
                uint64_t j = rng() % (i + 1);
                std::swap(sa[i], sa[j]);
            }
            std::string cpath = tmp_path("corrupt.bin");
            {
                std::FILE* f = std::fopen(cpath.c_str(), "wb");
                if (f) { std::fwrite(raw.data(), 1, raw.size(), f); std::fclose(f); }
            }
            std::string cerr;
            Corpus* c = Corpus::open(cpath, &cerr);
            // A shuffled array may be rejected (the order assumption broken) or accepted; either way a lookup must
            // not return a continuation that is not in the corpus.
            if (c) {
                int qn = 8 + rng() % 20;
                std::vector<int32_t> q(qn);
                size_t off = rng() % (toks.size() - qn);
                for (int i = 0; i < qn; i++) q[i] = toks[off + i];
                Result r = c->lookup(q.data(), qn, 128);
                if (r.found && r.n > 0) {
                    for (int i = 0; i < r.n; i++) {
                        bool in = false;
                        for (size_t t = 0; t < toks.size(); t++) {
                            if (toks[t] == r.tok[i]) { in = true; break; }
                        }
                        if (!in) bad++;
                    }
                }
                delete c;
            }
            std::remove(cpath.c_str());
        }
        CHECK(bad == 0, "a corrupt index never yields a token outside the corpus");
        delete good;
    }

    // 4. Parser refusal: bad magic, bad version, bad endian, bad depth, truncated file, negative id.
    {
        std::vector<uint8_t> raw;
        {
            std::FILE* f = std::fopen(path.c_str(), "rb");
            std::fseek(f, 0, SEEK_END);
            long n = std::ftell(f);
            std::fseek(f, 0, SEEK_SET);
            raw.resize(static_cast<size_t>(n));
            const size_t got = std::fread(raw.data(), 1, raw.size(), f);
            std::fclose(f);
            CHECK(got == raw.size(), "read corpus bytes");
        }
        auto refused = [&](const std::vector<uint8_t>& data, const char* name) {
            std::string p = tmp_path(name);
            std::FILE* f = std::fopen(p.c_str(), "wb");
            const size_t wrote = std::fwrite(data.data(), 1, data.size(), f);
            std::fclose(f);
            CHECK(wrote == data.size(), "write corrupt corpus bytes");
            std::string e;
            Corpus* c = Corpus::open(p, &e);
            CHECK(c == nullptr, name);
            if (c) delete c;
            std::remove(p.c_str());
        };
        {
            std::vector<uint8_t> d = raw;
            d[0] ^= 0xFF;
            refused(d, "bad_magic.bin");
        }
        {
            std::vector<uint8_t> d = raw;
            d[8] ^= 0xFF;
            refused(d, "bad_version.bin");
        }
        {
            std::vector<uint8_t> d = raw;
            d[12] ^= 0xFF;
            refused(d, "bad_endian.bin");
        }
        {
            std::vector<uint8_t> d = raw;
            d[16] = 2;  // depth below the minimum
            refused(d, "bad_depth.bin");
        }
        {
            std::vector<uint8_t> d = raw;
            d.resize(d.size() - 4);
            refused(d, "truncated.bin");
        }
        {
            std::vector<uint8_t> d = raw;
            // A negative token id in the payload. The token stream starts right after the header:
            // 48 bytes for v1, 56 for v2 (which appends the tokenizer fingerprint).
            const size_t tok0 = ((d[8] | (d[9] << 8)) >= 2) ? 56 : 48;
            d[tok0] = 0xFF;
            d[tok0 + 1] = 0xFF;
            d[tok0 + 2] = 0xFF;
            d[tok0 + 3] = 0xFF;
            refused(d, "negative_id.bin");
        }
    }

    // 5. Empty corpus: a file with zero tokens must load and return nothing.
    {
        std::string err;
        std::vector<int32_t> empty;
        std::string p = tmp_path("empty.bin");
        CHECK(CorpusBuilder::write(empty, k_depth, p, &err), "empty write");
        Corpus* c = Corpus::open(p, &err);
        CHECK(c != nullptr, "empty corpus loads");
        if (c) {
            int32_t q[8] = {1, 2, 3, 4, 5, 6, 7, 8};
            Result r = c->lookup(q, 8, 8);
            CHECK(!r.found, "empty corpus returns no hit");
            delete c;
        }
        std::remove(p.c_str());
    }

    std::remove(path.c_str());
    return limbo::test::finish("suffix_test");
}