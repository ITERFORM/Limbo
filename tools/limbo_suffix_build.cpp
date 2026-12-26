// Copyright (c) 2026 ITERFORM. SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-ITERFORM-Commercial
// tools/limbo_suffix_build.cpp — the offline builder for the suffix corpus (LSP-01; include/limbo/suffix.hpp).
//
//   limbo_suffix_build --model MODEL.gguf --depth D --out CORPUS --max-tokens N FILE|DIR...
//
// Tokenizes every given file with the model's own tokenizer, drops negative ids, skips hidden entries, build*,
// node_modules, binary files and files over --max-file-bytes, and writes the corpus atomically (temp file + rename).
// Deterministic: the output depends only on the inputs in the order given. The corpus is read-only at serve time.
#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#include "limbo/gguf.hpp"
#include "limbo/suffix.hpp"
#include "limbo/tok.hpp"

namespace {

struct Options {
    std::string model;
    std::string out;
    std::vector<std::string> inputs;
    uint16_t depth = 8;
    uint64_t max_tokens = 1'000'000'000ULL;
    uint64_t max_file_bytes = 32 * 1024 * 1024;
};

int parse_args(int argc, char** argv, Options& o) {
    auto parse_u64 = [](const char* s, uint64_t* out) {
        if (!s || !*s || *s == '-') return false;
        errno = 0;
        char* end = nullptr;
        unsigned long long v = std::strtoull(s, &end, 10);
        if (errno != 0 || end == s || *end != '\0') return false;
        *out = static_cast<uint64_t>(v);
        return true;
    };
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        auto need_val = [&](const char* flag, const char** out) -> bool {
            size_t fl = std::strlen(flag);
            if (a == flag) {
                if (i + 1 >= argc) {
                    std::fprintf(stderr, "limbo_suffix_build: %s requires a value\n", flag);
                    return false;
                }
                *out = argv[++i];
                return true;
            }
            if (a.starts_with(std::string(flag) + "=")) {
                *out = argv[i] + fl + 1;
                return true;
            }
            return false;
        };
        const char* v = nullptr;
        if (a == "-h" || a == "--help") {
            std::printf(
                "usage: limbo_suffix_build --model MODEL.gguf --depth D --out CORPUS [--max-tokens N] [--max-file-bytes N] FILE|DIR...\n"
                "  builds the read-only suffix corpus for speculation (LSP-01). Deterministic; the serve reads it with --suffix-corpus.\n");
            return 1;
        } else if (a == "--model" || a.starts_with("--model=")) {
            if (!need_val("--model", &v)) return -1;
            o.model = v;
        } else if (a == "--out" || a.starts_with("--out=")) {
            if (!need_val("--out", &v)) return -1;
            o.out = v;
        } else if (a == "--depth" || a.starts_with("--depth=")) {
            uint64_t d = 0;
            if (!need_val("--depth", &v) || !parse_u64(v, &d) || d < 1 || d > 65535) {
                std::fprintf(stderr, "limbo_suffix_build: invalid --depth\n");
                return -1;
            }
            o.depth = static_cast<uint16_t>(d);
        } else if (a == "--max-tokens" || a.starts_with("--max-tokens=")) {
            if (!need_val("--max-tokens", &v) || !parse_u64(v, &o.max_tokens) || o.max_tokens == 0) {
                std::fprintf(stderr, "limbo_suffix_build: invalid --max-tokens\n");
                return -1;
            }
        } else if (a == "--max-file-bytes" || a.starts_with("--max-file-bytes=")) {
            if (!need_val("--max-file-bytes", &v) || !parse_u64(v, &o.max_file_bytes) || o.max_file_bytes == 0) {
                std::fprintf(stderr, "limbo_suffix_build: invalid --max-file-bytes\n");
                return -1;
            }
        } else if (a == "--") {
            for (int j = i + 1; j < argc; ++j) o.inputs.push_back(argv[j]);
            break;
        } else if (a.starts_with("-")) {
            std::fprintf(stderr, "limbo_suffix_build: unknown flag: %s\n", a.c_str());
            return -1;
        } else {
            o.inputs.push_back(a);
        }
    }
    return (!o.model.empty() && !o.out.empty() && !o.inputs.empty()) ? 0 : -1;
}

// True when the file looks like text: no NUL byte in the first 8 KiB.
bool looks_text(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    char buf[8192];
    f.read(buf, sizeof buf);
    std::streamsize n = f.gcount();
    for (std::streamsize i = 0; i < n; i++) {
        if (buf[i] == '\0') return false;
    }
    return true;
}

}  // namespace

int main(int argc, char** argv) {
    Options o;
    const int prc = parse_args(argc, argv, o);
    if (prc == 1) return 0;
    if (prc != 0) {
        if (o.model.empty() || o.out.empty() || o.inputs.empty())
            std::fprintf(stderr, "limbo_suffix_build: --model, --out and at least one input are required\n");
        return 2;
    }

    std::string err;
    std::unique_ptr<limbo::gguf::File> gf = limbo::gguf::File::open(o.model, &err);
    if (!gf) {
        std::fprintf(stderr, "limbo_suffix_build: %s\n", err.c_str());
        return 3;
    }
    limbo::tok::Vocab v;
    if (!limbo::tok::Vocab::load(*gf, v, &err)) {
        std::fprintf(stderr, "limbo_suffix_build: tokenizer: %s\n", err.c_str());
        return 3;
    }
    limbo::tok::Tokenizer tok(v);

    // The corpus must be provably this model's: fingerprint the tokenizer it is built with, and the v2
    // header carries it, so a foreign model can never load it silently.
    const auto* toks = gf->get_str_array("tokenizer.ggml.tokens");
    const uint64_t tok_fp = toks ? limbo::suffix::tokenizer_fingerprint(*toks) : 0;

    auto tokenize = [&tok](const std::string& path) -> std::vector<int32_t> {
        if (!looks_text(path)) throw std::runtime_error("binary file");
        std::ifstream f(path, std::ios::binary);
        if (!f) throw std::runtime_error("unreadable");
        std::string text((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
        std::vector<int32_t> ids;
        tok.encode(text, ids);
        return ids;
    };

    limbo::suffix::CorpusBuilder b;
    limbo::suffix::CorpusBuilder::Stats s = b.build(o.inputs, o.depth, o.max_tokens, o.max_file_bytes, tokenize, o.out, &err, tok_fp);
    if (!err.empty()) {
        std::fprintf(stderr, "limbo_suffix_build: %s\n", err.c_str());
        return 4;
    }
    std::printf("wrote %s: %llu tokens, %llu entries, fingerprint %08x, tokenizer fp %016llx, %llu files, %llu skipped\n",
                o.out.c_str(), (unsigned long long)s.tokens, (unsigned long long)s.entries, s.sha,
                (unsigned long long)tok_fp, (unsigned long long)s.files, (unsigned long long)s.skipped);
    return 0;
}