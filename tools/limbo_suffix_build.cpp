// Copyright (c) 2026 ITERFORM. SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-ITERFORM-Commercial
// tools/limbo_suffix_build.cpp — the offline builder for the suffix corpus (LSP-01; include/limbo/suffix.hpp).
//
//   limbo_suffix_build --model MODEL.gguf --depth D --out CORPUS --max-tokens N FILE|DIR...
//
// Tokenizes every given file with the model's own tokenizer, drops negative ids, skips hidden entries, build*,
// node_modules, binary files and files over --max-file-bytes, and writes the corpus atomically (temp file + rename).
// Deterministic: the output depends only on the inputs in the order given. The corpus is read-only at serve time.
#include <algorithm>
#include <cstdint>
#include <cstdio>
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

bool parse_args(int argc, char** argv, Options& o) {
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        auto val = [&](const char* flag) -> const char* {
            size_t fl = std::strlen(flag);
            if (a == flag && i + 1 < argc) return argv[++i];
            if (a.starts_with(std::string(flag) + "=")) return argv[i] + fl + 1;
            return nullptr;
        };
        if (const char* v = val("--model")) o.model = v;
        else if (const char* v = val("--out")) o.out = v;
        else if (const char* v = val("--depth")) o.depth = static_cast<uint16_t>(std::atoi(v));
        else if (const char* v = val("--max-tokens")) o.max_tokens = std::strtoull(v, nullptr, 10);
        else if (const char* v = val("--max-file-bytes")) o.max_file_bytes = std::strtoull(v, nullptr, 10);
        else if (a == "-h" || a == "--help") {
            std::printf(
                "usage: limbo_suffix_build --model MODEL.gguf --depth D --out CORPUS [--max-tokens N] [--max-file-bytes N] FILE|DIR...\n"
                "  builds the read-only suffix corpus for speculation (LSP-01). Deterministic; the serve reads it with --suffix-corpus.\n");
            return false;
        } else o.inputs.push_back(a);
    }
    return !o.model.empty() && !o.out.empty() && !o.inputs.empty();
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
    if (!parse_args(argc, argv, o)) {
        if (o.model.empty() || o.out.empty() || o.inputs.empty()) {
            std::fprintf(stderr, "limbo_suffix_build: --model, --out and at least one input are required\n");
            return 2;
        }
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