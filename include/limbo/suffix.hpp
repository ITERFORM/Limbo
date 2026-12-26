// Copyright (c) 2026 ITERFORM. SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-ITERFORM-Commercial
#pragma once
// limbo/suffix.hpp — the read-only token corpus for speculation (LSP-01): a long-horizon suffix source beside the
// per-slot tape index (limbo/ngram.hpp).
//
// A conversation repeats itself, and so does the world it talks about: a function quoted back from a repo, a tool result echoed,
// a passage the agent has read before. The slot's tape only knows its own history; a corpus knows everything the operator chose
// to collect. This file is the corpus half: a versioned, endian-tagged binary of token ids plus a suffix-search index over them,
// mapped read-only at startup and shared by every slot. It never mutates and never holds conversation state.
//
// File format (interop facts, stated exactly; the builder and the reader agree on it):
//   header, 48 bytes (version 1) / 56 bytes (version 2):
//     magic   "LIMBOSFX" (8 bytes)
//     version u16 = 2 (the reader also accepts 1: a v1 corpus predates the fingerprint below)
//     flags   u16 = 0 (reserved)
//     endian  u32 = 0x04030201 (the little-endian probe: the bytes 01 02 03 04 read as u32 LE; a mismatch is rejected)
//     depth   u16   the backward context every suffix is ordered by, 3..64 (D)
//     pad     u16
//     tokens  u64   the number of token ids in the stream
//     entries u64   the number of suffix-array positions
//     sha     u32   FNV-1a 32 of the token stream (the fingerprint: it goes into the run manifest)
//     sa_of   u64   the suffix array's offset in the file (= header size + 4 * tokens)
//     tok_fp  u64   (version 2 only, bytes 48..55) FNV-1a 64 of the building model's tokenizer: the
//                   vocab size and every token string, length-framed. A v2 corpus whose tok_fp does not
//                   match the model it is loaded against belongs to a different tokenizer and is refused;
//                   0 means "no fingerprint" and is held to the range check alone, loudly.
//   payload:
//     tokens: `tokens` x int32, native endianness, raw token ids. Ids < 0 are rejected by the builder and the reader.
//     suffix array: `entries` x uint32, every position i (0 <= i < tokens) whose last D tokens are a valid context
//     (i >= D - 1 and tokens[i] >= 0), sorted by the backward-context comparator: position a before b when the D tokens
//     ending at a are equal to the D tokens ending at b and a < b; otherwise by the first differing token, descending.
//     Positions are u32, so a corpus holds at most 2^32 - 1 tokens.
//
// Lookup contract: the index hit is only a candidate. Every candidate is verified token by token against the stream before
// it counts, so a collision or a corrupt index can widen the candidate set but never change what is proposed. The result
// reports match length, candidate count, tie count and source; the caller decides (LSP-02/03 price it against the other
// sources; a wrong candidate can never change the output because the target verifies every draft).
#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <string_view>
#include <vector>

namespace limbo::suffix {

// What the file describes. Every field is what the loader verified; a Corpus that loaded is one of these.
struct Meta {
    uint16_t version = 0;
    uint16_t flags = 0;
    uint16_t depth = 0;      // D, 3..64
    uint64_t tokens = 0;
    uint64_t entries = 0;
    uint32_t sha = 0;        // FNV-1a 32 of the token stream
    uint64_t sa_offset = 0;
    uint64_t tok_fp = 0;     // v2: FNV-1a 64 of the building model's tokenizer; 0 = absent (v1)
    std::string path;        // what was opened (for the log)
    uint64_t bytes = 0;      // the file size
};

// One lookup's answer. `src` is always Corpus (this file is the only corpus source; the live tape is ngram::Index).
struct Result {
    bool found = false;
    int match = 0;           // tokens that agree going back from the query's end (capped at depth)
    int candidates = 0;      // index hits that survived exact-token verification
    int ties = 0;            // candidates with the same maximal match length
    int support = 0;         // how often this context appears in the corpus (the SA range length)
    int32_t tok[128] = {};   // the continuation: tokens after the best candidate's context, up to `max` or the corpus end
    int n = 0;               // tokens in tok
    int src = -1;            // position in the corpus of tok[0]'s predecessor (the match end); -1 when not found

    bool ok() const { return found && n > 0; }
};

// The corpus: mmap'd read-only for the life of the object. Immutable after load; shared by every slot.
class Corpus {
public:
    // The most index entries one lookup walks. A frequent context (a common 8-token span in code or docs) can own a
    // range of thousands of entries; the walk stops here, so a lookup is bounded work no matter the corpus. The
    // first entries in the range are the ones nearest the query's own position ordering, so the cap costs coverage,
    // not correctness: every entry it does see is verified exactly.
    static constexpr size_t kMaxWalk = 256;

    // Loads and validates the file at `path`. Returns nullptr and sets *err when the file is missing, too small, has a bad
    // magic/version/endian/depth, inconsistent counts or offsets, a truncated payload, or a suffix-array position out of
    // range. The mapping stays valid while the Corpus lives.
    static Corpus* open(const std::string& path, std::string* err);
    ~Corpus();
    Corpus(const Corpus&) = delete;
    Corpus& operator=(const Corpus&) = delete;

    const Meta& meta() const { return meta_; }
    // Every token id in the stream must be a legal id of the model the corpus is loaded against
    // (0 <= id < vocab_size). Negative ids never reach here (the reader rejects them); this is the
    // upper bound. Returns false and sets *err on the first offender.
    bool in_vocab(int64_t vocab_size, std::string* err) const;
    // The fingerprint for the run manifest: FNV-1a 32 of the token stream, hex, 8 chars.
    std::string fingerprint() const;
    bool loaded() const { return meta_.tokens != 0 || entries_empty_; }

    // The best continuation of `query` (the last tokens of the conversation, oldest first; only the last `depth` matter
    // for the index hit, but verification runs on all of them). At most `max` continuation tokens are returned.
    // Deterministic: the same query and corpus always give the same result.
    Result lookup(const int32_t* query, int qn, int max) const;

    // Bytes the mapping holds, for the start-up report.
    uint64_t bytes() const { return meta_.bytes; }

private:
    Corpus() = default;

    // The backward-context comparator over the stream: true when a sorts before b.
    bool less(size_t a, size_t b) const;
    // Tokens equal going back from stream positions a and b (capped at depth).
    int common(size_t a, size_t b) const;

    Meta meta_;
    bool entries_empty_ = false;
    void* map_ = nullptr;
    size_t map_len_ = 0;
    const int32_t* tokens_ = nullptr;   // meta_.tokens ids
    const uint32_t* sa_ = nullptr;      // meta_.entries positions
};

// The tokenizer fingerprint the v2 header carries: FNV-1a 64 over the vocab size and every token
// string, length-framed. Both the builder (from the model's GGUF) and the loader (from the same GGUF)
// compute it the same way, so a corpus and its model agree by construction and a foreign tokenizer
// cannot pass. Deterministic: the same token array always gives the same value.
uint64_t tokenizer_fingerprint(const std::vector<std::string_view>& tokens);

// The offline builder (tools/limbo_suffix_build): tokenizes the given files with the model's tokenizer, drops negative
// ids and duplicates of whole files, and writes the file format above atomically (temp file + rename).
class CorpusBuilder {
public:
    struct Stats {
        uint64_t files = 0;        // files accepted
        uint64_t skipped = 0;      // files refused (unreadable, too big, binary, hidden)
        uint64_t tokens = 0;       // tokens written
        uint64_t entries = 0;      // suffix-array positions
        uint32_t sha = 0;
    };

    // Builds from `paths` (each a file or a directory; directories are walked, skipping hidden entries, `build*`,
    // node_modules, binary files and files over `max_file_bytes`). `tokenize` turns one file's text into ids; it is
    // called per file and must not fail silently (a thrown std::exception refuses the file). Deterministic: the output
    // depends only on the inputs in the order given.
    Stats build(const std::vector<std::string>& paths, uint16_t depth, uint64_t max_tokens, uint64_t max_file_bytes,
                const std::function<std::vector<int32_t>(const std::string&)>& tokenize, const std::string& out,
                std::string* err, uint64_t tok_fp = 0);

    // Writes `tokens` (all >= 0) to `out` in the file format (version 2), atomically. `tok_fp` is the
    // building model's tokenizer fingerprint (0: none — the corpus then loads on the range check alone).
    // Used by the builder and by the tests.
    static bool write(const std::vector<int32_t>& tokens, uint16_t depth, const std::string& out, std::string* err,
                      Stats* stats = nullptr, uint64_t tok_fp = 0);
};

}  // namespace limbo::suffix