// Copyright (c) 2026 ITERFORM. SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-ITERFORM-Commercial
// tests/portfolio_test.cpp — the suffix portfolio's pure rules (LSP-03; include/limbo/cuda/backend.hpp §2.5).
//
// The contract, in one line: a source is taken when its expected tokens per ms beat every other source's and a plain
// row's, unless a strong-match bypass says the match is too long to price. Three rules are pure state and checked here
// without a GPU: the strong-match bypass (rule 2), the tail-extension gate (rule 4) and the donor's constant probability
// ladder for a corpus match (rule 3). A fourth check drives a real suffix Corpus through the bypass's corpus half: a
// match of >= 8 with a surviving candidate is the only corpus condition that fires, and a match shorter than 8 never
// does, however many candidates survive.
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

#include "limbo/check.hpp"
#include "limbo/cuda/backend.hpp"
#include "limbo/suffix.hpp"

using limbo::cuda::ext_match_prob;
using limbo::cuda::ext_rate_ok;
using limbo::cuda::portfolio_bypass;
using limbo::suffix::Corpus;
using limbo::suffix::CorpusBuilder;

namespace {

std::string tmp_path(const char* name) {
    return (limbo::test::tmp_dir("portfolio_test") / name).string();
}

// A corpus whose tokens are 1000 + i, so a query can be built from any window and the continuation predicted.
std::vector<int32_t> make_corpus() {
    std::vector<int32_t> t;
    for (int i = 0; i < 4096; ++i) t.push_back(1000 + i);
    return t;
}

}  // namespace

int main() {
    // 1. The strong-match bypass (rule 2): an in-tape match of at least bypass_min fires; a corpus match of at least 8
    //    with a surviving candidate fires; anything shorter does not.
    {
        CHECK(portfolio_bypass(7, 0, 0, 7), "bypass: an in-tape match of 7 fires at bypass_min 7");
        CHECK(!portfolio_bypass(6, 0, 0, 7), "bypass: an in-tape match of 6 does not fire at bypass_min 7");
        CHECK(portfolio_bypass(0, 8, 1, 7), "bypass: a corpus match of 8 with a candidate fires");
        CHECK(!portfolio_bypass(0, 8, 0, 7), "bypass: a corpus match of 8 with no candidate does not fire");
        CHECK(!portfolio_bypass(0, 7, 5, 7), "bypass: a corpus match of 7 does not fire however many candidates");
        CHECK(!portfolio_bypass(0, 0, 0, 7), "bypass: no match does not fire");
        CHECK(portfolio_bypass(10, 0, 0, 7), "bypass: an in-tape match above the threshold fires");
        // bypass_min 0 keeps the default (the backend maps 0 -> 7 before calling), so a 0 here means "in-tape arm off".
        CHECK(!portfolio_bypass(6, 0, 0, 0), "bypass: bypass_min 0 turns the in-tape arm off");
        CHECK(portfolio_bypass(0, 9, 3, 0), "bypass: the corpus arm still fires at bypass_min 0");
    }

    // 2. The tail-extension gate (rule 4): the extended rate must beat the base rate by at least the gate. The donor's
    //    gate is 1.5%, so a 1% improvement does not pass and a 2% one does.
    {
        const double base = 0.5;  // expected tokens per ms of the neural window
        CHECK(!ext_rate_ok(base, base * 1.01, 1.015), "gate: a 1% improvement does not beat a 1.5% gate");
        CHECK(ext_rate_ok(base, base * 1.02, 1.015), "gate: a 2% improvement beats a 1.5% gate");
        CHECK(!ext_rate_ok(base, base * 1.015, 1.015), "gate: exactly the gate does not beat it (strict >)");
        CHECK(ext_rate_ok(base, base * 1.016, 1.015), "gate: a hair above the gate beats it");
        CHECK(!ext_rate_ok(base, base, 1.015), "gate: no improvement does not beat the gate");
        CHECK(!ext_rate_ok(base, base * 0.9, 1.015), "gate: a worse extended rate does not beat the gate");
        // A gate of 1.0 (no margin) still requires strict improvement.
        CHECK(!ext_rate_ok(base, base, 1.0), "gate: at gate 1.0 equal rates do not pass (strict >)");
        CHECK(ext_rate_ok(base, base * 1.0001, 1.0), "gate: at gate 1.0 any improvement passes");
    }

    // 3. The donor's constant probability ladder (rule 3): the tail's starting price before the class-3 EMA learns.
    {
        CHECK(ext_match_prob(0, 3, 0) == 0.95, "ladder: unanimous with 3 ties -> 0.95");
        CHECK(ext_match_prob(0, 2, 0) == 0.90, "ladder: unanimous with 2 ties -> 0.90");
        CHECK(ext_match_prob(0, 1, 0) == 0.0, "ladder: a single candidate is not unanimous -> 0");
        CHECK(ext_match_prob(14, 0, 0) == 0.88, "ladder: a match of 14 with no ties -> 0.88");
        CHECK(ext_match_prob(13, 0, 0) == 0.0, "ladder: a match of 13 with no ties -> 0");
        // The ladder is match and ties only: support never moves it.
        CHECK(ext_match_prob(0, 3, 100) == 0.95 && ext_match_prob(0, 3, 0) == 0.95, "ladder: support does not move the price");
        // Unanimity dominates length: 2 ties at any length is 0.90, not 0.88.
        CHECK(ext_match_prob(20, 2, 0) == 0.90, "ladder: 2 ties dominate a long match");
    }

    // 4. The bypass's corpus half against a real Corpus: a query whose last `depth` tokens match the corpus fires only
    //    when the match is >= 8 and a candidate survived; the continuation the lookup returns is the corpus's own.
    {
        const std::vector<int32_t> toks = make_corpus();
        const std::string path = tmp_path("corpus.bin");
        std::string err;
        CorpusBuilder::Stats st;
        CHECK(CorpusBuilder::write(toks, 8, path, &err, &st), "corpus: write succeeded");
        Corpus* c = Corpus::open(path, &err);
        CHECK(c != nullptr, "corpus: open succeeded");
        if (c) {
            // A query of 8 tokens that appears in the corpus at positions 100..107: the continuation is 1008.. onward.
            std::vector<int32_t> q(toks.begin() + 100, toks.begin() + 108);
            const limbo::suffix::Result r = c->lookup(q.data(), 8, 16);
            CHECK(r.ok(), "corpus: an exact 8-token context is found");
            CHECK(r.match == 8, "corpus: the match length is the query length");
            CHECK(r.candidates > 0, "corpus: a candidate survived verification");
            // The continuation is the corpus's own tokens after the match end: tok[i] == 1000 + (src + 1 + i).
            CHECK(r.n == 16, "corpus: the continuation is as long as asked");
            CHECK(r.tok[0] == 1000 + r.src + 1, "corpus: the continuation starts right after the match end");
            // The bypass fires on this result.
            CHECK(portfolio_bypass(0, r.match, r.candidates, 7), "bypass: the real corpus result fires the corpus arm");

            // A query of 7 tokens: the match is capped at depth 8 but the query only carries 7, so match < 8 and the
            // corpus arm must not fire even though a candidate survived.
            std::vector<int32_t> q7(toks.begin() + 100, toks.begin() + 107);
            const limbo::suffix::Result r7 = c->lookup(q7.data(), 7, 16);
            CHECK(r7.ok(), "corpus: a 7-token context is still found");
            CHECK(!portfolio_bypass(0, r7.match, r7.candidates, 7), "bypass: a 7-token match does not fire the corpus arm");

            // A context that is not in the corpus: no candidate, the corpus arm must not fire.
            std::vector<int32_t> qmiss = {999001, 999002, 999003, 999004, 999005, 999006, 999007, 999008};
            const limbo::suffix::Result rm = c->lookup(qmiss.data(), 8, 16);
            CHECK(!rm.ok(), "corpus: an unknown context is not found");
            CHECK(!portfolio_bypass(0, rm.match, rm.candidates, 7), "bypass: an unknown context does not fire");
            delete c;
        }
    }

    return limbo::test::finish("portfolio_test");
}