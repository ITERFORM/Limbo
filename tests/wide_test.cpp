// Copyright (c) 2026 ITERFORM. SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-ITERFORM-Comment
// tests/wide_test.cpp — the wide suffix horizon's AIMD ladder (LSP-02; include/limbo/cuda/backend.hpp wide_aimd).
//
// The contract, in one line: the horizon is a pure function of the accept ratios of the wide cycles that ran, and it
// never leaves [lo, hi]. Every check below drives wide_aimd with explicit (proposed, kept) pairs — the same pairs the
// backend's wide_learn feeds it — and asserts the ladder the donor's spec §2.4 states: min 8, max 127, >= 3/4 doubles,
// < 1/2 halves, else holds; a round below the minimum moves nothing. The seed at 16 (the backend's wide_init_) is the
// first ladder step's starting horizon, checked in the sequences below.
#include <cstdio>
#include <string>
#include <vector>

#include "limbo/check.hpp"
#include "limbo/cuda/backend.hpp"

using limbo::cuda::wide_aimd;

namespace {

// One ladder step: a (proposed, kept) round, the horizon before it, the horizon it must give. The seed (16) is the
// first step's `before`.
struct Step {
    int kwide, kept, before, want;
};

// Drives one sequence, checking every step. Returns the number of failures it caused.
int ladder(const std::vector<Step>& steps, int lo, int hi, int* ups, int* downs) {
    int h = steps.empty() ? 0 : steps.front().before;
    int bad = 0;
    for (const Step& s : steps) {
        int up = 0, down = 0;
        const int after = wide_aimd(h, s.kwide, s.kept, lo, hi, &up, &down);
        if (up) ++*ups;
        if (down) ++*downs;
        if (after != s.want) {
            std::printf("  FAIL: (%d, %d) with horizon %d gave %d, expected %d\n", s.kwide, s.kept, h, after, s.want);
            ++bad;
            ++limbo::test::failures();
        }
        h = after;
    }
    return bad;
}

}  // namespace

int main() {
    int ups = 0, downs = 0;

    // 1. The donor's ladder: 16 -> 32 -> 64 -> 127 on unanimous acceptance, clamped at the max.
    {
        const std::vector<Step> steps = {
            {16, 16, 16, 32},      // 16/16 = 1.00 >= 0.75: double
            {32, 32, 32, 64},      // 32/32: double
            {64, 64, 64, 127},     // 64/64: double, clamped to 127
            {127, 127, 127, 127},  // already at the max: stays
        };
        ladder(steps, 8, 127, &ups, &downs);
        CHECK(ups == 3 && downs == 0, "wide: the growth ladder 16 -> 32 -> 64 -> 127, clamped");
    }

    // 2. The halving side: 127 -> 63 -> 31 -> 15 -> 8, clamped at the min; then it holds.
    {
        ups = downs = 0;
        const std::vector<Step> steps = {
            {127, 0, 127, 63},   // 0/127 < 0.5: halve
            {63, 0, 63, 31},
            {31, 0, 31, 15},
            {15, 0, 15, 8},      // 15/2 = 7 -> clamped to 8
            {8, 0, 8, 8},        // already at the min: stays
        };
        ladder(steps, 8, 127, &ups, &downs);
        CHECK(downs == 4 && ups == 0, "wide: the halving ladder 127 -> 63 -> 31 -> 15 -> 8, clamped");
    }

    // 3. The hold band: 0.5 <= ratio < 0.75 moves nothing.
    {
        ups = downs = 0;
        const std::vector<Step> steps = {
            {16, 8, 16, 16},    // 8/16 = 0.50: not < 0.5, holds
            {16, 9, 16, 16},    // 9/16 = 0.5625: holds
            {16, 11, 16, 16},   // 11/16 = 0.6875: holds
            {16, 12, 16, 32},   // 12/16 = 0.75: doubles (the boundary is >=)
        };
        ladder(steps, 8, 127, &ups, &downs);
        CHECK(ups == 1 && downs == 0, "wide: the hold band [0.5, 0.75) moves nothing; 0.75 doubles");
    }

    // 4. A round below the minimum moves nothing, whatever its ratio.
    {
        ups = downs = 0;
        const std::vector<Step> steps = {
            {7, 7, 16, 16},     // 7 < 8: holds even unanimous
            {7, 0, 16, 16},     // 7 < 8: holds even empty
            {16, 0, 16, 8},     // 16 >= 8 and 0/16 < 0.5: halves
        };
        ladder(steps, 8, 127, &ups, &downs);
        CHECK(ups == 0 && downs == 1, "wide: a round below the minimum moves nothing");
    }

    // 5. Determinism: a pseudo-random sequence replayed from the same start gives the same ladder, and never leaves
    //    [8, 127]. The sequence is generated with a fixed LCG, so the check is reproducible anywhere.
    {
        unsigned x = 12345;
        auto nxt = [&] { x = x * 1664525u + 1013904223u; return (x >> 8) % 128; };
        std::vector<Step> seq;
        for (int i = 0; i < 200; i++) {
            const int k = 8 + int(nxt() % 120);
            const int kept = int(nxt() % (k + 1));
            seq.push_back({k, kept, 0, 0});
        }
        auto replay = [&](std::vector<int>& out) {
            int h = seq.empty() ? 16 : seq.front().before;
            for (const Step& s : seq) {
                const int after = wide_aimd(h, s.kwide, s.kept, 8, 127, nullptr, nullptr);
                if (after < 8 || after > 127) {
                    std::printf("  FAIL: horizon left [8, 127]: %d\n", after);
                    ++limbo::test::failures();
                    return false;
                }
                out.push_back(after);
                h = after;
            }
            return true;
        };
        std::vector<int> first, second;
        replay(first);
        replay(second);
        CHECK(first.size() == seq.size() && first == second,
              "wide: the ladder is deterministic under deterministic execution");
    }

    return limbo::test::finish("wide_test");
}