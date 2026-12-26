// Copyright (c) 2026 ITERFORM. SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-ITERFORM-Commercial
// tests/tq_parity_test.cpp — TQ2_T/TQK/TQP decoders held to the agention-gyro reference, bit for bit.
//
// The reference is agention-gyro src/tq_ref.c (Apache-2.0, AgentionAI). This test links it
// directly and compares tq_dequantize_row against limbo::quants::dequant_row_ref on random blocks
// of every supported type. Any mismatch is a bug in one of the two; the reference is normative
// (SPEC.md: "where this text and that function disagree, report it as a bug").
#include "limbo/quants.hpp"
#include "limbo/types.hpp"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

extern "C" {
#include "tq_ref.h"
}

namespace {

// Block bytes per type id (SPEC.md §2).
struct TqType {
    uint32_t id;
    const char* name;
    size_t block_bytes;
};

constexpr TqType kTqTypes[] = {
    {144, "TQ2_T", 34},
    {145, "TQK6", 26},
    {146, "TQK7", 30},
    {147, "TQP5", 42},
    {148, "TQP6", 50},
    {149, "TQP7", 58},
};

}  // namespace

int main() {
    std::mt19937 rng(0x71310);
    int failures = 0;

    for (const auto& tt : kTqTypes) {
        // 64 random blocks per type.
        constexpr int kBlocks = 64;
        const uint64_t n = kBlocks * 128;
        std::vector<uint8_t> src(n / 128 * tt.block_bytes);
        std::vector<float> ref_out(n), limbo_out(n);

        // Random bytes; the f16 scale gets a random bit pattern too (any pattern is valid).
        std::uniform_int_distribution<int> byte_dist(0, 255);
        for (auto& b : src) b = uint8_t(byte_dist(rng));

        // Decode with the reference.
        const int rc = tq_dequantize_row(int(tt.id), src.data(), ref_out.data(), int64_t(n));
        if (rc != 0) {
            std::printf("FAIL %s: reference decoder returned %d\n", tt.name, rc);
            ++failures;
            continue;
        }

        // Decode with limbo.
        const bool ok = limbo::quants::dequant_row_ref(tt.id, src.data(), limbo_out.data(), n);
        if (!ok) {
            std::printf("FAIL %s: limbo dequant_row_ref returned false\n", tt.name);
            ++failures;
            continue;
        }

        // Compare bit for bit.
        uint64_t mismatches = 0;
        for (uint64_t i = 0; i < n; ++i) {
            uint32_t a, b;
            std::memcpy(&a, &ref_out[i], 4);
            std::memcpy(&b, &limbo_out[i], 4);
            if (a != b) ++mismatches;
        }
        if (mismatches) {
            std::printf("FAIL %s: %llu / %llu values differ\n", tt.name,
                        static_cast<unsigned long long>(mismatches),
                        static_cast<unsigned long long>(n));
            ++failures;
        } else {
            std::printf("ok   %s: %llu values bit-identical\n", tt.name,
                        static_cast<unsigned long long>(n));
        }
    }

    if (failures) {
        std::printf("%d type(s) failed\n", failures);
        return 1;
    }
    std::printf("all TQ parity checks passed\n");
    return 0;
}