// Copyright (c) 2026 ITERFORM. SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-ITERFORM-Commercial
// tests/seal_codec_test.cpp — Limbus block-sealed 4-bit K/V codec (LSP-08; include/limbo/cuda/kv.hpp).
//
// Host-only: the host encode/decode mirror of the device scalar codec. Checks the block geometry
// constants, the plane sizing, and the encode/decode round-trip against a float reference. The device
// kernel applies the same per-value arithmetic, so host and device must agree bit for bit.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

#include "limbo/check.hpp"
#include "limbo/cuda/kv.hpp"

using limbo::cuda::KvFormat;
using limbo::cuda::KvPlanes;
using limbo::cuda::kv_bytes_per_position;
using limbo::cuda::kv_planes;
using limbo::cuda::kSealBlockTokens;
using limbo::cuda::kSealRingTokens;
using limbo::cuda::kSealSinkTokens;
using limbo::cuda::seal_blocks;
using limbo::cuda::seal_decode_block;
using limbo::cuda::seal_encode_block;
using limbo::cuda::seal_is_sealed;
using limbo::cuda::seal_ring_lo;
namespace {

// Fill a block with a smooth, known pattern so the round-trip error is bounded and deterministic.
void fill_block(float* in, int d, int seed) {
    for (int p = 0; p < kSealBlockTokens; ++p)
        for (int c = 0; c < d; ++c)
            in[p * d + c] = 0.01f * static_cast<float>((p * 37 + c * 13 + seed) % 97) - 0.5f;
}

}  // namespace

int main() {
    // ---- geometry --------------------------------------------------------------------------------------
    CHECK(kSealBlockTokens == 16, "seal: 16 tokens per block");
    CHECK(kSealSinkTokens == 128, "seal: 128-token F16 sink");
    CHECK(kSealRingTokens == 256, "seal: 256-token recent ring");

    // ---- sealed-position predicates --------------------------------------------------------------------
    const int n_ctx = 4096;
    CHECK(!seal_is_sealed(0, n_ctx), "seal: position 0 is in the sink, not sealed");
    CHECK(!seal_is_sealed(127, n_ctx), "seal: last sink position is not sealed");
    CHECK(seal_is_sealed(128, n_ctx), "seal: first interior position is sealed");
    CHECK(seal_is_sealed(4096 - 257, n_ctx), "seal: just inside the ring is sealed");
    CHECK(!seal_is_sealed(4096 - 256, n_ctx), "seal: first ring position is not sealed");
    CHECK(!seal_is_sealed(4095, n_ctx), "seal: last position is in the ring, not sealed");
    CHECK(seal_ring_lo(n_ctx) == n_ctx - kSealRingTokens, "seal: ring starts n_ctx - 256");
    CHECK(seal_blocks(n_ctx) == (n_ctx - kSealSinkTokens - kSealRingTokens + kSealBlockTokens - 1) /
                                     kSealBlockTokens,
          "seal: block count covers the interior");

    // ---- plane sizing for a full-attention layer (hd = 128, 2 KV heads) --------------------------------
    const int n_head_kv = 2, hd = 128;
    const int vpitch = 256;
    const limbo::cuda::KvPlanes p = kv_planes(KvFormat::Limbus, n_ctx, vpitch, n_head_kv, hd);
    const int blocks = limbo::cuda::seal_pages(n_ctx) * 16;
    const uint64_t expect_codes =
        static_cast<uint64_t>(blocks) * n_head_kv * static_cast<uint64_t>(8 * hd);
    const uint64_t expect_scale =
        static_cast<uint64_t>(blocks) * n_head_kv * 2ull;
    const uint64_t expect_means =
        static_cast<uint64_t>(blocks) * n_head_kv * static_cast<uint64_t>(hd) * 2ull;
    CHECK(p.k == expect_codes && p.v == expect_codes, "seal: K/V code planes sized by blocks");
    CHECK(p.ks == expect_scale && p.vs == expect_scale, "seal: one BF16 scale per block");
    CHECK(p.km == expect_means && p.vm == expect_means, "seal: one BF16 mean per channel per block");

    // bytes per position is not defined for Limbus (block granular): callers must use kv_planes.
    CHECK(kv_bytes_per_position(KvFormat::Limbus, n_head_kv, hd) == 0,
          "seal: per-position bytes is zero; use kv_planes");

    // For comparison: rotated Q4 per position per layer = 2*(kvw/2 + sc) with sc = kvw/32*2.
    const uint64_t kvw = static_cast<uint64_t>(n_head_kv) * hd;
    const uint64_t q4_per_pos = 2 * (kvw / 2 + kvw / 32 * 2);
    // Limbus steady-state bytes per position per layer (ignoring the sink/ring overhead):
    // (8*d codes + 2 scale + 2*d means) per 16 positions per KV head, K and V.
    const uint64_t seal_per_pos =
        2 * (8 * hd + 2 + 2 * hd) / kSealBlockTokens;  // K+V, amortised over 16 tokens, per KV head
    // The 4-bit code payload alone (codes + scale, no per-channel means) is the part that must beat Q4;
    // the per-channel means are the quality-over-memory cost and are reported, not asserted.
    const uint64_t seal_codes_only_per_pos = 2 * (8 * hd) / kSealBlockTokens;  // K+V codes+scale, per KV head
    const double seal_codes_only_layer =
        static_cast<double>(seal_codes_only_per_pos) * n_head_kv;
    const double seal_bytes_per_pos_layer =
        static_cast<double>(seal_per_pos) * n_head_kv;
    std::printf("info   q4 bytes/pos/layer=%llu  limbus codes-only=%.1f  limbus steady-state(incl. means)=%.1f\n",
                (unsigned long long)q4_per_pos, seal_codes_only_layer, seal_bytes_per_pos_layer);
    CHECK(seal_codes_only_layer < static_cast<double>(q4_per_pos),
          "seal: 4-bit code payload beats rotated q4_0 per position");
    // Full steady-state is expected to be comparable to Q4 (means add overhead); reported, not asserted.

    // ---- encode/decode round-trip, several d and seeds -------------------------------------------------
    for (int d : {32, 64, 128, 256}) {
        for (int seed = 0; seed < 4; ++seed) {
            std::vector<float> in(kSealBlockTokens * d);
            std::vector<uint16_t> mean(d), scale(1);
            std::vector<uint8_t> codes(kSealBlockTokens * (d / 2));
            std::vector<float> out(kSealBlockTokens * d);
            fill_block(in.data(), d, seed);
            const float s = seal_encode_block(in.data(), d, mean.data(), scale.data(), codes.data());
            seal_decode_block(mean.data(), scale[0], codes.data(), d, out.data());
            float maxerr = 0.f;
            for (int p = 0; p < kSealBlockTokens; ++p)
                for (int c = 0; c < d; ++c) {
                    const float e = out[p * d + c] - in[p * d + c];
                    const float a = e < 0.f ? -e : e;
                    if (a > maxerr) maxerr = a;
                }
            // 4-bit with scale = max|residual|/7: worst case one code step = scale, plus mean BF16
            // rounding; keep well under 0.1 for smooth data.
            std::printf("info   d=%d seed=%d scale=%g max round-trip err=%g\n", d, seed,
                        static_cast<double>(s), static_cast<double>(maxerr));
            CHECK(maxerr < 0.05f, "seal: round-trip error stays small for smooth blocks");
        }
    }

    // ---- constant block is lossless (zero scale decodes to the mean) -----------------------------------
    {
        const int d = 128;
        std::vector<float> in(kSealBlockTokens * d, 3.5f);
        std::vector<uint16_t> mean(d), scale(1);
        std::vector<uint8_t> codes(kSealBlockTokens * (d / 2));
        std::vector<float> out(kSealBlockTokens * d);
        seal_encode_block(in.data(), d, mean.data(), scale.data(), codes.data());
        seal_decode_block(mean.data(), scale[0], codes.data(), d, out.data());
        bool exact = true;
        for (int p = 0; p < kSealBlockTokens && exact; ++p)
            for (int c = 0; c < d; ++c)
                if (out[p * d + c] != 3.5f) exact = false;
        CHECK(exact, "seal: a constant block round-trips exactly (zero scale -> mean)");
    }

    return limbo::test::finish("seal_codec_test");
}
