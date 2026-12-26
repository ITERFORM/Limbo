// Copyright (c) 2026 ITERFORM. SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-ITERFORM-Commercial
// tests/cuda_limbus_test.cu — Limbus (LSP-08) device codec round-trip.
//
// Encodes the sealed interior of one layer on the GPU with seal_encode_block_kernel and checks that the
// device-produced codes/scale/means are bit-identical to a host encode of the same K/V block, and that
// decoding the device planes back reconstructs the source within the 4-bit bound. This pins the device
// kernel to the host codec in kv.hpp and the plane offsets (dseal_*_*_offset) to the host geometry.
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <algorithm>
#include <vector>
#include <cuda_runtime.h>

#include "limbo/check.hpp"
#include "limbo/cuda/kv.hpp"

using limbo::cuda::KvFormat;
using limbo::cuda::kv_planes;
using limbo::cuda::seal_blocks;
using limbo::cuda::seal_pages;
using limbo::cuda::seal_block_page;
using limbo::cuda::seal_block_slot;
using limbo::cuda::seal_decode_block;
using limbo::cuda::seal_encode_block;
using limbo::cuda::kSealSinkTokens;
using limbo::cuda::kSealRingTokens;
using limbo::cuda::kSealBlockTokens;

// Device entry points implemented in src/cuda/attn_decode.cu (namespace limbo::cuda::dec).
namespace limbo::cuda::dec {
bool seal_encode_blocks(const float* kbuf, const float* vbuf, uint8_t* kq, uint16_t* ks, uint16_t* km,
                        uint8_t* vq, uint16_t* vs, uint16_t* vm, int n_ctx, int n_head_kv, int hd,
                        int n_blocks, int first_block, int count, int stage_mask, const int* pt, cudaStream_t s);
}  // namespace limbo::cuda::dec

namespace {

// Deterministic smooth K/V pattern matching the host codec test, laid out [position][n_head_kv*hd].
void fill_kv(std::vector<float>& kbuf, std::vector<float>& vbuf, int n_ctx, int n_head_kv, int hd, int seed) {
    const int kvw = n_head_kv * hd;
    kbuf.assign(size_t(n_ctx) * kvw, 0.f);
    vbuf.assign(size_t(n_ctx) * kvw, 0.f);
    for (int pos = 0; pos < n_ctx; ++pos)
        for (int kh = 0; kh < n_head_kv; ++kh)
            for (int d = 0; d < hd; ++d) {
                const int idx = pos * kvw + kh * hd + d;
                kbuf[idx] = 0.01f * static_cast<float>((pos * 7 + d * 3 + kh * 13 + seed) % 89) - 0.5f;
                vbuf[idx] = 0.01f * static_cast<float>((pos * 5 + d * 11 + kh * 7 + seed * 3) % 83) - 0.5f;
            }
}

// Gather the [16][hd] slice for block b of KV head kh from the strided kbuf/vbuf into contiguous buffers.
void gather_block(const std::vector<float>& kbuf, const std::vector<float>& vbuf, int n_ctx, int n_head_kv, int hd,
                  int kh, int b, std::vector<float>& kblk, std::vector<float>& vblk) {
    const int kvw = n_head_kv * hd;
    const int lo = kSealSinkTokens + b * kSealBlockTokens;
    kblk.assign(size_t(kSealBlockTokens) * hd, 0.f);
    vblk.assign(size_t(kSealBlockTokens) * hd, 0.f);
    for (int p = 0; p < kSealBlockTokens; ++p) {
        const int pos = lo + p;
        if (pos >= n_ctx) break;
        for (int d = 0; d < hd; ++d) {
            kblk[size_t(p) * hd + d] = kbuf[size_t(pos) * kvw + kh * hd + d];
            vblk[size_t(p) * hd + d] = vbuf[size_t(pos) * kvw + kh * hd + d];
        }
    }
}

}  // namespace

int main() {
    for (int hd : {64, 128}) {
        for (int n_ctx : {512, 1024}) {
            const int n_head_kv = 2;
            const int n_blocks = seal_blocks(n_ctx);
            const int n_pages = seal_pages(n_ctx);
            const int kvw = n_head_kv * hd;
            // Paged sealed geometry (LSP-08b): [n_pages][n_head_kv][16 slots][per-block]. With the
            // identity table (pt null) logical page lp sits on physical page lp.
            const uint64_t codes_bytes = uint64_t(n_pages) * 16 * n_head_kv * 8ull * hd;
            const uint64_t scale_bytes = uint64_t(n_pages) * 16 * n_head_kv * 2ull;
            const uint64_t means_bytes = uint64_t(n_pages) * 16 * n_head_kv * hd * 2ull;

            std::vector<float> kbuf, vbuf;
            fill_kv(kbuf, vbuf, n_ctx, n_head_kv, hd, /*seed=*/hd);

            uint8_t *dkq, *dvq;
            uint16_t *dks, *dvs, *dkm, *dvm;
            cudaMalloc(&dkq, codes_bytes); cudaMalloc(&dvq, codes_bytes);
            cudaMalloc(&dks, scale_bytes); cudaMalloc(&dvs, scale_bytes);
            cudaMalloc(&dkm, means_bytes); cudaMalloc(&dvm, means_bytes);
            cudaMemset(dkq, 0, codes_bytes); cudaMemset(dvq, 0, codes_bytes);
            cudaMemset(dks, 0, scale_bytes); cudaMemset(dvs, 0, scale_bytes);
            cudaMemset(dkm, 0, means_bytes); cudaMemset(dvm, 0, means_bytes);
            std::vector<float> dkb((size_t)n_ctx * kvw), vkb((size_t)n_ctx * kvw);
            cudaMemcpy(dkb.data(), kbuf.data(), sizeof(float) * kbuf.size(), cudaMemcpyHostToDevice);
            cudaMemcpy(vkb.data(), vbuf.data(), sizeof(float) * vbuf.size(), cudaMemcpyHostToDevice);

            // The encoder must touch only the blocks it is asked for: encode the subset [2, 4) into the
            // zeroed planes and check that no other block's scale was written (the incremental seal
            // contract -- a block is sealed once, on demand, and never rewritten).
            if (n_blocks >= 4) {
                CHECK(limbo::cuda::dec::seal_encode_blocks(dkb.data(), vkb.data(), dkq, dks, dkm, dvq, dvs, dvm,
                                                           n_ctx, n_head_kv, hd, n_blocks, 2, 2, 0, nullptr, nullptr),
                      "limbus gpu: subset encode launch succeeded");
                bool scoped = true;
                for (int b = 0; b < n_blocks && scoped; ++b) {
                    for (int kh = 0; kh < n_head_kv; ++kh) {
                        uint16_t sc = 1;
                        cudaMemcpy(&sc, dks + limbo::cuda::seal_scale_offset_p(n_head_kv, kh, seal_block_page(b), seal_block_slot(b)),
                                   sizeof(uint16_t),
                                   cudaMemcpyDeviceToHost);
                        const bool inside = b >= 2 && b < 4;
                        if (inside ? sc == 0 : sc != 0) scoped = false;
                    }
                }
                CHECK(scoped, "limbus gpu: subset encode writes only its own blocks");
            }

            const bool launched = limbo::cuda::dec::seal_encode_blocks(
                dkb.data(), vkb.data(), dkq, dks, dkm, dvq, dvs, dvm, n_ctx, n_head_kv, hd, n_blocks, 0, n_blocks, 0, nullptr, nullptr);
            CHECK(launched, "limbus gpu: encode launch succeeded");

            int checked = 0, bit_exact = 0, maxerr_budget = 0;
            float worst_err = 0.f;
            for (int kh = 0; kh < n_head_kv; ++kh) {
                for (int b = 0; b < n_blocks; ++b) {
                    // Identity table: the logical page of block b is its physical page.
                    const int lp = seal_block_page(b), sl = seal_block_slot(b);
                    std::vector<float> kblk, vblk;
                    gather_block(kbuf, vbuf, n_ctx, n_head_kv, hd, kh, b, kblk, vblk);
                    if (kblk.empty()) continue;

                    // Device planes for this (kh, b). Offsets are ELEMENT offsets into the typed planes
                    // (codes uint8, scales/means uint16) — the same geometry the encode/attention kernels use.
                    const uint64_t coff = limbo::cuda::seal_codes_offset_p(n_head_kv, hd, kh, lp, sl);
                    const uint64_t scoff = limbo::cuda::seal_scale_offset_p(n_head_kv, kh, lp, sl);
                    const uint64_t moff = limbo::cuda::seal_means_offset_p(n_head_kv, hd, kh, lp, sl);
                    std::vector<uint8_t> dcodes(8ull * hd);
                    std::vector<uint16_t> dscale(1), dmean(hd);
                    cudaMemcpy(dcodes.data(), dkq + coff, sizeof(uint8_t) * dcodes.size(), cudaMemcpyDeviceToHost);
                    cudaMemcpy(dscale.data(), dks + scoff, sizeof(uint16_t), cudaMemcpyDeviceToHost);
                    cudaMemcpy(dmean.data(), dkm + moff, sizeof(uint16_t) * hd, cudaMemcpyDeviceToHost);

                    // Host encode of the same block.
                    std::vector<uint16_t> hmean(hd), hscale(1);
                    std::vector<uint8_t> hcodes(8ull * hd);
                    seal_encode_block(kblk.data(), hd, hmean.data(), hscale.data(), hcodes.data());

                    ++checked;
                    if (hscale[0] == dscale[0] &&
                        std::memcmp(hcodes.data(), dcodes.data(), hcodes.size()) == 0 &&
                        std::memcmp(hmean.data(), dmean.data(), hmean.size() * sizeof(uint16_t)) == 0)
                        ++bit_exact;

                    // Decode the device planes on the host (same codec the attention kernel uses) and compare to source.
                    std::vector<uint8_t> vkodes(8ull * hd);
                    std::vector<uint16_t> vscale(1), vmean(hd);
                    const uint64_t vcoff = limbo::cuda::seal_codes_offset_p(n_head_kv, hd, kh, lp, sl);
                    const uint64_t vschoff = limbo::cuda::seal_scale_offset_p(n_head_kv, kh, lp, sl);
                    const uint64_t vmoff = limbo::cuda::seal_means_offset_p(n_head_kv, hd, kh, lp, sl);
                    cudaMemcpy(vkodes.data(), dvq + vcoff, sizeof(uint8_t) * vkodes.size(), cudaMemcpyDeviceToHost);
                    cudaMemcpy(vscale.data(), dvs + vschoff, sizeof(uint16_t), cudaMemcpyDeviceToHost);
                    cudaMemcpy(vmean.data(), dvm + vmoff, sizeof(uint16_t) * hd, cudaMemcpyDeviceToHost);

                    std::vector<float> kout((size_t)kSealBlockTokens * hd), vout((size_t)kSealBlockTokens * hd);
                    seal_decode_block(dmean.data(), dscale[0], dcodes.data(), hd, kout.data());
                    seal_decode_block(vmean.data(), vscale[0], vkodes.data(), hd, vout.data());
                    float err = 0.f;
                    for (int p = 0; p < kSealBlockTokens; ++p)
                        for (int d = 0; d < hd; ++d) {
                            const float ke = std::fabs(kout[size_t(p) * hd + d] - kblk[size_t(p) * hd + d]);
                            const float ve = std::fabs(vout[size_t(p) * hd + d] - vblk[size_t(p) * hd + d]);
                            err = std::max(err, std::max(ke, ve));
                        }
                    worst_err = std::max(worst_err, err);
                    if (err < 0.05f) ++maxerr_budget;
                }
            }
            cudaFree(dkq); cudaFree(dvq); cudaFree(dks); cudaFree(dvs); cudaFree(dkm); cudaFree(dvm);

            std::printf("info   hd=%d n_ctx=%d blocks=%d: bit-exact device==host %d/%d, decode ok %d/%d, worst err=%g\n",
                        hd, n_ctx, n_blocks, bit_exact, checked, maxerr_budget, checked, static_cast<double>(worst_err));
            CHECK(bit_exact == checked, "limbus gpu: device encode is bit-exact with the host codec");
            CHECK(maxerr_budget == checked && worst_err < 0.05f,
                  "limbus gpu: device planes decode back to the source within bound");
        }
    }
    return limbo::test::finish("cuda_limbus_test");
}