// Copyright (c) 2026 ITERFORM. SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-ITERFORM-Commercial
// tests/limbus_encode_bench.cu — measures the marginal per-block cost of dec::seal_encode_blocks so the
// old path's per-pass work (encode ALL possible blocks, every pass, every full-attention layer) can be
// quantified at the production geometry. The kernel grid is (n_blocks, n_head_kv), so cost is linear in
// the block count; we measure at a small n_ctx that fits beside a running serve and extrapolate.
#include <cstdio>
#include <cstdint>
#include <vector>
#include <cuda_runtime.h>

#include "limbo/cuda/kv.hpp"

namespace limbo::cuda::dec {
bool seal_encode_blocks(const float* kbuf, const float* vbuf, uint8_t* kq, uint16_t* ks, uint16_t* km,
                        uint8_t* vq, uint16_t* vs, uint16_t* vm, int n_ctx, int n_head_kv, int hd,
                        int n_blocks, int first_block, int count, int stage_mask, const int* pt, cudaStream_t s);
}  // namespace limbo::cuda::dec

using limbo::cuda::seal_blocks;
using limbo::cuda::seal_pages;

int main(int argc, char** argv) {
    const int n_ctx = argc > 1 ? std::atoi(argv[1]) : 8192;
    const int n_head_kv = argc > 2 ? std::atoi(argv[2]) : 8;   // Cyber-Frost geometry
    const int hd = argc > 3 ? std::atoi(argv[3]) : 256;
    const int n_blocks = seal_blocks(n_ctx);
    const int kvw = n_head_kv * hd;

    // Paged sealed geometry (LSP-08b): [n_pages][n_head_kv][16 slots][per-block], identity table.
    const int n_pages = seal_pages(n_ctx);
    const uint64_t codes_bytes = uint64_t(n_pages) * 16 * n_head_kv * 8ull * hd;
    const uint64_t scale_bytes = uint64_t(n_pages) * 16 * n_head_kv * 2ull;
    const uint64_t means_bytes = uint64_t(n_pages) * 16 * n_head_kv * hd * 2ull;

    // Staging buffers filled with a deterministic pattern (content does not matter for timing).
    std::vector<float> hkb(size_t(n_ctx) * kvw), hvb(size_t(n_ctx) * kvw);
    for (size_t i = 0; i < hkb.size(); ++i) hkb[i] = 0.01f * float(i % 89) - 0.5f;
    for (size_t i = 0; i < hvb.size(); ++i) hvb[i] = 0.01f * float(i % 83) - 0.5f;
    float *dkb, *dvb;
    cudaMalloc(&dkb, sizeof(float) * hkb.size());
    cudaMalloc(&dvb, sizeof(float) * hvb.size());
    cudaMemcpy(dkb, hkb.data(), sizeof(float) * hkb.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dvb, hvb.data(), sizeof(float) * hvb.size(), cudaMemcpyHostToDevice);

    uint8_t *dkq, *dvq;
    uint16_t *dks, *dvs, *dkm, *dvm;
    cudaMalloc(&dkq, codes_bytes); cudaMalloc(&dvq, codes_bytes);
    cudaMalloc(&dks, scale_bytes); cudaMalloc(&dvs, scale_bytes);
    cudaMalloc(&dkm, means_bytes); cudaMalloc(&dvm, means_bytes);

    auto time_calls = [&](int count, int iters) -> double {
        cudaEvent_t a, b;
        cudaEventCreate(&a); cudaEventCreate(&b);
        // warmup
        for (int i = 0; i < 3; ++i)
            limbo::cuda::dec::seal_encode_blocks(dkb, dvb, dkq, dks, dkm, dvq, dvs, dvm, n_ctx, n_head_kv,
                                                 hd, n_blocks, 0, count, 0, nullptr, nullptr);
        cudaDeviceSynchronize();
        cudaEventRecord(a);
        for (int i = 0; i < iters; ++i)
            limbo::cuda::dec::seal_encode_blocks(dkb, dvb, dkq, dks, dkm, dvq, dvs, dvm, n_ctx, n_head_kv,
                                                 hd, n_blocks, 0, count, 0, nullptr, nullptr);
        cudaEventRecord(b);
        cudaEventSynchronize(b);
        float ms = 0;
        cudaEventElapsedTime(&ms, a, b);
        cudaEventDestroy(a); cudaEventDestroy(b);
        return ms / iters;
    };

    const double t1 = time_calls(1, 50);
    const double tall = time_calls(n_blocks, 20);
    const double marginal = (tall - t1) / double(n_blocks - 1);   // ms per block

    printf("geometry: n_ctx=%d n_head_kv=%d hd=%d -> n_blocks=%d\n", n_ctx, n_head_kv, hd, n_blocks);
    printf("encode 1 block:      %.4f ms\n", t1);
    printf("encode %d blocks:     %.4f ms\n", n_blocks, tall);
    printf("marginal per block:  %.6f ms (%.1f us)\n", marginal, marginal * 1000.0);

    // Extrapolation to the production geometry at n_ctx=142000.
    const int prod_ctx = 142000;
    const int prod_blocks = seal_blocks(prod_ctx);
    const double prod_pass_per_layer_ms = marginal * prod_blocks;
    printf("\n--- extrapolated to n_ctx=142000 (linear in block count; grid is (n_blocks, n_head_kv)) ---\n");
    printf("old path per pass per layer: %d blocks x %.6f ms = %.2f ms\n", prod_blocks, marginal, prod_pass_per_layer_ms);
    for (int layers : {8, 16, 24, 32, 48})
        printf("  x %2d full-attn layers: %.1f ms per verify pass\n", layers, prod_pass_per_layer_ms * layers);

    cudaFree(dkb); cudaFree(dvb); cudaFree(dkq); cudaFree(dvq); cudaFree(dks); cudaFree(dvs); cudaFree(dkm); cudaFree(dvm);
    return 0;
}
