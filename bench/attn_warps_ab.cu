// Copyright (c) 2026 ITERFORM. SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-ITERFORM-Commercial
// bench/attn_warps_ab.cu — times ops::attention_rows at prefill shapes and hashes its output (bench/attention-warps-2026-12-02.md).
//   nvcc -std=c++20 -O2 -Iinclude -Isrc/cuda bench/attn_warps_ab.cu build/liblimbo_cuda.a build/liblimbo.a -o build/attn_warps_ab
//   build/attn_warps_ab; LIMBO_ATTN_WARPS=2 build/attn_warps_ab
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <vector>

#include "ops.hpp"

static float frand(uint32_t& s) {
    s = s * 1664525u + 1013904223u;
    return static_cast<float>(s >> 8) / 16777216.0f * 2.f - 1.f;
}

static uint64_t fnv(const void* p, size_t n) {
    uint64_t h = 1469598103934665603ull;
    const uint8_t* b = static_cast<const uint8_t*>(p);
    for (size_t i = 0; i < n; ++i) h = (h ^ b[i]) * 1099511628211ull;
    return h;
}

static void run(int pos0, int T, int n_ctx, bool exact) {
    constexpr int NH = 16, NKV = 2, HD = 256;
    const int vpitch = (n_ctx + 63) / 64 * 64, len = pos0 + T;
    uint32_t seed = 777u + static_cast<uint32_t>(pos0 * 7 + T);
    std::vector<float> q(size_t(T) * NH * HD), qfull(size_t(T) * NH * 2 * HD);
    for (int t = 0; t < T; ++t)
        for (int h = 0; h < NH; ++h)
            for (int d = 0; d < HD; ++d) {
                const float x = frand(seed) * 3.f;
                q[(size_t(t) * NH + h) * HD + d] = x;
                qfull[(size_t(t) * NH + h) * 2 * HD + d] = x;
                qfull[(size_t(t) * NH + h) * 2 * HD + HD + d] = frand(seed) * 2.f;
            }
    std::vector<__half> kc(size_t(n_ctx) * NKV * HD, __float2half(0.f)), vt(size_t(NKV) * HD * vpitch, __float2half(0.f));
    for (int p = 0; p < len; ++p)
        for (int kh = 0; kh < NKV; ++kh)
            for (int d = 0; d < HD; ++d) {
                kc[(size_t(p) * NKV + kh) * HD + d] = __float2half(frand(seed));
                vt[(size_t(kh) * HD + d) * vpitch + p] = __float2half(frand(seed));
            }
    float *dq, *dqf, *dout;
    __half *dk, *dv;
    cudaMalloc(&dq, q.size() * 4);
    cudaMalloc(&dqf, qfull.size() * 4);
    cudaMalloc(&dout, q.size() * 4);
    cudaMalloc(&dk, kc.size() * 2);
    cudaMalloc(&dv, vt.size() * 2);
    cudaMemcpy(dq, q.data(), q.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dqf, qfull.data(), qfull.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dk, kc.data(), kc.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dv, vt.data(), vt.size() * 2, cudaMemcpyHostToDevice);
    namespace ops = limbo::cuda::ops;
    for (int i = 0; i < 5; ++i) ops::attention_rows(dq, dk, dv, dqf, dout, pos0, T, n_ctx, vpitch, NH, NKV, HD, 1.0f / 16.0f, nullptr, exact);
    cudaDeviceSynchronize();
    cudaEvent_t a, b;
    cudaEventCreate(&a);
    cudaEventCreate(&b);
    float best = 1e30f, sum = 0;
    const int reps = 40;
    for (int r = 0; r < reps; ++r) {
        cudaEventRecord(a);
        ops::attention_rows(dq, dk, dv, dqf, dout, pos0, T, n_ctx, vpitch, NH, NKV, HD, 1.0f / 16.0f, nullptr, exact);
        cudaEventRecord(b);
        cudaEventSynchronize(b);
        float ms = 0;
        cudaEventElapsedTime(&ms, a, b);
        best = ms < best ? ms : best;
        sum += ms;
    }
    std::vector<float> out(q.size());
    cudaMemcpy(out.data(), dout, out.size() * 4, cudaMemcpyDeviceToHost);
    std::printf("pos0 %5d T %4d n_ctx %5d %s  best %.3f ms  mean %.3f ms  hash %016llx  err %s\n", pos0, T, n_ctx, exact ? "exact" : "1-plane", best,
                sum / reps, static_cast<unsigned long long>(fnv(out.data(), out.size() * 4)), cudaGetErrorString(cudaGetLastError()));
    cudaFree(dq); cudaFree(dqf); cudaFree(dout); cudaFree(dk); cudaFree(dv);
}

int main() {
    run(0, 2048, 2048, true);
    run(0, 2048, 2048, false);
    run(8192, 512, 8704, true);
    run(8192, 512, 8704, false);
    run(0, 100, 128, true);    // a ragged tail: T not a multiple of 32 or 64
    run(64, 37, 128, true);
    return 0;
}
