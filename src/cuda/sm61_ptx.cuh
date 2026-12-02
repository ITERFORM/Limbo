// Copyright (c) 2026 ITERFORM. SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-ITERFORM-Commercial
// src/cuda/sm61_ptx.cuh — stand-ins for ldmatrix, mma.m16n8k16 (f16 inputs, f32 accumulate) and the int8 mma, written with
// warp shuffles and __dp4a, for the kernels that are built for __CUDA_ARCH__ < 800 (Pascal, Volta, Turing). On sm_80+ the kernels
// use the instructions themselves and none of this is called.
// Provenance, as the contributor of these stand-ins states it (PR #1): written from scratch directly from NVIDIA's public PTX ISA
// fragment-layout specification using standard CUDA __shfl_sync, __dp4a, __half22float2 and fmaf intrinsics.
#pragma once
#include <cuda_fp16.h>
#include <cstdint>

__device__ __forceinline__ uint32_t emul_ldsm_mat(const void* p, int m) {
    const int lane = threadIdx.x & 31, grp = lane >> 2, tid = lane & 3;
    uint4 v = make_uint4(0u, 0u, 0u, 0u);
    if ((lane >> 3) == m) v = *reinterpret_cast<const uint4*>(p);
    const int src = grp + (m << 3);
    const uint32_t w0 = __shfl_sync(0xffffffffu, v.x, src);
    const uint32_t w1 = __shfl_sync(0xffffffffu, v.y, src);
    const uint32_t w2 = __shfl_sync(0xffffffffu, v.z, src);
    const uint32_t w3 = __shfl_sync(0xffffffffu, v.w, src);
    return (tid == 0) ? w0 : (tid == 1) ? w1 : (tid == 2) ? w2 : w3;
}

__device__ __forceinline__ void emul_ldsm2(uint32_t& r0, uint32_t& r1, const void* p) {
    r0 = emul_ldsm_mat(p, 0);
    r1 = emul_ldsm_mat(p, 1);
}

__device__ __forceinline__ void emul_ldsm4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* p) {
    r0 = emul_ldsm_mat(p, 0);
    r1 = emul_ldsm_mat(p, 1);
    r2 = emul_ldsm_mat(p, 2);
    r3 = emul_ldsm_mat(p, 3);
}

static __device__ __noinline__ void emul_mma_s8(int* d, uint32_t a0, uint32_t a1, uint32_t b0, int c0, int c1, int c2, int c3) {
    const int lane = threadIdx.x & 31, grp = lane >> 2, tid = lane & 3;
    int s0 = c0, s1 = c1, s2 = c2, s3 = c3;
    const int n0 = 2 * tid, n1 = 2 * tid + 1;
    for (int k = 0; k < 4; ++k) {
        const int av0 = static_cast<int>(__shfl_sync(0xffffffffu, a0, grp * 4 + k));
        const int av1 = static_cast<int>(__shfl_sync(0xffffffffu, a1, grp * 4 + k));
        const int bv0 = static_cast<int>(__shfl_sync(0xffffffffu, b0, n0 * 4 + k));
        const int bv1 = static_cast<int>(__shfl_sync(0xffffffffu, b0, n1 * 4 + k));
        s0 = __dp4a(av0, bv0, s0);
        s1 = __dp4a(av0, bv1, s1);
        s2 = __dp4a(av1, bv0, s2);
        s3 = __dp4a(av1, bv1, s3);
    }
    d[0] = s0; d[1] = s1; d[2] = s2; d[3] = s3;
}

static __device__ __noinline__ void emul_mma_f16(float* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
    const int lane = threadIdx.x & 31, grp = lane >> 2, tid = lane & 3;
    const int n0 = 2 * tid, n1 = 2 * tid + 1;
    for (int hk = 0; hk < 2; ++hk) {
        const uint32_t ma0 = a[hk * 2], ma1 = a[hk * 2 + 1], mb = hk ? b1 : b0;
        for (int k = 0; k < 4; ++k) {
            const uint32_t av0 = __shfl_sync(0xffffffffu, ma0, grp * 4 + k);
            const uint32_t av1 = __shfl_sync(0xffffffffu, ma1, grp * 4 + k);
            const uint32_t bv0 = __shfl_sync(0xffffffffu, mb, n0 * 4 + k);
            const uint32_t bv1 = __shfl_sync(0xffffffffu, mb, n1 * 4 + k);
            const float2 fa0 = __half22float2(*reinterpret_cast<const __half2*>(&av0));
            const float2 fa1 = __half22float2(*reinterpret_cast<const __half2*>(&av1));
            const float2 fb0 = __half22float2(*reinterpret_cast<const __half2*>(&bv0));
            const float2 fb1 = __half22float2(*reinterpret_cast<const __half2*>(&bv1));
            d[0] = fmaf(fa0.x, fb0.x, fmaf(fa0.y, fb0.y, d[0]));
            d[1] = fmaf(fa0.x, fb1.x, fmaf(fa0.y, fb1.y, d[1]));
            d[2] = fmaf(fa1.x, fb0.x, fmaf(fa1.y, fb0.y, d[2]));
            d[3] = fmaf(fa1.x, fb1.x, fmaf(fa1.y, fb1.y, d[3]));
        }
    }
}
