// Copyright (c) 2026 ITERFORM. SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-ITERFORM-Commercial
// tests/cuda_mma_test.cu — ldmatrix and the two mma forms the tensor-core kernels use, every implementation of each, against a CPU
// reference built from the PTX ISA's fragment layouts. No model, no weights: one warp and random matrices.
//
// Which implementations exist depends on the architecture the test was compiled for, and the test asks the loaded kernel which
// that was (cudaFuncGetAttributes: ptxVersion):
//   mma.m16n8k16, f16 inputs, f32 accumulate    native (sm_80+)   turing_mma_f16: two m16n8k8 (sm_75+)   emul_mma_f16: shuffles + fmaf
//   mma.m16n8k16, int8 inputs, int32 accumulate native (sm_80+)   turing_mma_s8: two m8n8k16 (sm_75+)    emul_mma_s8: shuffles + dp4a
//   ldmatrix x2 / x4                            native (sm_75+)   emul_ldsm2 / emul_ldsm4
// The kernels' own wrappers (mmq::mma_s8, mmq::ldsm_x2, mmq::ldsm_x4) are tested too: they are what the GEMM calls, and they pick
// the native form, the Turing form or the stand-in by __CUDA_ARCH__. A build for sm_89 therefore checks native, Turing and
// stand-in against each other on one card; CUDA_ARCH=75 makes the driver compile the PTX for whatever card is here, which runs the
// Turing branch on an Ampere or Ada GPU (the instructions are valid there) — the same code a Turing card would run.
//
// The fragment layouts (groupID g = lane >> 2, t = lane & 3), m16n8k16:
//   f16:  A = a[0] (row g, k 2t,2t+1)  a[1] (row g+8, k 2t,2t+1)  a[2] (row g, k 2t+8,2t+9)  a[3] (row g+8, k 2t+8,2t+9)
//         B = b0 (k 2t,2t+1, col g)    b1 (k 2t+8,2t+9, col g)
//   int8: A = a0 (row g, k 4t..4t+3)   a1 (row g+8, k 4t..4t+3)       B = b0 (k 4t..4t+3, col g)
//   C/D:  c0 (row g, col 2t)  c1 (row g, col 2t+1)  c2 (row g+8, col 2t)  c3 (row g+8, col 2t+1)
// ldmatrix: lane 8m+r supplies the address of row r of matrix m; lane l receives, for matrix m, row l >> 2, columns 2(l & 3), +1.
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>

#include "../src/cuda/gemm_mmq.cuh"
#include "limbo/check.hpp"

namespace {

using limbo::cuda::mmq::ldsm_x2;
using limbo::cuda::mmq::ldsm_x4;
using limbo::cuda::mmq::mma_s8;

#define CU(call)                                                                                    \
    do {                                                                                            \
        const cudaError_t e_ = (call);                                                              \
        if (e_ != cudaSuccess) {                                                                    \
            std::printf("FAIL %s: %s\n", #call, cudaGetErrorString(e_));                            \
            ++limbo::test::failures();                                                              \
            return;                                                                                 \
        }                                                                                           \
    } while (0)

// ---- ldmatrix --------------------------------------------------------------------------------------------------------------
// V 0: the kernels' wrappers   V 1: the stand-ins.  out[V][lane][0..3] = x4 registers, out[V][lane][4..5] = x2 registers.
template <int V>
__global__ void ldsm_kernel(uint32_t* out) {
    __shared__ __align__(16) uint16_t s[32 * 8];
    for (int i = threadIdx.x; i < 32 * 8; i += 32) s[i] = static_cast<uint16_t>(1000 + i * 7);
    __syncwarp();
    const int l = threadIdx.x;
    uint32_t r[6];
    if (V == 0) {
        ldsm_x4(r[0], r[1], r[2], r[3], &s[l * 8]);
        ldsm_x2(r[4], r[5], &s[l * 8]);
    } else {
        emul_ldsm4(r[0], r[1], r[2], r[3], &s[l * 8]);
        emul_ldsm2(r[4], r[5], &s[l * 8]);
    }
    for (int i = 0; i < 6; ++i) out[(V * 32 + l) * 6 + i] = r[i];
}

void test_ldmatrix() {
    uint32_t* d = nullptr;
    CU(cudaMalloc(&d, 2 * 32 * 6 * sizeof(uint32_t)));
    ldsm_kernel<0><<<1, 32>>>(d);
    ldsm_kernel<1><<<1, 32>>>(d);
    CU(cudaGetLastError());
    std::vector<uint32_t> h(2 * 32 * 6);
    CU(cudaMemcpy(h.data(), d, h.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost));
    cudaFree(d);
    auto elem = [](int row, int col) { return static_cast<uint32_t>(1000 + (row * 8 + col) * 7); };
    for (int v = 0; v < 2; ++v) {
        bool ok = true;
        for (int l = 0; l < 32 && ok; ++l)
            for (int m = 0; m < 4; ++m) {
                const int row = 8 * m + (l >> 2), col = 2 * (l & 3);
                const uint32_t want = elem(row, col) | (elem(row, col + 1) << 16);
                if (h[(v * 32 + l) * 6 + m] != want) ok = false;
                if (m < 2 && h[(v * 32 + l) * 6 + 4 + m] != want) ok = false;
            }
        CHECK(ok, v == 0 ? "ldmatrix x2 and x4 through the kernels' wrappers match the layout"
                         : "ldmatrix x2 and x4 stand-ins match the layout");
    }
}

// ---- mma, f16 --------------------------------------------------------------------------------------------------------------
// V 0: native m16n8k16 (sm_80+)   V 1: turing_mma_f16 (sm_75+)   V 2: emul_mma_f16
template <int V>
__global__ void mma_f16_kernel(const uint32_t* fa, const uint32_t* fb, const float* fc, float* fd) {
    const int l = threadIdx.x;
    uint32_t a[4] = {fa[l * 4], fa[l * 4 + 1], fa[l * 4 + 2], fa[l * 4 + 3]};
    const uint32_t b0 = fb[l * 2], b1 = fb[l * 2 + 1];
    float d[4] = {fc[l * 4], fc[l * 4 + 1], fc[l * 4 + 2], fc[l * 4 + 3]};
    if (V == 0) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                     : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                     : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#endif
    } else if (V == 1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
        turing_mma_f16(d, a, b0, b1);
#endif
    } else {
        emul_mma_f16(d, a, b0, b1);
    }
    for (int i = 0; i < 4; ++i) fd[l * 4 + i] = d[i];
}

// ---- mma, int8 -------------------------------------------------------------------------------------------------------------
// V 0: the kernels' wrapper mmq::mma_s8 (native, Turing or stand-in by architecture)   V 1: turing_mma_s8   V 2: emul_mma_s8
template <int V>
__global__ void mma_s8_kernel(const uint32_t* fa, const uint32_t* fb, const int* fc, int* fd) {
    const int l = threadIdx.x;
    const uint32_t a0 = fa[l * 2], a1 = fa[l * 2 + 1], b0 = fb[l];
    int d[4] = {fc[l * 4], fc[l * 4 + 1], fc[l * 4 + 2], fc[l * 4 + 3]};
    if (V == 0) {
        mma_s8(d, a0, a1, b0, d[0], d[1], d[2], d[3]);
    } else if (V == 1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
        turing_mma_s8(d, a0, a1, b0, d[0], d[1], d[2], d[3]);
#endif
    } else {
        emul_mma_s8(d, a0, a1, b0, d[0], d[1], d[2], d[3]);
    }
    for (int i = 0; i < 4; ++i) fd[l * 4 + i] = d[i];
}

template <typename K>
int ptx_of(K kernel) {
    cudaFuncAttributes at{};
    return cudaFuncGetAttributes(&at, kernel) == cudaSuccess ? at.ptxVersion : 0;
}

uint32_t pack_h(float lo, float hi) {
    return static_cast<uint32_t>(__half_as_ushort(__float2half(lo))) | (static_cast<uint32_t>(__half_as_ushort(__float2half(hi))) << 16);
}

const char* const kNameF16[3] = {"native m16n8k16 (f16)", "two m16n8k8 (Turing, f16)", "shuffle stand-in (f16)"};
const char* const kNameS8[3] = {"the kernels' mma_s8 wrapper", "two m8n8k16 (Turing, int8)", "shuffle + dp4a stand-in (int8)"};

template <int V>
void run_f16(bool avail, int trials, std::mt19937& rng) {
    if (!avail) {
        std::printf("skip %s: not built for this architecture\n", kNameF16[V]);
        return;
    }
    std::uniform_real_distribution<float> u(-2.f, 2.f);
    uint32_t *da = nullptr, *db = nullptr;
    float *dc = nullptr, *dd = nullptr;
    CU(cudaMalloc(&da, 32 * 4 * 4));
    CU(cudaMalloc(&db, 32 * 2 * 4));
    CU(cudaMalloc(&dc, 32 * 4 * 4));
    CU(cudaMalloc(&dd, 32 * 4 * 4));
    double worst = 0;
    bool ok = true;
    for (int tr = 0; tr < trials && ok; ++tr) {
        float A[16][16], B[16][8], C[16][8];
        for (auto& row : A) for (float& x : row) x = __half2float(__float2half(u(rng)));
        for (auto& row : B) for (float& x : row) x = __half2float(__float2half(u(rng)));
        for (auto& row : C) for (float& x : row) x = u(rng);
        std::vector<uint32_t> fa(32 * 4), fb(32 * 2);
        std::vector<float> fc(32 * 4);
        for (int l = 0; l < 32; ++l) {
            const int g = l >> 2, t = l & 3;
            fa[l * 4 + 0] = pack_h(A[g][2 * t], A[g][2 * t + 1]);
            fa[l * 4 + 1] = pack_h(A[g + 8][2 * t], A[g + 8][2 * t + 1]);
            fa[l * 4 + 2] = pack_h(A[g][2 * t + 8], A[g][2 * t + 9]);
            fa[l * 4 + 3] = pack_h(A[g + 8][2 * t + 8], A[g + 8][2 * t + 9]);
            fb[l * 2 + 0] = pack_h(B[2 * t][g], B[2 * t + 1][g]);
            fb[l * 2 + 1] = pack_h(B[2 * t + 8][g], B[2 * t + 9][g]);
            fc[l * 4 + 0] = C[g][2 * t];
            fc[l * 4 + 1] = C[g][2 * t + 1];
            fc[l * 4 + 2] = C[g + 8][2 * t];
            fc[l * 4 + 3] = C[g + 8][2 * t + 1];
        }
        CU(cudaMemcpy(da, fa.data(), fa.size() * 4, cudaMemcpyHostToDevice));
        CU(cudaMemcpy(db, fb.data(), fb.size() * 4, cudaMemcpyHostToDevice));
        CU(cudaMemcpy(dc, fc.data(), fc.size() * 4, cudaMemcpyHostToDevice));
        mma_f16_kernel<V><<<1, 32>>>(da, db, dc, dd);
        CU(cudaGetLastError());
        std::vector<float> out(32 * 4);
        CU(cudaMemcpy(out.data(), dd, out.size() * 4, cudaMemcpyDeviceToHost));
        for (int l = 0; l < 32 && ok; ++l) {
            const int g = l >> 2, t = l & 3;
            const int rows[4] = {g, g, g + 8, g + 8}, cols[4] = {2 * t, 2 * t + 1, 2 * t, 2 * t + 1};
            for (int i = 0; i < 4; ++i) {
                double ref = C[rows[i]][cols[i]], mag = std::fabs(ref);
                for (int k = 0; k < 16; ++k) {
                    ref += static_cast<double>(A[rows[i]][k]) * B[k][cols[i]];
                    mag += std::fabs(static_cast<double>(A[rows[i]][k]) * B[k][cols[i]]);
                }
                const double err = std::fabs(out[l * 4 + i] - ref) / (mag + 1e-3);
                worst = std::fmax(worst, err);
                if (!(err < 2e-5)) ok = false;
            }
        }
    }
    cudaFree(da); cudaFree(db); cudaFree(dc); cudaFree(dd);
    char what[160];
    std::snprintf(what, sizeof what, "mma f16, %s: %d random tiles match the fragment layout (worst relative error %.1e)", kNameF16[V], trials, worst);
    CHECK(ok, what);
}

template <int V>
void run_s8(bool avail, int trials, std::mt19937& rng) {
    if (!avail) {
        std::printf("skip %s: not built for this architecture\n", kNameS8[V]);
        return;
    }
    std::uniform_int_distribution<int> u(-128, 127), uc(-100000, 100000);
    uint32_t *da = nullptr, *db = nullptr;
    int *dc = nullptr, *dd = nullptr;
    CU(cudaMalloc(&da, 32 * 2 * 4));
    CU(cudaMalloc(&db, 32 * 4));
    CU(cudaMalloc(&dc, 32 * 4 * 4));
    CU(cudaMalloc(&dd, 32 * 4 * 4));
    bool ok = true;
    for (int tr = 0; tr < trials && ok; ++tr) {
        int A[16][16], B[16][8], C[16][8];
        const bool extreme = tr < 2;  // all -128 (the largest products) and all 127
        for (auto& row : A) for (int& x : row) x = extreme ? (tr == 0 ? -128 : 127) : u(rng);
        for (auto& row : B) for (int& x : row) x = extreme ? (tr == 0 ? -128 : 127) : u(rng);
        for (auto& row : C) for (int& x : row) x = extreme ? 0 : uc(rng);
        auto pack4 = [](int a, int b, int c, int d) {
            return (static_cast<uint32_t>(a) & 0xffu) | ((static_cast<uint32_t>(b) & 0xffu) << 8) |
                   ((static_cast<uint32_t>(c) & 0xffu) << 16) | ((static_cast<uint32_t>(d) & 0xffu) << 24);
        };
        std::vector<uint32_t> fa(32 * 2), fb(32);
        std::vector<int> fc(32 * 4);
        for (int l = 0; l < 32; ++l) {
            const int g = l >> 2, t = l & 3;
            fa[l * 2 + 0] = pack4(A[g][4 * t], A[g][4 * t + 1], A[g][4 * t + 2], A[g][4 * t + 3]);
            fa[l * 2 + 1] = pack4(A[g + 8][4 * t], A[g + 8][4 * t + 1], A[g + 8][4 * t + 2], A[g + 8][4 * t + 3]);
            fb[l] = pack4(B[4 * t][g], B[4 * t + 1][g], B[4 * t + 2][g], B[4 * t + 3][g]);
            fc[l * 4 + 0] = C[g][2 * t];
            fc[l * 4 + 1] = C[g][2 * t + 1];
            fc[l * 4 + 2] = C[g + 8][2 * t];
            fc[l * 4 + 3] = C[g + 8][2 * t + 1];
        }
        CU(cudaMemcpy(da, fa.data(), fa.size() * 4, cudaMemcpyHostToDevice));
        CU(cudaMemcpy(db, fb.data(), fb.size() * 4, cudaMemcpyHostToDevice));
        CU(cudaMemcpy(dc, fc.data(), fc.size() * 4, cudaMemcpyHostToDevice));
        mma_s8_kernel<V><<<1, 32>>>(da, db, dc, dd);
        CU(cudaGetLastError());
        std::vector<int> out(32 * 4);
        CU(cudaMemcpy(out.data(), dd, out.size() * 4, cudaMemcpyDeviceToHost));
        for (int l = 0; l < 32 && ok; ++l) {
            const int g = l >> 2, t = l & 3;
            const int rows[4] = {g, g, g + 8, g + 8}, cols[4] = {2 * t, 2 * t + 1, 2 * t, 2 * t + 1};
            for (int i = 0; i < 4; ++i) {
                int ref = C[rows[i]][cols[i]];
                for (int k = 0; k < 16; ++k) ref += A[rows[i]][k] * B[k][cols[i]];
                if (out[l * 4 + i] != ref) ok = false;  // integer arithmetic: exact
            }
        }
    }
    cudaFree(da); cudaFree(db); cudaFree(dc); cudaFree(dd);
    char what[160];
    std::snprintf(what, sizeof what, "mma int8, %s: %d tiles equal the exact integer product", kNameS8[V], trials);
    CHECK(ok, what);
}

}  // namespace

int main() {
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev == 0) {
        std::printf("SKIP cuda_mma_test: no CUDA device\n");
        return 0;
    }
    cudaDeviceProp prop{};
    cudaGetDeviceProperties(&prop, 0);
    const int ptx_f16 = ptx_of(mma_f16_kernel<2>), ptx_s8 = ptx_of(mma_s8_kernel<2>);
    std::printf("device %s (sm_%d%d), kernels compiled for compute_%d\n", prop.name, prop.major, prop.minor, ptx_f16);
    std::mt19937 rng(20261203);
    test_ldmatrix();
    run_f16<0>(ptx_f16 >= 80, 64, rng);
    run_f16<1>(ptx_f16 >= 75, 64, rng);
    run_f16<2>(true, 64, rng);
    run_s8<0>(true, 64, rng);
    run_s8<1>(ptx_s8 >= 75, 64, rng);
    run_s8<2>(true, 64, rng);
    return limbo::test::finish("cuda_mma_test");
}
