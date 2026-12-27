// Copyright (c) 2026 ITERFORM. SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-ITERFORM-Commercial
// src/cuda/gemm.cu — batched weight products on the int8 tensor cores. See include/limbo/cuda/gemm.hpp.
//
// Written from the block layouts in include/limbo/quants.hpp and the decode math already verified in
// src/cuda/gemv.cu; the tiling is our own. Ideas: decode a weight tile once into shared memory as int8 and
// apply it to every token row (docs/donors/kindi.md §2.3), the int32 "magic" accumulator whose bits read as a
// float so one FADD replaces an int-to-float conversion (kindi §2.3), grouped MoE GEMM over per-expert token
// lists (kindi §2.3).
//
// One block = 4 warps = a tile of 128 shared-memory weight rows x BM token rows, walked over K in stages of
// BK = 128 columns. Per stage the block decodes its weight rows to int8 (+ one fp32 scale per 16/32 columns),
// copies the activation planes of its token rows, then every warp runs mma.m16n8k16 over its 2 x 16 weight
// rows and all BM tokens. After each group of columns that shares a weight scale the int32 planes are
// recombined in fp32 and scaled into the fp32 accumulators.
#include <cuda_fp16.h>

#include <cfloat>
#include <cstdio>
#include <vector>
#include <type_traits>
#include <algorithm>
#include <cstdlib>
#include <atomic>
#include <deque>
#include <mutex>

#include "limbo/cuda/arch_caps.hpp"
#include "limbo/cuda/gemm.hpp"
#include "ops.hpp"
#include "ops_common.cuh"
#include "limbo/quants.hpp"
#include "limbo/types.hpp"

#include "gemm_mmq.cuh"
#include "gemm_frag.cuh"

namespace limbo::cuda {

namespace {

using namespace mmq;
using frag::moe_smem_bytes;
using frag::moe_total_smem_bytes;

uint64_t* g_t2s = nullptr;
uint32_t* g_t3s = nullptr;
int8_t* g_tnl = nullptr;
uint32_t* g_sel2 = nullptr;
bool g_sel2_ok = false;
uint32_t* g_g3xxs = nullptr;   // the fragment kernel's copies of the IQ3_XXS / IQ2_XXS / IQ2_XS grids and their 7-bit sign table
uint64_t* g_g2xxs = nullptr;
uint64_t* g_g2xs = nullptr;
uint8_t* g_sgn = nullptr;

template <int NT, int BM, int MODE>
bool dispatch_type(uint32_t type, const Args& a, dim3 grid, cudaStream_t s) {
    switch (type) {
        case kQ8_0: return launch_mmq<kQ8_0, NT, BM, MODE>(a, grid, s);
        case kQ6_K: return launch_mmq<kQ6_K, NT, BM, MODE>(a, grid, s);
        case kIQ2_S: return launch_mmq<kIQ2_S, NT, BM, MODE>(a, grid, s);
        case kIQ3_S: return launch_mmq<kIQ3_S, NT, BM, MODE>(a, grid, s);
        case kIQ4_XS: return launch_mmq<kIQ4_XS, NT, BM, MODE>(a, grid, s);
        default: return false;
    }
}

template <int BM, int MODE>
bool dispatch(int nt, uint32_t type, const Args& a, dim3 grid, cudaStream_t s) {
    switch (nt) {
        case 1: return dispatch_type<1, BM, MODE>(type, a, grid, s);
        case 2: return dispatch_type<2, BM, MODE>(type, a, grid, s);
        case 3: return dispatch_type<3, BM, MODE>(type, a, grid, s);
        default: return false;
    }
}

// The dense tile: 64 token rows, or 32 with three planes (the register file cannot hold 64 rows of them).
static int dev_max_smem() {
    return DeviceCaps::current().max_smem_optin;
}

template <int MODE>
bool dispatch_dense(int nt, uint32_t type, const Args& a, int n_out, int T, cudaStream_t s) {
    if (nt == 3 || (nt == 2 && dev_max_smem() <= 49152)) {
        const dim3 grid(static_cast<unsigned>((n_out + kBN - 1) / kBN), static_cast<unsigned>((T + 31) / 32));
        return nt == 3 ? dispatch_type<3, 32, MODE>(type, a, grid, s) : dispatch_type<2, 32, MODE>(type, a, grid, s);
    }
    const dim3 grid(static_cast<unsigned>((n_out + kBN - 1) / kBN), static_cast<unsigned>((T + 63) / 64));
    if (nt == 1) return dispatch_type<1, 64, MODE>(type, a, grid, s);
    if (dispatch_type<2, 64, MODE>(type, a, grid, s)) return true;
    const dim3 grid32(static_cast<unsigned>((n_out + kBN - 1) / kBN), static_cast<unsigned>((T + 31) / 32));
    return dispatch_type<2, 32, MODE>(type, a, grid32, s);
}


template <int NT, int BM, int MODE>
bool dispatch_dn(uint32_t type, const Args& a, int T, int n_out, cudaStream_t s) {
    return dispatch_dn_split(NT, BM, MODE, type, a, T, n_out, s);
}

// row alignment (IQ3_S's window is wide enough), and K a multiple of 256.
bool moe_fast_ok(uint32_t type, const Args& a) {
    if (dev_max_smem() <= 49152) return false;
    if (a.K % 256 != 0 || a.expert_bytes % 16 != 0) return false;
    if (a.eptr && ((reinterpret_cast<uintptr_t>(a.W0) | reinterpret_cast<uintptr_t>(a.W1)) % 16) != 0) return false;
    static const bool ext_frag = std::getenv("LIMBO_MOE_NO_FRAG_EXT") == nullptr;
    if (type == kIQ2_S) return g_sel2_ok;
    if (type == kIQ3_XXS) return ext_frag && g_t2s != nullptr;
    return type == kIQ3_S || type == kQ6_K;
}


bool frag_type(uint32_t type) {
    return type == kIQ3_S || type == kQ6_K || type == kQ4_K || type == kQ5_K || type == kIQ3_XXS || type == kIQ2_XXS || type == kIQ2_XS ||
           type == kQ2_K || type == kQ3_K || type == kQ8_0 || type == kIQ4_XS || (type == kIQ2_S && g_sel2_ok);
}

template <int BM, int MODE, int NBUF, int MT>
bool dispatch_frag(int nt, uint32_t type, const Args& a, dim3 grid, cudaStream_t s) {
    return dispatch_frag_split(BM, MODE, NBUF, MT, nt, type, a, grid, s);
}

template <int BM, int MODE, int NBUF, int MT = 2>
bool dispatch_moe(int nt, uint32_t type, const Args& a, dim3 grid, cudaStream_t s) {
    return dispatch_moe_type_split(nt, BM, MODE, NBUF, MT, type, a, grid, s);
}

// The bytes of a row of n_in elements (n_in need not be a multiple of 256 for the 32- and 64-element block formats:
// Inkling-2's expert down rows are 1,152 wide).
uint64_t row_bytes_of(uint32_t type, int n_in) {
    return n_in % 256 == 0 ? static_cast<uint64_t>(n_in / 256) * sb_bytes(type)
                           : limbo::type_bytes(type, static_cast<uint64_t>(n_in));
}

Args base_args(uint32_t type, const void* W, const int8_t* xq, const float* xs, int xrows, int K, float* y, int ldy,
               int n_out) {
    Args a{};
    a.W0 = static_cast<const uint8_t*>(W);
    a.row_bytes = row_bytes_of(type, K);
    a.xq = xq;
    a.xs = xs;
    a.xterm_stride = static_cast<uint64_t>(xrows) * K;
    a.y = y;
    a.ldy = ldy;
    a.n_out = n_out;
    a.K = K;
    a.tb = Tabs{g_t2s, g_t3s, g_tnl, g_sel2, g_g2xxs, g_g2xs, g_g3xxs, nullptr, g_sgn};
    return a;
}

}  // namespace

bool gemm_init(std::string* err) {
    if (g_t2s) return true;
    std::vector<int8_t> nl(quants::kIq4NlValues, quants::kIq4NlValues + 16);
    cudaError_t e = cudaMalloc(reinterpret_cast<void**>(&g_t2s), sizeof(uint64_t) * 1024);
    if (e == cudaSuccess) e = cudaMalloc(reinterpret_cast<void**>(&g_t3s), sizeof(uint32_t) * 512);
    if (e == cudaSuccess) e = cudaMalloc(reinterpret_cast<void**>(&g_tnl), 16);
    if (e == cudaSuccess) e = cudaMemcpy(g_t2s, quants::kIq2sGrid, sizeof(uint64_t) * 1024, cudaMemcpyHostToDevice);
    if (e == cudaSuccess) e = cudaMemcpy(g_t3s, quants::kIq3sGrid, sizeof(uint32_t) * 512, cudaMemcpyHostToDevice);
    if (e == cudaSuccess) e = cudaMemcpy(g_tnl, nl.data(), 16, cudaMemcpyHostToDevice);
    if (e == cudaSuccess) e = cudaMalloc(reinterpret_cast<void**>(&g_g3xxs), sizeof(uint32_t) * 256);
    if (e == cudaSuccess) e = cudaMalloc(reinterpret_cast<void**>(&g_g2xxs), sizeof(uint64_t) * 256);
    if (e == cudaSuccess) e = cudaMalloc(reinterpret_cast<void**>(&g_g2xs), sizeof(uint64_t) * 512);
    if (e == cudaSuccess) e = cudaMalloc(reinterpret_cast<void**>(&g_sgn), 128);
    if (e == cudaSuccess) e = cudaMemcpy(g_g3xxs, quants::kIq3xxsGrid, sizeof(uint32_t) * 256, cudaMemcpyHostToDevice);
    if (e == cudaSuccess) e = cudaMemcpy(g_g2xxs, quants::kIq2xxsGrid, sizeof(uint64_t) * 256, cudaMemcpyHostToDevice);
    if (e == cudaSuccess) e = cudaMemcpy(g_g2xs, quants::kIq2xsGrid, sizeof(uint64_t) * 512, cudaMemcpyHostToDevice);
    if (e == cudaSuccess) e = cudaMemcpy(g_sgn, quants::kSignsIq2xs, 128, cudaMemcpyHostToDevice);
    // The IQ2_S grid only holds the byte values 8, 25 and 43: an entry is 8 codes of 0/1/2, i.e. a byte-permute
    // selector (one nibble per output byte) into the bytes {8, 25, 43} of a constant. Two selectors (elements
    // 0-3 and 4-7) per entry, 4 KB for the whole grid instead of 8.
    if (e == cudaSuccess) {
        std::vector<uint32_t> sel(1024);
        g_sel2_ok = true;
        for (int i = 0; i < 1024; ++i) {
            uint32_t lo = 0, hi = 0;
            for (int k = 0; k < 8; ++k) {
                const uint32_t v = static_cast<uint32_t>((quants::kIq2sGrid[i] >> (8 * k)) & 0xff);
                const uint32_t code = v == 8 ? 0u : v == 25 ? 1u : v == 43 ? 2u : 3u;
                if (code == 3u) g_sel2_ok = false;
                (k < 4 ? lo : hi) |= code << (4 * (k & 3));
            }
            sel[static_cast<size_t>(i)] = lo | (hi << 16);
        }
        e = cudaMalloc(reinterpret_cast<void**>(&g_sel2), sizeof(uint32_t) * 1024);
        if (e == cudaSuccess) e = cudaMemcpy(g_sel2, sel.data(), sizeof(uint32_t) * 1024, cudaMemcpyHostToDevice);
    }
    if (e != cudaSuccess) {
        if (err) *err = std::string("gemm_init: ") + cudaGetErrorString(e);
        return false;
    }
    return ext_init_a(err) && ext_init_b(err) && ext_init_c(err);
}

// The int8 path: F16, the formats of dispatch_type and the extension groups (not BF16, F32: the callers fall back to the GEMV).
bool gemm_supported(uint32_t type) {
    if (!DeviceCaps::current().ptx_mma_is_safe()) return false;
    return type == static_cast<uint32_t>(Type::F16) || type == kQ8_0 || type == kQ6_K || type == kIQ2_S || type == kIQ3_S ||
           type == kIQ4_XS || mmq::ext_group(type) != 0;
}

namespace {

// One block of 32 values of one row, quantised by one warp (lane = position in the block): the block's amplitude as an
// integer of R levels, split into nt balanced base-128 digits (digit nt-1 in [-64, 63], the others likewise, digit 0 in
// [-127, 127]); nt = 1 is Q8_1. q is [nt][rows][K], sc is [rows][K/32].
template <int NT>
__device__ __forceinline__ void quant_block(float v, int lane, int64_t row, int b, int rows, int K, int8_t* q, float* sc,
                                            float* sums = nullptr) {
    constexpr float R = NT == 1 ? 127.0f : NT == 2 ? 16192.0f : 2000000.0f;
    const int nb = K / 32;
    float amax = fabsf(v);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    if constexpr (NT == 1) {
        // Q8_1: d = amax / 127, q = round(x * (127 / amax)) with ties away from zero (roundf), the scale kept in
        // fp32, as the int8 tensor-core path of llama.cpp lays it out (one scale per 32 values).
        int qi = 0;
        if (amax > 0.f) qi = static_cast<int>(roundf(v * __fdiv_rn(127.0f, amax)));
        q[row * K + b * 32 + lane] = static_cast<int8_t>(qi);
        const float sx = amax > 0.f ? __fdiv_rn(amax, 127.0f) : 0.f;
        if (lane == 0) sc[row * nb + b] = sx;
        if (sums) {
            int s16 = qi;
#pragma unroll
            for (int o = 8; o > 0; o >>= 1) s16 += __shfl_xor_sync(0xffffffffu, s16, o);
            if ((lane & 15) == 0) sums[row * (K / 16) + b * 2 + (lane >> 4)] = sx * static_cast<float>(s16);
        }
        return;
    }
    int X = 0;
    if (amax > 0.f) X = __float2int_rn(v * __fdiv_rn(R, amax));
    int8_t dig[NT];
    int rem = X;
#pragma unroll
    for (int t = NT - 1; t >= 1; --t) {
        const int d = ((rem + 64) & 127) - 64;
        dig[t] = static_cast<int8_t>(d);
        rem = (rem - d) >> 7;
    }
    dig[0] = static_cast<int8_t>(rem);
#pragma unroll
    for (int t = 0; t < NT; ++t) q[(static_cast<int64_t>(t) * rows + row) * K + b * 32 + lane] = dig[t];
    const float sx = amax > 0.f ? __fdiv_rn(amax, R) : 0.f;
    if (lane == 0) sc[row * nb + b] = sx;
    if (sums) {
        int s16 = X;
#pragma unroll
        for (int o = 8; o > 0; o >>= 1) s16 += __shfl_xor_sync(0xffffffffu, s16, o);
        if ((lane & 15) == 0) sums[row * (K / 16) + b * 2 + (lane >> 4)] = sx * static_cast<float>(s16);
    }
}

// One warp per (row, block of 32).
template <int NT>
__global__ void act_quant_kernel(const float* x, int64_t x_stride, int rows, int K, int8_t* q, float* sc, float* sums) {
    const int nb = K / 32;
    const int64_t gw = static_cast<int64_t>(blockIdx.x) * 8 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (gw >= static_cast<int64_t>(rows) * nb) return;
    const int64_t row = gw / nb;
    const int b = static_cast<int>(gw % nb);
    quant_block<NT>(x[row * x_stride + b * 32 + lane], lane, row, b, rows, K, q, sc, sums);
}

// Fused silu(g) * u + act_quant in one pass: eliminates ops::swiglu launch and f.h global round-trip.
template <int NT>
__global__ void swiglu_act_quant_kernel(const float* __restrict__ g, const float* __restrict__ u,
                                        int64_t stride, int rows, int K, int8_t* q, float* sc, float* sums) {
    const int nb = K / 32;
    const int64_t gw = static_cast<int64_t>(blockIdx.x) * 8 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (gw >= static_cast<int64_t>(rows) * nb) return;
    const int64_t row = gw / nb;
    const int b = static_cast<int>(gw % nb);
    const int64_t idx = row * stride + b * 32 + lane;
    const float gv = g[idx];
    const float v = (gv / (1.0f + expf(-gv))) * u[idx];
    quant_block<NT>(v, lane, row, b, rows, K, q, sc, sums);
}

// rmsnorm_rows_kernel (ops_rows.cu) and the quantiser of its output in one pass: one block of 256 threads per row, the
// sum of squares in double over the same element order, y written as the norm does, and a warp quantises each block
// of 32 of y straight from the registers. Same values as the two kernels, one launch and one pass less.
template <int NT>
__global__ void __launch_bounds__(256) rmsnorm_quant_kernel(const float* x, const float* w, float* y, int n, float eps, int rows,
                                                            int8_t* q, float* sc) {
    __shared__ double sm[32];
    const float* xr = x + static_cast<int64_t>(blockIdx.x) * n;
    float* yr = y + static_cast<int64_t>(blockIdx.x) * n;
    double ss = 0;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const double v = xr[i];
        ss += v * v;
    }
    ss = ops::block_sum(ss, sm);
    __shared__ float s_inv;
    if (threadIdx.x == 0) s_inv = static_cast<float>(1.0 / sqrt(ss / n + static_cast<double>(eps)));
    __syncthreads();
    const float inv = s_inv;
    for (int i = threadIdx.x, k = 0; i < n; i += blockDim.x, ++k) {
        const float v = xr[i] * inv * w[i];
        yr[i] = v;
        quant_block<NT>(v, threadIdx.x & 31, blockIdx.x, (i >> 5), rows, n, q, sc);
    }
}

}  // namespace

bool act_quant_sums(const float* x, int rows, int K, int nt, int8_t* q, float* sc, float* sums, cudaStream_t s) {
    if (rows <= 0 || K % 128 != 0) return false;
    const int64_t warps = static_cast<int64_t>(rows) * (K / 32);
    const unsigned grid = static_cast<unsigned>((warps + 7) / 8);
    switch (nt) {
        case 1: act_quant_kernel<1><<<grid, 256, 0, s>>>(x, K, rows, K, q, sc, sums); break;
        case 2: act_quant_kernel<2><<<grid, 256, 0, s>>>(x, K, rows, K, q, sc, sums); break;
        case 3: act_quant_kernel<3><<<grid, 256, 0, s>>>(x, K, rows, K, q, sc, sums); break;
        default: return false;
    }
    return cudaGetLastError() == cudaSuccess;
}

bool act_quant(const float* x, int rows, int K, int nt, int8_t* q, float* sc, cudaStream_t s) {
    return act_quant_sums(x, rows, K, nt, q, sc, nullptr, s);
}

bool gemm_needs_sums(uint32_t type) {
    return type == static_cast<uint32_t>(Type::Q4_K) || type == static_cast<uint32_t>(Type::Q5_K) || type == static_cast<uint32_t>(Type::Q2_K);
}

bool rmsnorm_quant(const float* x, const float* w, float* y, int rows, int n, float eps, int nt, int8_t* q, float* sc,
                   cudaStream_t s) {
    if (rows <= 0 || n % 256 != 0) return false;
    const unsigned grid = static_cast<unsigned>(rows);
    switch (nt) {
        case 1: rmsnorm_quant_kernel<1><<<grid, 256, 0, s>>>(x, w, y, n, eps, rows, q, sc); break;
        case 2: rmsnorm_quant_kernel<2><<<grid, 256, 0, s>>>(x, w, y, n, eps, rows, q, sc); break;
        case 3: rmsnorm_quant_kernel<3><<<grid, 256, 0, s>>>(x, w, y, n, eps, rows, q, sc); break;
        default: return false;
    }
    return cudaGetLastError() == cudaSuccess;
}

namespace {
// One launch of an extension format's kernel (gemm_ext_*.cu).
bool ext_launch(uint32_t type, const Args& a, int nt, int bm, int mode, dim3 grid, cudaStream_t s) {
    switch (mmq::ext_group(type)) {
        case 1: return ext_launch_a(type, a, nt, bm, mode, grid, s);
        case 2: return ext_launch_b(type, a, nt, bm, mode, grid, s);
        case 3: return ext_launch_c(type, a, nt, bm, mode, grid, s);
        default: return false;
    }
}
}  // namespace

// ---- decode products through the fragment-direct kernel: one weight decode serves 16 rows, int8 activation planes -------
// The path depends on format, width and stream only, never on the row count: a step and every window share the bits.
namespace {

__global__ void ksplit_reduce_kernel(const float* __restrict__ part, int S, int T, int n_out, float* __restrict__ y, int ldy, bool accumulate) {
    const int64_t n = static_cast<int64_t>(T) * n_out;
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = part[i];
    for (int z = 1; z < S; ++z) v += part[static_cast<int64_t>(z) * n + i];
    float* yp = (T == 1) ? (y + i) : (y + (i / n_out) * ldy + i % n_out);
    *yp = accumulate ? *yp + v : v;
}

__global__ void ksplit_reduce_f4_kernel(const float4* __restrict__ part, int S, int T, int n_out4, float4* __restrict__ y, int ldy4, bool accumulate) {
    const int64_t n4 = static_cast<int64_t>(T) * n_out4;
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n4) return;
    float4 v = part[i];
    for (int z = 1; z < S; ++z) {
        const float4 p = part[static_cast<int64_t>(z) * n4 + i];
        v.x += p.x;
        v.y += p.y;
        v.z += p.z;
        v.w += p.w;
    }
    float4* yp = (T == 1) ? (y + i) : (y + (i / n_out4) * ldy4 + i % n_out4);
    if (accumulate) {
        const float4 cur = *yp;
        *yp = make_float4(cur.x + v.x, cur.y + v.y, cur.z + v.z, cur.w + v.w);
    } else {
        *yp = v;
    }
}

static inline void launch_ksplit_reduce(const float* part, int S, int C, int n_out, float* y, int y_stride, bool accumulate, cudaStream_t s) {
    if ((n_out & 3) == 0 && (y_stride & 3) == 0 && (reinterpret_cast<uintptr_t>(y) & 15u) == 0) {
        const int n_out4 = n_out >> 2, ldy4 = y_stride >> 2;
        const int64_t n4 = static_cast<int64_t>(C) * n_out4;
        ksplit_reduce_f4_kernel<<<static_cast<unsigned>((n4 + 255) / 256), 256, 0, s>>>(
            reinterpret_cast<const float4*>(part), S, C, n_out4, reinterpret_cast<float4*>(y), ldy4, accumulate);
        return;
    }
    const int64_t n = static_cast<int64_t>(C) * n_out;
    ksplit_reduce_kernel<<<static_cast<unsigned>((n + 255) / 256), 256, 0, s>>>(part, S, C, n_out, y, y_stride, accumulate);
}

int env_int(const char* k, int d) {
    const char* v = std::getenv(k);
    return v && *v ? std::atoi(v) : d;
}
// LIMBO_FRAG=0: FP32 kernels only; LIMBO_FRAG_NT: activation planes (1..3)
const int g_frag_on = env_int("LIMBO_FRAG", 1);
const int g_frag_min_c = std::max(1, env_int("LIMBO_FRAG_MIN_C", 1));
const bool g_pf_frag = env_int("LIMBO_PF_FRAG", 1) != 0;   // prefill products on the fragment kernel
const int g_frag_nt = std::min(3, std::max(1, env_int("LIMBO_FRAG_NT", 2)));
const int g_frag_blocks = env_int("LIMBO_FRAG_BLOCKS", 272);   // blocks a product aims for before K is cut
constexpr int kFragMaxIn = 32768;                              // widest input (the DFlash2 fc: 25,600)
constexpr int kFragMaxCols = 16;
constexpr size_t kFragPart = size_t(1) << 20;                  // floats of K-slice sums

// a stream's scratch, made before any graph capture
struct FragScratch {
    cudaStream_t s = nullptr;
    int8_t* xq = nullptr;   // [3][16][kFragMaxIn]
    float* xs = nullptr;    // [16][kFragMaxIn / 32]
    float* xsum = nullptr;  // [16][kFragMaxIn / 16]: the formats with a minimum
    float* part = nullptr;  // [kFragPart]
    float* h = nullptr;     // [kFragMaxIn]: gemv_swiglu's silu(g) * u
    bool wide = false;      // only matrices of >= 4096 inputs or outputs
    int aq_depth = 0;       // ref-counted scoped opt-in cache (safe to nest; safe during graph capture)
    const float* aq_x = nullptr;
    int aq_xs = 0, aq_C = 0, aq_n_in = 0, aq_nt = 0;
    bool aq_sum = false;
};

// 16-row tiles, one stage buffer, 4 warps of 32 weight rows (the fastest of the four forms measured)
template <int MODE>
bool dispatch_window(int nt, uint32_t type, const Args& a, dim3 grid, cudaStream_t s) {
    static const bool win_mt2 = std::getenv("LIMBO_WIN_MT2") != nullptr;
    return win_mt2 ? dispatch_frag<16, MODE, 1, 2>(nt, type, a, grid, s) : dispatch_frag<16, MODE, 1, 1>(nt, type, a, grid, s);
}
std::mutex g_frag_mu;
std::deque<FragScratch> g_frag;  // deque: push_back never invalidates pointers cached in frag_aq_scope()
std::atomic<uint64_t> g_frag_gen{1};

}  // namespace

void frag_aq_scope(cudaStream_t s, bool on) {
    thread_local uint64_t tl_gen = 0;
    thread_local cudaStream_t tl_s = nullptr;
    thread_local FragScratch* tl_p = nullptr;
    const uint64_t gen = g_frag_gen.load(std::memory_order_acquire);
    FragScratch* g = (tl_gen == gen && tl_s == s) ? tl_p : nullptr;
    if (!g) {
        std::lock_guard<std::mutex> lk(g_frag_mu);
        for (FragScratch& e : g_frag) {
            if (e.s == s) { g = &e; break; }
        }
        tl_gen = g_frag_gen.load(std::memory_order_relaxed);
        tl_s = s;
        tl_p = g;
    }
    if (!g) return;
    if (on) {
        if (g->aq_depth++ == 0) g->aq_x = nullptr;
    } else {
        if (g->aq_depth > 0 && --g->aq_depth == 0) g->aq_x = nullptr;
    }
}

bool frag_reserve(cudaStream_t s, std::string* err, bool wide_only) {
    if (g_frag_on <= 0 || dev_max_smem() <= 49152) return true;
    std::lock_guard<std::mutex> lk(g_frag_mu);
    for (const FragScratch& f : g_frag)
        if (f.s == s) return true;
    FragScratch f;
    f.s = s;
    f.wide = wide_only;
    if (cudaMalloc(&f.xq, size_t(3) * kFragMaxCols * kFragMaxIn) != cudaSuccess ||
        cudaMalloc(&f.xs, size_t(kFragMaxCols) * (kFragMaxIn / 32) * 4) != cudaSuccess ||
        cudaMalloc(&f.xsum, size_t(kFragMaxCols) * (kFragMaxIn / 16) * 4) != cudaSuccess || cudaMalloc(&f.part, kFragPart * 4) != cudaSuccess ||
        cudaMalloc(&f.h, size_t(kFragMaxIn) * 4) != cudaSuccess) {
        cudaGetLastError();
        if (f.xq) cudaFree(f.xq);
        if (f.xs) cudaFree(f.xs);
        if (f.xsum) cudaFree(f.xsum);
        if (f.part) cudaFree(f.part);
        if (f.h) cudaFree(f.h);
        if (err) *err = "out of device memory for the window scratch";
        return false;
    }
    g_frag.push_back(f);
    g_frag_gen.fetch_add(1, std::memory_order_release);
    return true;
}

void frag_release(cudaStream_t s) {
    std::lock_guard<std::mutex> lk(g_frag_mu);
    for (size_t i = 0; i < g_frag.size(); ++i)
        if (g_frag[i].s == s) {
            cudaStreamSynchronize(s);
            cudaFree(g_frag[i].xq);
            cudaFree(g_frag[i].xs);
            cudaFree(g_frag[i].xsum);
            cudaFree(g_frag[i].part);
            cudaFree(g_frag[i].h);
            g_frag.erase(g_frag.begin() + static_cast<std::ptrdiff_t>(i));
            g_frag_gen.fetch_add(1, std::memory_order_release);
            return;
        }
}

namespace {
bool frag_scratch(uint32_t type, int n_in, int n_out, cudaStream_t s, FragScratch* out) {
    // n_in <= 0 is not a shape the window has: frag_cols derives its slice count from n_in / 256 and that count is a
    // divisor, and a zero length would also launch a zero-sized grid. Every caller in gemv.cu checks its operands
    // before it gets here; this is the second lock, so the fragment path can never be the one that divides by zero.
    if (g_frag_on <= 0 || n_in <= 0 || n_in % 256 != 0 || n_in > kFragMaxIn || !g_t2s) return false;
    if (!frag_type(type)) return false;
    std::lock_guard<std::mutex> lk(g_frag_mu);
    for (const FragScratch& e : g_frag)   // (the legacy default stream is a null handle: found or not is its own answer)
        if (e.s == s) {
            if (e.wide && n_in < 4096 && n_out < 4096) return false;   // by shape alone: a row has the same bits at any width
            if (out) *out = e;
            return true;
        }
    return false;   // a stream without scratch keeps the FP32 kernels
}
}  // namespace

bool frag_takes(uint32_t type, int n_in, int n_out, cudaStream_t s) { return frag_scratch(type, n_in, n_out, s, nullptr); }

bool frag_swiglu(uint32_t type, const void* W, const float* g, const float* u, float* y, int n_out, int n_in, bool accumulate,
                 cudaStream_t s) {
    FragScratch f;
    if (n_out <= 0 || !frag_scratch(type, n_in, n_out, s, &f)) return false;
    const int nt = g_frag_nt;
    Args a = base_args(type, W, f.xq, f.xs, 1, n_in, y, n_out, n_out);
    a.T = 1;
    float* xsum = gemm_needs_sums(type) ? f.xsum : nullptr;
    a.xsum = xsum;
    const int rb = (n_out + kBN - 1) / kBN, nst = n_in / 256;
    int S = std::max(1, std::min(nst / 4, (g_frag_blocks + rb - 1) / rb));
    S = static_cast<int>(std::max<int64_t>(1, std::min<int64_t>(S, static_cast<int64_t>(kFragPart / (size_t(kFragMaxCols) * n_out)))));
    S = (nst + (nst + S - 1) / S - 1) / ((nst + S - 1) / S);
    const int64_t warps = n_in / 32;
    switch (nt) {
        case 1: swiglu_act_quant_kernel<1><<<static_cast<unsigned>((warps + 7) / 8), 256, 0, s>>>(g, u, n_in, 1, n_in, f.xq, f.xs, xsum); break;
        case 2: swiglu_act_quant_kernel<2><<<static_cast<unsigned>((warps + 7) / 8), 256, 0, s>>>(g, u, n_in, 1, n_in, f.xq, f.xs, xsum); break;
        default: swiglu_act_quant_kernel<3><<<static_cast<unsigned>((warps + 7) / 8), 256, 0, s>>>(g, u, n_in, 1, n_in, f.xq, f.xs, xsum); break;
    }
    if (f.aq_depth > 0 && f.aq_x != nullptr) {
        std::lock_guard<std::mutex> lk(g_frag_mu);
        for (FragScratch& e : g_frag) {
            if (e.s == s) {
                e.aq_x = nullptr;
                break;
            }
        }
    }
    a.ksplit = S;
    a.part = S > 1 ? f.part : nullptr;
    if (S > 1) a.ldy = n_out;
    const dim3 grid(static_cast<unsigned>(rb), 1, static_cast<unsigned>(S));
    const bool acc = accumulate && S == 1;
    if (!(acc ? dispatch_window<kAcc>(nt, type, a, grid, s) : dispatch_window<kStore>(nt, type, a, grid, s))) return false;
    if (S == 1) return true;
    launch_ksplit_reduce(f.part, S, 1, n_out, y, n_out, accumulate, s);
    return cudaGetLastError() == cudaSuccess;
}

bool frag_cols(uint32_t type, const void* W, const float* x, int x_stride, float* y, int y_stride, int n_out, int n_in, int C,
               bool accumulate, cudaStream_t s) {
    if (C < g_frag_min_c || C > kFragMaxCols || n_out <= 0 || n_in <= 0) return false;
    FragScratch f;
    if (!frag_scratch(type, n_in, n_out, s, &f)) return false;
    const int nt = g_frag_nt;
    Args a = base_args(type, W, f.xq, f.xs, C, n_in, y, y_stride, n_out);
    a.T = C;
    float* xsum = gemm_needs_sums(type) ? f.xsum : nullptr;
    a.xsum = xsum;
    // from the shape alone, never from C: a column's sums are the same in every window
    const int rb = (n_out + kBN - 1) / kBN, nst = n_in / 256;
    // nst >= 1 here: frag_scratch admits n_in > 0 and n_in % 256 == 0, so the divisor below is never zero
    int S = std::max(1, std::min(nst / 4, (g_frag_blocks + rb - 1) / rb));
    S = static_cast<int>(std::max<int64_t>(1, std::min<int64_t>(S, static_cast<int64_t>(kFragPart / (size_t(kFragMaxCols) * n_out)))));
    S = (nst + (nst + S - 1) / S - 1) / ((nst + S - 1) / S);   // no empty slices
    const bool need_sum = xsum != nullptr;
    bool aq_hit = false;
    if (f.aq_depth > 0) {
        aq_hit = (f.aq_x == x && f.aq_xs == x_stride && f.aq_C == C && f.aq_n_in == n_in && f.aq_nt == nt && (!need_sum || f.aq_sum));
    }
    if (!aq_hit) {
        const int64_t warps = static_cast<int64_t>(C) * (n_in / 32);
        switch (nt) {
            case 1: act_quant_kernel<1><<<static_cast<unsigned>((warps + 7) / 8), 256, 0, s>>>(x, x_stride, C, n_in, f.xq, f.xs, xsum); break;
            case 2: act_quant_kernel<2><<<static_cast<unsigned>((warps + 7) / 8), 256, 0, s>>>(x, x_stride, C, n_in, f.xq, f.xs, xsum); break;
            default: act_quant_kernel<3><<<static_cast<unsigned>((warps + 7) / 8), 256, 0, s>>>(x, x_stride, C, n_in, f.xq, f.xs, xsum); break;
        }
        if (f.aq_depth > 0) {
            std::lock_guard<std::mutex> lk(g_frag_mu);
            for (FragScratch& g : g_frag) {
                if (g.s == s) {
                    g.aq_x = x;
                    g.aq_xs = x_stride;
                    g.aq_C = C;
                    g.aq_n_in = n_in;
                    g.aq_nt = nt;
                    g.aq_sum = need_sum;
                    break;
                }
            }
        }
    }
    a.ksplit = S;
    a.part = S > 1 ? f.part : nullptr;
    if (S > 1) a.ldy = n_out;
    const dim3 grid(static_cast<unsigned>(rb), 1, static_cast<unsigned>(S));
    const bool acc = accumulate && S == 1;
    if (!(acc ? dispatch_window<kAcc>(nt, type, a, grid, s) : dispatch_window<kStore>(nt, type, a, grid, s))) return false;
    if (S == 1) return true;
    launch_ksplit_reduce(f.part, S, C, n_out, y, y_stride, accumulate, s);
    return cudaGetLastError() == cudaSuccess;
}

bool gemm(uint32_t type, const void* W, const int8_t* xq, const float* xs, int nt, int T, float* y, int n_out,
          int n_in, bool accumulate, cudaStream_t s, const float* xsum) {
    if (!gemm_supported(type) || n_in % kBK != 0 || n_out <= 0 || T <= 0 || !g_t2s) return false;
    if (type == static_cast<uint32_t>(Type::F16)) return gemm_f16(W, xq, xs, nt, T, y, n_out, n_in, accumulate, s);
    Args a = base_args(type, W, xq, xs, T, n_in, y, n_out, n_out);
    a.T = T;
    a.xsum = xsum;
    if (nt < 1 || nt > 3) return false;
    // the fragment kernel for the formats it decodes (IQ3_S at 1024 rows: 1.7x the shared-tile kernel)
    if (n_in % 256 == 0 && g_pf_frag && dev_max_smem() > 49152 && frag_type(type) && (!gemm_needs_sums(type) || xsum)) {
        const int bm = nt == 3 ? 32 : 64;
        const dim3 grid(static_cast<unsigned>((n_out + kBN - 1) / kBN), static_cast<unsigned>((T + bm - 1) / bm));
        bool ok = false;
        if (nt == 1) {
            static const bool d_mt2 = std::getenv("LIMBO_FRAG_DENSE_MT2") != nullptr;
            if (d_mt2) ok = accumulate ? dispatch_frag<64, kAcc, 1, 2>(nt, type, a, grid, s) : dispatch_frag<64, kStore, 1, 2>(nt, type, a, grid, s);
            else ok = accumulate ? dispatch_frag<64, kAcc, 1, 1>(nt, type, a, grid, s) : dispatch_frag<64, kStore, 1, 1>(nt, type, a, grid, s);
        }
        else if (nt == 2) ok = accumulate ? dispatch_dn<2, 64, kAcc>(type, a, T, n_out, s) : dispatch_dn<2, 64, kStore>(type, a, T, n_out, s);
        else ok = accumulate ? dispatch_dn<3, 32, kAcc>(type, a, T, n_out, s) : dispatch_dn<3, 32, kStore>(type, a, T, n_out, s);
        if (ok) return true;
    }
    if (mmq::ext_group(type)) {
        if (gemm_needs_sums(type) && !xsum) return false;
        const int bm = (nt == 3 || (nt == 2 && dev_max_smem() <= 49152)) ? 32 : 64;
        const dim3 grid(static_cast<unsigned>((n_out + kBN - 1) / kBN), static_cast<unsigned>((T + bm - 1) / bm));
        return ext_launch(type, a, nt, bm, accumulate ? kAcc : kStore, grid, s);
    }
    return accumulate ? dispatch_dense<kAcc>(nt, type, a, n_out, T, s) : dispatch_dense<kStore>(nt, type, a, n_out, T, s);
}

namespace {

constexpr int kMoeSmallMax = kMoeBmBig;  // an expert with up to this many pairs is cut into tiles of kMoeBmSmall
// (a threshold of 16 or 24 instead measured the same within 3 percent at 512 and 2048 tokens)

// One block: counts the pairs per expert, scans, places each pair, cuts the tiles.
__global__ void moe_build_kernel(const int32_t* ids, int T, int n_expert, int n_used, MoeLists L) {
    __shared__ int s_cnt[1024], s_start[1025], s_cur[1024], s_t0[1025], s_t1[1025];
    const int tid = threadIdx.x, total = T * n_used;
    for (int e = tid; e < n_expert; e += blockDim.x) {
        s_cnt[e] = 0;
        s_cur[e] = 0;
    }
    __syncthreads();
    for (int p = tid; p < total; p += blockDim.x) {
        const int e = ids[p];
        if (e >= 0 && e < n_expert) atomicAdd(&s_cnt[e], 1);
    }
    __syncthreads();
    if (tid == 0) {
        int acc = 0, t0 = 0, t1 = 0;
        for (int e = 0; e < n_expert; ++e) {
            s_start[e] = acc;
            s_t0[e] = t0;
            s_t1[e] = t1;
            acc += s_cnt[e];
            if (s_cnt[e] <= kMoeSmallMax) t0 += (s_cnt[e] + kMoeBmSmall - 1) / kMoeBmSmall;
            else t1 += (s_cnt[e] + L.big_bm - 1) / L.big_bm;
        }
        s_start[n_expert] = acc;
        L.n_tiles[0] = t0;
        L.n_tiles[1] = t1;
    }
    __syncthreads();
    for (int e = tid; e < n_expert; e += blockDim.x) {
        L.cnt[e] = s_cnt[e];
        L.start[e] = s_start[e];
    }
    if (tid == 0) L.start[n_expert] = s_start[n_expert];
    for (int p = tid; p < total; p += blockDim.x) {
        const int e = ids[p];
        if (e < 0 || e >= n_expert) { L.pos_of[p] = -1; continue; }
        const int pos = s_start[e] + atomicAdd(&s_cur[e], 1);
        L.list_tok[pos] = p / n_used;
        L.pos_of[p] = pos;
    }
    for (int e = tid; e < n_expert; e += blockDim.x) {
        const int c = s_cnt[e];
        if (c == 0) continue;
        if (c <= kMoeSmallMax) {
            for (int m = 0; m * kMoeBmSmall < c; ++m)
                L.tiles_small[s_t0[e] + m] = make_int4(e, s_start[e] + m * kMoeBmSmall, min(kMoeBmSmall, c - m * kMoeBmSmall), 0);
        } else {
            const int bb = L.big_bm;
            for (int m = 0; m * bb < c; ++m)
                L.tiles_big[s_t1[e] + m] = make_int4(e, s_start[e] + m * bb, min(bb, c - m * bb), 0);
        }
    }
}

}  // namespace

bool moe_bm64_ok(uint32_t type, int K, uint64_t expert_bytes) {
    if (!gemm_supported(type) || K % kBK != 0 || !g_t2s) return false;
    const size_t max_smem = size_t(dev_max_smem());
    // ext_group formats (Q4_K/Q5_K/Q2_K etc.) require ~49,920 B at NT=2, BM=64 -> exceed sm_61 48 KB.
    if (mmq::ext_group(type)) return max_smem > kDefaultBlockSmemBytes;
    Args a = base_args(type, nullptr, nullptr, nullptr, 1, K, nullptr, 1, 1);
    a.expert_bytes = expert_bytes;
    if (!moe_fast_ok(type, a)) return false;
    if (type == kQ6_K) return moe_total_smem_bytes<kQ6_K, 2, 64, kStore, 1>() <= max_smem;
    if (type == kIQ3_S) return moe_total_smem_bytes<kIQ3_S, 2, 64, kStore, 1>() <= max_smem;
    if (type == kIQ2_S) return moe_total_smem_bytes<kIQ2_S, 2, 64, kStore, 1>() <= max_smem;
    return true;
}

bool moe_build(const int32_t* ids, int T, int n_expert, int n_used, const MoeLists& L, cudaStream_t s) {
    if (n_expert <= 0 || n_expert > 1024 || n_used <= 0 || T <= 0 || (L.big_bm != kMoeBmBig && L.big_bm != 64)) return false;
    moe_build_kernel<<<1, 1024, 0, s>>>(ids, T, n_expert, n_used, L);
    return cudaGetLastError() == cudaSuccess;
}

bool moe_gate_up(uint32_t type, const void* Wg, const void* Wu, uint64_t expert_bytes, const int8_t* xq,
                 const float* xs, int nt, int T, int n_pairs, const MoeLists& L, int n_expert, float* h, int n_ff,
                 int K, cudaStream_t s, const float* xsum, const float* g_scale, const float* u_scale) {
    if (!gemm_supported(type) || K % kBK != 0 || n_ff % 64 != 0 || !g_t2s) return false;
    Args a = base_args(type, Wg, xq, xs, T, K, h, n_ff, n_ff);
    a.W1 = static_cast<const uint8_t*>(Wu);
    a.expert_bytes = expert_bytes;
    a.eptr = L.eptr;
    a.xrow_list = L.list_tok;
    a.xsum = xsum;
    a.g_scale = g_scale;
    a.u_scale = u_scale;
    const dim3 gs(static_cast<unsigned>(n_ff / 64), static_cast<unsigned>(moe_max_tiles_small(n_expert)));
    const dim3 gb(static_cast<unsigned>(n_ff / 64), static_cast<unsigned>(moe_max_tiles_big(n_pairs, n_expert)));
    if (nt <= 2 && moe_fast_ok(type, a) && mmq::ext_group(type)) {
        a.tiles = L.tiles_small;
        a.n_tiles = L.n_tiles;
        if (!dispatch_moe<kMoeBmSmall, kGateUp, 1>(nt, type, a, gs, s)) return false;
        a.tiles = L.tiles_big;
        a.n_tiles = L.n_tiles + 1;
        return L.big_bm == 64 ? dispatch_moe<64, kGateUp, 1>(nt, type, a, gb, s) : dispatch_moe<kMoeBmBig, kGateUp, 1>(nt, type, a, gb, s);
    }
    if (mmq::ext_group(type)) {
        if (gemm_needs_sums(type) && !xsum) return false;
        a.tiles = L.tiles_small;
        a.n_tiles = L.n_tiles;
        if (!ext_launch(type, a, nt, kMoeBmSmall, kGateUp, gs, s)) return false;
        a.tiles = L.tiles_big;
        a.n_tiles = L.n_tiles + 1;
        return ext_launch(type, a, nt, L.big_bm, kGateUp, gb, s);
    }
    if (moe_fast_ok(type, a) && L.big_bm == 64) {
        a.tiles = L.tiles_small;
        a.n_tiles = L.n_tiles;
        if (dispatch_moe<kMoeBmSmall, kGateUp, 1>(nt, type, a, gs, s)) {
            a.tiles = L.tiles_big;
            a.n_tiles = L.n_tiles + 1;
            if (dispatch_moe<64, kGateUp, 1>(nt, type, a, gb, s)) return true;
        }
    } else if (moe_fast_ok(type, a)) {
        a.tiles = L.tiles_small;
        a.n_tiles = L.n_tiles;
        if (dispatch_moe<kMoeBmSmall, kGateUp, 1>(nt, type, a, gs, s)) {
            a.tiles = L.tiles_big;
            a.n_tiles = L.n_tiles + 1;
            if (dispatch_moe<kMoeBmBig, kGateUp, 1>(nt, type, a, gb, s)) return true;
        }
    }
    // the generic kernel handles any tile size: one pass over the big class' tiles of 16 would need a third list,
    // so this path is reserved for the 16-wide small class and 32-wide big class through the same kernel
    a.tiles = L.tiles_small;
    a.n_tiles = L.n_tiles;
    if (!dispatch<kMoeBmSmall, kGateUp>(nt, type, a, gs, s)) return false;
    a.tiles = L.tiles_big;
    a.n_tiles = L.n_tiles + 1;
    if (L.big_bm != kMoeBmBig) return false;
    return dispatch<kMoeBmBig, kGateUp>(nt, type, a, gb, s);
}

bool moe_down(uint32_t type, const void* Wd, uint64_t expert_bytes, const int8_t* hq, const float* hs, int nt,
              int n_pairs, const MoeLists& L, int n_expert, float* dn, int n_out, int K, cudaStream_t s,
              const float* hsum, const float* d_scale) {
    if (!gemm_supported(type) || K % kBK != 0 || !g_t2s) return false;
    Args a = base_args(type, Wd, hq, hs, n_pairs, K, dn, n_out, n_out);
    a.xsum = hsum;
    a.expert_bytes = expert_bytes;
    a.eptr = L.eptr;
    a.d_scale = d_scale;
    const dim3 gs(static_cast<unsigned>((n_out + kBN - 1) / kBN), static_cast<unsigned>(moe_max_tiles_small(n_expert)));
    const dim3 gb(static_cast<unsigned>((n_out + kBN - 1) / kBN), static_cast<unsigned>(moe_max_tiles_big(n_pairs, n_expert)));
    if (nt <= 2 && moe_fast_ok(type, a) && mmq::ext_group(type)) {
        a.tiles = L.tiles_small;
        a.n_tiles = L.n_tiles;
        if (!dispatch_moe<kMoeBmSmall, kStore, 1>(nt, type, a, gs, s)) return false;
        a.tiles = L.tiles_big;
        a.n_tiles = L.n_tiles + 1;
        return L.big_bm == 64 ? dispatch_moe<64, kStore, 1>(nt, type, a, gb, s) : dispatch_moe<kMoeBmBig, kStore, 1>(nt, type, a, gb, s);
    }
    if (mmq::ext_group(type)) {
        if (gemm_needs_sums(type) && !hsum) return false;
        a.tiles = L.tiles_small;
        a.n_tiles = L.n_tiles;
        if (!ext_launch(type, a, nt, kMoeBmSmall, kStore, gs, s)) return false;
        a.tiles = L.tiles_big;
        a.n_tiles = L.n_tiles + 1;
        return ext_launch(type, a, nt, L.big_bm, kStore, gb, s);
    }
    if (moe_fast_ok(type, a) && L.big_bm == 64) {
        a.tiles = L.tiles_small;
        a.n_tiles = L.n_tiles;
        if (dispatch_moe<kMoeBmSmall, kStore, 1>(nt, type, a, gs, s)) {
            a.tiles = L.tiles_big;
            a.n_tiles = L.n_tiles + 1;
            if (dispatch_moe<64, kStore, 1>(nt, type, a, gb, s)) return true;
        }
    } else if (moe_fast_ok(type, a)) {
        a.tiles = L.tiles_small;
        a.n_tiles = L.n_tiles;
        if (dispatch_moe<kMoeBmSmall, kStore, 1>(nt, type, a, gs, s)) {
            a.tiles = L.tiles_big;
            a.n_tiles = L.n_tiles + 1;
            if (dispatch_moe<kMoeBmBig, kStore, 1>(nt, type, a, gb, s)) return true;
        }
    }
    a.tiles = L.tiles_small;
    a.n_tiles = L.n_tiles;
    if (!dispatch<kMoeBmSmall, kStore>(nt, type, a, gs, s)) return false;
    a.tiles = L.tiles_big;
    a.n_tiles = L.n_tiles + 1;
    if (L.big_bm != kMoeBmBig) return false;
    return dispatch<kMoeBmBig, kStore>(nt, type, a, gb, s);
}

bool moe_rows(uint32_t type, const void* W, uint64_t expert_bytes, const int8_t* xq, const float* xs, int nt, int T,
              int n_pairs, const MoeLists& L, int n_expert, float* y, int n_out, int K, cudaStream_t s,
              const float* xsum) {
    if (!gemm_supported(type) || K % kBK != 0 || !g_t2s) return false;
    Args a = base_args(type, W, xq, xs, T, K, y, n_out, n_out);
    a.xsum = xsum;
    a.xrow_list = L.list_tok;
    a.expert_bytes = expert_bytes;
    a.eptr = L.eptr;
    const dim3 gs(static_cast<unsigned>((n_out + kBN - 1) / kBN), static_cast<unsigned>(moe_max_tiles_small(n_expert)));
    const dim3 gb(static_cast<unsigned>((n_out + kBN - 1) / kBN), static_cast<unsigned>(moe_max_tiles_big(n_pairs, n_expert)));
    if (mmq::ext_group(type)) {
        if (gemm_needs_sums(type) && !xsum) return false;
        a.tiles = L.tiles_small;
        a.n_tiles = L.n_tiles;
        if (!ext_launch(type, a, nt, kMoeBmSmall, kStore, gs, s)) return false;
        a.tiles = L.tiles_big;
        a.n_tiles = L.n_tiles + 1;
        return ext_launch(type, a, nt, L.big_bm, kStore, gb, s);
    }
    if (moe_fast_ok(type, a) && L.big_bm == 64) {
        a.tiles = L.tiles_small;
        a.n_tiles = L.n_tiles;
        if (dispatch_moe<kMoeBmSmall, kStore, 1>(nt, type, a, gs, s)) {
            a.tiles = L.tiles_big;
            a.n_tiles = L.n_tiles + 1;
            if (dispatch_moe<64, kStore, 1>(nt, type, a, gb, s)) return true;
        }
    } else if (moe_fast_ok(type, a)) {
        a.tiles = L.tiles_small;
        a.n_tiles = L.n_tiles;
        if (dispatch_moe<kMoeBmSmall, kStore, 1>(nt, type, a, gs, s)) {
            a.tiles = L.tiles_big;
            a.n_tiles = L.n_tiles + 1;
            if (dispatch_moe<kMoeBmBig, kStore, 1>(nt, type, a, gb, s)) return true;
        }
    }
    a.tiles = L.tiles_small;
    a.n_tiles = L.n_tiles;
    if (!dispatch<kMoeBmSmall, kStore>(nt, type, a, gs, s)) return false;
    a.tiles = L.tiles_big;
    a.n_tiles = L.n_tiles + 1;
    if (L.big_bm != kMoeBmBig) return false;
    return dispatch<kMoeBmBig, kStore>(nt, type, a, gb, s);
}

namespace {

// y[t][n] for a 32-row tile and a 16-token tile: warp w owns weight rows n0+4w..n0+4w+3; lane L keeps one partial
// sum per (row, token) over its elements 8L..8L+7 of every 256 columns, then the shuffle tree of gemv.cu. A lane's
// x elements are read once for all four rows, and the tile of x sits in shared memory as float4 slots
// [token][half][lane] so that the 16-byte reads of a warp are consecutive (no bank conflicts).
constexpr int kF32Rows = 4, kF32Tok = 16;
__global__ void __launch_bounds__(256) gemm_f32_kernel(const float* W, const float* x, float* y, int T, int n_out,
                                                       int n_in) {
    extern __shared__ float4 sx4[];  // [kF32Tok][64]
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row0 = blockIdx.x * (8 * kF32Rows) + warp * kF32Rows, t0 = blockIdx.y * kF32Tok;
    float acc[kF32Rows][kF32Tok];
#pragma unroll
    for (int r = 0; r < kF32Rows; ++r)
#pragma unroll
        for (int i = 0; i < kF32Tok; ++i) acc[r][i] = 0.f;
    const int nsb = n_in / 256;
    for (int s = 0; s < nsb; ++s) {
        __syncthreads();
        for (int i = threadIdx.x; i < kF32Tok * 64; i += 256) {
            const int tk = i >> 6, c4 = i & 63;  // c4 = 2 * lane + half
            const int t = min(t0 + tk, T - 1);
            sx4[tk * 64 + (c4 & 1) * 32 + (c4 >> 1)] = *reinterpret_cast<const float4*>(x + static_cast<int64_t>(t) * n_in + s * 256 + c4 * 4);
        }
        __syncthreads();
        float w[kF32Rows][8];
#pragma unroll
        for (int r = 0; r < kF32Rows; ++r) {
            const int row = min(row0 + r, n_out - 1);
            const float4* wv = reinterpret_cast<const float4*>(W + static_cast<int64_t>(row) * n_in + s * 256 + lane * 8);
            const float4 w0 = __ldg(wv), w1 = __ldg(wv + 1);
            w[r][0] = w0.x; w[r][1] = w0.y; w[r][2] = w0.z; w[r][3] = w0.w;
            w[r][4] = w1.x; w[r][5] = w1.y; w[r][6] = w1.z; w[r][7] = w1.w;
        }
#pragma unroll
        for (int tk = 0; tk < kF32Tok; ++tk) {
            const float4 x0 = sx4[tk * 64 + lane], x1 = sx4[tk * 64 + 32 + lane];
#pragma unroll
            for (int r = 0; r < kF32Rows; ++r) {
                float a = acc[r][tk];
                a += w[r][0] * x0.x;
                a += w[r][1] * x0.y;
                a += w[r][2] * x0.z;
                a += w[r][3] * x0.w;
                a += w[r][4] * x1.x;
                a += w[r][5] * x1.y;
                a += w[r][6] * x1.z;
                a += w[r][7] * x1.w;
                acc[r][tk] = a;
            }
        }
    }
#pragma unroll
    for (int r = 0; r < kF32Rows; ++r) {
        if (row0 + r >= n_out) continue;
#pragma unroll
        for (int tk = 0; tk < kF32Tok; ++tk) {
            float v = acc[r][tk];
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
            if (lane == 0 && t0 + tk < T) y[static_cast<int64_t>(t0 + tk) * n_out + row0 + r] = v;
        }
    }
}

}  // namespace

bool gemm_f32(const float* W, const float* x, float* y, int T, int n_out, int n_in, cudaStream_t s) {
    if (!W || !x || !y || n_in % 256 != 0 || T <= 0 || n_out <= 0) return false;
    if (((reinterpret_cast<uintptr_t>(W) | reinterpret_cast<uintptr_t>(x)) & 15u) != 0) return false;
    constexpr size_t smem = kF32Tok * 64 * sizeof(float4);
    const dim3 grid(static_cast<unsigned>((n_out + 8 * kF32Rows - 1) / (8 * kF32Rows)), static_cast<unsigned>((T + kF32Tok - 1) / kF32Tok));
    gemm_f32_kernel<<<grid, 256, smem, s>>>(W, x, y, T, n_out, n_in);
    return cudaGetLastError() == cudaSuccess;
}

}  // namespace limbo::cuda
