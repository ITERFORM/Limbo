// Copyright (c) 2026 ITERFORM. SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-ITERFORM-Commercial
// src/cuda/gemm_moe.cu — fragment-direct MoE/window/decode GEMM kernel and dispatchers (split from gemm.cu).
#include <cuda_fp16.h>

#include <algorithm>
#include <cfloat>
#include <cstdio>
#include <cstdlib>
#include <type_traits>

#include "gemm_frag.cuh"
#include "limbo/cuda/arch_caps.hpp"

namespace limbo::cuda {

namespace {

using namespace mmq;
using namespace frag;


// MT = m-tiles of 16 weight rows per warp: 2 gives 4 warps per block, 1 gives 8 warps (the same 128 rows, half the
// registers per thread, twice the warps to hide latency). With MT = 1 the gate rows and the up rows of the fused
// gate/up sit in different warps (an even and an odd one): the up warp hands its accumulators over through shared
// memory at the end.
template <uint32_t TY, int NT, int BM, int MODE, int NBUF, int MT>
__global__ void __launch_bounds__(256 / MT) moe_kernel(const Args a) {
    constexpr int NTH = 256 / MT;
    extern __shared__ __align__(16) uint8_t smem[];
    constexpr int RC = raw_chunks<TY>(), RP = RC * 16;
    constexpr int GS = group_size<TY>(), KS = GS / 16, TN = BM / 8, SBB = sb_bytes(TY);
    constexpr size_t kRawBytes = size_t(128) * RP, kXBytes = size_t(NT) * BM * kXP, kScBytes = size_t(BM) * 8 * 4;
    constexpr size_t kSmBytes = has_min<TY>() ? size_t(BM) * 16 * 4 : 0;   // activation sums per 16 columns
    constexpr size_t kBufBytes = kRawBytes + kXBytes + kScBytes + kSmBytes;
    __shared__ __align__(16) uint32_t s_tab[TY == kIQ2_S || TY == kIQ2_XS ? 1024 : TY == kIQ3_S || TY == kIQ2_XXS ? 512 : TY == kIQ3_XXS ? 256 : 1];
    __shared__ uint8_t s_sgn[TY == kIQ3_XXS || TY == kIQ2_XXS || TY == kIQ2_XS ? 128 : TY == kIQ4_XS ? 16 : 1];   // signs, or IQ4_XS's table
    __shared__ int s_xrow[BM];

    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    const int gq = lane >> 2, tq = lane & 3;

    if constexpr (TY == kIQ2_S) {
        for (int i = tid; i < 1024; i += NTH) s_tab[i] = a.tb.sel2[i];
    } else if constexpr (TY == kIQ3_S) {
        for (int i = tid; i < 512; i += NTH) s_tab[i] = a.tb.t3s[i];
    } else if constexpr (TY == kIQ3_XXS) {
        for (int i = tid; i < 256; i += NTH) s_tab[i] = a.tb.g3xxs[i];
    } else if constexpr (TY == kIQ2_XXS) {
        for (int i = tid; i < 512; i += NTH) s_tab[i] = reinterpret_cast<const uint32_t*>(a.tb.g2xxs)[i];
    } else if constexpr (TY == kIQ2_XS) {
        for (int i = tid; i < 1024; i += NTH) s_tab[i] = reinterpret_cast<const uint32_t*>(a.tb.g2xs)[i];
    }
    if constexpr (TY == kIQ3_XXS || TY == kIQ2_XXS || TY == kIQ2_XS) {
        for (int i = tid; i < 128; i += NTH) s_sgn[i] = a.tb.signs[i];
    } else if constexpr (TY == kIQ4_XS) {
        if (tid < 16) s_sgn[tid] = static_cast<uint8_t>(a.tb.tnl[tid]);
    }

    int e = 0, off, cnt;
    if (a.tiles) {
        const int4 tl = a.tiles[blockIdx.y < static_cast<unsigned>(*a.n_tiles) ? blockIdx.y : 0];
        if (static_cast<int>(blockIdx.y) >= *a.n_tiles) return;
        e = tl.x;
        off = tl.y;
        cnt = tl.z;
    } else {  // dense: a tile is BM consecutive rows of xq
        off = blockIdx.y * BM;
        cnt = min(BM, a.T - off);
    }
    const uint8_t* eb_ = a.eptr ? a.eptr[e] : nullptr;
    const uint8_t* wb0 = eb_ ? eb_ + reinterpret_cast<uintptr_t>(a.W0) : a.W0 + static_cast<uint64_t>(e) * a.expert_bytes;
    const uint8_t* wb1 = MODE == kGateUp ? (eb_ ? eb_ + reinterpret_cast<uintptr_t>(a.W1)
                                                : a.W1 + static_cast<uint64_t>(e) * a.expert_bytes)
                                         : nullptr;
    const int n0 = blockIdx.x * (MODE == kGateUp ? 64 : 128);

    for (int i = tid; i < BM; i += NTH) {
        const int p = off + (i < cnt ? i : 0);
        s_xrow[i] = a.xrow_list ? a.xrow_list[p] : p;
    }
    __syncthreads();

    // smem row r of this block -> (weights, global row): warp w owns r in [16 MT w, 16 MT (w + 1)), m-tile j = (r >> 4) & 1 - gate/up: the odd m-tiles are up rows
    auto grow_of = [&](int r) -> int {
        const int grow = MODE == kGateUp ? n0 + (r >> 5) * 16 + (r & 15) : n0 + r;
        return grow >= a.n_out ? a.n_out - 1 : grow;
    };
    auto row_base = [&](int r) -> const uint8_t* {   // the row's first byte
        const uint8_t* wb = wb0;
        if constexpr (MODE == kGateUp) wb = ((r >> 4) & 1) ? wb1 : wb0;
        return wb + static_cast<uint64_t>(grow_of(r)) * a.row_bytes;
    };
    auto row_ptr = [&](int r, int sb) -> const uint8_t* { return row_base(r) + static_cast<uint64_t>(sb) * SBB; };

    auto issue = [&](int st, int buf) {
        uint8_t* raw = smem + buf * kBufBytes;
        uint8_t* xs = raw + kRawBytes;
        float* xsc = reinterpret_cast<float*>(xs + kXBytes);
        for (int c = tid; c < 128 * RC; c += NTH) {
            const int r = c / RC, ch = c % RC;
            const uint8_t* p = row_ptr(r, st);
            const uint8_t* win = reinterpret_cast<const uint8_t*>(reinterpret_cast<uintptr_t>(p) & ~static_cast<uintptr_t>(15));
            const uint8_t* src = win + ch * 16;
            // the last row of the matrix: the row's end is the end of the allocation, so this copy is bounded there
            const int avail = grow_of(r) + 1 == a.n_out ? static_cast<int>(row_base(r) + a.row_bytes - src) : 16;
            cp_async16_bounded(raw + r * RP + ch * 16, src, avail);
        }
        for (int c = tid; c < NT * BM * 16; c += NTH) {
            const int t = c / (BM * 16), rem = c % (BM * 16);
            const int row = rem >> 4, c16 = rem & 15;
            cp_async16(xs + (t * BM + row) * kXP + c16 * 16,
                       a.xq + t * a.xterm_stride + static_cast<uint64_t>(s_xrow[row]) * a.K + st * 256 + c16 * 16);
        }
        for (int c = tid; c < BM * 2; c += NTH) {
            const int row = c >> 1, h = c & 1;
            cp_async16(xsc + row * 8 + h * 4, a.xs + static_cast<uint64_t>(s_xrow[row]) * (a.K / 32) + st * 8 + h * 4);
        }
        if constexpr (has_min<TY>()) {
            float* xsm = xsc + BM * 8;
            for (int c = tid; c < BM * 4; c += NTH) {
                const int row = c >> 2, q4 = c & 3;
                cp_async16(xsm + row * 16 + q4 * 4, a.xsum + static_cast<uint64_t>(s_xrow[row]) * (a.K / 16) + st * 16 + q4 * 4);
            }
        }
        cp_async_commit();
    };

    float acc[MT][TN][4];
#pragma unroll
    for (int j = 0; j < MT; ++j)
#pragma unroll
        for (int n = 0; n < TN; ++n)
#pragma unroll
            for (int i = 0; i < 4; ++i) acc[j][n][i] = 0.f;

    // dense K slice blockIdx.z (a.ksplit > 1): its stages only, its sums to its own plane of a.part
    int st0 = 0, nstage = a.K / 256;
    if (!a.tiles && a.ksplit > 1) {
        const int per = (nstage + a.ksplit - 1) / a.ksplit;
        st0 = min(nstage, static_cast<int>(blockIdx.z) * per);
        nstage = min(nstage, st0 + per);
    }
    if (st0 < nstage) issue(st0, 0);
    for (int st = st0; st < nstage; ++st) {
        const int buf = NBUF == 2 ? ((st - st0) & 1) : 0;
        cp_async_wait_all();
        __syncthreads();
        if constexpr (NBUF == 2) {
            if (st + 1 < nstage) issue(st + 1, buf ^ 1);
        }
        const uint8_t* raw = smem + buf * kBufBytes;
        const uint8_t* xs = raw + kRawBytes;
        const float* xsc = reinterpret_cast<const float*>(xs + kXBytes);

        // this thread's 4 rows: warp wid, m-tile j, rows gq and gq+8
        const uint8_t* rp[MT][2];
        float dsc[MT][2];
#pragma unroll
        for (int j = 0; j < MT; ++j)
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int r = wid * (16 * MT) + j * 16 + gq + h * 8;
                const uint8_t* p = row_ptr(r, st);
                rp[j][h] = raw + r * RP + (reinterpret_cast<uintptr_t>(p) & 15);
                dsc[j][h] = __half2float(__ushort_as_half(*reinterpret_cast<const unsigned short*>(rp[j][h] + d_offset<TY>())));
            }

#pragma unroll (TY == kQ2_K ? 1 : 16)
        for (int i = 0; i < 16; i += KS) {
            uint32_t A[KS][MT][2];
            float SW[MT][2], MN[MT][2];
            uint32_t B[KS][NT][TN];
#pragma unroll
            for (int s = 0; s < KS; ++s) {
#pragma unroll
                for (int j = 0; j < MT; ++j)
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        float sc, mnv = 0.f;
                        frag_decode<TY>(rp[j][h], dsc[j][h], i + s, tq, s_tab, s_sgn, A[s][j][h], sc, mnv);
                        if (s == 0) {
                            SW[j][h] = sc;
                            MN[j][h] = mnv;
                        }
                    }
#pragma unroll
                for (int t = 0; t < NT; ++t) {
                    if constexpr (TN >= 4) {
#pragma unroll
                        for (int p = 0; p < TN / 4; ++p)
                            ldsm_x4(B[s][t][4 * p], B[s][t][4 * p + 1], B[s][t][4 * p + 2], B[s][t][4 * p + 3],
                                    xs + (t * BM + (4 * p + (lane >> 3)) * 8 + (lane & 7)) * kXP + (i + s) * 16);
                    } else {
#pragma unroll
                        for (int p = 0; p < TN / 2; ++p)
                            ldsm_x2(B[s][t][2 * p], B[s][t][2 * p + 1],
                                    xs + (t * BM + (2 * p + ((lane >> 3) & 1)) * 8 + (lane & 7)) * kXP + (i + s) * 16);
                    }
                }
            }
            const int xb = i / 2;
            float sxr[TN][2];
#pragma unroll
            for (int tn = 0; tn < TN; ++tn) {
                sxr[tn][0] = xsc[(tn * 8 + 2 * tq) * 8 + xb];
                sxr[tn][1] = xsc[(tn * 8 + 2 * tq + 1) * 8 + xb];
            }
#pragma unroll
            for (int j = 0; j < MT; ++j)
#pragma unroll
                for (int tn = 0; tn < TN; ++tn) {
                    int d[NT][4];
#pragma unroll
                    for (int t = 0; t < NT; ++t) {
                        mma_s8(d[t], A[0][j][0], A[0][j][1], B[0][t][tn], kMagic, kMagic, kMagic, kMagic);
#pragma unroll
                        for (int s = 1; s < KS; ++s)
                            mma_s8(d[t], A[s][j][0], A[s][j][1], B[s][t][tn], d[t][0], d[t][1], d[t][2], d[t][3]);
                    }
                    const float sx0 = sxr[tn][0], sx1 = sxr[tn][1];
#pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        float v = __int_as_float(d[0][q]) - kMagicF;
#pragma unroll
                        for (int t = 1; t < NT; ++t) v = fmaf(v, 128.0f, __int_as_float(d[t][q]) - kMagicF);
                        const float sw = SW[j][q >> 1];
                        const float sx = (q & 1) ? sx1 : sx0;
                        acc[j][tn][q] = fmaf(sw * sx, v, acc[j][tn][q]);
                        if constexpr (has_min<TY>()) {   // minus min x sum of the group's activations
                            const float* xsm = xsc + BM * 8;
                            const int tok = tn * 8 + 2 * tq + (q & 1);
                            const float xg = GS == 32 ? xsm[tok * 16 + 2 * xb] + xsm[tok * 16 + 2 * xb + 1] : xsm[tok * 16 + i];
                            acc[j][tn][q] = fmaf(-MN[j][q >> 1], xg, acc[j][tn][q]);
                        }
                    }
                }
        }
        if constexpr (NBUF == 1) __syncthreads();
        if constexpr (NBUF == 1) {
            if (st + 1 < nstage) issue(st + 1, 0);
        }
    }

    const float gs_e = (a.tiles && a.g_scale) ? a.g_scale[e] : 1.0f;
    const float us_e = (a.tiles && a.u_scale) ? a.u_scale[e] : 1.0f;
    const float ds_e = (a.tiles && a.d_scale) ? a.d_scale[e] : 1.0f;
    if constexpr (MODE == kGateUp && MT == 1) {
        // an odd warp holds the up rows of the gate rows its even neighbour holds: hand them over through shared memory
        float* ex = reinterpret_cast<float*>(smem);  // [warp pair][BM tokens][16 rows]
        __syncthreads();
        if (wid & 1) {
#pragma unroll
            for (int tn = 0; tn < TN; ++tn)
#pragma unroll
                for (int q = 0; q < 4; ++q)
                    ex[((wid >> 1) * BM + tn * 8 + 2 * tq + (q & 1)) * 16 + gq + (q >= 2 ? 8 : 0)] = acc[0][tn][q];
        }
        __syncthreads();
        if (!(wid & 1)) {
#pragma unroll
            for (int tn = 0; tn < TN; ++tn)
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const int tok = tn * 8 + 2 * tq + (q & 1);
                    if (tok >= cnt) continue;
                    const int rr = gq + (q >= 2 ? 8 : 0), n = n0 + (wid >> 1) * 16 + rr;
                    if (n < a.n_out)
                        a.y[static_cast<int64_t>(off + tok) * a.ldy + n] = silu_f(acc[0][tn][q] * gs_e) * (ex[((wid >> 1) * BM + tok) * 16 + rr] * us_e);
                }
        }
        return;
    }
    float* ybase = a.y;
    if constexpr (MODE != kGateUp) {
        if (!a.tiles && a.ksplit > 1) ybase = a.part + static_cast<int64_t>(blockIdx.z) * a.T * a.ldy;
    }
#pragma unroll
    for (int tn = 0; tn < TN; ++tn) {
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const int tok = tn * 8 + 2 * tq + (q & 1);
            if (tok >= cnt) continue;
            const int rr = gq + (q >= 2 ? 8 : 0);
            float* yrow = ybase + static_cast<int64_t>(off + tok) * a.ldy;
            if constexpr (MODE == kGateUp) {
                if constexpr (MT == 2) {
                    const int n = n0 + wid * 16 + rr;
                    if (n < a.n_out) yrow[n] = silu_f(acc[0][tn][q] * gs_e) * (acc[1][tn][q] * us_e);
                }
            } else {
#pragma unroll
                for (int j = 0; j < MT; ++j) {
                    const int n = n0 + wid * (16 * MT) + j * 16 + rr;
                    if (n >= a.n_out) continue;
                    if (MODE == kAcc && !(a.ksplit > 1 && !a.tiles)) yrow[n] += acc[j][tn][q] * ds_e;
                    else yrow[n] = acc[j][tn][q] * ds_e;
                }
            }
        }
    }
}

template <uint32_t TY, int NT, int BM, int MODE, int NBUF, int MT>
bool launch_moe(const Args& a, dim3 grid, cudaStream_t s) {
    constexpr size_t smem = moe_smem_bytes<TY, NT, BM, MODE, NBUF>();
    static KernelSmemCache cfg;
    if (!cfg.ensure(moe_kernel<TY, NT, BM, MODE, NBUF, MT>, smem)) return false;
    moe_kernel<TY, NT, BM, MODE, NBUF, MT><<<grid, 256 / MT, smem, s>>>(a);
    return cudaGetLastError() == cudaSuccess;
}


template <int NT, int BM, int MODE, int NBUF, int MT>
bool dispatch_moe_type(uint32_t type, const Args& a, dim3 grid, cudaStream_t s) {
    switch (type) {
        case kIQ2_S: return launch_moe<kIQ2_S, NT, BM, MODE, NBUF, MT>(a, grid, s);
        case kIQ3_S: return launch_moe<kIQ3_S, NT, BM, MODE, NBUF, MT>(a, grid, s);
        case kQ6_K: return launch_moe<kQ6_K, NT, BM, MODE, NBUF, MT>(a, grid, s);
        case kIQ3_XXS: return launch_moe<kIQ3_XXS, NT, BM, MODE, NBUF, MT>(a, grid, s);
        default: return false;
    }
}

// Opt-in cp.async double-buffering (NBUF=2) for sm_80/sm_89+ MoE prefill tiles that fit <= 99 KiB.
// Default off (set LIMBO_MOE_NBUF2=1 to enable for benchmarking on Ampere/Ada/Blackwell).
bool moe_nbuf2_enabled() {
    static const bool on = []() {
        const char* v = std::getenv("LIMBO_MOE_NBUF2");
        if (!(v && v[0] == '1' && v[1] == '\0')) return false;
        int dev = 0, maj = 0;
        if (cudaGetDevice(&dev) != cudaSuccess) return false;
        if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess) return false;
        return maj >= 8;
    }();
    return on;
}

template <uint32_t TY, int NT, int BM, int MODE, int MT>
bool launch_moe_nbuf2_if_fits(const Args& a, dim3 grid, cudaStream_t s) {
    if constexpr (moe_total_smem_bytes<TY, NT, BM, MODE, 2>() <= 101376u) {
        if (moe_nbuf2_enabled() && launch_moe<TY, NT, BM, MODE, 2, MT>(a, grid, s)) return true;
        cudaGetLastError();
    }
    return launch_moe<TY, NT, BM, MODE, 1, MT>(a, grid, s);
}

template <int NT, int BM, int MODE, int MT>
bool dispatch_moe_type_opt_nbuf2(uint32_t type, const Args& a, dim3 grid, cudaStream_t s) {
    switch (type) {
        case kIQ2_S: return launch_moe_nbuf2_if_fits<kIQ2_S, NT, BM, MODE, MT>(a, grid, s);
        case kIQ3_S: return launch_moe_nbuf2_if_fits<kIQ3_S, NT, BM, MODE, MT>(a, grid, s);
        case kQ6_K: return launch_moe_nbuf2_if_fits<kQ6_K, NT, BM, MODE, MT>(a, grid, s);
        case kIQ3_XXS: return launch_moe_nbuf2_if_fits<kIQ3_XXS, NT, BM, MODE, MT>(a, grid, s);
        default: return false;
    }
}


template <int BM, int MODE, int NBUF, int MT>
bool dispatch_frag(int nt, uint32_t type, const Args& a, dim3 grid, cudaStream_t s) {
    auto go = [&](auto ty) {
        constexpr uint32_t TY = decltype(ty)::value;
        switch (nt) {
            case 1: return launch_moe<TY, 1, BM, MODE, NBUF, MT>(a, grid, s);
            case 2: return launch_moe<TY, 2, BM, MODE, NBUF, MT>(a, grid, s);
            default: return launch_moe<TY, 3, BM, MODE, NBUF, MT>(a, grid, s);
        }
    };
    switch (type) {
        case kIQ2_S: return go(std::integral_constant<uint32_t, kIQ2_S>{});
        case kIQ3_S: return go(std::integral_constant<uint32_t, kIQ3_S>{});
        case kQ6_K: return go(std::integral_constant<uint32_t, kQ6_K>{});
        case kQ4_K: return go(std::integral_constant<uint32_t, kQ4_K>{});
        case kQ5_K: return go(std::integral_constant<uint32_t, kQ5_K>{});
        case kIQ3_XXS: return go(std::integral_constant<uint32_t, kIQ3_XXS>{});
        case kIQ2_XXS: return go(std::integral_constant<uint32_t, kIQ2_XXS>{});
        case kIQ2_XS: return go(std::integral_constant<uint32_t, kIQ2_XS>{});
        case kQ2_K: return go(std::integral_constant<uint32_t, kQ2_K>{});
        case kQ3_K: return go(std::integral_constant<uint32_t, kQ3_K>{});
        case kQ8_0: return go(std::integral_constant<uint32_t, kQ8_0>{});
        case kIQ4_XS: return go(std::integral_constant<uint32_t, kIQ4_XS>{});
        default: return false;
    }
}

// MT: m-tiles per warp (2: 4 warps per block, 1: 8 warps); the MoE kernels use 2, the dense ones 1.
template <int BM, int MODE, int NBUF, int MT = 2>
bool dispatch_moe(int nt, uint32_t type, const Args& a, dim3 grid, cudaStream_t s) {
    switch (nt) {
        case 1: return dispatch_moe_type<1, BM, MODE, NBUF, MT>(type, a, grid, s);
        case 2: return dispatch_moe_type<2, BM, MODE, NBUF, MT>(type, a, grid, s);
        case 3: return dispatch_moe_type<3, BM, MODE, NBUF, MT>(type, a, grid, s);
        default: return false;
    }
}

}  // namespace

bool dispatch_moe_type_split(int nt, int bm, int mode, int nbuf, int mt, uint32_t type, const Args& a, dim3 grid, cudaStream_t s) {
    if (nbuf != 1 || mt != 2) return false;
    if (mode == kGateUp) {
        if (bm == 16) {
            if (nt == 1) return dispatch_moe_type<1, 16, kGateUp, 1, 2>(type, a, grid, s);
            if (nt == 2) return dispatch_moe_type<2, 16, kGateUp, 1, 2>(type, a, grid, s);
            if (nt == 3) return dispatch_moe_type<3, 16, kGateUp, 1, 2>(type, a, grid, s);
        } else if (bm == 32) {
            if (nt == 1) return dispatch_moe_type<1, 32, kGateUp, 1, 2>(type, a, grid, s);
            if (nt == 2) return dispatch_moe_type_opt_nbuf2<2, 32, kGateUp, 2>(type, a, grid, s);
            if (nt == 3) return dispatch_moe_type_opt_nbuf2<3, 32, kGateUp, 2>(type, a, grid, s);
        } else if (bm == 64) {
            if (nt == 1) return dispatch_moe_type<1, 64, kGateUp, 1, 2>(type, a, grid, s);
            if (nt == 2) return dispatch_moe_type<2, 64, kGateUp, 1, 2>(type, a, grid, s);
            if (nt == 3) return dispatch_moe_type<3, 64, kGateUp, 1, 2>(type, a, grid, s);
        }
    } else if (mode == kStore) {
        if (bm == 16) {
            if (nt == 1) return dispatch_moe_type<1, 16, kStore, 1, 2>(type, a, grid, s);
            if (nt == 2) return dispatch_moe_type<2, 16, kStore, 1, 2>(type, a, grid, s);
            if (nt == 3) return dispatch_moe_type<3, 16, kStore, 1, 2>(type, a, grid, s);
        } else if (bm == 32) {
            if (nt == 1) return dispatch_moe_type<1, 32, kStore, 1, 2>(type, a, grid, s);
            if (nt == 2) return dispatch_moe_type_opt_nbuf2<2, 32, kStore, 2>(type, a, grid, s);
            if (nt == 3) return dispatch_moe_type_opt_nbuf2<3, 32, kStore, 2>(type, a, grid, s);
        } else if (bm == 64) {
            if (nt == 1) return dispatch_moe_type<1, 64, kStore, 1, 2>(type, a, grid, s);
            if (nt == 2) return dispatch_moe_type<2, 64, kStore, 1, 2>(type, a, grid, s);
            if (nt == 3) return dispatch_moe_type<3, 64, kStore, 1, 2>(type, a, grid, s);
        }
    }
    return false;
}

bool dispatch_frag_split(int bm, int mode, int nbuf, int mt, int nt, uint32_t type, const Args& a, dim3 grid, cudaStream_t s) {
    if (nbuf != 1) return false;
    if (bm == 16 && mode == kAcc && mt == 2) return dispatch_frag<16, kAcc, 1, 2>(nt, type, a, grid, s);
    if (bm == 16 && mode == kAcc && mt == 1) return dispatch_frag<16, kAcc, 1, 1>(nt, type, a, grid, s);
    if (bm == 16 && mode == kStore && mt == 2) return dispatch_frag<16, kStore, 1, 2>(nt, type, a, grid, s);
    if (bm == 16 && mode == kStore && mt == 1) return dispatch_frag<16, kStore, 1, 1>(nt, type, a, grid, s);
    if (bm == 64 && mode == kAcc && mt == 2) return dispatch_frag<64, kAcc, 1, 2>(nt, type, a, grid, s);
    if (bm == 64 && mode == kAcc && mt == 1) return dispatch_frag<64, kAcc, 1, 1>(nt, type, a, grid, s);
    if (bm == 64 && mode == kStore && mt == 2) return dispatch_frag<64, kStore, 1, 2>(nt, type, a, grid, s);
    if (bm == 64 && mode == kStore && mt == 1) return dispatch_frag<64, kStore, 1, 1>(nt, type, a, grid, s);
    return false;
}

}  // namespace limbo::cuda
