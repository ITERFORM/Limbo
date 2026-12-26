// Copyright (c) 2026 ITERFORM. SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-ITERFORM-Commercial
// src/cuda/gemm_dense.cu — dense prefill fragment-direct GEMM kernel and dispatcher (split from gemm.cu).
#include <cuda_fp16.h>

#include <algorithm>
#include <cfloat>
#include <cstdio>
#include <type_traits>

#include "gemm_frag.cuh"

namespace limbo::cuda {

namespace {

using namespace mmq;
using namespace frag;

// ---- the dense prefill kernel: moe_kernel's maths and order, weights and half super-block activations double buffered ----
// Raw rows padded to an odd chunk count (8-row byte reads hit one bank at 128 B); a slab grid keeps activations in L2.
constexpr int kDXP = 144;        // pitch in bytes of an activation row of a half stage: 128 columns + 16
constexpr int kDenseSlab = 16;   // token tiles per slab

__device__ __forceinline__ void cp_async4(void* dst, const void* src) {
    #if __CUDA_ARCH__ >= 800
    const uint32_t d = static_cast<uint32_t>(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"(d), "l"(src));
#else
    *reinterpret_cast<uint32_t*>(dst) = *reinterpret_cast<const uint32_t*>(src);
#endif
}

template <uint32_t TY>
__host__ __device__ constexpr int dn_pitch() { return raw_chunks<TY>() * 16 + ((raw_chunks<TY>() & 1) ? 0 : 16); }
template <uint32_t TY>
__host__ __device__ constexpr size_t dn_wbytes() { return size_t(128) * dn_pitch<TY>(); }
template <uint32_t TY, int NT, int BM>
__host__ __device__ constexpr size_t dn_xbytes() {   // one activation buffer: the planes, 4 scale groups, 8 sums of 16
    return size_t(NT) * BM * kDXP + size_t(BM) * 4 * 4 + (has_min<TY>() ? size_t(BM) * 8 * 4 : 0);
}
// two weight buffers when they fit beside the activations (the codebook tables take up to 4.4 KB of the 99 KB), else one
template <uint32_t TY, int NT, int BM>
__host__ __device__ constexpr int dn_wb() { return 2 * dn_wbytes<TY>() + 2 * dn_xbytes<TY, NT, BM>() + 4400 <= 101376 ? 2 : 1; }
template <uint32_t TY, int NT, int BM>
__host__ __device__ constexpr size_t dn_smem() { return size_t(dn_wb<TY, NT, BM>()) * dn_wbytes<TY>() + 2 * dn_xbytes<TY, NT, BM>(); }

template <uint32_t TY, int NT, int BM, int MODE>
__global__ void __launch_bounds__(256, 1) dense_kernel(const Args a) {
    constexpr int WB = dn_wb<TY, NT, BM>();
    constexpr int RC = raw_chunks<TY>(), RP = dn_pitch<TY>();
    constexpr int GS = group_size<TY>(), KS = GS / 16, TN = BM / 8, SBB = sb_bytes(TY);
    constexpr size_t kWBytes = dn_wbytes<TY>(), kXBuf = dn_xbytes<TY, NT, BM>();
    constexpr int XCH = NT * BM * 8 / 256, WCH = (128 * RC + 255) / 256, MCH = BM * 8 / 256;
    extern __shared__ __align__(16) uint8_t smem[];
    __shared__ __align__(16) uint32_t s_tab[TY == kIQ2_S || TY == kIQ2_XS ? 1024 : TY == kIQ3_S || TY == kIQ2_XXS ? 512 : TY == kIQ3_XXS ? 256 : 1];
    __shared__ uint8_t s_sgn[TY == kIQ3_XXS || TY == kIQ2_XXS || TY == kIQ2_XS ? 128 : TY == kIQ4_XS ? 16 : 1];

    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    const int gq = lane >> 2, tq = lane & 3;

    if constexpr (TY == kIQ2_S) {
        for (int i = tid; i < 1024; i += 256) s_tab[i] = a.tb.sel2[i];
    } else if constexpr (TY == kIQ3_S) {
        for (int i = tid; i < 512; i += 256) s_tab[i] = a.tb.t3s[i];
    } else if constexpr (TY == kIQ3_XXS) {
        for (int i = tid; i < 256; i += 256) s_tab[i] = a.tb.g3xxs[i];
    } else if constexpr (TY == kIQ2_XXS) {
        for (int i = tid; i < 512; i += 256) s_tab[i] = reinterpret_cast<const uint32_t*>(a.tb.g2xxs)[i];
    } else if constexpr (TY == kIQ2_XS) {
        for (int i = tid; i < 1024; i += 256) s_tab[i] = reinterpret_cast<const uint32_t*>(a.tb.g2xs)[i];
    }
    if constexpr (TY == kIQ3_XXS || TY == kIQ2_XXS || TY == kIQ2_XS) {
        for (int i = tid; i < 128; i += 256) s_sgn[i] = a.tb.signs[i];
    } else if constexpr (TY == kIQ4_XS) {
        if (tid < 16) s_sgn[tid] = static_cast<uint8_t>(a.tb.tnl[tid]);
    }

    // block -> (weight tile, token tile): a slab of kDenseSlab token tiles walks every weight tile
    const int nrow = (a.n_out + 127) >> 7, ntok = (a.T + BM - 1) / BM;
    const int slab = static_cast<int>(blockIdx.x) / (kDenseSlab * nrow);
    const int ws = min(kDenseSlab, ntok - slab * kDenseSlab);
    const int rem0 = static_cast<int>(blockIdx.x) - slab * kDenseSlab * nrow;
    const int n0 = (rem0 / ws) * 128, off = (slab * kDenseSlab + rem0 % ws) * BM;
    const int cnt = min(BM, a.T - off);
    const uint8_t* wb0 = a.W0;

    // this thread's copy descriptors: source bases (the K offset is added per stage) and shared-memory offsets
    const int8_t* xsrc[XCH];
    int xdst[XCH];
#pragma unroll
    for (int k = 0; k < XCH; ++k) {
        const int c = tid + 256 * k, t = c / (BM * 8), rem = c % (BM * 8), row = rem >> 3, c16 = rem & 7;
        const int p = off + (row < cnt ? row : 0);
        xsrc[k] = a.xq + t * a.xterm_stride + static_cast<uint64_t>(p) * a.K + c16 * 16;
        xdst[k] = (t * BM + row) * kDXP + c16 * 16;
    }
    const float* ssrc;
    int sdst;
    {
        const int row = tid >> 2, g = tid & 3, p = off + (row < cnt ? row : 0);
        ssrc = a.xs + static_cast<uint64_t>(p) * (a.K / 32) + g;
        sdst = g * BM + row;
    }
    [[maybe_unused]] const float* msrc[MCH];
    [[maybe_unused]] int mdst[MCH];
    if constexpr (has_min<TY>()) {
#pragma unroll
        for (int k = 0; k < MCH; ++k) {
            const int c = tid + 256 * k, row = c >> 3, g = c & 7, p = off + (row < cnt ? row : 0);
            msrc[k] = a.xsum + static_cast<uint64_t>(p) * (a.K / 16) + g;
            mdst[k] = g * BM + row;
        }
    }
    const uint8_t* wsrc[WCH];
    int wdst[WCH];
    const uint8_t* wend[WCH];   // the row's end for the matrix's last row, nullptr for every other row
#pragma unroll
    for (int k = 0; k < WCH; ++k) {
        const int c = tid + 256 * k, r = c / RC, ch = c % RC;
        int grow = n0 + r;
        if (grow >= a.n_out) grow = a.n_out - 1;
        wsrc[k] = wb0 + static_cast<uint64_t>(grow) * a.row_bytes + ch * 16;
        wdst[k] = r * RP + ch * 16;
        wend[k] = grow + 1 == a.n_out ? wb0 + static_cast<uint64_t>(grow + 1) * a.row_bytes : nullptr;
    }

    auto issue_w = [&](int sb, int wbuf) {
        uint8_t* raw = smem + wbuf * kWBytes;
#pragma unroll
        for (int k = 0; k < WCH; ++k) {
            if (256 * k + tid < 128 * RC) {   // the row's window starts at the 16-byte floor of its super-block
                const uint8_t* p = wsrc[k] + static_cast<uint64_t>(sb) * SBB;
                const uint8_t* src = reinterpret_cast<const uint8_t*>(reinterpret_cast<uintptr_t>(p) & ~static_cast<uintptr_t>(15));
                cp_async16_bounded(raw + wdst[k], src, wend[k] ? static_cast<int>(wend[k] - src) : 16);
            }
        }
    };
    auto issue_x = [&](int sb, int h, int buf) {
        uint8_t* xb = smem + WB * kWBytes + buf * kXBuf;
        float* sxs = reinterpret_cast<float*>(xb + NT * BM * kDXP);
        const int ko = sb * 256 + h * 128;
#pragma unroll
        for (int k = 0; k < XCH; ++k) cp_async16(xb + xdst[k], xsrc[k] + ko);
        if (BM * 4 >= 256 || tid < BM * 4) cp_async4(sxs + sdst, ssrc + sb * 8 + h * 4);
        if constexpr (has_min<TY>()) {
            float* sms = sxs + BM * 4;
#pragma unroll
            for (int k = 0; k < MCH; ++k) cp_async4(sms + mdst[k], msrc[k] + sb * 16 + h * 8);
        }
    };

    float acc[TN][4];
#pragma unroll
    for (int n = 0; n < TN; ++n)
#pragma unroll
        for (int i = 0; i < 4; ++i) acc[n][i] = 0.f;

    // one half super-block (hc: 0 or 1) from an activation buffer and this thread's two rows
    auto compute = [&](auto hc, const uint8_t* const* rp, const float* dsc, const uint8_t* xb) {
        constexpr int h = decltype(hc)::value;
        const float* sxs = reinterpret_cast<const float*>(xb + NT * BM * kDXP);
        [[maybe_unused]] const float* sms = sxs + BM * 4;
#pragma unroll
        for (int ii = 0; ii < 8; ii += KS) {
            const int i = 8 * h + ii;
            uint32_t A[KS][2];
            float SW[2], MN[2];
            uint32_t B[KS][NT][TN];
#pragma unroll
            for (int s = 0; s < KS; ++s) {
#pragma unroll
                for (int hh = 0; hh < 2; ++hh) {
                    float sc, mnv = 0.f;
                    frag_decode<TY>(rp[hh], dsc[hh], i + s, tq, s_tab, s_sgn, A[s][hh], sc, mnv);
                    if (s == 0) {
                        SW[hh] = sc;
                        MN[hh] = mnv;
                    }
                }
#pragma unroll
                for (int t = 0; t < NT; ++t) {
                    if constexpr (TN >= 4) {
#pragma unroll
                        for (int p = 0; p < TN / 4; ++p)
                            ldsm_x4(B[s][t][4 * p], B[s][t][4 * p + 1], B[s][t][4 * p + 2], B[s][t][4 * p + 3],
                                    xb + (t * BM + (4 * p + (lane >> 3)) * 8 + (lane & 7)) * kDXP + (ii + s) * 16);
                    } else {
#pragma unroll
                        for (int p = 0; p < TN / 2; ++p)
                            ldsm_x2(B[s][t][2 * p], B[s][t][2 * p + 1],
                                    xb + (t * BM + (2 * p + ((lane >> 3) & 1)) * 8 + (lane & 7)) * kDXP + (ii + s) * 16);
                    }
                }
            }
#pragma unroll
            for (int tn = 0; tn < TN; ++tn) {
                // two planes: the exact integer 128 a + b converted once (the fp32 recombination's value)
                constexpr int kInit = NT == 2 ? 0 : kMagic;
                int d[NT][4];
#pragma unroll
                for (int t = 0; t < NT; ++t) {
                    mma_s8(d[t], A[0][0], A[0][1], B[0][t][tn], kInit, kInit, kInit, kInit);
#pragma unroll
                    for (int s = 1; s < KS; ++s) mma_s8(d[t], A[s][0], A[s][1], B[s][t][tn], d[t][0], d[t][1], d[t][2], d[t][3]);
                }
                const float2 sx = *reinterpret_cast<const float2*>(sxs + (ii >> 1) * BM + tn * 8 + 2 * tq);
                [[maybe_unused]] float2 m0 = make_float2(0.f, 0.f), m1 = m0;
                if constexpr (has_min<TY>()) {
                    m0 = *reinterpret_cast<const float2*>(sms + ii * BM + tn * 8 + 2 * tq);
                    if constexpr (GS == 32) m1 = *reinterpret_cast<const float2*>(sms + (ii + 1) * BM + tn * 8 + 2 * tq);
                }
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    float v;
                    if constexpr (NT == 2) {
                        v = __int2float_rn(d[0][q] * 128 + d[1][q]);
                    } else {
                        v = __int_as_float(d[0][q]) - kMagicF;
#pragma unroll
                        for (int t = 1; t < NT; ++t) v = fmaf(v, 128.0f, __int_as_float(d[t][q]) - kMagicF);
                    }
                    const float sw = SW[q >> 1];
                    const float sxv = (q & 1) ? sx.y : sx.x;
                    acc[tn][q] = fmaf(sw * sxv, v, acc[tn][q]);
                    if constexpr (has_min<TY>()) {   // minus min x sum of the group's activations
                        const float xg = GS == 32 ? ((q & 1) ? m0.y + m1.y : m0.x + m1.x) : ((q & 1) ? m0.y : m0.x);
                        acc[tn][q] = fmaf(-MN[q >> 1], xg, acc[tn][q]);
                    }
                }
            }
        }
    };

    uint32_t rlow[2];   // low bits of the address of this thread's rows, super-block 0
#pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
        int grow = n0 + wid * 16 + gq + hh * 8;
        if (grow >= a.n_out) grow = a.n_out - 1;
        rlow[hh] = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(wb0 + static_cast<uint64_t>(grow) * a.row_bytes));
    }

    const int nsb = a.K >> 8;
    __syncthreads();
    if constexpr (WB == 2) issue_w(0, 0);
    issue_x(0, 0, 0);
    cp_async_commit();
    for (int sb = 0; sb < nsb; ++sb) {
        const uint8_t* wraw = smem + (WB == 2 ? (sb & 1) : 0) * kWBytes;
        cp_async_wait_all();
        __syncthreads();
        if constexpr (WB == 1) {
            issue_w(sb, 0);
            cp_async_commit();
            cp_async_wait_all();
            __syncthreads();
        }
#if __CUDA_ARCH__ >= 800
        issue_x(sb, 1, 1);
        if constexpr (WB == 2) {
            if (sb + 1 < nsb) issue_w(sb + 1, (sb + 1) & 1);
        }
        cp_async_commit();

        const uint8_t* rp[2];
        float dsc[2];
#pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
            const int r = wid * 16 + gq + hh * 8;
            rp[hh] = wraw + r * RP + ((rlow[hh] + sb * SBB) & 15);
            dsc[hh] = __half2float(__ushort_as_half(*reinterpret_cast<const unsigned short*>(rp[hh] + d_offset<TY>())));
        }
        compute(std::integral_constant<int, 0>{}, rp, dsc, smem + WB * kWBytes);

        cp_async_wait_all();
        __syncthreads();
        if (sb + 1 < nsb) {
            issue_x(sb + 1, 0, 0);
            cp_async_commit();
        }
        compute(std::integral_constant<int, 1>{}, rp, dsc, smem + WB * kWBytes + kXBuf);
#else
        const uint8_t* rp[2];
        float dsc[2];
#pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
            const int r = wid * 16 + gq + hh * 8;
            rp[hh] = wraw + r * RP + ((rlow[hh] + sb * SBB) & 15);
            dsc[hh] = __half2float(__ushort_as_half(*reinterpret_cast<const unsigned short*>(rp[hh] + d_offset<TY>())));
        }
        compute(std::integral_constant<int, 0>{}, rp, dsc, smem + WB * kWBytes);
        __syncthreads();
        issue_x(sb, 1, 1);
        __syncthreads();
        compute(std::integral_constant<int, 1>{}, rp, dsc, smem + WB * kWBytes + kXBuf);
        __syncthreads();
        if (sb + 1 < nsb) {
            if constexpr (WB == 2) issue_w(sb + 1, (sb + 1) & 1);
            issue_x(sb + 1, 0, 0);
        }
#endif
    }

    // all the loads of an accumulating product go out before the first add
    [[maybe_unused]] float yv[TN][4];
    if constexpr (MODE == kAcc) {
#pragma unroll
        for (int tn = 0; tn < TN; ++tn)
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const int tok = tn * 8 + 2 * tq + (q & 1), n = n0 + wid * 16 + gq + (q >= 2 ? 8 : 0);
                yv[tn][q] = (tok < cnt && n < a.n_out) ? a.y[static_cast<int64_t>(off + tok) * a.ldy + n] : 0.f;
            }
    }
#pragma unroll
    for (int tn = 0; tn < TN; ++tn) {
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const int tok = tn * 8 + 2 * tq + (q & 1);
            if (tok >= cnt) continue;
            const int n = n0 + wid * 16 + gq + (q >= 2 ? 8 : 0);
            if (n >= a.n_out) continue;
            float* yp = a.y + static_cast<int64_t>(off + tok) * a.ldy + n;
            if constexpr (MODE == kAcc) *yp = yv[tn][q] + acc[tn][q];
            else *yp = acc[tn][q];
        }
    }
}

template <uint32_t TY, int NT, int BM, int MODE>
bool launch_dense(const Args& a, int T, int n_out, cudaStream_t s) {
    constexpr size_t smem = dn_smem<TY, NT, BM>();
    static int configured = 0;
    if (configured < 0) return false;
    if (configured == 0) {
        if (cudaFuncSetAttribute(dense_kernel<TY, NT, BM, MODE>, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem)) != cudaSuccess) {
            cudaGetLastError();
            configured = -1;
            return false;
        }
        configured = 1;
    }
    const unsigned grid = static_cast<unsigned>(((n_out + 127) / 128) * ((T + BM - 1) / BM));
    dense_kernel<TY, NT, BM, MODE><<<grid, 256, smem, s>>>(a);
    return cudaGetLastError() == cudaSuccess;
}

template <int NT, int BM, int MODE>
bool dispatch_dn(uint32_t type, const Args& a, int T, int n_out, cudaStream_t s) {
    auto go = [&](auto ty) { return launch_dense<decltype(ty)::value, NT, BM, MODE>(a, T, n_out, s); };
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

// Whether the fragment kernel can take this expert stack: an i-quant with 16-byte aligned rows (IQ2_S), or any

}  // namespace

bool dispatch_dn_split(int nt, int bm, int mode, uint32_t type, const Args& a, int T, int n_out, cudaStream_t s) {
    if (nt == 2 && bm == 64 && mode == kAcc) return dispatch_dn<2, 64, kAcc>(type, a, T, n_out, s);
    if (nt == 2 && bm == 64 && mode == kStore) return dispatch_dn<2, 64, kStore>(type, a, T, n_out, s);
    if (nt == 3 && bm == 32 && mode == kAcc) return dispatch_dn<3, 32, kAcc>(type, a, T, n_out, s);
    if (nt == 3 && bm == 32 && mode == kStore) return dispatch_dn<3, 32, kStore>(type, a, T, n_out, s);
    return false;
}

}  // namespace limbo::cuda
