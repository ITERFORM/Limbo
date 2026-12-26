// Copyright (c) 2026 ITERFORM. SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-ITERFORM-Commercial
// src/cuda/gemm_frag.cuh — shared fragment-decode helpers and split-TU dispatch declarations for gemm_moe.cu,
// gemm_dense.cu, and gemm.cu (keeps each TU well under cicc memory/time spikes on sm_61/CI runners).
#pragma once

#include <cuda_fp16.h>
#include <cstdint>

#include "gemm_mmq.cuh"
#include "limbo/quants.hpp"
#include "limbo/types.hpp"

namespace limbo::cuda {

namespace frag {

using namespace mmq;

constexpr int kXP = 256 + 16;  // pitch in bytes of an activation row of one super-block stage

template <uint32_t TY>
__host__ __device__ constexpr int raw_chunks() {
    return TY == kIQ2_S ? 7 : TY == kQ6_K ? 15 : TY == kQ4_K ? 9 : TY == kQ5_K ? 11 : TY == kIQ3_XXS ? 7 : TY == kIQ2_XXS ? 5 : TY == kIQ2_XS ? 6
         : TY == kQ2_K ? 7 : TY == kQ8_0 ? 17 : TY == kIQ4_XS ? 9 : 8;   // the super-block from an even offset in a 16-byte window (IQ2_S: 82 bytes from any offset);
}
// Byte offset of the fp16 super-block scale d inside a super-block.
template <uint32_t TY>
__host__ __device__ constexpr int d_offset() {
    return TY == kQ6_K ? 208 : TY == kQ2_K ? 80 : TY == kQ3_K ? 108 : 0;
}

__device__ __forceinline__ void cp_async16(void* dst, const void* src) {
    #if __CUDA_ARCH__ >= 800
    const uint32_t d = static_cast<uint32_t>(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(d), "l"(src));
#else
    *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(src);
#endif
}

// The same 16-byte window copy, bounded: `avail` is how many of the 16 bytes exist at src, and the rest of the slot is
// zeroed. The weight window of the fragment kernels is a whole number of 16-byte chunks and a row ends inside it, so
// for the LAST row of a matrix the unbounded form reads up to 18 bytes past the end of the weight allocation (every
// other row's tail is the next row's first bytes, inside the allocation). Nothing is decoded from those bytes: the
// kernels read only the super-block's own SBB bytes out of the window.
__device__ __forceinline__ void cp_async16_bounded(void* dst, const void* src, int avail) {
    if (avail >= 16) {
        cp_async16(dst, src);
        return;
    }
    // cp.async's src-size form only takes 4, 8 or 16, so a short tail is written one byte at a time (at most one chunk
    // a row, one row a block: the cost is not measurable) and every read stays inside the bytes that exist
    uint8_t* d = static_cast<uint8_t*>(dst);
    const uint8_t* s = static_cast<const uint8_t*>(src);
    for (int i = 0; i < 16; ++i) d[i] = i < avail ? s[i] : 0;
}
__device__ __forceinline__ void cp_async_commit() {
#if __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::);
#endif
}
__device__ __forceinline__ void cp_async_wait_all() {
#if __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group 0;\n" ::);
#endif
}

// The A-fragment word (columns 4t..4t+3 of the 16 of step i) and the weight scale of that step for one row,
// from the raw super-block at rp in shared memory; mn: the group's minimum (formats with one, has_min).
template <uint32_t TY>
__device__ __forceinline__ void frag_decode(const uint8_t* rp, float d, int i, int t, const uint32_t* tab, const uint8_t* sgn,
                                            uint32_t& areg, float& scale, float& mn) {
    const int m = 2 * i + (t >> 1);  // the 8-column group
    // columns 16i + 4t .. +3: 32-group i / 2, 8-group l inside it, the low (e 0) or high half of that 8-group
    const int ib32 = i >> 1, l = m & 3, e = t & 1;
    if constexpr (TY == kQ8_0) {  // 8 blocks of (f16 d, 32 codes)
        const uint8_t* blk = rp + 34 * ib32;
        scale = __half2float(__ushort_as_half(*reinterpret_cast<const unsigned short*>(blk)));
        areg = ld32_2(blk + 2 + 16 * (i & 1) + 4 * t);
    } else if constexpr (TY == kIQ4_XS) {  // 4-bit codes into the non-linear table (sgn holds it), 6-bit scales minus 32
        const int sh = rp[2] | (rp[3] << 8), sl = rp[4 + (ib32 >> 1)];
        const int ls = ((sl >> (4 * (ib32 & 1))) & 0xf) | (((sh >> (2 * ib32)) & 3) << 4);
        scale = d * static_cast<float>(ls - 32);
        const uint32_t w = ld32_2(rp + 8 + 16 * ib32 + 4 * t);
        const int sh4 = (i & 1) ? 4 : 0;
        const int8_t* nl = reinterpret_cast<const int8_t*>(sgn);
        uint32_t o = 0;
#pragma unroll
        for (int k = 0; k < 4; ++k) o |= (static_cast<uint32_t>(nl[(w >> (8 * k + sh4)) & 0xf]) & 0xffu) << (8 * k);
        areg = o;
    } else if constexpr (TY == kIQ3_XXS) {
        const uint32_t word = ld32_2(rp + 66 + 4 * ib32);
        scale = d * (0.5f + static_cast<float>(word >> 28)) * 0.5f;
        const unsigned sg = sgn[(word >> (7 * l)) & 127];
        areg = negate_where(tab[rp[2 + 4 * i + t]], sign_bytes(e ? (sg >> 4) : sg));
    } else if constexpr (TY == kIQ2_XXS) {
        const uint32_t idxw = ld32_2(rp + 2 + 8 * ib32), sgnw = ld32_2(rp + 6 + 8 * ib32);
        scale = d * (0.5f + static_cast<float>(sgnw >> 28)) * 0.25f;
        const uint2 gg = reinterpret_cast<const uint2*>(tab)[(idxw >> (8 * l)) & 0xff];
        const unsigned sg = sgn[(sgnw >> (7 * l)) & 127];
        areg = negate_where(e ? gg.y : gg.x, sign_bytes(e ? (sg >> 4) : sg));
    } else if constexpr (TY == kIQ2_XS) {
        const unsigned q = ld16(rp + 2 + 2 * m);
        const uint8_t scb = rp[66 + ib32];
        scale = d * (0.5f + static_cast<float>((i & 1) ? (scb >> 4) : (scb & 0xf))) * 0.25f;
        const uint2 gg = reinterpret_cast<const uint2*>(tab)[q & 511];
        const unsigned sg = sgn[q >> 9];
        areg = negate_where(e ? gg.y : gg.x, sign_bytes(e ? (sg >> 4) : sg));
    } else if constexpr (TY == kQ2_K) {
        // value 128 half + 32 j + 16 h + l: 2-bit field j of byte 32 half + 16 h + l, scale and minimum of 16-group 8 half + 2 j + h
        const int half = i >> 3, j = (i >> 1) & 3, h = i & 1;
        const unsigned scb = rp[8 * half + 2 * j + h];
        scale = d * static_cast<float>(scb & 15);
        mn = __half2float(__ushort_as_half(*reinterpret_cast<const unsigned short*>(rp + 82))) * static_cast<float>(scb >> 4);
        areg = (ld32_2(rp + 16 + 32 * half + 16 * h + 4 * t) >> (2 * j)) & 0x03030303u;
    } else if constexpr (TY == kQ3_K) {
        // as Q2_K plus the high bit (bit 4 half + j of hmask[16 h + l]: set = the code, clear = 4 less), the 6-bit scale minus 32
        const int half = i >> 3, j = (i >> 1) & 3, h = i & 1;
        const int is = 8 * half + 2 * j + h, g = is >> 2, i4 = is & 3;
        const unsigned lob = rp[96 + (g & 1) * 4 + i4];
        const int slo = (g >> 1) ? static_cast<int>((lob >> 4) & 15) : static_cast<int>(lob & 15);
        const int shi = (rp[104 + i4] >> (2 * g)) & 3;
        scale = d * static_cast<float>((slo | (shi << 4)) - 32);
        const int o16 = 16 * h + 4 * t;
        areg = __vsub4(((ld32_2(rp + 32 + 32 * half + o16) >> (2 * j)) & 0x03030303u) | (((ld32_2(rp + o16) >> (4 * half + j)) & 0x01010101u) << 2),
                       0x04040404u);
    } else if constexpr (TY == kQ4_K || TY == kQ5_K) {
        // group s32 of 32 columns, its 64-column chunk c and nibble g, position p inside it
        const int s32 = i >> 1, c = s32 >> 1, g = s32 & 1, p = 16 * (i & 1) + 4 * t;
        int sc, mi;
        k4_scale_min(s32, rp + 4, sc, mi);
        scale = d * static_cast<float>(sc);
        mn = __half2float(__ushort_as_half(*reinterpret_cast<const unsigned short*>(rp + 2))) * static_cast<float>(mi);
        if constexpr (TY == kQ4_K) {
            areg = (ld32_2(rp + 16 + 32 * c + p) >> (4 * g)) & 0x0F0F0F0Fu;
        } else {   // the fifth bit: bit s32 of the bytes qh[p .. p + 3]
            areg = ((ld32_2(rp + 48 + 32 * c + p) >> (4 * g)) & 0x0F0F0F0Fu) | (((ld32_2(rp + 16 + p) >> s32) & 0x01010101u) << 4);
        }
    } else if constexpr (TY == kIQ2_S) {
        const int ib32 = i >> 1, l4 = 2 * (i & 1) + (t >> 1);
        const unsigned idx = static_cast<unsigned>(rp[2 + m]) | ((static_cast<unsigned>(rp[66 + ib32]) << (8 - 2 * l4)) & 0x300u);
        const uint32_t sel = tab[idx];
        const uint32_t s16 = (t & 1) ? (sel >> 16) : (sel & 0xFFFFu);
        const uint32_t g = __byte_perm(0x002b1908u, 0u, s16);
        const unsigned sg = rp[34 + m];
        areg = negate_where(g, sign_bytes((t & 1) ? (sg >> 4) : sg));
        const uint8_t scb = rp[74 + ib32];
        const int nib = (i & 1) ? (scb >> 4) : (scb & 0xf);
        scale = d * (0.5f + static_cast<float>(nib)) * 0.25f;
    } else if constexpr (TY == kQ6_K) {
        // columns 16i + 4t .. +3: half-block h, 32-run qi, offset l inside the run (the natural order of decode8q)
        const int half = i >> 3, qi = (i >> 1) & 3, l = (i & 1) * 16 + t * 4;
        const uint32_t l4 = ld32_2(rp + half * 64 + (qi & 1) * 32 + l), h4 = ld32_2(rp + 128 + half * 32 + l);
        const uint32_t v = ((l4 >> ((qi >> 1) * 4)) & 0x0F0F0F0Fu) | (((h4 >> (2 * qi)) & 0x03030303u) << 4);
        areg = ((v | 0x80808080u) - 0x20202020u) ^ 0x80808080u;  // v - 32 per byte
        scale = d * static_cast<float>(static_cast<int8_t>(rp[192 + half * 8 + qi * 2 + (i & 1)]));
    } else {  // IQ3_S
        const int l = 2 * (i & 1) + (t >> 1);
        const unsigned qhb = rp[66 + (i >> 1)];
        const unsigned idx = static_cast<unsigned>(rp[2 + 2 * m + (t & 1)]) | ((qhb << (8 - 2 * l - (t & 1))) & 256u);
        const uint32_t g = tab[idx];
        const unsigned sg = rp[74 + m];
        areg = negate_where(g, sign_bytes((t & 1) ? (sg >> 4) : sg));
        const uint8_t scb = rp[106 + (i >> 2)];
        const int nib = ((i >> 1) & 1) ? (scb >> 4) : (scb & 0xf);
        scale = d * (1.f + 2.f * static_cast<float>(nib));
    }
}

template <uint32_t TY, int BM>
__host__ __device__ constexpr size_t moe_static_smem_bytes() {
    constexpr size_t tab_elems = (TY == kIQ2_S || TY == kIQ2_XS) ? 1024 : (TY == kIQ3_S || TY == kIQ2_XXS) ? 512 : (TY == kIQ3_XXS) ? 256 : 1;
    constexpr size_t sgn_bytes = (TY == kIQ3_XXS || TY == kIQ2_XXS || TY == kIQ2_XS) ? 128 : (TY == kIQ4_XS) ? 16 : 1;
    return tab_elems * sizeof(uint32_t) + sgn_bytes + size_t(BM) * sizeof(int);
}

template <uint32_t TY, int NT, int BM, int MODE, int NBUF>
__host__ __device__ constexpr size_t moe_smem_bytes() {
    return size_t(NBUF) * (size_t(128) * raw_chunks<TY>() * 16 + size_t(NT) * BM * kXP + size_t(BM) * 8 * 4 + (has_min<TY>() ? size_t(BM) * 16 * 4 : 0));
}

template <uint32_t TY, int NT, int BM, int MODE, int NBUF>
__host__ __device__ constexpr size_t moe_total_smem_bytes() {
    return moe_smem_bytes<TY, NT, BM, MODE, NBUF>() + moe_static_smem_bytes<TY, BM>();
}

}  // namespace frag

bool dispatch_moe_type_split(int nt, int bm, int mode, int nbuf, int mt, uint32_t type, const mmq::Args& a, dim3 grid, cudaStream_t s);
bool dispatch_frag_split(int bm, int mode, int nbuf, int mt, int nt, uint32_t type, const mmq::Args& a, dim3 grid, cudaStream_t s);
bool dispatch_dn_split(int nt, int bm, int mode, uint32_t type, const mmq::Args& a, int T, int n_out, cudaStream_t s);

}  // namespace limbo::cuda
