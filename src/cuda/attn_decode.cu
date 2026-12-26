// Copyright (c) 2026 ITERFORM. SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-ITERFORM-Commercial
// src/cuda/attn_decode.cu — full attention for the decode step and verify windows (T = 1..8 query rows).
//
// Model math (bench/rung1-graph-spec.md): q and k are RMS-normed per head, partially rotated (NEOX, first
// rope_dim dims), k and v go to the f16 cache, scores are q.k * scale in float, softmax in float, the output is
// the probability-weighted V times the sigmoid of the gate half of q_full.
//
// The attention itself is a split flash-decode (docs/donors/kindi.md 2.4): the positions are cut into chunks of
// 256 at fixed absolute boundaries, a block per (KV head, chunk, row) scores its chunk for the 8 query heads that
// share the KV head, so every K row and every V column is read from memory once for all 8 heads, and writes the
// chunk's (max, sum, numerator). A second kernel merges the chunks in position order. The chunk boundaries, the
// lane mapping and every reduction tree are fixed, so a row's result is the same whatever the number of rows in
// the launch or the length of the context beyond it.
//
// Q8/Q4 pools with a group of at most 8 take attn_tc_kernel at every row count (K/V read once per 8 row-head pairs).
//
// Paging (docs/paged-kv.md): a chunk's rows live in page pt[chunk] of the pool (pt null: the chunk is its own page, the contiguous
// layout, which the MTP block's small cache keeps). Page p owns positions [p*256, p*256+256): K and the Q8 / Q4 planes are indexed
// by p*256 + position-in-page, an f16 V page is [kv head][256 dims][256 positions] (vpg elements a page, vst a dimension row).
#include <cfloat>
#include <cmath>
#include <cstdlib>

#include "dec_ops.hpp"
#include "limbo/cuda/arch_caps.hpp"
#include "limbo/cuda/kv.hpp"
#include "sm61_ptx.cuh"

namespace limbo::cuda::dec {

namespace {

constexpr int kGMax = 12;    // widest query group per KV head the scorers instantiate (G = 8 and 12)
constexpr int kHD = 256;     // head dimension
constexpr int kCH = kAttnChunk;

__device__ __forceinline__ void cp_async16_a(void* dst, const void* src) {
    #if __CUDA_ARCH__ >= 800
    const uint32_t d = static_cast<uint32_t>(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(d), "l"(src));
#else
    *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(src);
#endif
}
__device__ __forceinline__ void cp_async_commit_a() {
#if __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::);
#endif
}
__device__ __forceinline__ void cp_async_wait_all_a() {
#if __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group 0;\n" ::);
#endif
}

__device__ __forceinline__ float sigmoid_d(float x) { return 1.0f / (1.0f + expf(-x)); }

template <typename T>
__device__ __forceinline__ T warp_sum_d(T v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__device__ __forceinline__ float warp_max_d(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

template <typename T>
__device__ __forceinline__ T block_sum_d(T v, T* sm) {
    v = warp_sum_d(v);
    if ((threadIdx.x & 31) == 0) sm[threadIdx.x >> 5] = v;
    __syncthreads();
    T r = 0;
    for (int i = 0; i < static_cast<int>(blockDim.x >> 5); ++i) r += sm[i];
    __syncthreads();
    return r;
}

// The page of a position (pt null: the chunk index itself) and its row on the pool's position axis.
__device__ __forceinline__ int page_of(const int* pt, int pos) { return pt ? pt[pos / kCH] : pos / kCH; }
__device__ __forceinline__ int64_t page_pos(const int* pt, int pos) { return static_cast<int64_t>(page_of(pt, pos)) * kCH + pos % kCH; }

// ---- preparation: the same arithmetic as ops::attn_prep, for T rows ---------------------------------------
// The rotation with M-RoPE's three positions: pair i takes its position from lane i % 3 (docs/vision.md
// §5; qwen4exp declares sections [11,11,10] = exactly how many pairs each lane gets). Equal positions make it
// rope_elem_d bit for bit, so the plain path never changes under it.
__device__ __forceinline__ float rope_elem_m(const float* sv, int d, int p0, int p1, int p2, double base, int rope_dim) {
    const int pairs = rope_dim / 2;
    if (d >= rope_dim) return sv[d];
    const int i = d < pairs ? d : d - pairs;
    const int lane = i % 3;
    const int pos = lane == 0 ? p0 : lane == 1 ? p1 : p2;
    const double theta = static_cast<double>(pos) / pow(base, 2.0 * i / static_cast<double>(rope_dim));
    const float c = static_cast<float>(cos(theta)), sn = static_cast<float>(sin(theta));
    const float a = sv[i], b = sv[i + pairs];
    return d < pairs ? __fsub_rn(__fmul_rn(a, c), __fmul_rn(b, sn)) : __fadd_rn(__fmul_rn(a, sn), __fmul_rn(b, c));
}

// grid (n_head + 2 * n_head_kv, T), block hd (256).
__global__ void attn_prep_kernel(const float* qfull, const float* kbuf, const float* vbuf, const float* qn, const float* kn,
                                 float* q_out, __half* kc, __half* vc, const int* pos0_dev, const int* pt, int vpg, int vst,
                                 double eps, double base, int rope_dim, int n_head, int n_head_kv, int hd,
                                 const int* rope3, int rope_shift, const int32_t* rows_pos) {
    __shared__ double sm[32];
    __shared__ float sv[256];
    __shared__ float s_inv;
    const int b = blockIdx.x, t = blockIdx.y, d = threadIdx.x;  // blockDim.x == hd == 256
    const int pos = rows_pos ? rows_pos[t] : *pos0_dev + t;
    int rp0, rp1, rp2;
    if (rope3) {
        rp0 = rope3[3 * t];
        rp1 = rope3[3 * t + 1];
        rp2 = rope3[3 * t + 2];
    } else {
        rp0 = rp1 = rp2 = pos + rope_shift;
    }
    const int64_t kvw = static_cast<int64_t>(n_head_kv) * hd;
    if (b < n_head) {
        const float* src = qfull + (static_cast<int64_t>(t) * n_head + b) * 2 * hd;
        const double v = src[d];
        const double ss = block_sum_d(v * v, sm);
        if (d == 0) s_inv = static_cast<float>(1.0 / sqrt(ss / hd + eps));
        __syncthreads();
        const float inv = s_inv;
        sv[d] = src[d] * inv * qn[d];
        __syncthreads();
        q_out[(static_cast<int64_t>(t) * n_head + b) * hd + d] = rope_elem_m(sv, d, rp0, rp1, rp2, base, rope_dim);
    } else if (b < n_head + n_head_kv) {
        const int kh = b - n_head;
        const float* src = kbuf + t * kvw + static_cast<int64_t>(kh) * hd;
        const double v = src[d];
        const double ss = block_sum_d(v * v, sm);
        if (d == 0) s_inv = static_cast<float>(1.0 / sqrt(ss / hd + eps));
        __syncthreads();
        const float inv = s_inv;
        sv[d] = src[d] * (inv * kn[d]);
        __syncthreads();
        kc[page_pos(pt, pos) * kvw + static_cast<int64_t>(kh) * hd + d] = __float2half_rn(rope_elem_m(sv, d, rp0, rp1, rp2, base, rope_dim));
    } else {
        const int vh = b - n_head - n_head_kv;
        vc[static_cast<int64_t>(page_of(pt, pos)) * vpg + (static_cast<int64_t>(vh) * hd + d) * vst + pos % kCH] =
            __float2half_rn(vbuf[t * kvw + static_cast<int64_t>(vh) * hd + d]);
    }
}

// ---- split flash-decode -------------------------------------------------------------------------------------

__device__ __forceinline__ void unpack8(const uint4& r, float* f) {
    const __half2* h = reinterpret_cast<const __half2*>(&r);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 t = __half22float2(h[i]);
        f[2 * i] = t.x;
        f[2 * i + 1] = t.y;
    }
}

// Butterfly reduce-scatter of 32 values per lane over the warp: lane L returns the sum over the warp of value L.
// 31 shuffles and 31 adds for 32 sums, against 160 shuffles for 32 separate warp reductions.
__device__ __forceinline__ float reduce_scatter32(const float (&v)[32], int lane) {
    float a[16], b[8], c[4], d[2];
    {
        const bool hi = (lane & 16) != 0;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            const float keep = hi ? v[i + 16] : v[i], send = hi ? v[i] : v[i + 16];
            a[i] = keep + __shfl_xor_sync(0xffffffffu, send, 16);
        }
    }
    {
        const bool hi = (lane & 8) != 0;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float keep = hi ? a[i + 8] : a[i], send = hi ? a[i] : a[i + 8];
            b[i] = keep + __shfl_xor_sync(0xffffffffu, send, 8);
        }
    }
    {
        const bool hi = (lane & 4) != 0;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float keep = hi ? b[i + 4] : b[i], send = hi ? b[i] : b[i + 4];
            c[i] = keep + __shfl_xor_sync(0xffffffffu, send, 4);
        }
    }
    {
        const bool hi = (lane & 2) != 0;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const float keep = hi ? c[i + 2] : c[i], send = hi ? c[i] : c[i + 2];
            d[i] = keep + __shfl_xor_sync(0xffffffffu, send, 2);
        }
    }
    const bool hi = (lane & 1) != 0;
    const float keep = hi ? d[1] : d[0], send = hi ? d[0] : d[1];
    return keep + __shfl_xor_sync(0xffffffffu, send, 1);
}

// grid (n_chunks_max, n_head_kv, T), block 256 (8 warps). Scratch layout: po[T][n_head][n_chunks_max][256] then
// pml[T][n_head][n_chunks_max][2].
template <int G, int GR = G>  // head slots per KV head: 8 (rung 1) or 12 (qwen4exp); GR of them real (6 for the 27Bs)
__global__ void __launch_bounds__(256, 2)
    attn_part_kernel(const float* __restrict__ q, const __half* __restrict__ kc, const __half* __restrict__ vc, float* po,
                     float* pml, const int* pos0_dev, int n_chunks_max, const int* pt, int vpg, int vst, float scale, int n_head,
                     int n_head_kv) {
    __shared__ __align__(16) float s_p[8][kCH];  // one band of 8 heads
    const int t = blockIdx.x, kh = blockIdx.y, c = blockIdx.z;   // rows fastest: a chunk's rows run together and share it in L2
    const int grp = n_head / n_head_kv;  // query heads per KV head (<= G; the slots past it are zero and not written)
    const int pos = *pos0_dev + t;
    const int start = c * kCH;
    if (start > pos) return;
    const int len = min(kCH, pos + 1 - start);
    const int pg = pt ? pt[c] : c, pbase = pg * kCH;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int64_t kvw = static_cast<int64_t>(n_head_kv) * kHD;

    // The query dims of every head of the group load once; the three phases below then run per band of 8
    // heads (reduce_scatter32 scatters 4 positions x 8 heads across the warp's 32 lanes), so a group of 12
    // is two bands and the arithmetic of a group of 8 is unchanged.
    float qr[G][8];
    {
        const float* qb = q + (static_cast<int64_t>(t) * n_head + kh * grp) * kHD + lane * 8;
#pragma unroll
        for (int h = 0; h < G; ++h) {
            const float4 a = (h < grp ? *reinterpret_cast<const float4*>(qb + h * kHD) : make_float4(0.f, 0.f, 0.f, 0.f)), b = (h < grp ? *reinterpret_cast<const float4*>(qb + h * kHD + 4) : make_float4(0.f, 0.f, 0.f, 0.f));
            qr[h][0] = a.x; qr[h][1] = a.y; qr[h][2] = a.z; qr[h][3] = a.w;
            qr[h][4] = b.x; qr[h][5] = b.y; qr[h][6] = b.z; qr[h][7] = b.w;
        }
    }
    for (int h0 = 0; h0 < G; h0 += 8) {
    // ---- scores: this lane owns dims 8*lane .. 8*lane+7 of every K row, a warp scores 4 positions per pass
    {
        const __half* kbase = kc + static_cast<int64_t>(kh) * kHD + lane * 8;
        uint4 kn[4];
        auto load_quad = [&](int qd, uint4 (&dst)[4]) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int pl = warp * 32 + qd * 4 + i;
                dst[i] = pl < len ? __ldg(reinterpret_cast<const uint4*>(kbase + (pbase + pl) * kvw)) : make_uint4(0, 0, 0, 0);
            }
        };
        load_quad(0, kn);
#pragma unroll 1
        for (int qd = 0; qd < 8; ++qd) {
            uint4 kr[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) kr[i] = kn[i];
            if (qd + 1 < 8) load_quad(qd + 1, kn);
            float v[32];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                float kf[8];
                unpack8(kr[i], kf);
#pragma unroll
                for (int h = 0; h < 8; ++h) {
                    float acc = 0.f;
                    if (h0 + h < GR) {
#pragma unroll
                        for (int j = 0; j < 8; ++j) acc = fmaf(qr[h0 + h][j], kf[j], acc);
                    }
                    v[i * 8 + h] = acc;
                }
            }
            const float sum = reduce_scatter32(v, lane);
            s_p[lane & 7][warp * 32 + qd * 4 + (lane >> 3)] = sum * scale;
        }
    }
    __syncthreads();

    // ---- softmax over the chunk: head h0 + warp belongs to warp warp
    {
        float m = -FLT_MAX;
        for (int p = lane; p < len; p += 32) m = fmaxf(m, s_p[warp][p]);
        m = warp_max_d(m);
        float l = 0.f;
        for (int p = lane; p < kCH; p += 32) {
            const float e = p < len ? expf(s_p[warp][p] - m) : 0.f;
            s_p[warp][p] = e;
            l += e;
        }
        l = warp_sum_d(l);
        if (lane == 0 && h0 + warp < grp) {
            float* o = pml + ((static_cast<int64_t>(t) * n_head + kh * grp + h0 + warp) * n_chunks_max + c) * 2;
            o[0] = m;
            o[1] = l;
        }
    }
    __syncthreads();

    // ---- numerators: V is [kv head][dim][position], so a warp reads 256 consecutive positions of one dimension
    // (a lane 8 of them), forms the 8 per-head partial dots, and reduce-scatters 4 dimensions x 8 heads at once
    {
        float pr[8][8];
#pragma unroll
        for (int h = 0; h < 8; ++h) {
            const float4 a = *reinterpret_cast<const float4*>(&s_p[h][lane * 8]), b = *reinterpret_cast<const float4*>(&s_p[h][lane * 8 + 4]);
            pr[h][0] = a.x; pr[h][1] = a.y; pr[h][2] = a.z; pr[h][3] = a.w;
            pr[h][4] = b.x; pr[h][5] = b.y; pr[h][6] = b.z; pr[h][7] = b.w;
        }
        const bool live = lane * 8 < len;
        const int rem = len - lane * 8;  // valid positions of this lane's group when it straddles the end
        const __half* vbase = vc + static_cast<int64_t>(pg) * vpg + (static_cast<int64_t>(kh) * kHD) * vst + lane * 8;
        uint4 vn[4];
        auto load_quad = [&](int qd, uint4 (&dst)[4]) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int d = warp * 32 + qd * 4 + i;
                dst[i] = live ? __ldg(reinterpret_cast<const uint4*>(vbase + static_cast<int64_t>(d) * vst)) : make_uint4(0, 0, 0, 0);
            }
        };
        load_quad(0, vn);
#pragma unroll 1
        for (int qd = 0; qd < 8; ++qd) {
            uint4 vr[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) vr[i] = vn[i];
            if (qd + 1 < 8) load_quad(qd + 1, vn);
            float v[32];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                float vf[8];
                unpack8(vr[i], vf);
                if (rem < 8) {
#pragma unroll
                    for (int j = 0; j < 8; ++j) vf[j] = j < rem ? vf[j] : 0.f;  // stale cache rows past the end
                }
#pragma unroll
                for (int h = 0; h < 8; ++h) {
                    float acc = 0.f;
                    if (h0 + h < GR) {
#pragma unroll
                        for (int j = 0; j < 8; ++j) acc = fmaf(pr[h][j], vf[j], acc);
                    }
                    v[i * 8 + h] = acc;
                }
            }
            const float sum = reduce_scatter32(v, lane);
            const int d = warp * 32 + qd * 4 + (lane >> 3), h = lane & 7;
            if (h0 + h < grp) po[((static_cast<int64_t>(t) * n_head + kh * grp + h0 + h) * n_chunks_max + c) * kHD + d] = sum;
        }
    }
    __syncthreads();
    }
}

// grid (n_head, T), block 256, dynamic smem n_chunks_max floats. out = (sum_c w_c o_c) / (sum_c w_c l_c) * gate; with unrot the
// merged output is rotated back first (a Q4 cache holds rotated values).
__global__ void __launch_bounds__(256)
    attn_combine_kernel(const float* __restrict__ po, const float* __restrict__ pml, const float* __restrict__ qfull,
                        float* out, const int* pos0_dev, int n_chunks_max, int n_head, bool unrot = false, int span = kCH) {
    extern __shared__ float s_w[];
    __shared__ float s_red[32];
    __shared__ float s_rot[256];
    const int head = blockIdx.x, t = blockIdx.y, d = threadIdx.x;
    const int pos = *pos0_dev + t;
    const int nc = pos / span + 1;
    const int64_t row = static_cast<int64_t>(t) * n_head + head;
    const float* ml = pml + row * n_chunks_max * 2;
    float m = -FLT_MAX;
    for (int c = d; c < nc; c += blockDim.x) m = fmaxf(m, ml[2 * c]);
    m = warp_max_d(m);
    if ((d & 31) == 0) s_red[d >> 5] = m;
    __syncthreads();
    float M = -FLT_MAX;
    for (int i = 0; i < static_cast<int>(blockDim.x >> 5); ++i) M = fmaxf(M, s_red[i]);
    for (int c = d; c < nc; c += blockDim.x) s_w[c] = expf(ml[2 * c] - M);
    __syncthreads();
    float L = 0.f, O = 0.f;
    const float* ob = po + row * n_chunks_max * kHD + d;
    for (int c = 0; c < nc; ++c) {
        const float w = s_w[c];
        L = fmaf(w, ml[2 * c + 1], L);
        O = fmaf(w, ob[static_cast<int64_t>(c) * kHD], O);
    }
    const float inv = L > 0.f ? 1.0f / L : 0.0f;
    const float g = sigmoid_d(qfull[row * 2 * kHD + kHD + d]);
    out[row * kHD + d] = (unrot ? kv_unrotate256(O * inv, s_rot) : O * inv) * g;
}


// ---- the same, over a Q8 cache (include/limbo/cuda/kv.hpp) ----------------------------------------------------------
// grid (n_head + 2 * n_head_kv, T), block hd (256): K and V of the position are quantised per block of 32 dimensions (a warp).
__global__ void attn_prep_q8_kernel(const float* qfull, const float* kbuf, const float* vbuf, const float* qn, const float* kn,
                                    float* q_out, int8_t* kq, uint16_t* ks, int8_t* vq, uint16_t* vs, const int* pos0_dev, const int* pt,
                                    double eps, double base, int rope_dim, int n_head, int n_head_kv, int hd,
                                    const int* rope3, int rope_shift,
                                    int res_pages, int8_t* hkq, uint16_t* hks, int8_t* hvq, uint16_t* hvs,
                                    const int32_t* rows_pos) {
    __shared__ double sm[32];
    __shared__ float sv[256];
    __shared__ float s_inv;
    const int b = blockIdx.x, t = blockIdx.y, d = threadIdx.x;
    const int pos = rows_pos ? rows_pos[t] : *pos0_dev + t;
    int rp0, rp1, rp2;
    if (rope3) {
        rp0 = rope3[3 * t];
        rp1 = rope3[3 * t + 1];
        rp2 = rope3[3 * t + 2];
    } else {
        rp0 = rp1 = rp2 = pos + rope_shift;
    }
    const int64_t kvw = static_cast<int64_t>(n_head_kv) * hd;
    if (b < n_head) {
        const float* src = qfull + (static_cast<int64_t>(t) * n_head + b) * 2 * hd;
        const double v = src[d];
        const double ss = block_sum_d(v * v, sm);
        if (d == 0) s_inv = static_cast<float>(1.0 / sqrt(ss / hd + eps));
        __syncthreads();
        const float inv = s_inv;
        sv[d] = src[d] * inv * qn[d];
        __syncthreads();
        q_out[(static_cast<int64_t>(t) * n_head + b) * hd + d] = rope_elem_m(sv, d, rp0, rp1, rp2, base, rope_dim);
    } else if (b < n_head + n_head_kv) {
        const int kh = b - n_head;
        const float* src = kbuf + t * kvw + static_cast<int64_t>(kh) * hd;
        const double v = src[d];
        const double ss = block_sum_d(v * v, sm);
        if (d == 0) s_inv = static_cast<float>(1.0 / sqrt(ss / hd + eps));
        __syncthreads();
        const float inv = s_inv;
        sv[d] = src[d] * (inv * kn[d]);
        __syncthreads();
        uint16_t dh;
        const int8_t q = kv_quant_lane(rope_elem_m(sv, d, rp0, rp1, rp2, base, rope_dim), &dh);
        const int pg = pt ? pt[pos >> 8] : -1;
        const bool oh = (res_pages > 0 && pg >= res_pages && hkq != nullptr);
        const int64_t ppos = (pg >= 0) ? (static_cast<int64_t>(oh ? (pg - res_pages) : pg) * 256 + (pos & 255)) : page_pos(pt, pos);
        const int64_t row = ppos * n_head_kv + kh;
        (oh ? hkq : kq)[row * hd + d] = q;
        if ((d & 31) == 0) (oh ? hks : ks)[row * (hd / kKvBlock) + (d >> 5)] = dh;
    } else {
        const int vh = b - n_head - n_head_kv;
        uint16_t dh;
        const int8_t q = kv_quant_lane(vbuf[t * kvw + static_cast<int64_t>(vh) * hd + d], &dh);
        const int pg = pt ? pt[pos >> 8] : -1;
        const bool oh = (res_pages > 0 && pg >= res_pages && hvq != nullptr);
        const int64_t ppos = (pg >= 0) ? (static_cast<int64_t>(oh ? (pg - res_pages) : pg) * 256 + (pos & 255)) : page_pos(pt, pos);
        const int64_t row = ppos * n_head_kv + vh;
        (oh ? hvq : vq)[row * hd + d] = q;
        if ((d & 31) == 0) (oh ? hvs : vs)[row * (hd / kKvBlock) + (d >> 5)] = dh;
    }
}

__device__ __forceinline__ void unpack8_i8(const uint2& r, float* f) {
    const uint32_t w[2] = {r.x, r.y};
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) f[4 * i + j] = static_cast<float>(static_cast<int8_t>(w[i] >> (8 * j)));
}

// grid (n_chunks_max, n_head_kv, T), block 256. Scores: a warp scores 4 positions per pass (a lane owns 8 dimensions of a K row,
// the scale of its block of 32 multiplies the lane's partial dot); numerators: warp w owns dimensions 32w..32w+31 and walks the
// chunk's positions, one int8 per lane per position, so the partial numerators need no cross-lane reduction.
template <int G, int GR = G, bool Tree = false>  // head slots per KV head: 8 (rung 1) or 12 (qwen4exp); GR of them real (6 for the 27Bs)
__global__ void __launch_bounds__(256, 2)
    attn_part_q8_kernel(const float* __restrict__ q, const int8_t* __restrict__ kq, const uint16_t* __restrict__ ks,
                        const int8_t* __restrict__ vq, const uint16_t* __restrict__ vs, float* po, float* pml, const int* pos0_dev,
                        int n_chunks_max, const int* pt, float scale, int n_head, int n_head_kv,
                        int res_pages, const int8_t* __restrict__ hkq, const uint16_t* __restrict__ hks,
                        const int8_t* __restrict__ hvq, const uint16_t* __restrict__ hvs,
                        const int32_t* __restrict__ rows_pos, const uint64_t* __restrict__ attn_mask) {
    __shared__ __align__(16) float s_pt[kCH][G];  // scores, then probabilities: [position][head]
    const int t = blockIdx.x, kh = blockIdx.y, c = blockIdx.z;   // rows fastest: a chunk's rows run together and share it in L2
    const int grp = n_head / n_head_kv;  // query heads per KV head (<= G; the slots past it are zero and not written)
    const int pos = Tree ? rows_pos[t] : *pos0_dev + t;
    const int start = c * kCH;
    if (start > pos) return;
    const int len = min(kCH, pos + 1 - start);
    const int pg = pt ? pt[c] : c;
    const bool on_host = (res_pages > 0 && pg >= res_pages && hkq != nullptr);
    if (on_host) { kq = hkq; ks = hks; vq = hvq; vs = hvs; }
    const int pbase = (on_host ? (pg - res_pages) : pg) * kCH;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int64_t nbl = kHD / kKvBlock;  // scales per row
    const int tree_pos0 = Tree ? rows_pos[0] : 0;   // first position of the tree window
    const uint64_t mask = Tree ? attn_mask[t] : 0;  // this row's attention mask (window-relative bits)

    {
        float qr[G][8];
        const float* qb = q + (static_cast<int64_t>(t) * n_head + kh * grp) * kHD + lane * 8;
#pragma unroll
        for (int h = 0; h < G; ++h) {
            const float4 a = (h < grp ? *reinterpret_cast<const float4*>(qb + h * kHD) : make_float4(0.f, 0.f, 0.f, 0.f)), b = (h < grp ? *reinterpret_cast<const float4*>(qb + h * kHD + 4) : make_float4(0.f, 0.f, 0.f, 0.f));
            qr[h][0] = a.x; qr[h][1] = a.y; qr[h][2] = a.z; qr[h][3] = a.w;
            qr[h][4] = b.x; qr[h][5] = b.y; qr[h][6] = b.z; qr[h][7] = b.w;
        }
        const int64_t kstride = static_cast<int64_t>(n_head_kv);
        // per band of 8 heads (reduce_scatter32 scatters 4 positions x 8 heads), as the f16 scorer: a group of 12 is two
        // bands, and a group of 8 does exactly what it did
        for (int h0 = 0; h0 < G; h0 += 8) {
        uint2 kn[4];
        uint16_t sn[4];
        auto load_quad = [&](int qd, uint2 (&dst)[4], uint16_t (&sc)[4]) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int pl = warp * 32 + qd * 4 + i;
                const int64_t row = (static_cast<int64_t>(pbase + pl) * kstride + kh);
                dst[i] = pl < len ? __ldg(reinterpret_cast<const uint2*>(kq + row * kHD + lane * 8)) : make_uint2(0, 0);
                sc[i] = pl < len ? __ldg(ks + row * nbl + (lane >> 2)) : static_cast<uint16_t>(0);
            }
        };
        load_quad(0, kn, sn);
#pragma unroll 1
        for (int qd = 0; qd < 8; ++qd) {
            uint2 kr[4];
            uint16_t sr[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                kr[i] = kn[i];
                sr[i] = sn[i];
            }
            if (qd + 1 < 8) load_quad(qd + 1, kn, sn);
            float v[32];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                float kf[8];
                unpack8_i8(kr[i], kf);
                const float sc = __half2float(__ushort_as_half(sr[i]));
#pragma unroll
                for (int h = 0; h < 8; ++h) {
                    float acc = 0.f;
                    if (h0 + h < GR) {
#pragma unroll
                        for (int j = 0; j < 8; ++j) acc = fmaf(qr[h0 + h][j], kf[j], acc);
                    }
                    v[i * 8 + h] = acc * sc;
                }
            }
            const float sum = reduce_scatter32(v, lane);
            if (h0 + (lane & 7) < G) s_pt[warp * 32 + qd * 4 + (lane >> 3)][h0 + (lane & 7)] = sum * scale;
        }
        }
    }
    __syncthreads();

    for (int hh = warp; hh < G; hh += 8) {
        float m = -FLT_MAX;
        for (int p = lane; p < len; p += 32) {
            float sc = s_pt[p][hh];
            if constexpr (Tree) {
                const int rel = start + p - tree_pos0;
                if (!(rel < 0 || (rel < 64 && ((mask >> rel) & 1)))) sc = -FLT_MAX;
            }
            m = fmaxf(m, sc);
        }
        m = warp_max_d(m);
        float l = 0.f;
        for (int p = lane; p < kCH; p += 32) {
            bool keep = p < len;
            if constexpr (Tree) {
                const int rel = start + p - tree_pos0;
                keep = keep && (rel < 0 || (rel < 64 && ((mask >> rel) & 1)));
            }
            const float e = keep ? expf(s_pt[p][hh] - m) : 0.f;
            s_pt[p][hh] = e;
            l += e;
        }
        l = warp_sum_d(l);
        if (lane == 0 && hh < grp) {
            float* o = pml + ((static_cast<int64_t>(t) * n_head + kh * grp + hh) * n_chunks_max + c) * 2;
            o[0] = m;
            o[1] = l;
        }
    }
    __syncthreads();

    {
        float acc[G];
#pragma unroll
        for (int h = 0; h < G; ++h) acc[h] = 0.f;
        const int64_t kstride = static_cast<int64_t>(n_head_kv);
#pragma unroll 4
        for (int p = 0; p < len; ++p) {
            const int64_t row = (static_cast<int64_t>(pbase + p) * kstride + kh);
            const float v = static_cast<float>(__ldg(vq + row * kHD + warp * 32 + lane)) *
                            __half2float(__ushort_as_half(__ldg(vs + row * nbl + warp)));
#pragma unroll
            for (int h4 = 0; h4 < GR; h4 += 4) {
                if (h4 + 4 <= GR) {
                    const float4 a = *reinterpret_cast<const float4*>(&s_pt[p][h4]);
                    acc[h4] = fmaf(a.x, v, acc[h4]);
                    acc[h4 + 1] = fmaf(a.y, v, acc[h4 + 1]);
                    acc[h4 + 2] = fmaf(a.z, v, acc[h4 + 2]);
                    acc[h4 + 3] = fmaf(a.w, v, acc[h4 + 3]);
                } else {
                    const float2 a = *reinterpret_cast<const float2*>(&s_pt[p][h4]);
                    acc[h4] = fmaf(a.x, v, acc[h4]);
                    acc[h4 + 1] = fmaf(a.y, v, acc[h4 + 1]);
                }
            }
        }
#pragma unroll
        for (int h = 0; h < G; ++h)
            if (h < grp) po[((static_cast<int64_t>(t) * n_head + kh * grp + h) * n_chunks_max + c) * kHD + warp * 32 + lane] = acc[h];
    }
}

// ---- the same, over a Q4 cache (include/limbo/cuda/kv.hpp) ----------------------------------------------------------
// grid (n_head + 2 * n_head_kv, T), block hd (256): the query, the key and the value are rotated (kv_rotate256), K and V become
// 4-bit codes per block of 32 dimensions (a warp), two to a byte.
__global__ void attn_prep_q4_kernel(const float* qfull, const float* kbuf, const float* vbuf, const float* qn, const float* kn,
                                    float* q_out, uint8_t* kq, uint16_t* ks, uint8_t* vq, uint16_t* vs, const int* pos0_dev, const int* pt,
                                    double eps, double base, int rope_dim, int n_head, int n_head_kv, int hd,
                                    const int* rope3, int rope_shift, const int32_t* rows_pos) {
    __shared__ double sm[32];
    __shared__ float sv[256];
    __shared__ float s_rot[256];
    __shared__ float s_inv;
    const int b = blockIdx.x, t = blockIdx.y, d = threadIdx.x;
    const int pos = rows_pos ? rows_pos[t] : *pos0_dev + t;
    int rp0, rp1, rp2;
    if (rope3) {
        rp0 = rope3[3 * t];
        rp1 = rope3[3 * t + 1];
        rp2 = rope3[3 * t + 2];
    } else {
        rp0 = rp1 = rp2 = pos + rope_shift;
    }
    const int64_t kvw = static_cast<int64_t>(n_head_kv) * hd;
    if (b < n_head + n_head_kv) {
        const bool is_q = b < n_head;
        const int kh = b - n_head;
        const float* src = is_q ? qfull + (static_cast<int64_t>(t) * n_head + b) * 2 * hd : kbuf + t * kvw + static_cast<int64_t>(kh) * hd;
        const double v = src[d];
        const double ss = block_sum_d(v * v, sm);
        if (d == 0) s_inv = static_cast<float>(1.0 / sqrt(ss / hd + eps));
        __syncthreads();
        const float inv = s_inv;
        sv[d] = is_q ? src[d] * inv * qn[d] : src[d] * (inv * kn[d]);
        __syncthreads();
        const float r = kv_rotate256(rope_elem_m(sv, d, rp0, rp1, rp2, base, rope_dim), s_rot);
        if (is_q) {
            q_out[(static_cast<int64_t>(t) * n_head + b) * hd + d] = r;
        } else {
            uint16_t dh;
            const int byte = kv_pack4_lane(kv_quant4_lane(r, &dh));
            const int64_t row = page_pos(pt, pos) * n_head_kv + kh;
            if (byte >= 0) kq[row * (hd / 2) + (d >> 1)] = static_cast<uint8_t>(byte);
            if ((d & 31) == 0) ks[row * (hd / kKvBlock) + (d >> 5)] = dh;
        }
    } else {
        const int vh = b - n_head - n_head_kv;
        uint16_t dh;
        const int byte = kv_pack4_lane(kv_quant4_lane(kv_rotate256(vbuf[t * kvw + static_cast<int64_t>(vh) * hd + d], s_rot), &dh));
        const int64_t row = page_pos(pt, pos) * n_head_kv + vh;
        if (byte >= 0) vq[row * (hd / 2) + (d >> 1)] = static_cast<uint8_t>(byte);
        if ((d & 31) == 0) vs[row * (hd / kKvBlock) + (d >> 5)] = dh;
    }
}

// attn_part_q8_kernel over 4-bit codes: a lane's 8 key dimensions are one 32-bit word of the 128-byte row, a warp's 32 value
// dimensions 16 bytes of it.
template <int G, int GR = G, bool Tree = false>  // head slots per KV head (8); GR of them real (6 for the 27Bs)
__global__ void __launch_bounds__(256, 2)
    attn_part_q4_kernel(const float* __restrict__ q, const uint8_t* __restrict__ kq, const uint16_t* __restrict__ ks,
                        const uint8_t* __restrict__ vq, const uint16_t* __restrict__ vs, float* po, float* pml, const int* pos0_dev,
                        int n_chunks_max, const int* pt, float scale, int n_head, int n_head_kv,
                        const int32_t* __restrict__ rows_pos, const uint64_t* __restrict__ attn_mask) {
    __shared__ __align__(16) float s_pt[kCH][G];  // scores, then probabilities: [position][head]
    constexpr int kRB = kHD / 2;                    // bytes per row
    // the chunk's V, copied in while the scores run (the value loop held few loads in flight)
    __shared__ __align__(16) uint8_t s_v[kCH * kRB];
    __shared__ __align__(16) uint16_t s_vs[kCH * (kHD / kKvBlock)];
    const int t = blockIdx.x, kh = blockIdx.y, c = blockIdx.z;   // rows fastest: a chunk's rows run together and share it in L2
    const int grp = n_head / n_head_kv;  // query heads per KV head (<= G; the slots past it are zero and not written)
    const int pos = Tree ? rows_pos[t] : *pos0_dev + t;
    const int start = c * kCH;
    if (start > pos) return;
    const int len = min(kCH, pos + 1 - start);
    const int pbase = (pt ? pt[c] : c) * kCH;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int64_t nbl = kHD / kKvBlock;
    const int64_t kstride = static_cast<int64_t>(n_head_kv);
    const int tree_pos0 = Tree ? rows_pos[0] : 0;   // first position of the tree window
    const uint64_t mask = Tree ? attn_mask[t] : 0;  // this row's attention mask (window-relative bits)
    for (int u = threadIdx.x; u < len * (kRB / 16 + 1); u += blockDim.x) {   // 8 chunks of codes and 1 of scales per row
        const int p = u / (kRB / 16 + 1), k = u % (kRB / 16 + 1);
        const int64_t row = static_cast<int64_t>(pbase + p) * kstride + kh;
        if (k < kRB / 16) cp_async16_a(s_v + p * kRB + k * 16, vq + row * kRB + k * 16);
        else cp_async16_a(s_vs + p * nbl, vs + row * nbl);
    }
    cp_async_commit_a();

    {
        float qr[G][8];
        const float* qb = q + (static_cast<int64_t>(t) * n_head + kh * grp) * kHD + lane * 8;
#pragma unroll
        for (int h = 0; h < G; ++h) {
            const float4 a = (h < grp ? *reinterpret_cast<const float4*>(qb + h * kHD) : make_float4(0.f, 0.f, 0.f, 0.f)), b = (h < grp ? *reinterpret_cast<const float4*>(qb + h * kHD + 4) : make_float4(0.f, 0.f, 0.f, 0.f));
            qr[h][0] = a.x; qr[h][1] = a.y; qr[h][2] = a.z; qr[h][3] = a.w;
            qr[h][4] = b.x; qr[h][5] = b.y; qr[h][6] = b.z; qr[h][7] = b.w;
        }
        uint32_t kn[4];
        uint16_t sn[4];
        auto load_quad = [&](int qd, uint32_t (&dst)[4], uint16_t (&sc)[4]) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int pl = warp * 32 + qd * 4 + i;
                const int64_t row = static_cast<int64_t>(pbase + pl) * kstride + kh;
                dst[i] = pl < len ? __ldg(reinterpret_cast<const unsigned int*>(kq + row * kRB + lane * 4)) : 0x88888888u;
                sc[i] = pl < len ? __ldg(ks + row * nbl + (lane >> 2)) : static_cast<uint16_t>(0);
            }
        };
        load_quad(0, kn, sn);
#pragma unroll 1
        for (int qd = 0; qd < 8; ++qd) {
            uint32_t kr[4];
            uint16_t sr[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                kr[i] = kn[i];
                sr[i] = sn[i];
            }
            if (qd + 1 < 8) load_quad(qd + 1, kn, sn);
            float v[32];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                float kf[8];
#pragma unroll
                for (int j = 0; j < 8; ++j) kf[j] = kv_nib(kr[i], j);
                const float sc = __half2float(__ushort_as_half(sr[i]));
#pragma unroll
                for (int h = 0; h < G; ++h) {
                    float acc = 0.f;
                    if (h < GR) {
#pragma unroll
                        for (int j = 0; j < 8; ++j) acc = fmaf(qr[h][j], kf[j], acc);
                    }
                    v[i * G + h] = acc * sc;
                }
            }
            const float sum = reduce_scatter32(v, lane);
            s_pt[warp * 32 + qd * 4 + (lane >> 3)][lane & 7] = sum * scale;
        }
    }
    __syncthreads();

    {
        float m = -FLT_MAX;
        for (int p = lane; p < len; p += 32) {
            float sc = s_pt[p][warp];
            if constexpr (Tree) {
                const int rel = start + p - tree_pos0;
                if (!(rel < 0 || (rel < 64 && ((mask >> rel) & 1)))) sc = -FLT_MAX;
            }
            m = fmaxf(m, sc);
        }
        m = warp_max_d(m);
        float l = 0.f;
        for (int p = lane; p < kCH; p += 32) {
            bool keep = p < len;
            if constexpr (Tree) {
                const int rel = start + p - tree_pos0;
                keep = keep && (rel < 0 || (rel < 64 && ((mask >> rel) & 1)));
            }
            const float e = keep ? expf(s_pt[p][warp] - m) : 0.f;
            s_pt[p][warp] = e;
            l += e;
        }
        l = warp_sum_d(l);
        if (lane == 0 && warp < grp) {
            float* o = pml + ((static_cast<int64_t>(t) * n_head + kh * grp + warp) * n_chunks_max + c) * 2;
            o[0] = m;
            o[1] = l;
        }
    }
    cp_async_wait_all_a();   // this thread's V copies; the barrier makes everyone's visible
    __syncthreads();

    {
        float acc[G];
#pragma unroll
        for (int h = 0; h < G; ++h) acc[h] = 0.f;
#pragma unroll 4
        for (int p = 0; p < len; ++p) {
            const uint32_t byte = s_v[p * kRB + warp * 16 + (lane >> 1)];
            const float v = kv_nib(byte, lane & 1) * __half2float(__ushort_as_half(s_vs[p * nbl + warp]));
            const float4 a = *reinterpret_cast<const float4*>(&s_pt[p][0]);
            acc[0] = fmaf(a.x, v, acc[0]);
            acc[1] = fmaf(a.y, v, acc[1]);
            acc[2] = fmaf(a.z, v, acc[2]);
            acc[3] = fmaf(a.w, v, acc[3]);
            if constexpr (GR > 6) {
                const float4 b = *reinterpret_cast<const float4*>(&s_pt[p][4]);
                acc[4] = fmaf(b.x, v, acc[4]);
                acc[5] = fmaf(b.y, v, acc[5]);
                acc[6] = fmaf(b.z, v, acc[6]);
                acc[7] = fmaf(b.w, v, acc[7]);
            } else {
                const float2 b = *reinterpret_cast<const float2*>(&s_pt[p][4]);
                acc[4] = fmaf(b.x, v, acc[4]);
                acc[5] = fmaf(b.y, v, acc[5]);
            }
        }
#pragma unroll
        for (int h = 0; h < G; ++h)
            if (h < grp) po[((static_cast<int64_t>(t) * n_head + kh * grp + h) * n_chunks_max + c) * kHD + warp * 32 + lane] = acc[h];
    }
}

// ---- decode attention over a Q8 / Q4 pool on the tensor cores ---------------------------------------------------------------
// Block = KV head x key span x 8 (row, head) pairs; Q in registers as hi/lo f16 rows of one mma tile (fp32-accurate).
// Codes exact in f16, K scale in fp32 per 32 dims, V scale folded into P with a fixed 2^10 lift (bits independent of the window).
constexpr int kTcSpan = 512;   // keys per block (one partial per span)
constexpr float kTcLift = 1024.f;
constexpr int kTcPS = 40;      // floats per row of the shared P tile

template <bool Q4>
struct TcLay {
    static constexpr int kRow = Q4 ? 128 : 256;  // bytes of a pool row (one KV head of one position)
    static constexpr int kKS = Q4 ? 144 : 288;   // smem strides: conflict-free fragment reads
    static constexpr int kVS = Q4 ? 144 : 272;
    static constexpr int kVOff = 32 * kKS;
    static constexpr int kKSc = kVOff + 32 * kVS;
    static constexpr int kVSc = kKSc + 512;
    static constexpr int kSlot = kVSc + 512;
};

__device__ __forceinline__ void tc_mma(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
    #if __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n" : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
    emul_mma_f16(c, a, b0, b1);
#endif
}
__device__ __forceinline__ uint32_t tc_h2(float x0, float x1) {
    const __half2 h = __floats2half2_rn(x0, x1);
    return *reinterpret_cast<const uint32_t*>(&h);
}
// x = hi + lo, two f16 pairs
__device__ __forceinline__ void tc_split(float x0, float x1, uint32_t& hi, uint32_t& lo) {
    const __half2 h = __floats2half2_rn(x0, x1);
    hi = *reinterpret_cast<const uint32_t*>(&h);
    const float2 f = __half22float2(h);
    lo = tc_h2(x0 - f.x, x1 - f.y);
}
__device__ __forceinline__ uint32_t tc_sub2(uint32_t a, uint32_t b) {
    #if __CUDA_ARCH__ >= 800
    uint32_t r;
    asm("sub.f16x2 %0, %1, %2;\n" : "=r"(r) : "r"(a), "r"(b));
    return r;
#else
    const float2 fa = __half22float2(*reinterpret_cast<const __half2*>(&a)), fb = __half22float2(*reinterpret_cast<const __half2*>(&b));
    const __half2 h = __floats2half2_rn(fa.x - fb.x, fa.y - fb.y); return *reinterpret_cast<const uint32_t*>(&h);
#endif
}
__device__ __forceinline__ float tc_half(uint32_t packed, int hi) {
    return __half2float(__ushort_as_half(static_cast<unsigned short>(hi ? packed >> 16 : packed & 0xffffu)));
}

__device__ __forceinline__ void cp_async16_z(void* dst, const void* src, bool valid) {
    #if __CUDA_ARCH__ >= 800
    const uint32_t d = static_cast<uint32_t>(__cvta_generic_to_shared(dst));
    const int sz = valid ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(d), "l"(src), "r"(sz));
#else
    *reinterpret_cast<uint4*>(dst) = valid ? *reinterpret_cast<const uint4*>(src) : make_uint4(0u, 0u, 0u, 0u);
#endif
}
template <int N>
__device__ __forceinline__ void cp_async_wait_n() {
    #if __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group %0;\n" ::"n"(N));
#endif
}

// The 8 dims 8t..8t+7 of a 32-dim block as four f16 pairs (dim 8t+i, dim 8t+4+i): the k slots of the A tile follow the same order.
__device__ __forceinline__ void tc_kcodes_q4(uint32_t w, uint32_t* b) {
#pragma unroll
    for (int i = 0; i < 4; ++i) b[i] = tc_sub2(((w >> (4 * i)) & 0x000F000Fu) | 0x64006400u, 0x64086408u);
}
__device__ __forceinline__ void tc_kcodes_q8(uint2 w, uint32_t* b) {
#pragma unroll
    for (int i = 0; i < 4; ++i) b[i] = tc_sub2((__byte_perm(w.x, w.y, 0x4400 + 0x1111 * i) & 0x00FF00FFu) ^ 0x64806480u, 0x64806480u);
}

template <bool Q4, int R>
__global__ void __launch_bounds__(128, Q4 ? 3 : 2)
    attn_tc_kernel(const float* __restrict__ q, const uint8_t* __restrict__ kq, const uint16_t* __restrict__ ks, const uint8_t* __restrict__ vq,
                   const uint16_t* __restrict__ vs, float* po, float* pml, const int* pos0_dev, int nsp_max, const int* pt, float scale,
                   int n_head, int n_head_kv, int T) {
    using L = TcLay<Q4>;
    __shared__ __align__(16) uint8_t sm[R * L::kSlot + 8 * kTcPS * 4 + 8 * 4 * 8];
    float* Pb = reinterpret_cast<float*>(sm + R * L::kSlot);
    float* ML = Pb + 8 * kTcPS;
    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int gi = blockIdx.x, sp = blockIdx.y, kh = blockIdx.z;
    const int grp = n_head / n_head_kv, npairs = T * grp, pos0 = *pos0_dev;
    const int span_start = sp * kTcSpan;
    if (span_start > pos0 + T - 1) return;
    const int pend = pos0 + T;
    const int lim = min(span_start + kTcSpan, pend);
    const int nblk = (lim - span_start + 31) / 32;
    const int pg = min(gi * 8 + g, npairs - 1);
    const int rowt = pg / grp, hh = pg - rowt * grp;
    const int qpos = pos0 + rowt;

    // Q as A fragments: kstep 2c + s, regs {hi (row g), lo (row g+8), hi (k+8), lo (k+8)}
    uint32_t A[16][4];
    {
        const float* qp = q + (static_cast<int64_t>(rowt) * n_head + kh * grp + hh) * kHD + 8 * t;
#pragma unroll
        for (int c = 0; c < 8; ++c) {
            const float4 x0 = *reinterpret_cast<const float4*>(qp + 32 * c), x1 = *reinterpret_cast<const float4*>(qp + 32 * c + 4);
            tc_split(x0.x, x1.x, A[2 * c][0], A[2 * c][1]);
            tc_split(x0.y, x1.y, A[2 * c][2], A[2 * c][3]);
            tc_split(x0.z, x1.z, A[2 * c + 1][0], A[2 * c + 1][1]);
            tc_split(x0.w, x1.w, A[2 * c + 1][2], A[2 * c + 1][3]);
        }
    }

    auto issue_stage = [&](int s) {
        const int base = span_start + 32 * s;
        const int c = base / kCH;
        const int64_t pb = static_cast<int64_t>(pt ? pt[c] : c) * kCH + (base % kCH);
        uint8_t* slot = sm + (s % R) * L::kSlot;
        constexpr int PK = L::kRow / 16;
        for (int u = tid; u < 64 * PK + 64; u += 128) {
            if (u < 64 * PK) {
                const int isv = u >= 32 * PK, v = isv ? u - 32 * PK : u, key = v / PK, piece = v % PK;
                const bool ok = base + key < pend;
                const int64_t row = (pb + (ok ? key : 0)) * n_head_kv + kh;
                cp_async16_z(slot + (isv ? L::kVOff + key * L::kVS : key * L::kKS) + piece * 16, (isv ? vq : kq) + row * L::kRow + piece * 16, ok);
            } else {
                const int j = u - 64 * PK, key = j & 31, isv = j >> 5;
                const bool ok = base + key < pend;
                const int64_t row = (pb + (ok ? key : 0)) * n_head_kv + kh;
                cp_async16_z(slot + (isv ? L::kVSc : L::kKSc) + key * 16, (isv ? vs : ks) + row * 8, ok);
            }
        }
    };

#pragma unroll
    for (int s = 0; s < R - 1; ++s) {
        if (s < nblk) issue_stage(s);
#if __CUDA_ARCH__ >= 800
        asm volatile("cp.async.commit_group;\n" ::);
#endif
    }

    float o[2][4][4];
#pragma unroll
    for (int a = 0; a < 2; ++a)
#pragma unroll
        for (int d = 0; d < 4; ++d)
#pragma unroll
            for (int i = 0; i < 4; ++i) o[a][d][i] = 0.f;
    float m_run = -INFINITY, l_run = 0.f;
    const uint32_t vsel = 0x4400u + 0x1111u * static_cast<uint32_t>(Q4 ? (g >> 1) : (g & 3));
    const int vsh = Q4 ? 4 * (g & 1) : 0;

    for (int kb = 0; kb < nblk; ++kb) {
        cp_async_wait_n<R - 2>();
        __syncthreads();
        if (kb + R - 1 < nblk) issue_stage(kb + R - 1);
#if __CUDA_ARCH__ >= 800
        asm volatile("cp.async.commit_group;\n" ::);
#endif
        const uint8_t* slot = sm + (kb % R) * L::kSlot;

        // ---- scores of the keys 8w..8w+7 of the stage
        {
            const uint8_t* kr = slot + (8 * w + g) * L::kKS;
            const uint4 sc0 = *reinterpret_cast<const uint4*>(slot + L::kKSc + (8 * w + 2 * t) * 16);
            const uint4 sc1 = *reinterpret_cast<const uint4*>(slot + L::kKSc + (8 * w + 2 * t + 1) * 16);
            const uint32_t s0r[4] = {sc0.x, sc0.y, sc0.z, sc0.w}, s1r[4] = {sc1.x, sc1.y, sc1.z, sc1.w};
            float S0 = 0.f, S1 = 0.f;
#pragma unroll
            for (int c = 0; c < 8; ++c) {
                uint32_t b[4];
                if constexpr (Q4) tc_kcodes_q4(*reinterpret_cast<const uint32_t*>(kr + 16 * c + 4 * t), b);
                else tc_kcodes_q8(*reinterpret_cast<const uint2*>(kr + 32 * c + 8 * t), b);
                float C[4] = {0.f, 0.f, 0.f, 0.f};
                tc_mma(C, A[2 * c], b[0], b[1]);
                tc_mma(C, A[2 * c + 1], b[2], b[3]);
                S0 = fmaf(tc_half(s0r[c >> 1], c & 1), C[0] + C[2], S0);
                S1 = fmaf(tc_half(s1r[c >> 1], c & 1), C[1] + C[3], S1);
            }
            const int kabs = span_start + 32 * kb + 8 * w + 2 * t;
            const float s0 = kabs <= qpos ? S0 * scale : -INFINITY, s1 = kabs + 1 <= qpos ? S1 * scale : -INFINITY;
            float mw = fmaxf(s0, s1);
            mw = fmaxf(mw, __shfl_xor_sync(0xffffffffu, mw, 1));
            mw = fmaxf(mw, __shfl_xor_sync(0xffffffffu, mw, 2));
            const float mr = mw == -INFINITY ? 0.f : mw;
            const float p0 = s0 == -INFINITY ? 0.f : expf(s0 - mr), p1 = s1 == -INFINITY ? 0.f : expf(s1 - mr);
            float lw = p0 + p1;
            lw += __shfl_xor_sync(0xffffffffu, lw, 1);
            lw += __shfl_xor_sync(0xffffffffu, lw, 2);
            *reinterpret_cast<float2*>(Pb + g * kTcPS + 8 * w + 2 * t) = make_float2(p0, p1);
            if (t == 0) *reinterpret_cast<float2*>(ML + (g * 4 + w) * 2) = make_float2(mw, lw);
        }
        __syncthreads();

        // ---- softmax state over the 4 score groups, then P V over this warp's 64 value dims
        const float4 ma = *reinterpret_cast<const float4*>(ML + g * 8), mb = *reinterpret_cast<const float4*>(ML + g * 8 + 4);
        const float mj[4] = {ma.x, ma.z, mb.x, mb.z}, lj[4] = {ma.y, ma.w, mb.y, mb.w};
        const float mn = fmaxf(m_run, fmaxf(fmaxf(mj[0], mj[1]), fmaxf(mj[2], mj[3])));
        float alpha = 1.f, f[4] = {0.f, 0.f, 0.f, 0.f};
        if (mn != -INFINITY) {
            alpha = m_run == -INFINITY ? 0.f : expf(m_run - mn);
#pragma unroll
            for (int j = 0; j < 4; ++j) f[j] = mj[j] == -INFINITY ? 0.f : expf(mj[j] - mn);
        }
        l_run = fmaf(f[3], lj[3], fmaf(f[2], lj[2], fmaf(f[1], lj[1], fmaf(f[0], lj[0], l_run * alpha))));
        m_run = mn;
        if (!__all_sync(0xffffffffu, alpha == 1.f)) {   // the running max rarely moves: x1.0 is exact, skipping it changes no bit
#pragma unroll
            for (int a = 0; a < 2; ++a)
#pragma unroll
                for (int d = 0; d < 4; ++d)
#pragma unroll
                    for (int i = 0; i < 4; ++i) o[a][d][i] *= alpha;
        }

#pragma unroll
        for (int s = 0; s < 2; ++s) {
            const float2 pA = *reinterpret_cast<const float2*>(Pb + g * kTcPS + 16 * s + 2 * t);
            const float2 pB = *reinterpret_cast<const float2*>(Pb + g * kTcPS + 16 * s + 8 + 2 * t);
            const float fA = f[2 * s] * kTcLift, fB = f[2 * s + 1] * kTcLift;
            const int k0 = 16 * s + 2 * t;
            const uint8_t* vsb = slot + L::kVSc + 4 * w;
            const uint32_t vsA0 = *reinterpret_cast<const uint32_t*>(vsb + k0 * 16), vsA1 = *reinterpret_cast<const uint32_t*>(vsb + (k0 + 1) * 16),
                           vsB0 = *reinterpret_cast<const uint32_t*>(vsb + (k0 + 8) * 16), vsB1 = *reinterpret_cast<const uint32_t*>(vsb + (k0 + 9) * 16);
            const uint8_t* vb = slot + L::kVOff;
#pragma unroll
            for (int bi = 0; bi < 2; ++bi) {
                const float x0 = fmaxf(-65504.f, fminf(pA.x * (fA * tc_half(vsA0, bi)), 65504.f));
                const float x1 = fmaxf(-65504.f, fminf(pA.y * (fA * tc_half(vsA1, bi)), 65504.f));
                const float x2 = fmaxf(-65504.f, fminf(pB.x * (fB * tc_half(vsB0, bi)), 65504.f));
                const float x3 = fmaxf(-65504.f, fminf(pB.y * (fB * tc_half(vsB1, bi)), 65504.f));
                uint32_t a[4];
                tc_split(x0, x1, a[0], a[1]);
                tc_split(x2, x3, a[2], a[3]);
                const int bk = 2 * w + bi;
                if constexpr (Q4) {
                    const uint4 rA0 = *reinterpret_cast<const uint4*>(vb + k0 * L::kVS + 16 * bk), rA1 = *reinterpret_cast<const uint4*>(vb + (k0 + 1) * L::kVS + 16 * bk),
                                rB0 = *reinterpret_cast<const uint4*>(vb + (k0 + 8) * L::kVS + 16 * bk), rB1 = *reinterpret_cast<const uint4*>(vb + (k0 + 9) * L::kVS + 16 * bk);
                    const uint32_t wa0[4] = {rA0.x, rA0.y, rA0.z, rA0.w}, wa1[4] = {rA1.x, rA1.y, rA1.z, rA1.w}, wb0[4] = {rB0.x, rB0.y, rB0.z, rB0.w},
                                   wb1[4] = {rB1.x, rB1.y, rB1.z, rB1.w};
#pragma unroll
                    for (int dt = 0; dt < 4; ++dt) {
                        const uint32_t b0 = tc_sub2(((__byte_perm(wa0[dt], wa1[dt], vsel) >> vsh) & 0x000F000Fu) | 0x64006400u, 0x64086408u);
                        const uint32_t b1 = tc_sub2(((__byte_perm(wb0[dt], wb1[dt], vsel) >> vsh) & 0x000F000Fu) | 0x64006400u, 0x64086408u);
                        tc_mma(o[bi][dt], a, b0, b1);
                    }
                } else {
#pragma unroll
                    for (int dt = 0; dt < 4; ++dt) {
                        const int off = 32 * bk + 8 * dt + 4 * (g >> 2);
                        const uint32_t wa0 = *reinterpret_cast<const uint32_t*>(vb + k0 * L::kVS + off), wa1 = *reinterpret_cast<const uint32_t*>(vb + (k0 + 1) * L::kVS + off),
                                       wb0 = *reinterpret_cast<const uint32_t*>(vb + (k0 + 8) * L::kVS + off), wb1 = *reinterpret_cast<const uint32_t*>(vb + (k0 + 9) * L::kVS + off);
                        const uint32_t b0 = tc_sub2((__byte_perm(wa0, wa1, vsel) & 0x00FF00FFu) ^ 0x64806480u, 0x64806480u);
                        const uint32_t b1 = tc_sub2((__byte_perm(wb0, wb1, vsel) & 0x00FF00FFu) ^ 0x64806480u, 0x64806480u);
                        tc_mma(o[bi][dt], a, b0, b1);
                    }
                }
            }
        }
    }

    if (gi * 8 + g < npairs && span_start <= qpos) {
        const int64_t base = (static_cast<int64_t>(rowt) * n_head + kh * grp + hh) * nsp_max + sp;
        const float inv = 1.f / kTcLift;
#pragma unroll
        for (int bi = 0; bi < 2; ++bi)
#pragma unroll
            for (int dt = 0; dt < 4; ++dt)
                *reinterpret_cast<float2*>(po + base * kHD + 64 * w + 32 * bi + 8 * dt + 2 * t) =
                    make_float2((o[bi][dt][0] + o[bi][dt][2]) * inv, (o[bi][dt][1] + o[bi][dt][3]) * inv);
        if (w == 0 && t == 0) *reinterpret_cast<float2*>(pml + base * 2) = make_float2(m_run, l_run);
    }
}

// LIMBO_ATTN_TC=0: the scalar kernels for every row count (dev switch).
// Automatically disabled on Pascal (slow SW-emulated MMA) and GTX 16 (sm_75 without Tensor Cores).
bool tc_on() {
    static const bool env_on = [] {
        const char* e = std::getenv("LIMBO_ATTN_TC");
        return !(e && *e == '0');
    }();
    if (!env_on) return false;
    const DeviceCaps caps = DeviceCaps::current();
    return caps.has_fp16_tc() && caps.sm() >= 75;
}



// ---- tree verification (LSP-05): attention with per-row positions and explicit masks ------------------------------
// The tree-verification path replaces the implicit pos = *pos0_dev + t with an explicit per-row position array
// (rows_pos[t] = absolute KV position of row t) and applies an attention mask (attn_mask[t] = bitmask of which
// rows in the window row t may attend, bit j set = row j). This is the same split flash-decode as attention(),
// but with the causal mask replaced by the tree's attention extent. rows_pos and attn_mask are device arrays of
// length T (the number of rows in the window). The KV write still uses the per-row position from rows_pos.
// T may be up to kMaxTreeNodes (64) for tree mode; the scratch must be sized accordingly.

// grid (n_chunks_max, n_head_kv, T), block 256. Same as attn_part_kernel but with per-row positions and masks.
template <int G, int GR = G>
__global__ void __launch_bounds__(256, 2)
    attn_part_tree_kernel(const float* __restrict__ q, const __half* __restrict__ kc, const __half* __restrict__ vc, float* po,
                     float* pml, const int32_t* __restrict__ rows_pos, const uint64_t* __restrict__ attn_mask,
                     int n_chunks_max, const int* pt, int vpg, int vst, float scale, int n_head, int n_head_kv, int T) {
    __shared__ __align__(16) float s_p[8][kCH];
    const int t = blockIdx.x, kh = blockIdx.y, c = blockIdx.z;
    const int grp = n_head / n_head_kv;
    const int pos = rows_pos[t];
    const int tree_pos0 = rows_pos[0];  // first position of the tree window: masks are relative to it
   const int start = c * kCH;
   if (start > pos) return;
   const int len = min(kCH, pos + 1 - start);
   const int pg = pt ? pt[c] : c, pbase = pg * kCH;
   const int64_t kvw = static_cast<int64_t>(n_head_kv) * kHD;

    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;

    // Load query dims
    float qr[G][8];
    {
        const float* qb = q + (static_cast<int64_t>(t) * n_head + kh * grp) * kHD + lane * 8;
#pragma unroll
        for (int h = 0; h < G; ++h) {
            const float4 a = (h < grp ? *reinterpret_cast<const float4*>(qb + h * kHD) : make_float4(0.f, 0.f, 0.f, 0.f)),
                         b = (h < grp ? *reinterpret_cast<const float4*>(qb + h * kHD + 4) : make_float4(0.f, 0.f, 0.f, 0.f));
            qr[h][0] = a.x; qr[h][1] = a.y; qr[h][2] = a.z; qr[h][3] = a.w;
            qr[h][4] = b.x; qr[h][5] = b.y; qr[h][6] = b.z; qr[h][7] = b.w;
        }
    }
    for (int h0 = 0; h0 < G; h0 += 8) {
    // ---- scores ----
    {
        const __half* kbase = kc + static_cast<int64_t>(kh) * kHD + lane * 8;
        uint4 kn[4];
        auto load_quad = [&](int qd, uint4 (&dst)[4]) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int pl = warp * 32 + qd * 4 + i;
                dst[i] = pl < len ? __ldg(reinterpret_cast<const uint4*>(kbase + (pbase + pl) * kvw)) : make_uint4(0, 0, 0, 0);
            }
        };
        load_quad(0, kn);
#pragma unroll 1
        for (int qd = 0; qd < 8; ++qd) {
            uint4 kr[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) kr[i] = kn[i];
            if (qd + 1 < 8) load_quad(qd + 1, kn);
            float v[32];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                float kf[8];
                unpack8(kr[i], kf);
#pragma unroll
                for (int h = 0; h < 8; ++h) {
                    float acc = 0.f;
                    if (h0 + h < GR) {
#pragma unroll
                        for (int j = 0; j < 8; ++j) acc = fmaf(qr[h0 + h][j], kf[j], acc);
                    }
                    v[i * 8 + h] = acc;
                }
            }
            const float sum = reduce_scatter32(v, lane);
            s_p[lane & 7][warp * 32 + qd * 4 + (lane >> 3)] = sum * scale;
        }
    }
    __syncthreads();

    // ---- softmax over the chunk: apply tree mask ----
    {
        const uint64_t mask = attn_mask[t];
        float m = -FLT_MAX;
        for (int p = lane; p < len; p += 32) {
            const int abs_pos = start + p;
            // The mask bit is the position relative to the window's first position; everything before the
            // window is the prefix and always visible.
            const int rel = abs_pos - tree_pos0;
            bool visible = (rel < 0) || (rel < 64 && ((mask >> rel) & 1) != 0);
            if (visible) m = fmaxf(m, s_p[warp][p]);
        }
        m = warp_max_d(m);
        float l = 0.f;
        for (int p = lane; p < kCH; p += 32) {
            const int abs_pos = start + p;
            const int rel = abs_pos - tree_pos0;
            const bool visible = (rel < 0) || (rel < 64 && ((mask >> rel) & 1) != 0);
            const float e = (p < len && visible) ? expf(s_p[warp][p] - m) : 0.f;
            s_p[warp][p] = e;
            l += e;
        }
        l = warp_sum_d(l);
        if (lane == 0 && h0 + warp < grp) {
            float* o = pml + ((static_cast<int64_t>(t) * n_head + kh * grp + h0 + warp) * n_chunks_max + c) * 2;
            o[0] = m;
            o[1] = l;
        }
    }
    __syncthreads();

    // ---- numerators ----
    {
        float pr[8][8];
#pragma unroll
        for (int h = 0; h < 8; ++h) {
            const float4 a = *reinterpret_cast<const float4*>(&s_p[h][lane * 8]),
                       b = *reinterpret_cast<const float4*>(&s_p[h][lane * 8 + 4]);
            pr[h][0] = a.x; pr[h][1] = a.y; pr[h][2] = a.z; pr[h][3] = a.w;
            pr[h][4] = b.x; pr[h][5] = b.y; pr[h][6] = b.z; pr[h][7] = b.w;
        }
        const int rem = len - lane * 8;
        const bool live = rem > 0;
        const __half* vbase = vc + static_cast<int64_t>(pg) * vpg + (static_cast<int64_t>(kh) * kHD) * vst + lane * 8;
        uint4 vn[4];
        auto load_quad = [&](int qd, uint4 (&dst)[4]) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int d = warp * 32 + qd * 4 + i;
                dst[i] = live ? __ldg(reinterpret_cast<const uint4*>(vbase + static_cast<int64_t>(d) * vst)) : make_uint4(0, 0, 0, 0);
            }
        };
        load_quad(0, vn);
#pragma unroll 1
        for (int qd = 0; qd < 8; ++qd) {
            uint4 vr[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) vr[i] = vn[i];
            if (qd + 1 < 8) load_quad(qd + 1, vn);
            float v[32];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                float vf[8];
                unpack8(vr[i], vf);
                if (rem < 8) {
#pragma unroll
                    for (int j = 0; j < 8; ++j)
                        if (j >= rem) vf[j] = 0.f;
                }
#pragma unroll
                for (int h = 0; h < 8; ++h) {
                    float acc = 0.f;
                    if (h0 + h < GR) {
#pragma unroll
                        for (int j = 0; j < 8; ++j) acc = fmaf(pr[h][j], vf[j], acc);
                    }
                    v[i * 8 + h] = acc;
                }
            }
            const float sum = reduce_scatter32(v, lane);
            const int d = warp * 32 + qd * 4 + (lane >> 3), h = lane & 7;
            if (h0 + h < grp) po[((static_cast<int64_t>(t) * n_head + kh * grp + h0 + h) * n_chunks_max + c) * kHD + d] = sum;
        }
    }
    __syncthreads();
    }
}

// grid (n_head, T), block 256. Same as attn_combine_kernel but with per-row positions.
__global__ void __launch_bounds__(256)
    attn_combine_tree_kernel(const float* __restrict__ po, const float* __restrict__ pml, const float* __restrict__ qfull,
                        float* out, const int32_t* __restrict__ rows_pos, int n_chunks_max, int n_head, bool unrot = false, int span = kCH) {
    extern __shared__ float s_w[];
    __shared__ float s_red[32];
    __shared__ float s_rot[256];
    const int head = blockIdx.x, t = blockIdx.y, d = threadIdx.x;
    const int pos = rows_pos[t];
    const int nc = pos / span + 1;
    const int64_t row = static_cast<int64_t>(t) * n_head + head;
    const float* ml = pml + row * n_chunks_max * 2;
    float m = -FLT_MAX;
    for (int c = d; c < nc; c += blockDim.x) m = fmaxf(m, ml[2 * c]);
    m = warp_max_d(m);
    if ((d & 31) == 0) s_red[d >> 5] = m;
    __syncthreads();
    float M = -FLT_MAX;
    for (int i = 0; i < static_cast<int>(blockDim.x >> 5); ++i) M = fmaxf(M, s_red[i]);
    for (int c = d; c < nc; c += blockDim.x) s_w[c] = expf(ml[2 * c] - M);
    __syncthreads();
    float L = 0.f, O = 0.f;
    const float* ob = po + row * n_chunks_max * kHD + d;
    for (int c = 0; c < nc; ++c) {
        const float w = s_w[c];
        L = fmaf(w, ml[2 * c + 1], L);
        O = fmaf(w, ob[static_cast<int64_t>(c) * kHD], O);
    }
    const float inv = L > 0.f ? 1.0f / L : 0.0f;
    const float g = sigmoid_d(qfull[row * 2 * kHD + kHD + d]);
    out[row * kHD + d] = (unrot ? kv_unrotate256(O * inv, s_rot) : O * inv) * g;
}

static int v_page_elems(const int* pt, int n_head_kv, int hd) { return pt ? n_head_kv * hd * kCH : kCH; }
static int v_row_stride(const int* pt, int vpitch) { return pt ? kCH : vpitch; }

}  // namespace

bool attention_tree(const float* q, const __half* kcache, const __half* vcache, const float* qfull, float* out, float* scratch,
               const int32_t* rows_pos, const uint64_t* attn_mask, int T, int max_ctx, int vpitch, int n_head, int n_head_kv, int hd,
               float scale, cudaStream_t s, const int* pt) {
    if (hd != kHD || n_head_kv <= 0 || n_head % n_head_kv != 0 || T < 1 || T > kMaxTreeNodes) return false;
    const int grp = n_head / n_head_kv;
    if (grp > kGMax) return false;
    const int nc = (max_ctx + kCH - 1) / kCH;
    float* po = scratch;
    float* pml = scratch + static_cast<size_t>(T) * n_head * nc * kHD;
    const dim3 grid(static_cast<unsigned>(T), static_cast<unsigned>(n_head_kv), static_cast<unsigned>(nc));
    if (grp == 6)
        attn_part_tree_kernel<8, 6><<<grid, 256, 0, s>>>(q, kcache, vcache, po, pml, rows_pos, attn_mask, nc, pt,
                                                 v_page_elems(pt, n_head_kv, hd), v_row_stride(pt, vpitch), scale, n_head, n_head_kv, T);
    else if (grp <= 8)
        attn_part_tree_kernel<8><<<grid, 256, 0, s>>>(q, kcache, vcache, po, pml, rows_pos, attn_mask, nc, pt,
                                                 v_page_elems(pt, n_head_kv, hd), v_row_stride(pt, vpitch), scale, n_head, n_head_kv, T);
    else
        attn_part_tree_kernel<12><<<grid, 256, 0, s>>>(q, kcache, vcache, po, pml, rows_pos, attn_mask, nc, pt,
                                                  v_page_elems(pt, n_head_kv, hd), v_row_stride(pt, vpitch), scale, n_head, n_head_kv, T);
    attn_combine_tree_kernel<<<dim3(static_cast<unsigned>(n_head), static_cast<unsigned>(T)), 256, static_cast<size_t>(nc) * sizeof(float), s>>>(
        po, pml, qfull, out, rows_pos, nc, n_head);
    return cudaGetLastError() == cudaSuccess;
}

// The f16 V layout a launch uses: paged (pt set) a page is [kv head][256 dims][256 positions], contiguous a chunk's columns
// start c*256 into rows vpitch apart.
void attn_prep(const float* qfull, const float* kbuf, const float* vbuf, const float* qn, const float* kn, float* q_out,
               __half* kcache, __half* vcache, const int* pos0, int T, int vpitch, double eps, double rope_base,
               int rope_dim, int n_head, int n_head_kv, int hd, cudaStream_t s, const int* pt, const int* rope3, int rope_shift,
               const int32_t* rows_pos) {
    const dim3 grid(static_cast<unsigned>(n_head + 2 * n_head_kv), static_cast<unsigned>(T));
    attn_prep_kernel<<<grid, hd, 0, s>>>(qfull, kbuf, vbuf, qn, kn, q_out, kcache, vcache, pos0, pt, v_page_elems(pt, n_head_kv, hd),
                                         v_row_stride(pt, vpitch), eps, rope_base, rope_dim, n_head, n_head_kv, hd, rope3, rope_shift, rows_pos);
}

size_t attn_scratch_floats(int max_ctx, int max_rows, int n_head) {
    const size_t nc = static_cast<size_t>((max_ctx + kCH - 1) / kCH);
    return static_cast<size_t>(max_rows) * static_cast<size_t>(n_head) * nc * (kHD + 2);
}

bool attention(const float* q, const __half* kcache, const __half* vcache, const float* qfull, float* out, float* scratch,
               const int* pos0, int T, int max_ctx, int vpitch, int n_head, int n_head_kv, int hd, float scale,
               cudaStream_t s, const int* pt) {
    if (hd != kHD || n_head_kv <= 0 || n_head % n_head_kv != 0 || T < 1 || T > kMaxRows) return false;
    const int grp = n_head / n_head_kv;
    if (grp > kGMax) return false;
    const int nc = (max_ctx + kCH - 1) / kCH;
    float* po = scratch;
    float* pml = scratch + static_cast<size_t>(T) * n_head * nc * kHD;
    const dim3 grid(static_cast<unsigned>(T), static_cast<unsigned>(n_head_kv), static_cast<unsigned>(nc));
    if (grp == 6)
        attn_part_kernel<8, 6><<<grid, 256, 0, s>>>(q, kcache, vcache, po, pml, pos0, nc, pt, v_page_elems(pt, n_head_kv, hd),
                                                 v_row_stride(pt, vpitch), scale, n_head, n_head_kv);
    else if (grp <= 8)
        attn_part_kernel<8><<<grid, 256, 0, s>>>(q, kcache, vcache, po, pml, pos0, nc, pt, v_page_elems(pt, n_head_kv, hd),
                                                 v_row_stride(pt, vpitch), scale, n_head, n_head_kv);
    else
        attn_part_kernel<12><<<grid, 256, 0, s>>>(q, kcache, vcache, po, pml, pos0, nc, pt, v_page_elems(pt, n_head_kv, hd),
                                                  v_row_stride(pt, vpitch), scale, n_head, n_head_kv);
    attn_combine_kernel<<<dim3(static_cast<unsigned>(n_head), static_cast<unsigned>(T)), 256, static_cast<size_t>(nc) * sizeof(float), s>>>(
        po, pml, qfull, out, pos0, nc, n_head);
    return cudaGetLastError() == cudaSuccess;
}

void attn_prep_q8(const float* qfull, const float* kbuf, const float* vbuf, const float* qn, const float* kn, float* q_out, int8_t* kq,
                  uint16_t* ks, int8_t* vq, uint16_t* vs, const int* pos0, int T, double eps, double rope_base, int rope_dim, int n_head,
                  int n_head_kv, int hd, cudaStream_t s, const int* pt, const int* rope3, int rope_shift,
                  int res_pages, int8_t* hkq, uint16_t* hks, int8_t* hvq, uint16_t* hvs,
                  const int32_t* rows_pos) {
    const dim3 grid(static_cast<unsigned>(n_head + 2 * n_head_kv), static_cast<unsigned>(T));
    attn_prep_q8_kernel<<<grid, hd, 0, s>>>(qfull, kbuf, vbuf, qn, kn, q_out, kq, ks, vq, vs, pos0, pt, eps, rope_base, rope_dim, n_head,
                                           n_head_kv, hd, rope3, rope_shift, res_pages, hkq, hks, hvq, hvs, rows_pos);
}

// Tensor-core split flash-decode over a Q8 / Q4 pool: partials per span of kTcSpan keys, merged by the combine kernel.
template <bool Q4>
static bool attention_tc(const float* q, const int8_t* kq, const uint16_t* ks, const int8_t* vq, const uint16_t* vs, const float* qfull,
                         float* out, float* scratch, const int* pos0, int T, int max_ctx, int n_head, int n_head_kv, float scale,
                         cudaStream_t s, const int* pt) {
    const int grp = n_head / n_head_kv;
    const int nsp = (max_ctx + kTcSpan - 1) / kTcSpan;
    float* po = scratch;
    float* pml = scratch + static_cast<size_t>(T) * n_head * nsp * kHD;
    const dim3 grid(static_cast<unsigned>((T * grp + 7) / 8), static_cast<unsigned>(nsp), static_cast<unsigned>(n_head_kv));
    attn_tc_kernel<Q4, Q4 ? 3 : 2><<<grid, 128, 0, s>>>(q, reinterpret_cast<const uint8_t*>(kq), ks, reinterpret_cast<const uint8_t*>(vq), vs, po, pml,
                                                       pos0, nsp, pt, scale, n_head, n_head_kv, T);
    attn_combine_kernel<<<dim3(static_cast<unsigned>(n_head), static_cast<unsigned>(T)), 256, static_cast<size_t>(nsp) * sizeof(float), s>>>(
        po, pml, qfull, out, pos0, nsp, n_head, Q4, kTcSpan);
    return cudaGetLastError() == cudaSuccess;
}

bool attention_q8(const float* q, const int8_t* kq, const uint16_t* ks, const int8_t* vq, const uint16_t* vs, const float* qfull, float* out,
                  float* scratch, const int* pos0, int T, int max_ctx, int n_head, int n_head_kv, int hd, float scale, cudaStream_t s,
                  const int* pt, int res_pages,
                  const int8_t* hkq, const uint16_t* hks, const int8_t* hvq, const uint16_t* hvs) {
    if (hd != kHD || n_head_kv <= 0 || n_head % n_head_kv != 0 || T < 1 || T > kMaxRows) return false;
    const int grp = n_head / n_head_kv;
    if (grp > kGMax) return false;
    if (tc_on() && grp <= 8 && res_pages == 0) return attention_tc<false>(q, kq, ks, vq, vs, qfull, out, scratch, pos0, T, max_ctx, n_head, n_head_kv, scale, s, pt);
    const int nc = (max_ctx + kCH - 1) / kCH;
    float* po = scratch;
    float* pml = scratch + static_cast<size_t>(T) * n_head * nc * kHD;
    const dim3 grid(static_cast<unsigned>(T), static_cast<unsigned>(n_head_kv), static_cast<unsigned>(nc));
    if (grp == 6)
        attn_part_q8_kernel<8, 6, false><<<grid, 256, 0, s>>>(q, kq, ks, vq, vs, po, pml, pos0, nc, pt, scale, n_head, n_head_kv, res_pages, hkq, hks, hvq, hvs, nullptr, nullptr);
    else if (grp <= 8)
        attn_part_q8_kernel<8, 8, false><<<grid, 256, 0, s>>>(q, kq, ks, vq, vs, po, pml, pos0, nc, pt, scale, n_head, n_head_kv, res_pages, hkq, hks, hvq, hvs, nullptr, nullptr);
    else
        attn_part_q8_kernel<12, 12, false><<<grid, 256, 0, s>>>(q, kq, ks, vq, vs, po, pml, pos0, nc, pt, scale, n_head, n_head_kv, res_pages, hkq, hks, hvq, hvs, nullptr, nullptr);
    attn_combine_kernel<<<dim3(static_cast<unsigned>(n_head), static_cast<unsigned>(T)), 256, static_cast<size_t>(nc) * sizeof(float), s>>>(
        po, pml, qfull, out, pos0, nc, n_head);
    return cudaGetLastError() == cudaSuccess;
}

// Tree verification over a Q8 cache: the same split flash-decode, but each row reads its position from rows_pos and
// attends only the window rows its mask selects (plus the prefix). The tensor-core path is linear-only; the tree takes
// the scalar split path.
bool attention_tree_q8(const float* q, const int8_t* kq, const uint16_t* ks, const int8_t* vq, const uint16_t* vs, const float* qfull,
                       float* out, float* scratch, const int32_t* rows_pos, const uint64_t* attn_mask, int T, int max_ctx, int n_head,
                       int n_head_kv, int hd, float scale, cudaStream_t s, const int* pt) {
    if (hd != kHD || n_head_kv <= 0 || n_head % n_head_kv != 0 || T < 1 || T > kMaxTreeNodes) return false;
    const int grp = n_head / n_head_kv;
    if (grp > kGMax) return false;
    const int nc = (max_ctx + kCH - 1) / kCH;
    float* po = scratch;
    float* pml = scratch + static_cast<size_t>(T) * n_head * nc * kHD;
    const dim3 grid(static_cast<unsigned>(T), static_cast<unsigned>(n_head_kv), static_cast<unsigned>(nc));
    if (grp == 6)
        attn_part_q8_kernel<8, 6, true><<<grid, 256, 0, s>>>(q, kq, ks, vq, vs, po, pml, nullptr, nc, pt, scale, n_head, n_head_kv, 0, nullptr, nullptr, nullptr, nullptr, rows_pos, attn_mask);
    else if (grp <= 8)
        attn_part_q8_kernel<8, 8, true><<<grid, 256, 0, s>>>(q, kq, ks, vq, vs, po, pml, nullptr, nc, pt, scale, n_head, n_head_kv, 0, nullptr, nullptr, nullptr, nullptr, rows_pos, attn_mask);
    else
        attn_part_q8_kernel<12, 12, true><<<grid, 256, 0, s>>>(q, kq, ks, vq, vs, po, pml, nullptr, nc, pt, scale, n_head, n_head_kv, 0, nullptr, nullptr, nullptr, nullptr, rows_pos, attn_mask);
    attn_combine_tree_kernel<<<dim3(static_cast<unsigned>(n_head), static_cast<unsigned>(T)), 256, static_cast<size_t>(nc) * sizeof(float), s>>>(
        po, pml, qfull, out, rows_pos, nc, n_head);
    return cudaGetLastError() == cudaSuccess;
}

void attn_prep_q4(const float* qfull, const float* kbuf, const float* vbuf, const float* qn, const float* kn, float* q_out, int8_t* kq,
                  uint16_t* ks, int8_t* vq, uint16_t* vs, const int* pos0, int T, double eps, double rope_base, int rope_dim, int n_head,
                  int n_head_kv, int hd, cudaStream_t s, const int* pt, const int* rope3, int rope_shift,
                  const int32_t* rows_pos) {
    const dim3 grid(static_cast<unsigned>(n_head + 2 * n_head_kv), static_cast<unsigned>(T));
    attn_prep_q4_kernel<<<grid, hd, 0, s>>>(qfull, kbuf, vbuf, qn, kn, q_out, reinterpret_cast<uint8_t*>(kq), ks, reinterpret_cast<uint8_t*>(vq),
                                           vs, pos0, pt, eps, rope_base, rope_dim, n_head, n_head_kv, hd, rope3, rope_shift, rows_pos);
}

// Limbus preparation: write the rope+RMS-normed query and the unrotated normed K / V of the T positions into the
// sink / ring edge planes. Limbus does not rotate (the scorer plain-dots the normed-rope query against the edge
// values, and the sealed codec stores unrotated normed K/V), so K is stored exactly as the F16 prep stores it but
// as BF16 and only for positions in the sink [0, kSealSinkTokens) or the ring [n_ctx - kSealRingTokens, n_ctx).
// The edge planes are paged-free and position-indexed: K is [edge][kv head][hd] half, V is transposed
// [kv head][hd][epitch] half with edge = position minus the region base (the sink base is 0, the ring base is
// n_ctx - kSealRingTokens) — the same addressing attn_part_limbus_kernel uses to read them back. Sealed-interior
// positions are not written here (they are sealed by seal_encode_blocks).
__global__ void attn_prep_limbus_kernel(const float* qfull, const float* kbuf, const float* vbuf, const float* qn, const float* kn,
                                        float* q_out, __half* sk, __half* sv, const int* pos0_dev, const int* pt, int epitch,
                                        double eps, double base, int rope_dim, int n_head, int n_head_kv, int hd, int n_ctx,
                                        const int* rope3, int rope_shift, const int32_t* rows_pos,
                                        float* kstage, float* vstage, const int* seal_w) {
    __shared__ double sm[32];
    __shared__ float sv_sh[256];
    __shared__ float s_inv;
    const int b = blockIdx.x, t = blockIdx.y, d = threadIdx.x;  // blockDim.x == hd == 256
    const int pos = rows_pos ? rows_pos[t] : *pos0_dev + t;
    // The moving ring's lower bound: the committed watermark pushed before the pass (device memory, so a
    // captured graph sees the current value). Null: the static trailing ring, the pre-watermark behaviour.
    const int ring_lo = seal_w ? *seal_w : n_ctx - kSealRingTokens;
    int rp0, rp1, rp2;
    if (rope3) {
        rp0 = rope3[3 * t];
        rp1 = rope3[3 * t + 1];
        rp2 = rope3[3 * t + 2];
    } else {
        rp0 = rp1 = rp2 = pos + rope_shift;
    }
    const int64_t kvw = static_cast<int64_t>(n_head_kv) * hd;
    if (b < n_head) {
        const float* src = qfull + (static_cast<int64_t>(t) * n_head + b) * 2 * hd;
        const double v = src[d];
        const double ss = block_sum_d(v * v, sm);
        if (d == 0) s_inv = static_cast<float>(1.0 / sqrt(ss / hd + eps));
        __syncthreads();
        const float inv = s_inv;
        sv_sh[d] = src[d] * inv * qn[d];
        __syncthreads();
        q_out[(static_cast<int64_t>(t) * n_head + b) * hd + d] = rope_elem_m(sv_sh, d, rp0, rp1, rp2, base, rope_dim);
    } else if (b < n_head + n_head_kv) {
        const int kh = b - n_head;
        const float* src = kbuf + t * kvw + static_cast<int64_t>(kh) * hd;
        const double v = src[d];
        const double ss = block_sum_d(v * v, sm);
        if (d == 0) s_inv = static_cast<float>(1.0 / sqrt(ss / hd + eps));
        __syncthreads();
        const float inv = s_inv;
        sv_sh[d] = src[d] * (inv * kn[d]);
        __syncthreads();
        const float kv = rope_elem_m(sv_sh, d, rp0, rp1, rp2, base, rope_dim);
        // Stage this layer's copy of the value for the seal encoder (the same value the edge plane gets):
        // the encoder reads whole blocks from the per-layer staging ring at (pos & (kSealStagePositions-1))
        // once the block is committed.
        if (kstage && pos >= 0 && pos < n_ctx)
            kstage[static_cast<int64_t>(pos & (kSealStagePositions - 1)) * kvw + static_cast<int64_t>(kh) * hd + d] = kv;
        // sink: positions [0, kSealSinkTokens); ring: everything at or after the watermark. The ring edge is
        // (pos - static ring base) mod kSealRingTokens + kSealSinkTokens: a fixed congruence per position,
        // so a value staged by an earlier pass is still found under a later watermark, and it cannot alias
        // the sink edges.
        const bool in_sink = pos < kSealSinkTokens;
        const bool in_ring = !in_sink && pos >= ring_lo;
        if (in_sink || in_ring) {
            const int edge = in_sink ? pos : kSealSinkTokens + ((pos - (n_ctx - kSealRingTokens)) & (kSealRingTokens - 1));
            sk[static_cast<int64_t>(edge) * kvw + static_cast<int64_t>(kh) * hd + d] = __float2half_rn(kv);
        }
    } else {
        const int vh = b - n_head - n_head_kv;
        const float vv = vbuf[t * kvw + static_cast<int64_t>(vh) * hd + d];
        if (vstage && pos >= 0 && pos < n_ctx)
            vstage[static_cast<int64_t>(pos & (kSealStagePositions - 1)) * kvw + static_cast<int64_t>(vh) * hd + d] = vv;
        const bool in_sink = pos < kSealSinkTokens;
        const bool in_ring = !in_sink && pos >= ring_lo;
        if (in_sink || in_ring) {
            const int edge = in_sink ? pos : kSealSinkTokens + ((pos - (n_ctx - kSealRingTokens)) & (kSealRingTokens - 1));
            sv[static_cast<int64_t>(vh) * hd * epitch + static_cast<int64_t>(d) * epitch + edge] = __float2half_rn(vv);
        }
    }
}

void attn_prep_limbus(const float* qfull, const float* kbuf, const float* vbuf, const float* qn, const float* kn, float* q_out,
                     __half* sk, __half* sv, const int* pos0, int T, int n_ctx, double eps, double rope_base, int rope_dim, int n_head,
                     int n_head_kv, int hd, cudaStream_t s, const int* rope3, int rope_shift, const int32_t* rows_pos,
                     float* kstage, float* vstage, const int* seal_w) {
    const int epitch = (kSealSinkTokens + kSealRingTokens + 63) / 64 * 64;
    const dim3 grid(static_cast<unsigned>(n_head + 2 * n_head_kv), static_cast<unsigned>(T));
    attn_prep_limbus_kernel<<<grid, hd, 0, s>>>(qfull, kbuf, vbuf, qn, kn, q_out, sk, sv, pos0, nullptr, epitch, eps, rope_base, rope_dim,
                                               n_head, n_head_kv, hd, n_ctx, rope3, rope_shift, rows_pos, kstage, vstage, seal_w);
}

bool attention_q4(const float* q, const int8_t* kq, const uint16_t* ks, const int8_t* vq, const uint16_t* vs, const float* qfull, float* out,
                  float* scratch, const int* pos0, int T, int max_ctx, int n_head, int n_head_kv, int hd, float scale, cudaStream_t s,
                  const int* pt) {
    const int grp = n_head / n_head_kv;
    // the Q8/Q4 scorers keep the 8-head reduce-scatter layout: groups beyond 8 take the f16 path
    if (hd != kHD || n_head_kv <= 0 || n_head % n_head_kv != 0 || grp > 8 || T < 1 || T > kMaxRows) return false;
    if (tc_on()) return attention_tc<true>(q, kq, ks, vq, vs, qfull, out, scratch, pos0, T, max_ctx, n_head, n_head_kv, scale, s, pt);
    const int nc = (max_ctx + kCH - 1) / kCH;
    float* po = scratch;
    float* pml = scratch + static_cast<size_t>(T) * n_head * nc * kHD;
    const dim3 grid(static_cast<unsigned>(T), static_cast<unsigned>(n_head_kv), static_cast<unsigned>(nc));
    if (grp == 6)
        attn_part_q4_kernel<8, 6, false><<<grid, 256, 0, s>>>(q, reinterpret_cast<const uint8_t*>(kq), ks, reinterpret_cast<const uint8_t*>(vq), vs,
                                                       po, pml, pos0, nc, pt, scale, n_head, n_head_kv, nullptr, nullptr);
    else
        attn_part_q4_kernel<8, 8, false><<<grid, 256, 0, s>>>(q, reinterpret_cast<const uint8_t*>(kq), ks, reinterpret_cast<const uint8_t*>(vq), vs,
                                                    po, pml, pos0, nc, pt, scale, n_head, n_head_kv, nullptr, nullptr);
    attn_combine_kernel<<<dim3(static_cast<unsigned>(n_head), static_cast<unsigned>(T)), 256, static_cast<size_t>(nc) * sizeof(float), s>>>(
        po, pml, qfull, out, pos0, nc, n_head, true);
    return cudaGetLastError() == cudaSuccess;
}

// Tree verification over a Q4 cache: as attention_tree_q8, with the rotated-KV scorer and the un-rotate combine.
bool attention_tree_q4(const float* q, const int8_t* kq, const uint16_t* ks, const int8_t* vq, const uint16_t* vs, const float* qfull,
                       float* out, float* scratch, const int32_t* rows_pos, const uint64_t* attn_mask, int T, int max_ctx, int n_head,
                       int n_head_kv, int hd, float scale, cudaStream_t s, const int* pt) {
    const int grp = n_head / n_head_kv;
    // the Q8/Q4 scorers keep the 8-head reduce-scatter layout: groups beyond 8 take the f16 path
    if (hd != kHD || n_head_kv <= 0 || n_head % n_head_kv != 0 || grp > 8 || T < 1 || T > kMaxTreeNodes) return false;
    const int nc = (max_ctx + kCH - 1) / kCH;
    float* po = scratch;
    float* pml = scratch + static_cast<size_t>(T) * n_head * nc * kHD;
    const dim3 grid(static_cast<unsigned>(T), static_cast<unsigned>(n_head_kv), static_cast<unsigned>(nc));
    if (grp == 6)
        attn_part_q4_kernel<8, 6, true><<<grid, 256, 0, s>>>(q, reinterpret_cast<const uint8_t*>(kq), ks, reinterpret_cast<const uint8_t*>(vq), vs,
                                                       po, pml, nullptr, nc, pt, scale, n_head, n_head_kv, rows_pos, attn_mask);
    else
        attn_part_q4_kernel<8, 8, true><<<grid, 256, 0, s>>>(q, reinterpret_cast<const uint8_t*>(kq), ks, reinterpret_cast<const uint8_t*>(vq), vs,
                                                    po, pml, nullptr, nc, pt, scale, n_head, n_head_kv, rows_pos, attn_mask);
    attn_combine_tree_kernel<<<dim3(static_cast<unsigned>(n_head), static_cast<unsigned>(T)), 256, static_cast<size_t>(nc) * sizeof(float), s>>>(
        po, pml, qfull, out, rows_pos, nc, n_head, true);
    return cudaGetLastError() == cudaSuccess;
}

// ---- Limbus (LSP-08): block-sealed 4-bit K/V ------------------------------------------------------------
// Device-only geometry mirrors the host one in kv.hpp (which stays host-only so plain g++ sees it).
// 16-token blocks: per block per KV head per plane, codes are 8*d bytes, the scale 2, the means 2*d.
constexpr int kSealBlk = 16;
constexpr int kSealSink = 128;
constexpr int kSealRing = 256;
__device__ __forceinline__ int dseal_blocks(int n_ctx) {
    const int interior = n_ctx - kSealSink - kSealRing;
    return interior > 0 ? (interior + kSealBlk - 1) / kSealBlk : 0;
}
__device__ __forceinline__ int dseal_ring_lo(int n_ctx) { return n_ctx - kSealRing; }
__device__ __forceinline__ uint64_t dseal_codes_bytes(int d) { return static_cast<uint64_t>(8 * d); }
__device__ __forceinline__ uint64_t dseal_means_bytes(int d) { return static_cast<uint64_t>(2 * d); }
// Paged sealed offsets (LSP-08b): the codec planes are [n_pages][n_head_kv][16 slots][per-block], page-major,
// so one physical page is a contiguous span (page_copy = one memcpy per plane). Sealed block b covers
// positions 128 + 16b, i.e. logical page (b + 8)/16, slot (b + 8)%16; pt maps that logical page to its
// physical page (null pt: the identity table). Mirrors kv.hpp seal_*_offset_p exactly so the host allocator
// and these kernels agree on the layout. b is the sealed-interior block index (block 0 = positions 128..143).
__device__ __forceinline__ uint64_t dseal_paged_base(const int* pt, int n_head_kv, int kh, int b) {
    const int lp = (b + kSealSink / kSealBlk) / (kCH / kSealBlk);
    const int slot = (b + kSealSink / kSealBlk) % (kCH / kSealBlk);
    const int phys = pt ? pt[lp] : lp;
    return (static_cast<uint64_t>(phys) * static_cast<uint64_t>(n_head_kv) + static_cast<uint64_t>(kh)) * 16 +
           static_cast<uint64_t>(slot);
}
__device__ __forceinline__ uint64_t dseal_codes_offset(const int* pt, int n_head_kv, int d, int kh, int b) {
    return dseal_paged_base(pt, n_head_kv, kh, b) * dseal_codes_bytes(d);
}
__device__ __forceinline__ uint64_t dseal_scale_offset(const int* pt, int n_head_kv, int kh, int b) {
    return dseal_paged_base(pt, n_head_kv, kh, b);
}
__device__ __forceinline__ uint64_t dseal_means_offset(const int* pt, int n_head_kv, int d, int kh, int b) {
    return dseal_paged_base(pt, n_head_kv, kh, b) * static_cast<uint64_t>(d);
}

// Decode one K or V value from a sealed block. `base` is the start of this block's codes in one codes
// plane (K or V), `scale` and `means` are the block's scale and per-channel means (BF16). `p` is the
// position within the block (0..15), `c` the channel (0..hd). Returns the reconstructed float.
__device__ __forceinline__ float seal_read_val(const uint8_t* base, uint16_t scale_bf16, const uint16_t* means,
                                               int d, int p, int c) {
    const uint8_t byte = base[p * (d / 2) + (c >> 1)];
    const int code = (c & 1) ? (byte >> 4) : (byte & 15);
    const float m = seal_bf16_bits_to_float(means[c]);
    const float scale = seal_bf16_bits_to_float(scale_bf16);
    return m + (static_cast<float>(code) - 8.0f) * scale;
}

// Absolute position -> sealed block and position within the block. Returns false when the position is
// not in a sealed block (it lives in the sink or the recent ring instead).
__device__ __forceinline__ bool seal_loc(int pos, int n_ctx, int& b, int& p) {
    if (pos < kSealSink || pos >= dseal_ring_lo(n_ctx)) return false;
    b = (pos - kSealSink) / kSealBlk;
    p = (pos - kSealSink) % kSealBlk;
    return true;
}

// Encode one complete 16-token block (K and V) for one KV head. Grid: (count, n_head_kv), block 256;
// the block encoded is first_block + blockIdx.x. `kbuf`/`vbuf` hold K/V as [position][kvw] floats (one
// value per channel): a full-context buffer when stage_mask is 0, or a per-layer circular staging ring
// of kSealStagePositions positions addressed at (pos & stage_mask) otherwise; the kernel reads the
// block's 16 positions and writes codes, scale and means to the Limbus planes.
__global__ void seal_encode_block_kernel(const float* __restrict__ kbuf, const float* __restrict__ vbuf,
                                         uint8_t* kq, uint16_t* ks, uint16_t* km,
                                         uint8_t* vq, uint16_t* vs, uint16_t* vm,
                                         int n_ctx, int n_head_kv, int hd, int n_blocks, int first_block, int stage_mask,
                                         const int* pt) {
    const int b = first_block + static_cast<int>(blockIdx.x), kh = static_cast<int>(blockIdx.y), d = static_cast<int>(threadIdx.x);
    if (b >= n_blocks || kh >= n_head_kv || d >= hd) return;
    const int lo = kSealSink + b * kSealBlk;
    // gather the 16 positions' K and V for this channel into shared memory (one value per thread)
    __shared__ float ksm[kSealBlockTokens][256];   // [pos][channel] K
    __shared__ float vsm[kSealBlockTokens][256];   // [pos][channel] V
    __shared__ uint8_t kpc[kSealBlockTokens][256];  // staged per-channel K codes (0..15)
    __shared__ uint8_t vpc[kSealBlockTokens][256];  // staged per-channel V codes (0..15)
    __shared__ float skmax[256];                    // per-channel max |residual| K
    __shared__ float svmax[256];                    // per-channel max |residual| V
    __shared__ float bscale_k, bscale_v;            // block-level scales (max over all channels)
    for (int p = 0; p < kSealBlk; ++p) {
        const int pos = lo + p;
        const int sidx = stage_mask ? (pos & stage_mask) : pos;  // staging-ring index vs. absolute position
        if (pos < n_ctx) {
            ksm[p][d] = kbuf[static_cast<int64_t>(sidx) * n_head_kv * hd + static_cast<int64_t>(kh) * hd + d];
            vsm[p][d] = vbuf[static_cast<int64_t>(sidx) * n_head_kv * hd + static_cast<int64_t>(kh) * hd + d];
        } else {
            ksm[p][d] = 0.f;
            vsm[p][d] = 0.f;
        }
    }
    __syncthreads();

    // Per-channel mean (stored per channel) and per-channel max residual. The format uses a SINGLE
    // block-level scale (max residual over ALL channels and tokens, matching the host codec), so the
    // per-channel maxima are reduced below and every channel is quantized with that one scale. Writing
    // the scale from all threads previously raced (each channel's scale overwritten into the single
    // slot) and quantized with a per-channel scale the host does not use.
    double ksum = 0.0, vsum = 0.0;
    for (int p = 0; p < kSealBlockTokens; ++p) {
        ksum += ksm[p][d];
        vsum += vsm[p][d];
    }
    const float kmean = static_cast<float>(ksum / static_cast<double>(kSealBlockTokens));
    const float vmean = static_cast<float>(vsum / static_cast<double>(kSealBlockTokens));

    float kmaxr = 0.f, vmaxr = 0.f;
    for (int p = 0; p < kSealBlockTokens; ++p) {
        const float kr = ksm[p][d] - kmean;
        const float vr = vsm[p][d] - vmean;
        if (kr < 0.f) { const float a = -kr; if (a > kmaxr) kmaxr = a; } else if (kr > kmaxr) kmaxr = kr;
        if (vr < 0.f) { const float a = -vr; if (a > vmaxr) vmaxr = a; } else if (vr > vmaxr) vmaxr = vr;
    }
    skmax[d] = kmaxr;
    svmax[d] = vmaxr;
    const uint64_t coff = dseal_codes_offset(pt, n_head_kv, hd, kh, b);
    const uint64_t scoff = dseal_scale_offset(pt, n_head_kv, kh, b);
    const uint64_t moff = dseal_means_offset(pt, n_head_kv, hd, kh, b);
    km[moff + d] = seal_f2bf16_bits(kmean);
    vm[moff + d] = seal_f2bf16_bits(vmean);
    __syncthreads();

    // Block-level scale (thread 0 reduces per-channel maxima), written once — no race.
    if (d == 0) {
        float bk = 0.f, bv = 0.f;
        for (int c = 0; c < hd; ++c) { if (skmax[c] > bk) bk = skmax[c]; if (svmax[c] > bv) bv = svmax[c]; }
        bscale_k = bk / 7.0f;
        bscale_v = bv / 7.0f;
        ks[scoff] = seal_f2bf16_bits(bscale_k);
        vs[scoff] = seal_f2bf16_bits(bscale_v);
    }
    __syncthreads();
    const float kid = bscale_k > 0.f ? 1.0f / bscale_k : 0.f;
    const float vid = bscale_v > 0.f ? 1.0f / bscale_v : 0.f;
    // Stage per-channel codes with the block scale, then pack bytes (even thread single writer).
    for (int p = 0; p < kSealBlockTokens; ++p) {
        const int kc = static_cast<int>(roundf((ksm[p][d] - kmean) * kid)) + 8;
        const int vc = static_cast<int>(roundf((vsm[p][d] - vmean) * vid)) + 8;
        kpc[p][d] = static_cast<uint8_t>(kc < 0 ? 0 : (kc > 15 ? 15 : kc));
        vpc[p][d] = static_cast<uint8_t>(vc < 0 ? 0 : (vc > 15 ? 15 : vc));
    }
    __syncthreads();
    if ((d & 1) == 0) {
        const int t = d >> 1;
        for (int p = 0; p < kSealBlockTokens; ++p) {
            const uint64_t boff = coff + static_cast<uint64_t>(p) * (hd / 2);
            kq[boff + t] = static_cast<uint8_t>((kpc[p][2 * t + 1] << 4) | kpc[p][2 * t]);
            vq[boff + t] = static_cast<uint8_t>((vpc[p][2 * t + 1] << 4) | vpc[p][2 * t]);
        }
    }
}

// Launch the per-block encoder over the blocks [first_block, first_block + count) of one layer. The
// planes are sized n_blocks*n_head_kv by the same geometry the host codec uses (seal_blocks / kv_planes).
// kbuf/vbuf hold the staged values of the block's positions: a full-context buffer when stage_mask is 0,
// a per-layer circular staging ring addressed at (pos & stage_mask) otherwise. Returns false on launch
// error; count == 0 is a no-op success.
bool seal_encode_blocks(const float* kbuf, const float* vbuf, uint8_t* kq, uint16_t* ks, uint16_t* km,
                        uint8_t* vq, uint16_t* vs, uint16_t* vm, int n_ctx, int n_head_kv, int hd,
                        int n_blocks, int first_block, int count, int stage_mask, const int* pt, cudaStream_t s) {
    if (hd <= 0 || (hd & 1) != 0 || hd > 256 || n_blocks < 0 || n_head_kv < 0 || first_block < 0 || count < 0 || first_block + count > n_blocks)
        return false;
    if (count == 0) return true;
    seal_encode_block_kernel<<<dim3(static_cast<unsigned>(count), static_cast<unsigned>(n_head_kv)), static_cast<unsigned>(hd), 0, s>>>(
        kbuf, vbuf, kq, ks, km, vq, vs, vm, n_ctx, n_head_kv, hd, n_blocks, first_block, stage_mask, pt);
    return cudaGetLastError() == cudaSuccess;
}

// Split flash-decode scorer over a Limbus cache: each row reads its K/V by decoding sealed blocks on the
// fly (positions in the sink/ring are not sealed and are expected to be handled by a fallback; this
// kernel only scores positions that are sealed). Tree mask semantics mirror attn_part_q8_kernel.
template <int G, int GR = G, bool Tree = false>
__global__ void __launch_bounds__(256, 2)
    attn_part_limbus_kernel(const float* __restrict__ q, const uint8_t* __restrict__ kq, const uint16_t* __restrict__ ks,
                           const uint16_t* __restrict__ km, const uint8_t* __restrict__ vq, const uint16_t* __restrict__ vs,
                           const uint16_t* __restrict__ vm, float* po, float* pml, const int* pos0_dev,
                           int n_chunks_max, const int* pt, float scale, int n_head, int n_head_kv,
                           const __half* __restrict__ sk, const __half* __restrict__ sv, int epitch,
                          int hd, int n_ctx, const int32_t* __restrict__ rows_pos,
                          const uint64_t* __restrict__ attn_mask, const int* __restrict__ seal_w) {
    __shared__ __align__(16) float s_pt[kCH][G];
    const int t = blockIdx.x, kh = blockIdx.y, c = blockIdx.z;
    const int grp = n_head / n_head_kv;
    const int pos = Tree ? rows_pos[t] : *pos0_dev + t;
    const int start = c * kCH;
    if (start > pos) return;
    const int len = min(kCH, pos + 1 - start);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int tree_pos0 = Tree ? rows_pos[0] : 0;
    const uint64_t mask = Tree ? attn_mask[t] : 0;
    // The moving ring's lower bound: the committed watermark pushed before the pass (device memory, so a
    // captured graph sees the current value). Null: the static trailing ring, the pre-watermark behaviour.
    const int ring_lo = seal_w ? *seal_w : n_ctx - kSealRing;

    float qr[G][8];
    const float* qb = q + (static_cast<int64_t>(t) * n_head + kh * grp) * hd + lane * 8;
#pragma unroll
    for (int h = 0; h < G; ++h) {
        const float4 a = (h < grp ? *reinterpret_cast<const float4*>(qb + h * hd) : make_float4(0.f, 0.f, 0.f, 0.f)), b = (h < grp ? *reinterpret_cast<const float4*>(qb + h * hd + 4) : make_float4(0.f, 0.f, 0.f, 0.f));
        qr[h][0] = a.x; qr[h][1] = a.y; qr[h][2] = a.z; qr[h][3] = a.w;
        qr[h][4] = b.x; qr[h][5] = b.y; qr[h][6] = b.z; qr[h][7] = b.w;
    }
    for (int h0 = 0; h0 < G; h0 += 8) {
        for (int qd = 0; qd < 8; ++qd) {
            float v[32];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                float kf[8];
                const int pl = warp * 32 + qd * 4 + i;
                if (pl < len) {
                    // Logical position: the sealed codec and the edge planes are both addressed by the
                    // logical position (the page table pt maps the logical chunk to the physical page
                    // inside the paged offsets), so classification and block index use start + pl.
                    const int abs_pos = start + pl;
                    int b = 0, p_in = 0;
                    // Ring first: everything at or after the moving watermark is exact BF16 in the edge
                    // planes; below it, the sealed codec. (seal_loc's static upper bound no longer applies:
                    // near a full context the watermark can sit inside the static ring region.) The edge row
                    // of a ring position is the fixed congruence sink + ((pos - static base) & (ring - 1)),
                    // so values staged by earlier passes are still found and the sink edges never alias.
                    const int sink = kSealSinkTokens;
                    const bool in_sink = abs_pos < sink;
                    const bool in_ring = !in_sink && abs_pos >= ring_lo;
                    const bool sealed = !in_sink && !in_ring && abs_pos >= sink;
                    if (sealed) { b = (abs_pos - sink) / kSealBlk; p_in = (abs_pos - sink) % kSealBlk; }
                    if (in_sink || in_ring) {
                        const int edge = in_sink ? abs_pos : sink + ((abs_pos - (n_ctx - kSealRingTokens)) & (kSealRingTokens - 1));
                        const __half* krow = sk + (static_cast<int64_t>(edge) * n_head_kv + kh) * hd;
#pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            const int d = lane * 8 + j;
                            kf[j] = d < hd ? __half2float(krow[d]) : 0.f;
                        }
                    } else if (sealed) {
                        const uint16_t kscale = ks[dseal_scale_offset(pt, n_head_kv, kh, b)];
                        const uint64_t coff = dseal_codes_offset(pt, n_head_kv, hd, kh, b);
                        const uint8_t* kbase = kq + coff;
                        const uint16_t* kmeans = km + dseal_means_offset(pt, n_head_kv, hd, kh, b);
#pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            const int d = lane * 8 + j;
                            kf[j] = d < hd ? seal_read_val(kbase, kscale, kmeans, hd, p_in, d) : 0.f;
                        }
                    } else {
#pragma unroll
                        for (int j = 0; j < 8; ++j) kf[j] = 0.f;  // neither sealed nor in an edge window: score zero
                    }
                } else {
#pragma unroll
                    for (int j = 0; j < 8; ++j) kf[j] = 0.f;
                }
#pragma unroll
                for (int h = 0; h < 8; ++h) {
                    float acc = 0.f;
                    if (h0 + h < GR) {
#pragma unroll
                        for (int j = 0; j < 8; ++j) acc = fmaf(qr[h0 + h][j], kf[j], acc);
                    }
                    v[i * 8 + h] = acc;
                }
            }
            const float sum = reduce_scatter32(v, lane);
            if (h0 + (lane & 7) < G)
                s_pt[warp * 32 + qd * 4 + (lane >> 3)][h0 + (lane & 7)] = sum * scale;
        }
    }
    __syncthreads();

    for (int hh = warp; hh < G; hh += 8) {
        float m = -FLT_MAX;
        for (int p = lane; p < len; p += 32) {
            float sc = s_pt[p][hh];
            if constexpr (Tree) {
                const int rel = start + p - tree_pos0;
                if (!(rel < 0 || (rel < 64 && ((mask >> rel) & 1)))) sc = -FLT_MAX;
            }
            m = fmaxf(m, sc);
        }
        m = warp_max_d(m);
        float l = 0.f;
        for (int p = lane; p < kCH; p += 32) {
            bool keep = p < len;
            if constexpr (Tree) {
                const int rel = start + p - tree_pos0;
                keep = keep && (rel < 0 || (rel < 64 && ((mask >> rel) & 1)));
            }
            const float e = keep ? expf(s_pt[p][hh] - m) : 0.f;
            s_pt[p][hh] = e;
            l += e;
        }
        l = warp_sum_d(l);
        if (lane == 0 && hh < grp) {
            float* o = pml + ((static_cast<int64_t>(t) * n_head + kh * grp + hh) * n_chunks_max + c) * 2;
            o[0] = m;
            o[1] = l;
        }
    }
    __syncthreads();

    {
        float acc[G];
#pragma unroll
        for (int h = 0; h < G; ++h) acc[h] = 0.f;
#pragma unroll 4
        for (int p = 0; p < len; ++p) {
            const int abs_pos = start + p;  // logical position (see the K loop above)
            int b = 0, p_in = 0;
            // Ring first, exactly as in the K loop above (moving watermark, fixed-congruence edge rows).
            const int sink = kSealSinkTokens;
            const bool in_sink = abs_pos < sink;
            const bool in_ring = !in_sink && abs_pos >= ring_lo;
            const bool sealed = !in_sink && !in_ring && abs_pos >= sink;
            if (sealed) { b = (abs_pos - sink) / kSealBlk; p_in = (abs_pos - sink) % kSealBlk; }
            const float4 a = *reinterpret_cast<const float4*>(&s_pt[p][0]);
            const int d = warp * 32 + lane;
            float vv;
            if (in_sink || in_ring) {
                // transposed F16 edge V: [kv head][hd][edge pitch]
                const int edge = in_sink ? abs_pos : sink + ((abs_pos - (n_ctx - kSealRingTokens)) & (kSealRingTokens - 1));
                const __half* vrow = sv + (static_cast<int64_t>(kh) * hd + d) * epitch + edge;
                vv = d < hd ? __half2float(*vrow) : 0.f;
            } else if (sealed) {
                const uint64_t coff = dseal_codes_offset(pt, n_head_kv, hd, kh, b);
                const uint8_t* vbase = vq + coff;
                const uint16_t vscale = vs[dseal_scale_offset(pt, n_head_kv, kh, b)];
                const uint16_t* vmeans = vm + dseal_means_offset(pt, n_head_kv, hd, kh,b);
                vv = d < hd ? seal_read_val(vbase, vscale, vmeans, hd, p_in, d) : 0.f;
            } else {
                continue;  // neither sealed nor in an edge window: contributes nothing
            }
            acc[0] = fmaf(a.x, vv, acc[0]);
            acc[1] = fmaf(a.y, vv, acc[1]);
            acc[2] = fmaf(a.z, vv, acc[2]);
            acc[3] = fmaf(a.w, vv, acc[3]);
            if constexpr (GR > 4) {
                const float4 b = *reinterpret_cast<const float4*>(&s_pt[p][4]);
                acc[4] = fmaf(b.x, vv, acc[4]);
                acc[5] = fmaf(b.y, vv, acc[5]);
                acc[6] = fmaf(b.z, vv, acc[6]);
                acc[7] = fmaf(b.w, vv, acc[7]);
            }
        }
#pragma unroll
        for (int h = 0; h < G; ++h)
            if (h < grp) po[((static_cast<int64_t>(t) * n_head + kh * grp + h) * n_chunks_max + c) * hd + warp * 32 + lane] = acc[h];
    }
}

bool attention_limbus(const float* q, const uint8_t* kq, const uint16_t* ks, const uint16_t* km,
                     const uint8_t* vq, const uint16_t* vs, const uint16_t* vm, const __half* sk, const __half* sv,
                     const float* qfull, float* out, float* scratch, const int* pos0, int T, int n_ctx, int n_head,
                     int n_head_kv, int hd, float scale, cudaStream_t s, const int* pt, const int* seal_w) {
    const int grp = n_head / n_head_kv;
    if (hd != kHD || n_head_kv <= 0 || n_head % n_head_kv != 0 || grp > 8 || T < 1 || T > kMaxTreeNodes)
        return false;
    // The edge window (sink + ring) is a fixed 384 positions; the transposed V edge plane uses a pitch rounded
    // up to 64, matching kv_planes' edge sizing so the scorer and the writer agree on the layout.
    const int epitch = (kSealSinkTokens + kSealRingTokens + 63) / 64 * 64;
    const int nc = (n_ctx + kCH - 1) / kCH;
    float* po = scratch;
    float* pml = scratch + static_cast<size_t>(T) * n_head * nc * hd;
    const dim3 grid(static_cast<unsigned>(T), static_cast<unsigned>(n_head_kv), static_cast<unsigned>(nc));
    attn_part_limbus_kernel<8, 8, false><<<grid, 256, 0, s>>>(q, kq, ks, km, vq, vs, vm, po, pml, pos0,
                                                            nc, pt, scale, n_head, n_head_kv, sk, sv, epitch,
                                                            hd, n_ctx, nullptr, nullptr, seal_w);
    attn_combine_kernel<<<dim3(static_cast<unsigned>(n_head), static_cast<unsigned>(T)), 256, static_cast<size_t>(nc) * sizeof(float), s>>>(
        po, pml, qfull, out, pos0, nc, n_head);
    return cudaGetLastError() == cudaSuccess;
}

// Tree verification over a Limbus cache: as attention_limbus, but the rows carry per-row KV positions and an
// explicit window-relative attention mask (rows_pos / attn_mask) instead of the implicit pos = *pos0 + t causal
// window, and the combine is the tree variant. The sealed interior and the sink / ring edge planes are scored
// exactly as in the linear path; only the mask differs.
bool attention_limbus_tree(const float* q, const uint8_t* kq, const uint16_t* ks, const uint16_t* km, const uint8_t* vq,
                          const uint16_t* vs, const uint16_t* vm, const __half* sk, const __half* sv, const float* qfull, float* out,
                          float* scratch, const int32_t* rows_pos, const uint64_t* attn_mask, int T, int n_ctx, int n_head, int n_head_kv,
                          int hd, float scale, cudaStream_t s, const int* pt, const int* seal_w) {
    const int grp = n_head / n_head_kv;
    if (hd != kHD || n_head_kv <= 0 || n_head % n_head_kv != 0 || grp > 8 || T < 1 || T > kMaxTreeNodes) return false;
    const int epitch = (kSealSinkTokens + kSealRingTokens + 63) / 64 * 64;
    const int nc = (n_ctx + kCH - 1) / kCH;
    float* po = scratch;
    float* pml = scratch + static_cast<size_t>(T) * n_head * nc * hd;
    const dim3 grid(static_cast<unsigned>(T), static_cast<unsigned>(n_head_kv), static_cast<unsigned>(nc));
    attn_part_limbus_kernel<8, 8, true><<<grid, 256, 0, s>>>(q, kq, ks, km, vq, vs, vm, po, pml, nullptr, nc, pt, scale, n_head, n_head_kv,
                                                            sk, sv, epitch, hd, n_ctx, rows_pos, attn_mask, seal_w);
    attn_combine_tree_kernel<<<dim3(static_cast<unsigned>(n_head), static_cast<unsigned>(T)), 256, static_cast<size_t>(nc) * sizeof(float), s>>>(
        po, pml, qfull, out, rows_pos, nc, n_head);
    return cudaGetLastError() == cudaSuccess;
}

// Limbus window expander: decode a cache window [k0, k0 + n_rows) into contiguous f16 K/V windows for the
// windowed prefill attention. Sink (pos < kSealSinkTokens) and ring (pos >= wm) positions are read as exact
// BF16 from the edge planes; sealed positions go through the 4-bit codec (mean + (code - 8) * scale), the
// same region logic and addressing as attn_part_limbus_kernel and exactly the layout seal_encode_blocks
// writes. The cache is contiguous (no page table): the codec planes and the edge planes are indexed by
// absolute position. K window [row][kv head][hd]; V transposed [kv head][hd][wp], wp the window pitch.
__global__ void kv_expand_limbus_kernel(const uint8_t* kq, const uint16_t* ks, const uint16_t* km, const uint8_t* vq,
                                        const uint16_t* vs, const uint16_t* vm, const __half* sk, const __half* sv, __half* kw,
                                        __half* vw, int k0, int valid_end, int wm, int n_ctx, int epitch, int n_head_kv,
                                        int hd, int wp, const int* pt) {
    const int d = threadIdx.x, kh = blockIdx.y, p0 = blockIdx.x * 32;
    const int64_t kvw = static_cast<int64_t>(n_head_kv) * hd;
    __half h[32];
#pragma unroll
    for (int p = 0; p < 32; ++p) {
        const int pos = k0 + p0 + p;
        float kv = 0.f, vv = 0.f;
        if (pos < valid_end) {
            const bool in_sink = pos < kSealSinkTokens;
            const bool in_ring = !in_sink && pos >= wm;
            if (in_sink || in_ring) {
                const int edge = in_sink ? pos : kSealSinkTokens + ((pos - (n_ctx - kSealRingTokens)) & (kSealRingTokens - 1));
                kv = __half2float(sk[static_cast<int64_t>(edge) * kvw + static_cast<int64_t>(kh) * hd + d]);
                vv = __half2float(sv[static_cast<int64_t>(kh) * hd * epitch + static_cast<int64_t>(d) * epitch + edge]);
            } else {
                const int b = (pos - kSealSinkTokens) / kSealBlockTokens;
                const int p_in = (pos - kSealSinkTokens) % kSealBlockTokens;
                const uint64_t coff = dseal_codes_offset(pt, n_head_kv, hd, kh, b);
                const uint64_t moff = dseal_means_offset(pt, n_head_kv, hd, kh, b);
                const uint16_t ksc = ks[dseal_scale_offset(pt, n_head_kv, kh, b)];
                const uint8_t kb = kq[coff + static_cast<uint64_t>(p_in) * (hd / 2) + (d >> 1)];
                const int kc = (d & 1) ? (kb >> 4) : (kb & 15);
                kv = seal_bf16_bits_to_float(km[moff + d]) + (static_cast<float>(kc) - 8.f) * seal_bf16_bits_to_float(ksc);
                const uint16_t vsc = vs[dseal_scale_offset(pt, n_head_kv, kh, b)];
                const uint8_t vb = vq[coff + static_cast<uint64_t>(p_in) * (hd / 2) + (d >> 1)];
                const int vc = (d & 1) ? (vb >> 4) : (vb & 15);
                vv = seal_bf16_bits_to_float(vm[moff + d]) + (static_cast<float>(vc) - 8.f) * seal_bf16_bits_to_float(vsc);
            }
        }
        kw[(static_cast<int64_t>(p0 + p) * n_head_kv + kh) * hd + d] = __float2half_rn(kv);
        h[p] = __float2half_rn(vv);
    }
    uint4* dst = reinterpret_cast<uint4*>(vw + (static_cast<int64_t>(kh) * hd + d) * wp + p0);
#pragma unroll
    for (int i = 0; i < 4; ++i) dst[i] = *reinterpret_cast<const uint4*>(h + 8 * i);
}

void kv_expand_limbus(const uint8_t* kq, const uint16_t* ks, const uint16_t* km, const uint8_t* vq, const uint16_t* vs,
                      const uint16_t* vm, const __half* sk, const __half* sv, __half* kw, __half* vw, int k0, int n_rows,
                      int valid_end, int wm, int n_ctx, int n_head_kv, int hd, int wp, const int* pt, cudaStream_t s) {
    const int epitch = (kSealSinkTokens + kSealRingTokens + 63) / 64 * 64;
    kv_expand_limbus_kernel<<<dim3(static_cast<unsigned>(n_rows / 32), static_cast<unsigned>(n_head_kv)), 256, 0, s>>>(
        kq, ks, km, vq, vs, vm, sk, sv, kw, vw, k0, valid_end, wm, n_ctx, epitch, n_head_kv, hd, wp, pt);
}

// Re-stage the exact BF16 of positions [lo, hi) (a block boundary range inside the sealed interior) from the
// paged SEAL4 codec into a slot's BF16 edge planes. Used when a prefix is cut or adopted and the watermark
// rolls back: those positions stop being sealed, so the attention path reads them as edges again and their
// values have to come back from the codes. The edge row is the same fixed congruence attn_prep_limbus writes
// and attn_part_limbus_kernel reads, so a re-staged value is found under any later watermark.
__global__ void seal_restage_edges_kernel(const uint8_t* __restrict__ kq, const uint16_t* __restrict__ ks,
                                          const uint16_t* __restrict__ km, const uint8_t* __restrict__ vq,
                                          const uint16_t* __restrict__ vs, const uint16_t* __restrict__ vm, __half* lek,
                                          __half* lev, const int* pt, int n_ctx, int n_head_kv, int hd, int epitch, int lo,
                                          int hi) {
    const int kh = blockIdx.x, d = threadIdx.x;
    if (kh >= n_head_kv || d >= hd) return;
    const int64_t kvw = static_cast<int64_t>(n_head_kv) * hd;
    for (int p = lo; p < hi; ++p) {
        const int b = (p - kSealSinkTokens) / kSealBlockTokens;
        const int p_in = (p - kSealSinkTokens) % kSealBlockTokens;
        const uint64_t coff = dseal_codes_offset(pt, n_head_kv, hd, kh, b);
        const uint64_t moff = dseal_means_offset(pt, n_head_kv, hd, kh, b);
        const float ksc = seal_bf16_bits_to_float(ks[dseal_scale_offset(pt, n_head_kv, kh, b)]);
        const float vsc = seal_bf16_bits_to_float(vs[dseal_scale_offset(pt, n_head_kv, kh, b)]);
        const uint8_t kb = kq[coff + static_cast<uint64_t>(p_in) * (hd / 2) + (d >> 1)];
        const int kc = (d & 1) ? (kb >> 4) : (kb & 15);
        const uint8_t vb = vq[coff + static_cast<uint64_t>(p_in) * (hd / 2) + (d >> 1)];
        const int vc = (d & 1) ? (vb >> 4) : (vb & 15);
        const int edge = p < kSealSinkTokens
                             ? p
                             : kSealSinkTokens + ((p - (n_ctx - kSealRingTokens)) & (kSealRingTokens - 1));
        lek[static_cast<int64_t>(edge) * kvw + static_cast<int64_t>(kh) * hd + d] =
            __float2half_rn(seal_bf16_bits_to_float(km[moff + d]) + (static_cast<float>(kc) - 8.f) * ksc);
        lev[static_cast<int64_t>(kh) * hd * epitch + static_cast<int64_t>(d) * epitch + edge] =
            __float2half_rn(seal_bf16_bits_to_float(vm[moff + d]) + (static_cast<float>(vc) - 8.f) * vsc);
    }
}

bool seal_restage_edges(const uint8_t* kq, const uint16_t* ks, const uint16_t* km, const uint8_t* vq, const uint16_t* vs,
                        const uint16_t* vm, __half* lek, __half* lev, const int* pt, int n_ctx, int n_head_kv,
                        int hd, int lo, int hi, cudaStream_t s) {
    if (kq == nullptr || ks == nullptr || km == nullptr || vq == nullptr || vs == nullptr || vm == nullptr || lek == nullptr ||
        lev == nullptr)
        return false;
    if (lo % kSealBlk != 0 || lo < kSealSinkTokens || hi < lo || hi > n_ctx) return false;
    if (hi == lo) return true;
    const int epitch = (kSealSinkTokens + kSealRingTokens + 63) / 64 * 64;
    seal_restage_edges_kernel<<<dim3(static_cast<unsigned>(n_head_kv)), static_cast<unsigned>(hd), 0, s>>>(
        kq, ks, km, vq, vs, vm, lek, lev, pt, n_ctx, n_head_kv, hd, epitch, lo, hi);
    return cudaGetLastError() == cudaSuccess;
}

// edges -> staging rings (the inverse of seal_restage_edges' pages -> edges). The sealing encoder reads
// whole blocks from the per-layer staging ring at (pos & (kSealStagePositions-1)); after a share or a
// cut, the positions below the slot's write head were never staged by it, so those rows must be
// rebuilt from the edge planes before the watermark's blocks re-encode.
__global__ void seal_restage_stage_kernel(const __half* __restrict__ lek, const __half* __restrict__ lev,
                                          float* __restrict__ kstage, float* __restrict__ vstage, int n_ctx,
                                          int n_head_kv, int hd, int epitch, int lo, int hi) {
    const int kh = blockIdx.x, d = threadIdx.x;
    if (kh >= n_head_kv || d >= hd) return;
    const int64_t kvw = static_cast<int64_t>(n_head_kv) * hd;
    for (int p = lo; p < hi; ++p) {
        const int edge = p < kSealSinkTokens
                             ? p
                             : kSealSinkTokens + ((p - (n_ctx - kSealRingTokens)) & (kSealRingTokens - 1));
        const int64_t row =
            static_cast<int64_t>(p & (kSealStagePositions - 1)) * kvw + static_cast<int64_t>(kh) * hd + d;
        kstage[row] = __half2float(lek[static_cast<int64_t>(edge) * kvw + static_cast<int64_t>(kh) * hd + d]);
        vstage[row] = __half2float(lev[static_cast<int64_t>(kh) * hd * epitch + static_cast<int64_t>(d) * epitch + edge]);
    }
}

bool seal_restage_stage(const __half* lek, const __half* lev, float* kstage, float* vstage, int n_ctx,
                        int n_head_kv, int hd, int lo, int hi, cudaStream_t s) {
    if (lek == nullptr || lev == nullptr || kstage == nullptr || vstage == nullptr) return false;
    if (lo < 0 || hi < lo || hi > n_ctx) return false;
    if (hi == lo) return true;
    const int epitch = (kSealSinkTokens + kSealRingTokens + 63) / 64 * 64;
    seal_restage_stage_kernel<<<dim3(static_cast<unsigned>(n_head_kv)), static_cast<unsigned>(hd), 0, s>>>(
        lek, lev, kstage, vstage, n_ctx, n_head_kv, hd, epitch, lo, hi);
    return cudaGetLastError() == cudaSuccess;
}

}  // namespace limbo::cuda::dec
