// Copyright (c) 2026 ITERFORM. SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-ITERFORM-Commercial
#pragma once
// limbo/cuda/kv.hpp — the layouts of the full-attention K/V cache. Owner: the decode agent; the prefill agent writes and reads
// the same layouts in its batched attention.
//
// One cache per full-attention layer, `n_ctx` positions, `n_head_kv` KV heads of `hd` = 256 dimensions (rung 1: 2 x 256).
//
// F16 (the default, exact): K is [pos][kv head][256] half; V is stored transposed, [kv head][256][vpitch] half with
//   vpitch = n_ctx rounded up to 64, so a lane that owns a value dimension reads consecutive positions.
//
// Q8 (q8_0 numerics, half the bytes: 1088 B per position and layer against 2048): K and V alike are [pos][kv head][256] int8 with a
//   second plane of scales [pos][kv head][8] half, one scale per block of 32 consecutive dimensions of one position:
//       d = amax / 127 (amax over the block), q = round(x / d) (to nearest even), x ~ q * d, d stored as a half.
//   V is NOT transposed: a position's row is written when the position is, and a block never spans positions, so a token can
//   be quantised alone (a transposed V would need 32 positions to form a block). The planes are separate so the int8 rows
//   are 16-byte aligned (a ggml q8_0 block is 34 bytes); the numerics are q8_0's.
//
// Q4 (q4_0 numerics, 576 B per position and layer): K and V are [pos][kv head][128] bytes, dimension 2j in the low nibble of byte
//   j and 2j+1 in the high one, with Q8's scale plane (one half per block of 32 dimensions):
//       m = the block's value of largest magnitude (sign kept), d = m / -8, q = clamp(round(x / d) + 8, 0, 15), x ~ (q - 8) * d.
//   K is rotated before it is quantised: k' = R k with R = H D / 16 (H the 256-point Walsh-Hadamard matrix, D the fixed signs of
//   kv_rot_sign), an orthogonal map, so q'.k' = q.k when the query is rotated the same way (the attention preps write the
//   rotated query). V is rotated the same way and the attention's output rotated back (R^T = D H / 16), since sum_i p_i R v_i =
//   R sum_i p_i v_i. The rotation spreads a head's few large dimensions over all 256, which is what keeps 4-bit codes near 8-bit.
//
// Positions past the one being decoded are never read, so neither format needs clearing between sequences.
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <cmath>

namespace limbo::cuda {

enum class KvFormat : int { F16 = 0, Q8 = 1, Q4 = 2, Limbus = 3 };

constexpr int kKvBlock = 32;  // dimensions per Q8 / Q4 scale

// Limbus sealed block (LSP-08): a read-only, block-sealed 4-bit K/V representation kept beside F16 / Q8 / Q4.
//
// Geometry, fixed for the life of a pool:
//   kSealBlockTokens : positions per sealed block (16). Every block is sealed once, when its last
//                      position is written, and is immutable thereafter (a correctness boundary).
//   kSealSinkTokens  : leading positions kept as exact rotated BF16 (the prefix sink, 128). Cheaper
//                      than sealing and always exact; the recurrent checkpoint lives here.
//   kSealRingTokens  : trailing positions kept as rotated BF16 in a circular recent ring (256).
//                      Speculative branches write here; rollback rewinds the ring write pointer and
//                      never touches sealed blocks.
//   The sealed interior covers positions [kSealSinkTokens, n_ctx - kSealRingTokens) in whole
//   kSealBlockTokens blocks. A block is eligible for sealing only when it is a full-attention layer's
//   block and lies completely inside the interior; SWA layers never seal (they stay in the ring).
//
// Per KV head, per sealed block (head dim d):
//   K mean : d BF16  (per-channel mean of the 16 positions, pairwise FP32 sum, idempotent)
//   K scale: 1 BF16  (per-block, max|residual| / 7, zero-safe)
//   K codes: 8*d bytes (16 tokens x d dims x 4 bits, two 4-bit codes per byte)
//   V mean : d BF16
//   V scale: 1 BF16
//   V codes: 8*d bytes
//
// Residual of position p, channel c: r = x[p][c] - mean[c]; code = clamp(round(r / scale) + 8, 0, 15);
// decode: x ~ mean[c] + (code - 8) * scale. A zero scale decodes to the mean (lossless for a constant
// block). The mean is exact enough that residuals are small and centered, so 4 bits per value track
// the rotated q4_0 quality while the mean carries the bulk of the energy.
//
// Only full-attention layers seal; SWA layers stay in their bounded ring representation. Every block
// boundary, speculative rollback and prefix extension is a correctness boundary: sealed blocks are
// never rewritten, the ring holds everything not yet sealed, and a prefix extension re-seals from the
// first interior block past the sink.
constexpr int kSealBlockTokens = 16;
constexpr int kSealSinkTokens = 128;
constexpr int kSealRingTokens = 256;

// The number of sealed blocks needed for n_ctx positions (the interior, whole blocks only).
inline int seal_blocks(int n_ctx) {
    const int interior = n_ctx - kSealSinkTokens - kSealRingTokens;
    return interior > 0 ? (interior + kSealBlockTokens - 1) / kSealBlockTokens : 0;
}
// The first position that is not in the sink: sealed blocks start here.
inline int seal_interior_lo() { return kSealSinkTokens; }
// The first position of the recent ring: everything at or after it is unsealed, rotated BF16.
inline int seal_ring_lo(int n_ctx) { return n_ctx - kSealRingTokens; }
// True when position p lies in a sealed block of an n_ctx-long context (full-attention layers only).
inline bool seal_is_sealed(int p, int n_ctx) {
    return p >= kSealSinkTokens && p < seal_ring_lo(n_ctx);
}
// The block index of a sealed position, or -1 when the position is not sealed.
inline int seal_block_of(int p, int n_ctx) {
    if (!seal_is_sealed(p, n_ctx)) return -1;
    return (p - kSealSinkTokens) / kSealBlockTokens;
}
// True when a block is fully sealed (all its positions sealed): the unit that gets written once.
inline bool seal_block_complete(int b, int n_ctx) {
    const int lo = kSealSinkTokens + b * kSealBlockTokens;
    const int hi = lo + kSealBlockTokens;
    return lo >= kSealSinkTokens && hi <= seal_ring_lo(n_ctx);
}

// Watermark of the moving ring during decode. The not-yet-committed / not-yet-sealed tail lives in a BF16
// edge ring of kSealRingTokens slots, addressed by (pos - (n_ctx - kSealRingTokens)) & (kSealRingTokens-1):
// a fixed congruence per position, so a value staged by an earlier pass is still found under a later
// watermark, and it cannot alias the sink edges. Everything below the watermark is sealed exactly once,
// at commit time. The watermark may lag the committed end by at most kSealRingTokens - 64 positions (64 =
// kMaxTreeNodes, the widest window a speculative pass can carry): a 64-node tree starting at the committed
// end must still fit inside the ring. Returns the block-grid watermark for everything committed below
// pos_hi; the caller keeps the max with the current watermark (the watermark only ever moves up).
inline int seal_watermark_next(int pos_hi, int n_ctx) {
    constexpr int slack = kSealRingTokens - 64;
    int w = pos_hi - slack;
    // Never advance into the static ring region: near a full context the watermark clamps to the last
    // whole grid line inside it, and the remaining tail stays in the ring (attention masks pos < n_ctx).
    const int cap = n_ctx - kSealRingTokens;
    if (w > cap) w = cap;
    if (w <= kSealSinkTokens) return kSealSinkTokens;
    w = kSealSinkTokens + ((w - kSealSinkTokens) / kSealBlockTokens) * kSealBlockTokens;
    if (w > cap) w = kSealSinkTokens + ((cap - kSealSinkTokens) / kSealBlockTokens) * kSealBlockTokens;
    return w;
}

// Per-layer circular staging rings for the seal encoder: the encoder reads a block's 16 positions from
// kSealStagePositions positions of history (the sealing lag never exceeds kSealRingTokens - 64 + 16), so
// 512 slots cannot wrap during a read. The encoder indexes the staging buffer with (pos & mask) with
// mask = kSealStagePositions - 1; pass stage_mask 0 for a full-context absolute buffer (host-codec tests).
constexpr int kSealStagePositions = 512;

static_assert(kSealSinkTokens == 128 && kSealBlockTokens == 16 && kSealRingTokens == 256);

// Paged sealed geometry (LSP-08b): the sealed planes are carved into pages of kSealPagePositions = 256
// positions -- the KV pool's page size (kvpool.hpp) -- one page per slot table entry, so a slot's pages
// are physical and its table maps logical chunks to them. A slot's logical position p lives in physical
// page pt[p / 256] at slot (p % 256) / 16 of that page, position p % 16 inside the block. A block never
// straddles a page boundary (blocks start at 128 + 16b and 256 % 16 == 0), so a block's codes live whole
// in one page's slot. The sink [0, 128) and the moving ring (>= watermark) stay in the per-slot BF16
// edge planes, addressed by the fixed logical congruence, never by the page table.
constexpr int kSealPagePositions = 256;
inline int seal_pages(int n_ctx) { return (n_ctx + kSealPagePositions - 1) / kSealPagePositions; }
// The page and the slot of the page that holds sealed block b (block b covers positions 128 + 16b .. 143 + 16b).
inline int seal_block_page(int b) { return (b + kSealSinkTokens / kSealBlockTokens) / (kSealPagePositions / kSealBlockTokens); }
inline int seal_block_slot(int b) { return (b + kSealSinkTokens / kSealBlockTokens) % (kSealPagePositions / kSealBlockTokens); }
// The physical page of logical position p under the slot's table pt (null: the identity table), the slot
// of the page it sits in, and the position inside the block.
inline int seal_pos_page(int p, const int* pt) { return pt ? pt[p / kSealPagePositions] : p / kSealPagePositions; }
inline int seal_pos_slot(int p) { return (p % kSealPagePositions) / kSealBlockTokens; }
inline int seal_pos_inblock(int p) { return p % kSealBlockTokens; }

// (kv.kq / kv.ks / kv.km / kv.vq / kv.vs / kv.vm). Each plane is [n_pages][n_head_kv][16 slots][per-slot bytes]
// -- page-major, so one physical page is a contiguous span of every plane: copy-on-write (page_copy) is one
// memcpy per plane, exactly as for the F16 / Q8 / Q4 pools.
// Per block, per KV head, per head dimension d:
//   codes : 8*d bytes  (16 tokens x d 4-bit codes, two per byte)
//   scale : 2 bytes    (one BF16 per block)
//   means : d * 2 bytes (one BF16 per channel)
// So one block spans 8*d + 2 + 2d bytes across its three planes; the planes are indexed identically
// (physical page, head kh, slot), so a block's K data lives at the same (page, kh, slot) in kq, ks and km.
constexpr size_t seal_codes_bytes(int d) { return static_cast<size_t>(8 * d); }
constexpr size_t seal_scale_bytes = 2;
constexpr size_t seal_means_bytes(int d) { return static_cast<size_t>(d * 2); }
// Element offsets into the typed Limbus planes of one layer: codes are uint8 (so byte offset == element
// offset), scales and means are uint16 (so the offset is the element index, not the byte offset).
// Plane layout per layer: [n_pages][n_head_kv][16][per-block] with one scale uint16 and d mean uint16
// per block per KV head. phys is the physical page (pt[chunk]), kh the KV head, slot the block's slot in
// the page (0..15).
inline uint64_t seal_codes_offset_p(int n_head_kv, int d, int kh, int phys, int slot) {
    const uint64_t cb = seal_codes_bytes(d);
    return ((static_cast<uint64_t>(phys) * static_cast<uint64_t>(n_head_kv) + static_cast<uint64_t>(kh)) * 16 +
            static_cast<uint64_t>(slot)) * cb;
}
// Element offset of the block at (phys, kh, slot) within the uint16 scale plane (one BF16 per block).
inline uint64_t seal_scale_offset_p(int n_head_kv, int kh, int phys, int slot) {
    return (static_cast<uint64_t>(phys) * static_cast<uint64_t>(n_head_kv) + static_cast<uint64_t>(kh)) * 16 +
           static_cast<uint64_t>(slot);
}
// Element offset of the block at (phys, kh, slot) within the uint16 means plane (d BF16 per block).
inline uint64_t seal_means_offset_p(int n_head_kv, int d, int kh, int phys, int slot) {
    return ((static_cast<uint64_t>(phys) * static_cast<uint64_t>(n_head_kv) + static_cast<uint64_t>(kh)) * 16 +
            static_cast<uint64_t>(slot)) * static_cast<uint64_t>(d);
}

inline const char* kv_format_name(KvFormat f) {
    return f == KvFormat::F16 ? "f16" : f == KvFormat::Q8 ? "q8" : f == KvFormat::Q4 ? "q4" : "limbus";
}

// The bytes of one full-attention layer's planes for n_ctx positions: K values, V values, K scales, V scales
// (F16: no scales, V transposed with vpitch positions per row). Limbus adds per-block means (km / vm) and a
// single per-block scale (ks / vs) on top of the 4-bit codes (k / v), PLUS exact FP16 edge planes for the sink
// (kSealSinkTokens leading positions) and the recent ring (kSealRingTokens trailing positions), which Limbus does
// not seal. The edges use the F16 layouts verbatim: K as [pos][kv head][hd] half, V transposed as [kv head]
// [hd][vpitch] half with vpitch = the edge window rounded up to 64, so the scorer reads them with the same
// indexing as the F16 kernel. sk/sv are 0 for every format but Limbus.
struct KvPlanes {
    uint64_t k = 0, v = 0, ks = 0, vs = 0, km = 0, vm = 0;
    uint64_t sk = 0, sv = 0;  // Limbus only: exact FP16 K / V edge planes (sink + ring), F16 layout
    int sink_pos = 0, ring_pos = 0;  // Limbus only: positions in the sink / ring edge planes (0 otherwise)
    uint64_t total() const { return k + v + ks + vs + km + vm + sk + sv; }
    // The pooled planes only (the sealed pages): Limbus's edge planes are per-slot carves, not pool.
    uint64_t pool_total() const { return k + v + ks + vs + km + vm; }
};
inline KvPlanes kv_planes(KvFormat f, int n_ctx, int vpitch, int n_head_kv, int hd) {
    const uint64_t rows = static_cast<uint64_t>(n_ctx) * static_cast<uint64_t>(n_head_kv);
    KvPlanes p;
    if (f == KvFormat::F16) {
        p.k = rows * static_cast<uint64_t>(hd) * 2;
        p.v = static_cast<uint64_t>(n_head_kv) * static_cast<uint64_t>(hd) * static_cast<uint64_t>(vpitch) * 2;
        return p;
    }
    if (f == KvFormat::Limbus) {
        const uint64_t pages = static_cast<uint64_t>(seal_pages(n_ctx));
        const uint64_t per_head_block = static_cast<uint64_t>(n_head_kv);
        p.k = p.v = pages * 16 * per_head_block * static_cast<uint64_t>(8 * hd);          // 4-bit codes
        p.ks = p.vs = pages * 16 * per_head_block * 2;                                    // one BF16 scale per block
        p.km = p.vm = pages * 16 * per_head_block * static_cast<uint64_t>(hd) * 2;          // one BF16 mean per channel
        // Exact rotated-BF16 edge planes for the positions Limbus does not seal. The sink is the leading
        // kSealSinkTokens positions; the ring is the trailing kSealRingTokens. Both use the F16 layout (K rows,
        // V transposed) over an edge window of (sink + ring) positions, pitch rounded up to 64. During decode
        // the ring moves with the sealed watermark W: a sink position p is read from sk at row p, a ring
        // position p from sk at row sink + ((p - (n_ctx - ring)) & (ring - 1)) (and the V transposed
        // likewise), so the sink edges and the moving ring never alias and the window spans (sink + ring)
        // rows in each plane.
        const int sink = kSealSinkTokens;
        const int ring = kSealRingTokens;
        const int edge = sink + ring;                       // positions carried exactly in the edge planes
        const int epitch = (edge + 63) / 64 * 64;           // V transposed pitch over the edge window
        p.sk = static_cast<uint64_t>(edge) * static_cast<uint64_t>(n_head_kv) * static_cast<uint64_t>(hd) * 2;
        p.sv = static_cast<uint64_t>(n_head_kv) * static_cast<uint64_t>(hd) * static_cast<uint64_t>(epitch) * 2;
        p.sink_pos = sink;
        p.ring_pos = ring;
        return p;
    }
    p.k = p.v = f == KvFormat::Q8 ? rows * static_cast<uint64_t>(hd) : rows * static_cast<uint64_t>(hd) / 2;
    p.ks = p.vs = rows * static_cast<uint64_t>(hd / kKvBlock) * 2;
    return p;
}

// Bytes of K plus V per position per full-attention layer.
inline uint64_t kv_bytes_per_position(KvFormat f, int n_head_kv, int hd) {
    const uint64_t kvw = static_cast<uint64_t>(n_head_kv) * static_cast<uint64_t>(hd);
    const uint64_t sc = kvw / kKvBlock * 2;
    return f == KvFormat::F16 ? 2 * kvw * 2 : f == KvFormat::Q8 ? 2 * (kvw + sc)
           : f == KvFormat::Q4 ? 2 * (kvw / 2 + sc) : 0;  // Limbus is block-granular, use kv_planes
}

}  // namespace limbo::cuda

#ifdef __CUDACC__
#include <cuda_fp16.h>

namespace limbo::cuda {

// Quantises one block of 32 dimensions held one per lane of a warp: returns the int8 of this lane's value and writes the block's
// scale to *d_half (the same on every lane). Use with all 32 lanes active.
__device__ __forceinline__ int8_t kv_quant_lane(float x, uint16_t* d_half) {
    float a = fabsf(x);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o));
    const float d = a / 127.0f;
    const float inv = d > 0.f ? 127.0f / a : 0.f;
    *d_half = __half_as_ushort(__float2half_rn(d));
    return static_cast<int8_t>(__float2int_rn(x * inv));  // round to nearest even; the tie case is measure-zero
}

__device__ __forceinline__ float kv_dequant(int8_t q, uint16_t d_half) { return static_cast<float>(q) * __half2float(__ushort_as_half(d_half)); }

// Q4: one block of 32 dimensions held one per lane of a warp becomes this lane's code (0..15); the block's scale goes to *d_half.
// The value of largest magnitude is found with a total order (larger magnitude, then larger value), so every lane agrees on it.
__device__ __forceinline__ int kv_quant4_lane(float x, uint16_t* d_half) {
    float m = x;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float y = __shfl_xor_sync(0xffffffffu, m, o);
        const float ay = fabsf(y), am = fabsf(m);
        if (ay > am || (ay == am && y > m)) m = y;
    }
    const float d = m / -8.0f;
    const float id = d != 0.f ? 1.0f / d : 0.f;
    *d_half = __half_as_ushort(__float2half_rn(d));
    return min(15, max(0, __float2int_rn(x * id) + 8));
}

// Packs the codes of a warp's 32 lanes into 16 bytes: the even lane of a pair returns its byte (low nibble its own code, high
// nibble the odd neighbour's), the odd lane returns -1. Use with all 32 lanes active.
__device__ __forceinline__ int kv_pack4_lane(int q) {
    const int hi = __shfl_down_sync(0xffffffffu, q, 1);
    return (threadIdx.x & 1) ? -1 : (q | (hi << 4));
}

__device__ __forceinline__ float kv_nib(uint32_t w, int j) { return static_cast<float>(static_cast<int>((w >> (4 * j)) & 15u) - 8); }

// The fixed signs D of the Q4 key rotation.
__device__ __forceinline__ float kv_rot_sign(int d) {
    uint32_t h = static_cast<uint32_t>(d) * 2654435761u;
    h ^= h >> 16;
    h *= 2246822519u;
    h ^= h >> 13;
    return (h & 1u) ? -1.0f : 1.0f;
}

// R x for a block of 256 threads holding one dimension each (thread d holds x_d): returns (R x)_d. s is 256 floats of shared
// memory. Every thread of the block must call it.
__device__ __forceinline__ float kv_rotate256(float x, float* s) {
    const int d = static_cast<int>(threadIdx.x);
    float v = x * kv_rot_sign(d);
#pragma unroll
    for (int h = 1; h < 32; h <<= 1) {
        const float o = __shfl_xor_sync(0xffffffffu, v, h);
        v = (d & h) ? o - v : v + o;
    }
#pragma unroll
    for (int h = 32; h < 256; h <<= 1) {
        s[d] = v;
        __syncthreads();
        const float o = s[d ^ h];
        __syncthreads();
        v = (d & h) ? o - v : v + o;
    }
    return v * 0.0625f;
}

// R^T x, the inverse of kv_rotate256 (the Walsh-Hadamard butterflies first, then the signs). Same contract.
__device__ __forceinline__ float kv_unrotate256(float x, float* s) {
    const int d = static_cast<int>(threadIdx.x);
    float v = x;
#pragma unroll
    for (int h = 1; h < 32; h <<= 1) {
        const float o = __shfl_xor_sync(0xffffffffu, v, h);
        v = (d & h) ? o - v : v + o;
    }
#pragma unroll
    for (int h = 32; h < 256; h <<= 1) {
        s[d] = v;
        __syncthreads();
        const float o = s[d ^ h];
        __syncthreads();
        v = (d & h) ? o - v : v + o;
    }
    return v * 0.0625f * kv_rot_sign(d);
}

// ---- Limbus scalar codec (device) -----------------------------------------------------------------------
// BF16 bit conversion on device, matching the host seal_float_to_bf16/seal_bf16_to_float exactly.
__device__ __forceinline__ uint16_t seal_f2bf16_bits(float f) noexcept {
    const uint32_t x = __float_as_uint(f);
    const uint32_t sign = x & 0x80000000u;
    uint32_t mag = x & 0x7fffffffu;
    mag += 0x00007fffu;  // round half up on the discarded low 16 bits (matches host)
    return static_cast<uint16_t>((sign >> 16) | (mag >> 16));
}
__device__ __forceinline__ float seal_bf16_bits_to_float(uint16_t b) noexcept {
    return __uint_as_float(static_cast<uint32_t>(b) << 16);
}

// Quantise one residual r against a block mean and scale (both BF16) to a 4-bit code 0..15.
// r = x - mean; code = clamp(round(r / scale) + 8, 0, 15). A zero scale maps every residual to code 8
// (decode returns the mean exactly), so a constant block is lossless.
__device__ __forceinline__ int seal_quant4(float r, uint16_t mean_bf16, uint16_t scale_bf16) {
    const float mean = seal_bf16_bits_to_float(mean_bf16);
    const float scale = seal_bf16_bits_to_float(scale_bf16);
    const float id = scale > 0.f ? 1.0f / scale : 0.f;
    int code = static_cast<int>(roundf(r * id)) + 8;
    if (code < 0) code = 0;
    if (code > 15) code = 15;
    return code;
}
// Decode one 4-bit code back to a float: mean + (code - 8) * scale.
__device__ __forceinline__ float seal_dequant4(int code, uint16_t mean_bf16, uint16_t scale_bf16) {
    const float mean = seal_bf16_bits_to_float(mean_bf16);
    const float scale = seal_bf16_bits_to_float(scale_bf16);
    return mean + (static_cast<float>(code) - 8.0f) * scale;
}

// Unpack the two 4-bit codes of byte w: even dim index j -> low nibble, odd -> high nibble.
__device__ __forceinline__ int seal_nib(uint32_t w, int j) {
    return static_cast<int>((w >> (4 * j)) & 15u);
}

}  // namespace limbo::cuda
#endif

// ---- Limbus block codec (host, CPU-reference mirror of the device scalar codec) -------------------------
// Used by the fidelity test and by any host-side seal path; the device kernels apply the same arithmetic
// per value, so encode here and decode in a kernel must agree bit for bit.
namespace limbo::cuda {

// ---- pure-C++ BF16 conversion (host; no CUDA intrinsics) -----------------------------------------------
// bf16 = sign(1) exp(8) mant(7), a prefix of the IEEE float layout, so float -> bf16 is a shift plus
// rounding and bf16 -> float is a shift. Inf/NaN and subnormals are not expected in KV data and map
// through the bit pattern unchanged enough for a fidelity test.
inline uint16_t seal_float_to_bf16(float f) noexcept {
    uint32_t x;
    std::memcpy(&x, &f, sizeof(x));
    const uint32_t sign = x & 0x80000000u;
    uint32_t mag = x & 0x7fffffffu;
    mag += 0x00007fffu;  // round half up on the discarded low 16 bits
    return static_cast<uint16_t>((sign >> 16) | (mag >> 16));
}
inline float seal_bf16_to_float(uint16_t b) noexcept {
    const uint32_t x = static_cast<uint32_t>(b) << 16;
    float f;
    std::memcpy(&f, &x, sizeof(f));
    return f;
}

// Encode one 16-token block for one KV head and one head dimension d: in[p][d] for p in [0,16).
// Writes the per-channel BF16 mean (out_mean[d]), the single BF16 block scale (*out_scale), and the
// 16 x d 4-bit codes packed two per byte into out_codes (8*d bytes). Returns the block scale as float.
inline float seal_encode_block(const float* in, int d, uint16_t* out_mean, uint16_t* out_scale,
                               uint8_t* out_codes) {
    double sum[256];
    for (int c = 0; c < d; ++c) sum[c] = 0.0;
    for (int p = 0; p < kSealBlockTokens; ++p)
        for (int c = 0; c < d; ++c) sum[c] += static_cast<double>(in[p * d + c]);
    float meanf[256];
    float maxr = 0.f;
    for (int c = 0; c < d; ++c) {
        const float m = static_cast<float>(sum[c] / static_cast<double>(kSealBlockTokens));
        meanf[c] = m;
        out_mean[c] = seal_float_to_bf16(m);
    }
    // scale = max|residual| / 7 so the full code range [-7..+7] maps to [-scale*7, +scale*7]
    for (int p = 0; p < kSealBlockTokens; ++p)
        for (int c = 0; c < d; ++c) {
            const float r = in[p * d + c] - meanf[c];
            const float ar = r < 0.f ? -r : r;
            if (ar > maxr) maxr = ar;
        }
    const float scale = maxr / 7.0f;
    *out_scale = seal_float_to_bf16(scale);
    const float id = scale > 0.f ? 1.0f / scale : 0.f;
    for (int p = 0; p < kSealBlockTokens; ++p)
        for (int c = 0; c < d; ++c) {
            const float r = in[p * d + c] - meanf[c];
            int code = static_cast<int>(roundf(r * id)) + 8;
            if (code < 0) code = 0;
            if (code > 15) code = 15;
            const int byte = c / 2;
            if (c & 1) out_codes[p * (d / 2) + byte] =
                static_cast<uint8_t>(out_codes[p * (d / 2) + byte] | (static_cast<uint8_t>(code) << 4));
            else
                out_codes[p * (d / 2) + byte] = static_cast<uint8_t>(static_cast<uint8_t>(code));
        }
    return scale;
}

// Decode one 16-token block back to float (the approximation the attention kernels read): out[p][d].
inline void seal_decode_block(const uint16_t* mean, uint16_t scale_bf16, const uint8_t* codes, int d,
                              float* out) {
    const float scale = seal_bf16_to_float(scale_bf16);
    for (int p = 0; p < kSealBlockTokens; ++p)
        for (int c = 0; c < d; ++c) {
            const uint8_t byte = codes[p * (d / 2) + (c >> 1)];
            const int code = (c & 1) ? (byte >> 4) : (byte & 15);
            const float m = seal_bf16_to_float(mean[c]);
            out[p * d + c] = m + (static_cast<float>(code) - 8.0f) * scale;
        }
}

}  // namespace limbo::cuda
