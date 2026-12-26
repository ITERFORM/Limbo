// Copyright (c) 2026 ITERFORM. SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-ITERFORM-Commercial
#pragma once
// src/cuda/dec_ops.hpp — the decode kernels that take T query rows (T = 1 is the plain decode step, T = 2..8 a
// verify window): the same code runs both, so a row's result does not depend on how many rows share the launch.
// Owner: the decode agent. Only .cu translation units include this header.
//
// Row layout of every activation buffer: row t starts at t * (the single-token size), the same buffers as the
// T = 1 decode. The position of row t is *pos0 + t, read from device memory so one captured graph replays at
// every position.

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace limbo::cuda::dec {

constexpr int kMaxRows = 8;       // the widest verify window
constexpr int kPassMax = 16;      // the widest batched pass: rows of several conversations, each run <= kMaxRows
constexpr int kAttnChunk = 256;   // positions per flash-decode chunk (a chunk boundary is a fixed absolute position)

// Paged K/V (docs/paged-kv.md): every attention entry below takes `pt`, the page table of the sequence (int32 per 256-position chunk,
// device memory, read by the kernels: a captured graph replays against whatever it holds). Chunk c is page pt[c] of the pool; page p
// owns positions [p*256, p*256+256) of every plane, and an f16 V page is [kv head][256 dims][256 positions] (vpitch is then ignored).
// pt null: chunk c is page c and V rows are vpitch apart, the contiguous layout (the MTP block's own cache).

// Full-attention preparation for T rows, one launch: per-head RMS norm, NEOX partial RoPE and the f16 KV write of
// position *pos0 + t. qfull is [T][n_head][q | gate], kbuf and vbuf [T][n_head_kv * hd], q_out [T][n_head * hd].
// rope3 (device, [T][3]) overrides the rope position per row with its M-RoPE triple (pair i takes lane i % 3,
// docs/vision.md §5); rope_shift (host scalar) moves every row's rope position by a constant (the image delta);
// the KV write stays at *pos0 + t either way. Both null/zero: the plain rope at *pos0 + t, bit for bit.
void attn_prep(const float* qfull, const float* kbuf, const float* vbuf, const float* qn, const float* kn, float* q_out,
               __half* kcache, __half* vcache, const int* pos0, int T, int vpitch, double eps, double rope_base,
               int rope_dim, int n_head, int n_head_kv, int hd, cudaStream_t s, const int* pt = nullptr,
               const int* rope3 = nullptr, int rope_shift = 0, const int32_t* rows_pos = nullptr);

// Scratch of the split flash-decode: floats needed for up to max_rows rows at max_ctx positions.
size_t attn_scratch_floats(int max_ctx, int max_rows, int n_head);

// Split flash-decode for T rows: row t attends positions 0..*pos0 + t (causal inside a window; the keys of the
// window must already be in the cache). A (KV head, 256-position chunk, row) block scores its chunk for all the
// query heads of the group (each K row is read once for the group's 8 heads) and writes (max, sum, numerator);
// a combine kernel merges the chunks in position order and applies the sigmoid gate (the second half of qfull).
// out is [T][n_head * hd]. `scratch` is attn_scratch_floats() floats; the grid is sized for max_ctx positions so
// the same graph runs at every length. hd must be 256 and n_head / n_head_kv at most 8 (the group is padded to 8 slots).
bool attention(const float* q, const __half* kcache, const __half* vcache, const float* qfull, float* out, float* scratch,
                const int* pos0, int T, int max_ctx, int vpitch, int n_head, int n_head_kv, int hd, float scale,
                cudaStream_t s, const int* pt = nullptr);

// The same two stages over a Q8 cache (include/limbo/cuda/kv.hpp): K and V rows [pos][kv head][256] int8 with their scale planes
// [pos][kv head][8] half. attn_prep_q8 quantises the K and V of positions *pos0 + t; attention_q8 reads them (the combine is shared).
void attn_prep_q8(const float* qfull, const float* kbuf, const float* vbuf, const float* qn, const float* kn, float* q_out, int8_t* kq,
                  uint16_t* ks, int8_t* vq, uint16_t* vs, const int* pos0, int T, double eps, double rope_base, int rope_dim, int n_head,
                  int n_head_kv, int hd, cudaStream_t s, const int* pt = nullptr, const int* rope3 = nullptr, int rope_shift = 0,
                  int res_pages = 0, int8_t* hkq = nullptr, uint16_t* hks = nullptr, int8_t* hvq = nullptr, uint16_t* hvs = nullptr,
                  const int32_t* rows_pos = nullptr);
bool attention_q8(const float* q, const int8_t* kq, const uint16_t* ks, const int8_t* vq, const uint16_t* vs, const float* qfull, float* out,
                  float* scratch, const int* pos0, int T, int max_ctx, int n_head, int n_head_kv, int hd, float scale, cudaStream_t s,
                  const int* pt = nullptr, int res_pages = 0,
                  const int8_t* hkq = nullptr, const uint16_t* hks = nullptr, const int8_t* hvq = nullptr, const uint16_t* hvs = nullptr);

// The same over a Q4 cache: K and V rows (both rotated) [pos][kv head][128] bytes of nibbles with Q8's scale planes. attn_prep_q4
// writes the rotated query (q_out) beside the quantised K and V; attention_q4 scores it against the rotated keys and rotates the
// merged output back.
void attn_prep_q4(const float* qfull, const float* kbuf, const float* vbuf, const float* qn, const float* kn, float* q_out, int8_t* kq,
                  uint16_t* ks, int8_t* vq, uint16_t* vs, const int* pos0, int T, double eps, double rope_base, int rope_dim, int n_head,
                  int n_head_kv, int hd, cudaStream_t s, const int* pt = nullptr, const int* rope3 = nullptr, int rope_shift = 0,
                  const int32_t* rows_pos = nullptr);
bool attention_q4(const float* q, const int8_t* kq, const uint16_t* ks, const int8_t* vq, const uint16_t* vs, const float* qfull, float* out,
                  float* scratch, const int* pos0, int T, int max_ctx, int n_head, int n_head_kv, int hd, float scale, cudaStream_t s,
                  const int* pt = nullptr);

// The Limbus preparation: writes the rope+RMS-normed query and the unrotated normed K / V of the T positions into
// the sink / ring edge planes (sk: [edge][kv head][hd] half, sv: [kv head][hd][epitch] half transposed, edge =
// position minus the region base). Limbus does not rotate, so K is stored unrotated (the scorer plain-dots the
// only positions in the sink [0, kSealSinkTokens) or the ring
// [n_ctx - kSealRingTokens, n_ctx) are written; sealed-interior positions are sealed separately by
// seal_encode_blocks. epitch = round-up-to-64 of (kSealSinkTokens + kSealRingTokens).
// `kstage` / `vstage` (when set) receive this layer's copy of each staged position -- the same normed K / raw
// V the edge planes get -- into the per-layer seal staging ring at (pos & (kSealStagePositions-1));
// `seal_w` (when set) points at the per-slot sealed watermark in device memory (kv.hpp seal_watermark_next),
// which decides moving-ring vs sealed interior.
void attn_prep_limbus(const float* qfull, const float* kbuf, const float* vbuf, const float* qn, const float* kn, float* q_out,
                     __half* sk, __half* sv, const int* pos0, int T, int n_ctx, double eps, double rope_base, int rope_dim, int n_head,
                     int n_head_kv, int hd, cudaStream_t s, const int* rope3 = nullptr, int rope_shift = 0,
                     const int32_t* rows_pos = nullptr, float* kstage = nullptr, float* vstage = nullptr, const int* seal_w = nullptr);

// Split flash-decode over a Limbus cache: each row scores the sealed interior (decoding the 4-bit blocks on the
// fly, through the slot's page table pt) and the sink / ring edge planes (exact FP16), merging the chunks and
// applying the sigmoid gate. `scratch` is attn_scratch_floats() floats.
// hd must be 256 and n_head / n_head_kv at most 8.
// `seal_w` (device memory: the per-slot sealed watermark, pushed before the pass) moves the ring with the
// sealed interior; without it the ring is the static trailing window.
bool attention_limbus(const float* q, const uint8_t* kq, const uint16_t* ks, const uint16_t* km, const uint8_t* vq, const uint16_t* vs,
                     const uint16_t* vm, const __half* sk, const __half* sv, const float* qfull, float* out, float* scratch,
                     const int* pos0, int T, int n_ctx, int n_head, int n_head_kv, int hd, float scale, cudaStream_t s, const int* pt,
                    const int* seal_w = nullptr);

// Encode the interior sealed blocks. Only the count blocks starting at first_block are encoded: a block is
// sealed once, when its last position is committed, and never rewritten. kbuf/vbuf hold the staged values of
// the block's positions -- [n_ctx][n_head_kv][hd] float rows when stage_mask is 0 (a full-context buffer), or
// a per-layer circular staging ring of kSealStagePositions positions addressed at (pos & stage_mask) when
// stage_mask is set. The kernel computes the per-block scale, quantizes to 4-bit, and writes the packed codes
// + scale to the seal planes at kq/ks/km/vq/vs/vm through the page table pt (the block at logical page b/16
// goes to physical page pt[b/16], slot b%16). Called at commit time for the blocks that just became
// committed, and at prefill for the initial interior.
bool seal_encode_blocks(const float* kbuf, const float* vbuf, uint8_t* kq, uint16_t* ks, uint16_t* km,
                        uint8_t* vq, uint16_t* vs, uint16_t* vm, int n_ctx, int n_head_kv, int hd,
                        int n_blocks, int first_block, int count, int stage_mask, const int* pt, cudaStream_t s);

// Decode a Limbus cache window [k0, k0 + n_rows) into contiguous f16 K/V windows for the windowed prefill
// attention: sink and ring (pos >= wm) positions come from the exact BF16 edge planes, sealed positions
// through the 4-bit codec, read through the slot's page table pt. K window [row][kv head][hd]; V transposed
// [kv head][hd][wp]. n_rows a multiple of 32; positions at or past valid_end are zero.
void kv_expand_limbus(const uint8_t* kq, const uint16_t* ks, const uint16_t* km, const uint8_t* vq, const uint16_t* vs,
                      const uint16_t* vm, const __half* sk, const __half* sv, __half* kw, __half* vw, int k0, int n_rows,
                      int valid_end, int wm, int n_ctx, int n_head_kv, int hd, int wp, const int* pt, cudaStream_t s);

// Re-stage the edge planes of positions [lo, hi) from the sealed codec into a slot's BF16 edge planes,
// through the slot's page table pt (lo a multiple of 16 inside the sealed region; hi <= lo + 16 in
// practice). Used when a prefix is cut or adopted: the watermark rolls back to a block boundary and the
// positions between it and the cut end are no longer sealed, so their exact BF16 has to come back from
// the codes. Each edge plane is [edge][n_head_kv][hd] half, K rows, V transposed, edge = sink + ring.
bool seal_restage_edges(const uint8_t* kq, const uint16_t* ks, const uint16_t* km, const uint8_t* vq, const uint16_t* vs,
                        const uint16_t* vm, __half* lek, __half* lev, const int* pt, int n_ctx,
                        int n_head_kv, int hd, int lo, int hi, cudaStream_t s);

// The inverse restage, edges -> staging rings: positions [lo, hi) get their BF16 edge values into
// kstage/vstage at rows (p & (kSealStagePositions-1)). slot_share / slot_cut use it: a borrower (or a
// slot cut back) must hold the shared suffix in the staging rings before its commit-time sealing
// re-encodes those blocks -- the encoder reads whole blocks from the staging ring, and the borrower
// never staged the positions below its write head.
bool seal_restage_stage(const __half* lek, const __half* lev, float* kstage, float* vstage, int n_ctx,
                        int n_head_kv, int hd, int lo, int hi, cudaStream_t s);

// Tree verification over a Limbus cache: as attention_limbus (including the seal_w ring contract), with
// per-row KV positions and an explicit window-relative attention mask (rows_pos / attn_mask) in place of
// the implicit causal window.
bool attention_limbus_tree(const float* q, const uint8_t* kq, const uint16_t* ks, const uint16_t* km, const uint8_t* vq,
                          const uint16_t* vs, const uint16_t* vm, const __half* sk, const __half* sv, const float* qfull, float* out,
                          float* scratch, const int32_t* rows_pos, const uint64_t* attn_mask, int T, int n_ctx, int n_head, int n_head_kv,
                          int hd, float scale, cudaStream_t s, const int* pt, const int* seal_w = nullptr);

// ---- tree verification (LSP-05): attention with per-row positions and explicit masks ------------------------------
// The tree-verification path replaces the implicit pos = *pos0_dev + t with an explicit per-row position array
// (rows_pos[t] = absolute KV position of row t) and applies an attention mask (attn_mask[t] = bitmask of which
// rows in the window row t may attend, bit j set = row j). This is the same split flash-decode as attention(),
// but with the causal mask replaced by the tree's attention extent. rows_pos and attn_mask are device arrays of
// length T (the number of rows in the window). The KV write still uses the per-row position from rows_pos.
// T may be up to kMaxTreeNodes (64) for tree mode; the scratch must be sized accordingly.
bool attention_tree(const float* q, const __half* kcache, const __half* vcache, const float* qfull, float* out, float* scratch,
                    const int32_t* rows_pos, const uint64_t* attn_mask, int T, int max_ctx, int vpitch, int n_head, int n_head_kv,
                    int hd, float scale, cudaStream_t s, const int* pt = nullptr);
bool attention_tree_q8(const float* q, const int8_t* kq, const uint16_t* ks, const int8_t* vq, const uint16_t* vs, const float* qfull,
                       float* out, float* scratch, const int32_t* rows_pos, const uint64_t* attn_mask, int T, int max_ctx, int n_head,
                       int n_head_kv, int hd, float scale, cudaStream_t s, const int* pt = nullptr);
bool attention_tree_q4(const float* q, const int8_t* kq, const uint16_t* ks, const int8_t* vq, const uint16_t* vs, const float* qfull,
                       float* out, float* scratch, const int32_t* rows_pos, const uint64_t* attn_mask, int T, int max_ctx, int n_head,
                       int n_head_kv, int hd, float scale, cudaStream_t s, const int* pt = nullptr);

// ---- the small kernels of the decode critical path (src/cuda/dec_small.cu), T rows each --------------------------------

// y[t] = x[t] * inv(rms(x[t])) * w, sum of squares in double; n <= 16384, input rows contiguous, output rows y_stride apart
// (0: n). segs > 1: each row holds segs segments of n, normed apart with their own weights (w + k * n) in one launch.
bool rmsnorm(const float* x, const float* w, float* y, int n, float eps, int T, cudaStream_t s, int y_stride = 0,
             int x_stride = 0, int segs = 1);

// F32 weights, n_in <= 2048: y0[c * y_stride + r] = W0[r, :] . x[c * x_stride ..] (and y1 from W1 when n_z = 2), c < C.
bool f32_cols(const float* W0, const float* W1, const float* x, int x_stride, float* y0, float* y1, int y_stride, int n_out, int n_in, int C,
              int n_z, cudaStream_t s);

// Softmax over the router logits of each of T rows (n <= 256) and the top k by descending probability, ties to the lower
// expert id: ids[t][k], wts[t][k] = p / max(sum of the chosen p, 6.1035e-5).
bool topk(const float* logits, int n, int k, int T, int32_t* ids, float* wts, cudaStream_t s);

}  // namespace limbo::cuda::dec
// ---- tree verification (LSP-05): attention with per-row positions and explicit masks ------------------------------
// Same flash-decode split as above, but with the causal mask replaced by the tree's attention extent. rows_pos[t] =
// absolute KV position of row t; attn_mask[t] = bitmask of which rows row t may attend (bit j = row j; for positions
// < 64 the mask is checked, for larger positions they're always visible as prefix). T may be up to 64 for tree mode.
bool attention_tree(const float* q, const __half* kcache, const __half* vcache, const float* qfull, float* out, float* scratch,
               const int32_t* rows_pos, const uint64_t* attn_mask, int T, int max_ctx, int vpitch, int n_head, int n_head_kv, int hd,
               float scale, cudaStream_t s, const int* pt);
bool attention_tree_q8(const float* q, const int8_t* kq, const uint16_t* ks, const int8_t* vq, const uint16_t* vs, const float* qfull,
                       float* out, float* scratch, const int32_t* rows_pos, const uint64_t* attn_mask, int T, int max_ctx, int n_head,
                       int n_head_kv, int hd, float scale, cudaStream_t s, const int* pt);
bool attention_tree_q4(const float* q, const int8_t* kq, const uint16_t* ks, const int8_t* vq, const uint16_t* vs, const float* qfull,
                       float* out, float* scratch, const int32_t* rows_pos, const uint64_t* attn_mask, int T, int max_ctx, int n_head,
                       int n_head_kv, int hd, float scale, cudaStream_t s, const int* pt);

constexpr int kCH = 2048, kGMax = 12, kMaxTreeNodes = 64;  // chunk size, max query-group size, max tree verification nodes
