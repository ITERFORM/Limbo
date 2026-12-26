// Copyright (c) 2026 ITERFORM. SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-ITERFORM-Commercial
// src/cuda/swa_ring.cu — sliding-window attention ring overlay (LSP-09).
//
// Device kernels for the SWA ring: logical→ring mapping, ring write, stash/commit for branch verification.
#include <cuda_fp16.h>
#include "limbo/cuda/swa_ring.hpp"

namespace limbo::cuda {

// Write one position's K/V into the ring at the logical→ring mapped index.
__global__ void swa_ring_write_k(float* ring_k, int ring_size, int logical_pos,
                                  const float* k_new, int n_head_kv, int hd) {
    const int kh = blockIdx.x;
    const int ring_idx = swa_ring_index(logical_pos, ring_size);
    const int64_t rbase = (static_cast<int64_t>(ring_idx) * n_head_kv + kh) * hd;
    const int64_t nbase = static_cast<int64_t>(kh) * hd;
    if ((hd & 3) == 0) {
        const int n4 = hd >> 2;
        for (int i = threadIdx.x; i < n4; i += blockDim.x) {
            *reinterpret_cast<float4*>(ring_k + rbase + i * 4) =
                *reinterpret_cast<const float4*>(k_new + nbase + i * 4);
        }
    } else {
        for (int d = threadIdx.x; d < hd; d += blockDim.x) ring_k[rbase + d] = k_new[nbase + d];
    }
}

__global__ void swa_ring_write_v(float* ring_v, int ring_size, int logical_pos,
                                  const float* v_new, int n_head_kv, int hd) {
    const int kh = blockIdx.x;
    const int ring_idx = swa_ring_index(logical_pos, ring_size);
    const int64_t rbase = (static_cast<int64_t>(ring_idx) * n_head_kv + kh) * hd;
    const int64_t nbase = static_cast<int64_t>(kh) * hd;
    if ((hd & 3) == 0) {
        const int n4 = hd >> 2;
        for (int i = threadIdx.x; i < n4; i += blockDim.x) {
            *reinterpret_cast<float4*>(ring_v + rbase + i * 4) =
                *reinterpret_cast<const float4*>(v_new + nbase + i * 4);
        }
    } else {
        for (int d = threadIdx.x; d < hd; d += blockDim.x) ring_v[rbase + d] = v_new[nbase + d];
    }
}

// Read one position's K/V from the ring (for attention scoring).
__global__ void swa_ring_read_k(float* k_out, const float* ring_k, int ring_size, int logical_pos,
                                 int n_head_kv, int hd) {
    const int kh = blockIdx.x;
    const int ring_idx = swa_ring_index(logical_pos, ring_size);
    const int64_t rbase = (static_cast<int64_t>(ring_idx) * n_head_kv + kh) * hd;
    const int64_t obase = static_cast<int64_t>(kh) * hd;
    if ((hd & 3) == 0) {
        const int n4 = hd >> 2;
        for (int i = threadIdx.x; i < n4; i += blockDim.x) {
            *reinterpret_cast<float4*>(k_out + obase + i * 4) =
                *reinterpret_cast<const float4*>(ring_k + rbase + i * 4);
        }
    } else {
        for (int d = threadIdx.x; d < hd; d += blockDim.x) k_out[obase + d] = ring_k[rbase + d];
    }
}

__global__ void swa_ring_read_v(float* v_out, const float* ring_v, int ring_size, int logical_pos,
                                 int n_head_kv, int hd) {
    const int kh = blockIdx.x;
    const int ring_idx = swa_ring_index(logical_pos, ring_size);
    const int64_t rbase = (static_cast<int64_t>(ring_idx) * n_head_kv + kh) * hd;
    const int64_t obase = static_cast<int64_t>(kh) * hd;
    if ((hd & 3) == 0) {
        const int n4 = hd >> 2;
        for (int i = threadIdx.x; i < n4; i += blockDim.x) {
            *reinterpret_cast<float4*>(v_out + obase + i * 4) =
                *reinterpret_cast<const float4*>(ring_v + rbase + i * 4);
        }
    } else {
        for (int d = threadIdx.x; d < hd; d += blockDim.x) v_out[obase + d] = ring_v[rbase + d];
    }
}

// Stash: write speculative branch K/V to stash planes (not committed to ring yet).
// stash_k/v: [kSwaRingStashRows][n_head_kv][hd]; k_new/v_new: [n_rows][n_head_kv][hd]
__global__ void swa_ring_stash_k(float* stash_k, const float* k_new,
                                  int n_rows, int n_head_kv, int hd) {
    const int row = blockIdx.x;
    if (row >= n_rows) return;
    const int64_t row_elems = static_cast<int64_t>(n_head_kv) * hd;
    const int64_t base = static_cast<int64_t>(row) * row_elems;
    if ((hd & 3) == 0) {
        const int64_t n4 = row_elems >> 2;
        for (int64_t i = threadIdx.x; i < n4; i += blockDim.x) {
            reinterpret_cast<float4*>(stash_k + base)[i] =
                reinterpret_cast<const float4*>(k_new + base)[i];
        }
    } else {
        for (int64_t i = threadIdx.x; i < row_elems; i += blockDim.x) stash_k[base + i] = k_new[base + i];
    }
}

__global__ void swa_ring_stash_v(float* stash_v, const float* v_new,
                                  int n_rows, int n_head_kv, int hd) {
    const int row = blockIdx.x;
    if (row >= n_rows) return;
    const int64_t row_elems = static_cast<int64_t>(n_head_kv) * hd;
    const int64_t base = static_cast<int64_t>(row) * row_elems;
    if ((hd & 3) == 0) {
        const int64_t n4 = row_elems >> 2;
        for (int64_t i = threadIdx.x; i < n4; i += blockDim.x) {
            reinterpret_cast<float4*>(stash_v + base)[i] =
                reinterpret_cast<const float4*>(v_new + base)[i];
        }
    } else {
        for (int64_t i = threadIdx.x; i < row_elems; i += blockDim.x) stash_v[base + i] = v_new[base + i];
    }
}

// Commit: copy stash planes to ring at the committed position (on accept).
__global__ void swa_ring_commit_k(float* ring_k, int ring_size, int commit_pos,
                                   const float* stash_k, int n_rows, int n_head_kv, int hd) {
    const int row = blockIdx.x;
    if (row >= n_rows) return;
    const int ring_idx = swa_ring_index(commit_pos + row, ring_size);
    const int64_t row_elems = static_cast<int64_t>(n_head_kv) * hd;
    const int64_t rbase = static_cast<int64_t>(ring_idx) * row_elems;
    const int64_t sbase = static_cast<int64_t>(row) * row_elems;
    if ((hd & 3) == 0) {
        const int64_t n4 = row_elems >> 2;
        for (int64_t i = threadIdx.x; i < n4; i += blockDim.x) {
            reinterpret_cast<float4*>(ring_k + rbase)[i] =
                reinterpret_cast<const float4*>(stash_k + sbase)[i];
        }
    } else {
        for (int64_t i = threadIdx.x; i < row_elems; i += blockDim.x) ring_k[rbase + i] = stash_k[sbase + i];
    }
}

__global__ void swa_ring_commit_v(float* ring_v, int ring_size, int commit_pos,
                                   const float* stash_v, int n_rows, int n_head_kv, int hd) {
    const int row = blockIdx.x;
    if (row >= n_rows) return;
    const int ring_idx = swa_ring_index(commit_pos + row, ring_size);
    const int64_t row_elems = static_cast<int64_t>(n_head_kv) * hd;
    const int64_t rbase = static_cast<int64_t>(ring_idx) * row_elems;
    const int64_t sbase = static_cast<int64_t>(row) * row_elems;
    if ((hd & 3) == 0) {
        const int64_t n4 = row_elems >> 2;
        for (int64_t i = threadIdx.x; i < n4; i += blockDim.x) {
            reinterpret_cast<float4*>(ring_v + rbase)[i] =
                reinterpret_cast<const float4*>(stash_v + sbase)[i];
        }
    } else {
        for (int64_t i = threadIdx.x; i < row_elems; i += blockDim.x) ring_v[rbase + i] = stash_v[sbase + i];
    }
}

// Host-side launch helpers
namespace swa_ring {

static inline int pick_block(int n_elems) {
    int b = n_elems > 0 ? n_elems : 1;
    return b > 256 ? 256 : b;
}

void write_k(cudaStream_t stream, float* ring_k, int ring_size, int logical_pos,
                    const float* k_new, int n_head_kv, int hd) {
    if (n_head_kv <= 0 || hd <= 0 || ring_size <= 0) return;
    swa_ring_write_k<<<n_head_kv, pick_block((hd & 3) == 0 ? hd / 4 : hd), 0, stream>>>(ring_k, ring_size, logical_pos, k_new, n_head_kv, hd);
}

void write_v(cudaStream_t stream, float* ring_v, int ring_size, int logical_pos,
                    const float* v_new, int n_head_kv, int hd) {
    if (n_head_kv <= 0 || hd <= 0 || ring_size <= 0) return;
    swa_ring_write_v<<<n_head_kv, pick_block((hd & 3) == 0 ? hd / 4 : hd), 0, stream>>>(ring_v, ring_size, logical_pos, v_new, n_head_kv, hd);
}

void read_k(cudaStream_t stream, float* k_out, const float* ring_k, int ring_size, int logical_pos,
                   int n_head_kv, int hd) {
    if (n_head_kv <= 0 || hd <= 0 || ring_size <= 0) return;
    swa_ring_read_k<<<n_head_kv, pick_block((hd & 3) == 0 ? hd / 4 : hd), 0, stream>>>(k_out, ring_k, ring_size, logical_pos, n_head_kv, hd);
}

void read_v(cudaStream_t stream, float* v_out, const float* ring_v, int ring_size, int logical_pos,
                   int n_head_kv, int hd) {
    if (n_head_kv <= 0 || hd <= 0 || ring_size <= 0) return;
    swa_ring_read_v<<<n_head_kv, pick_block((hd & 3) == 0 ? hd / 4 : hd), 0, stream>>>(v_out, ring_v, ring_size, logical_pos, n_head_kv, hd);
}

void stash_k(cudaStream_t stream, float* stash_k, const float* k_new,
             int n_rows, int n_head_kv, int hd) {
    if (n_rows <= 0 || n_head_kv <= 0 || hd <= 0) return;
    const int n = (hd & 3) == 0 ? n_head_kv * (hd / 4) : n_head_kv * hd;
    swa_ring_stash_k<<<n_rows, pick_block(n), 0, stream>>>(stash_k, k_new, n_rows, n_head_kv, hd);
}

void stash_v(cudaStream_t stream, float* stash_v, const float* v_new,
             int n_rows, int n_head_kv, int hd) {
    if (n_rows <= 0 || n_head_kv <= 0 || hd <= 0) return;
    const int n = (hd & 3) == 0 ? n_head_kv * (hd / 4) : n_head_kv * hd;
    swa_ring_stash_v<<<n_rows, pick_block(n), 0, stream>>>(stash_v, v_new, n_rows, n_head_kv, hd);
}

void commit_k(cudaStream_t stream, float* ring_k, int ring_size, int commit_pos,
                     const float* stash_k, int n_rows, int n_head_kv, int hd) {
    if (n_rows <= 0 || n_head_kv <= 0 || hd <= 0 || ring_size <= 0) return;
    const int n = (hd & 3) == 0 ? n_head_kv * (hd / 4) : n_head_kv * hd;
    swa_ring_commit_k<<<n_rows, pick_block(n), 0, stream>>>(ring_k, ring_size, commit_pos, stash_k, n_rows, n_head_kv, hd);
}

void commit_v(cudaStream_t stream, float* ring_v, int ring_size, int commit_pos,
                     const float* stash_v, int n_rows, int n_head_kv, int hd) {
    if (n_rows <= 0 || n_head_kv <= 0 || hd <= 0 || ring_size <= 0) return;
    const int n = (hd & 3) == 0 ? n_head_kv * (hd / 4) : n_head_kv * hd;
    swa_ring_commit_v<<<n_rows, pick_block(n), 0, stream>>>(ring_v, ring_size, commit_pos, stash_v, n_rows, n_head_kv, hd);
}

}  // namespace swa_ring

}  // namespace limbo::cuda