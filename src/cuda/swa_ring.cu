// Copyright (c) 2026 ITERFORM. SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-ITERFORM-Commercial
// src/cuda/swa_ring.cu — sliding-window attention ring overlay (LSP-09).
//
// Device kernels for the SWA ring: logical→ring mapping, ring write, stash/commit for branch verification.
#include <cuda_fp16.h>
#include "limbo/cuda/swa_ring.hpp"

namespace limbo::cuda {

// Write one position's K/V into the ring at the logical→ring mapped index.
// grid: (n_head_kv), block: (hd / 4) with each thread writing 4 floats
__global__ void swa_ring_write_k(float* ring_k, int ring_size, int logical_pos, 
                                  const float* k_new, int n_head_kv, int hd) {
    const int kh = blockIdx.x;
    const int d_base = threadIdx.x * 4;
    
    if (d_base >= hd) return;
    
    const int ring_idx = swa_ring_index(logical_pos, ring_size);
    const int64_t ring_offset = (ring_idx * n_head_kv + kh) * hd + d_base;
    
    // Write 4 floats (vectorized)
    float4 val;
    val.x = k_new[kh * hd + d_base + 0];
    if (d_base + 1 < hd) val.y = k_new[kh * hd + d_base + 1];
    if (d_base + 2 < hd) val.z = k_new[kh * hd + d_base + 2];
    if (d_base + 3 < hd) val.w = k_new[kh * hd + d_base + 3];
    
    *reinterpret_cast<float4*>(ring_k + ring_offset) = val;
}

__global__ void swa_ring_write_v(float* ring_v, int ring_size, int logical_pos,
                                  const float* v_new, int n_head_kv, int hd) {
    const int kh = blockIdx.x;
    const int d_base = threadIdx.x * 4;
    
    if (d_base >= hd) return;
    
    const int ring_idx = swa_ring_index(logical_pos, ring_size);
    const int64_t ring_offset = (ring_idx * n_head_kv + kh) * hd + d_base;
    
    float4 val;
    val.x = v_new[kh * hd + d_base + 0];
    if (d_base + 1 < hd) val.y = v_new[kh * hd + d_base + 1];
    if (d_base + 2 < hd) val.z = v_new[kh * hd + d_base + 2];
    if (d_base + 3 < hd) val.w = v_new[kh * hd + d_base + 3];
    
    *reinterpret_cast<float4*>(ring_v + ring_offset) = val;
}

// Read one position's K/V from the ring (for attention scoring).
__global__ void swa_ring_read_k(float* k_out, const float* ring_k, int ring_size, int logical_pos,
                                 int n_head_kv, int hd) {
    const int kh = blockIdx.x;
    const int d_base = threadIdx.x * 4;
    
    if (d_base >= hd) return;
    
    const int ring_idx = swa_ring_index(logical_pos, ring_size);
    const int64_t ring_offset = (ring_idx * n_head_kv + kh) * hd + d_base;
    
    float4 val = *reinterpret_cast<const float4*>(ring_k + ring_offset);
    
    k_out[kh * hd + d_base + 0] = val.x;
    if (d_base + 1 < hd) k_out[kh * hd + d_base + 1] = val.y;
    if (d_base + 2 < hd) k_out[kh * hd + d_base + 2] = val.z;
    if (d_base + 3 < hd) k_out[kh * hd + d_base + 3] = val.w;
}

__global__ void swa_ring_read_v(float* v_out, const float* ring_v, int ring_size, int logical_pos,
                                 int n_head_kv, int hd) {
    const int kh = blockIdx.x;
    const int d_base = threadIdx.x * 4;
    
    if (d_base >= hd) return;
    
    const int ring_idx = swa_ring_index(logical_pos, ring_size);
    const int64_t ring_offset = (ring_idx * n_head_kv + kh) * hd + d_base;
    
    float4 val = *reinterpret_cast<const float4*>(ring_v + ring_offset);
    
    v_out[kh * hd + d_base + 0] = val.x;
    if (d_base + 1 < hd) v_out[kh * hd + d_base + 1] = val.y;
    if (d_base + 2 < hd) v_out[kh * hd + d_base + 2] = val.z;
    if (d_base + 3 < hd) v_out[kh * hd + d_base + 3] = val.w;
}

// Stash: write speculative branch K/V to stash planes (not committed to ring yet).
// stash_k/v: [kSwaRingStashRows][n_head_kv][hd]
// rows: n_rows rows, one row of [n_head_kv][hd] per block, stored linearly (stash row i = blockIdx.x)
__global__ void swa_ring_stash_k(float* stash_k, const float* k_new,
                                  int n_rows, int n_head_kv, int hd) {
    const int row = blockIdx.x;
    if (row >= n_rows) return;
    
    const int stash_idx = row;  // stash is linear, not circular
    
    const int kh = threadIdx.x / (hd / 4);
    const int d_base = (threadIdx.x % (hd / 4)) * 4;
    
    if (d_base >= hd) return;
    
    const int64_t stash_offset = (stash_idx * n_head_kv + kh) * hd + d_base;
    const int64_t new_offset = kh * hd + d_base;
    
    float4 val;
    val.x = k_new[new_offset + 0];
    if (d_base + 1 < hd) val.y = k_new[new_offset + 1];
    if (d_base + 2 < hd) val.z = k_new[new_offset + 2];
    if (d_base + 3 < hd) val.w = k_new[new_offset + 3];
    
    *reinterpret_cast<float4*>(stash_k + stash_offset) = val;
}

__global__ void swa_ring_stash_v(float* stash_v, const float* v_new,
                                  int n_rows, int n_head_kv, int hd) {
    const int row = blockIdx.x;
    if (row >= n_rows) return;
    
    const int stash_idx = row;
    
    const int kh = threadIdx.x / (hd / 4);
    const int d_base = (threadIdx.x % (hd / 4)) * 4;
    
    if (d_base >= hd) return;
    
    const int64_t stash_offset = (stash_idx * n_head_kv + kh) * hd + d_base;
    const int64_t new_offset = kh * hd + d_base;
    
    float4 val;
    val.x = v_new[new_offset + 0];
    if (d_base + 1 < hd) val.y = v_new[new_offset + 1];
    if (d_base + 2 < hd) val.z = v_new[new_offset + 2];
    if (d_base + 3 < hd) val.w = v_new[new_offset + 3];
    
    *reinterpret_cast<float4*>(stash_v + stash_offset) = val;
}

// Commit: copy stash planes to ring at the committed position (on accept).
// commit_pos: the logical position to start committing from
// n_rows: number of rows to commit (from stash)
__global__ void swa_ring_commit_k(float* ring_k, int ring_size, int commit_pos,
                                   const float* stash_k, int n_rows, int n_head_kv, int hd) {
    const int row = blockIdx.x;
    if (row >= n_rows) return;
    
    const int logical_pos = commit_pos + row;
    const int ring_idx = swa_ring_index(logical_pos, ring_size);
    
    const int kh = threadIdx.x / (hd / 4);
    const int d_base = (threadIdx.x % (hd / 4)) * 4;
    
    if (d_base >= hd) return;
    
    const int64_t ring_offset = (ring_idx * n_head_kv + kh) * hd + d_base;
    const int64_t stash_offset = (row * n_head_kv + kh) * hd + d_base;
    
    float4 val = *reinterpret_cast<const float4*>(stash_k + stash_offset);
    *reinterpret_cast<float4*>(ring_k + ring_offset) = val;
}

__global__ void swa_ring_commit_v(float* ring_v, int ring_size, int commit_pos,
                                   const float* stash_v, int n_rows, int n_head_kv, int hd) {
    const int row = blockIdx.x;
    if (row >= n_rows) return;
    
    const int logical_pos = commit_pos + row;
    const int ring_idx = swa_ring_index(logical_pos, ring_size);
    
    const int kh = threadIdx.x / (hd / 4);
    const int d_base = (threadIdx.x % (hd / 4)) * 4;
    
    if (d_base >= hd) return;
    
    const int64_t ring_offset = (ring_idx * n_head_kv + kh) * hd + d_base;
    const int64_t stash_offset = (row * n_head_kv + kh) * hd + d_base;
    
    float4 val = *reinterpret_cast<const float4*>(stash_v + stash_offset);
    *reinterpret_cast<float4*>(ring_v + ring_offset) = val;
}

// Host-side launch helpers
namespace swa_ring {

void write_k(cudaStream_t stream, float* ring_k, int ring_size, int logical_pos,
                    const float* k_new, int n_head_kv, int hd) {
    const int block_size = (hd + 3) / 4;
    swa_ring_write_k<<<n_head_kv, block_size, 0, stream>>>(ring_k, ring_size, logical_pos, k_new, n_head_kv, hd);
}

void write_v(cudaStream_t stream, float* ring_v, int ring_size, int logical_pos,
                    const float* v_new, int n_head_kv, int hd) {
    const int block_size = (hd + 3) / 4;
    swa_ring_write_v<<<n_head_kv, block_size, 0, stream>>>(ring_v, ring_size, logical_pos, v_new, n_head_kv, hd);
}

void read_k(cudaStream_t stream, float* k_out, const float* ring_k, int ring_size, int logical_pos,
                   int n_head_kv, int hd) {
    const int block_size = (hd + 3) / 4;
    swa_ring_read_k<<<n_head_kv, block_size, 0, stream>>>(k_out, ring_k, ring_size, logical_pos, n_head_kv, hd);
}

void read_v(cudaStream_t stream, float* v_out, const float* ring_v, int ring_size, int logical_pos,
                   int n_head_kv, int hd) {
    const int block_size = (hd + 3) / 4;
    swa_ring_read_v<<<n_head_kv, block_size, 0, stream>>>(v_out, ring_v, ring_size, logical_pos, n_head_kv, hd);
}

void stash_k(cudaStream_t stream, float* stash_k, const float* k_new,
             int n_rows, int n_head_kv, int hd) {
    const int block_size = n_head_kv * ((hd + 3) / 4);
    swa_ring_stash_k<<<n_rows, block_size, 0, stream>>>(stash_k, k_new, n_rows, n_head_kv, hd);
}

void stash_v(cudaStream_t stream, float* stash_v, const float* v_new,
             int n_rows, int n_head_kv, int hd) {
    const int block_size = n_head_kv * ((hd + 3) / 4);
    swa_ring_stash_v<<<n_rows, block_size, 0, stream>>>(stash_v, v_new, n_rows, n_head_kv, hd);
}

void commit_k(cudaStream_t stream, float* ring_k, int ring_size, int commit_pos,
                     const float* stash_k, int n_rows, int n_head_kv, int hd) {
    const int block_size = n_head_kv * ((hd + 3) / 4);
    swa_ring_commit_k<<<n_rows, block_size, 0, stream>>>(ring_k, ring_size, commit_pos, stash_k, n_rows, n_head_kv, hd);
}

void commit_v(cudaStream_t stream, float* ring_v, int ring_size, int commit_pos,
                     const float* stash_v, int n_rows, int n_head_kv, int hd) {
    const int block_size = n_head_kv * ((hd + 3) / 4);
    swa_ring_commit_v<<<n_rows, block_size, 0, stream>>>(ring_v, ring_size, commit_pos, stash_v, n_rows, n_head_kv, hd);
}

}  // namespace swa_ring

}  // namespace limbo::cuda