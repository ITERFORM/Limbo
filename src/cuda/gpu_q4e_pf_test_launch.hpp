// Copyright (c) 2026 ITERFORM. SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-ITERFORM-Commercial
// src/cuda/gpu_q4e_pf_test_launch.hpp — internal test launch interfaces for PR #36 kernels.
// These are NOT part of the public API; they exist solely to allow tests to call the production kernels directly.
#pragma once

#include <cuda_runtime.h>

namespace limbo::cuda::test {

// Split-K factor used by the production dispatcher (gpu_impl.hpp:469).
constexpr int kSplitK = 8;

// Launch hc_inject_q8_k: y[t][h] = sum_b d_b * dot(q8_block_b, x[t, b*32:(b+1)*32]) for hc = 4.
// W is Q8_0: [4][n_blocks][34] where each 34-byte block is {f16 d; i8 qs[32]}.
// x is [T][xs], pitch = xs. Only the first n_in elements per row are read.
void launch_hc_inject_q8_k(const uint8_t* W, const float* x, int xs, float* y, int n_in, int T, cudaStream_t s = 0);

// Launch bf16_gemm_k: y[t][n] = sum_k W[n][k] * x[t][k], W is BF16 [n_out][n_in], x is FP32 [T][xs].
// k_per is the number of K elements each split processes. When splits==1, writes directly to y.
// When splits>1, writes partial sums to y (caller must reduce with splitk_sum_k).
void launch_bf16_gemm_k(const uint16_t* W, const float* x, int xs, float* y, int ys,
                        int n_out, int n_in, int T, int k_per, int splits, cudaStream_t s = 0);

// Launch splitk_sum_k: y[t][n] = sum_z part[z][t][n].
void launch_splitk_sum_k(const float* part, float* y, int ys, int n_out, int T, int splits, cudaStream_t s = 0);

}  // namespace limbo::cuda::test