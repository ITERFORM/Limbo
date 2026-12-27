// Copyright (c) 2026 ITERFORM. SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-ITERFORM-Commercial
// src/cuda/vision_backend.cu — Borrowed-VRAM CUDA VisionTowerBackend for qwen3vl_merger mmproj.
//
// Zero permanent VRAM: all device buffers (one BF16 weight-staging slot + activations) are allocated
// inside encode() from free VRAM and released unconditionally before return. If free VRAM is below
// need + min_free_reserve_bytes, encode() falls back cleanly to vision::encode_ref on CPU.
#include "limbo/cuda/vision_backend.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace limbo::cuda {

namespace {

__device__ __forceinline__ float bf16_to_f32(uint16_t b) {
    return __uint_as_float(static_cast<uint32_t>(b) << 16);
}

// One block per row; double accumulators match vision::encode_ref layer_norm.
__global__ void vis_layer_norm_k(const float* __restrict__ x, int rows, int n,
                                 const float* __restrict__ w, const float* __restrict__ b,
                                 float eps, float* __restrict__ out) {
    const int r = blockIdx.x;
    if (r >= rows) return;
    const float* xr = x + static_cast<size_t>(r) * n;
    float* yr = out + static_cast<size_t>(r) * n;
    __shared__ double sh[32];
    const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
    double sum = 0.0;
    for (int i = tid; i < n; i += blockDim.x) sum += static_cast<double>(xr[i]);
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, off);
    if (lane == 0) sh[wid] = sum;
    __syncthreads();
    if (wid == 0) {
        double v = lane < (blockDim.x >> 5) ? sh[lane] : 0.0;
        for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
        if (lane == 0) sh[0] = v / static_cast<double>(n);
    }
    __syncthreads();
    const float mean = static_cast<float>(sh[0]);
    double q = 0.0;
    for (int i = tid; i < n; i += blockDim.x) {
        const double d = static_cast<double>(xr[i] - mean);
        q += d * d;
    }
    for (int off = 16; off > 0; off >>= 1) q += __shfl_down_sync(0xffffffffu, q, off);
    if (lane == 0) sh[wid] = q;
    __syncthreads();
    if (wid == 0) {
        double v = lane < (blockDim.x >> 5) ? sh[lane] : 0.0;
        for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
        if (lane == 0) sh[0] = static_cast<double>(1.0f / sqrtf(static_cast<float>(v / n) + eps));
    }
    __syncthreads();
    const float inv = static_cast<float>(sh[0]);
    for (int i = tid; i < n; i += blockDim.x) yr[i] = (xr[i] - mean) * inv * w[i] + b[i];
}

// Tiled 16x16 fp32 x BF16^T + bias GEMM: y[M, N] = a[M, K] @ w[N, K]^T + bias[N].
__global__ void vis_gemm_bf16_k(const float* __restrict__ a, int M, int K,
                                const uint16_t* __restrict__ w, int N,
                                const float* __restrict__ bias, float* __restrict__ y) {
    constexpr int T = 16;
    __shared__ float sA[T][T];
    __shared__ float sB[T][T];
    const int ty = threadIdx.y, tx = threadIdx.x;
    const int row = blockIdx.y * T + ty;
    const int col = blockIdx.x * T + tx;
    float acc = 0.0f;
    for (int k0 = 0; k0 < K; k0 += T) {
        const int ak = k0 + tx;
        const int bk = k0 + ty;
        sA[ty][tx] = (row < M && ak < K) ? __ldg(a + static_cast<size_t>(row) * K + ak) : 0.0f;
        const int wn = blockIdx.x * T + tx;
        sB[ty][tx] = (wn < N && bk < K) ? bf16_to_f32(__ldg(w + static_cast<size_t>(wn) * K + bk)) : 0.0f;
        __syncthreads();
#pragma unroll
        for (int i = 0; i < T; ++i) acc = fmaf(sA[ty][i], sB[i][tx], acc);
        __syncthreads();
    }
    if (row < M && col < N) {
        if (bias) acc += __ldg(bias + col);
        y[static_cast<size_t>(row) * N + col] = acc;
    }
}

// 2D RoPE on Q and K slices inside packed QKV [P, 3*E].
__global__ void vis_rope_2d_k(float* __restrict__ qkv, const float* __restrict__ cs,
                              const float* __restrict__ sn, int P, int E, int H, int D) {
    const int half = D >> 1;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = P * 2 * H * half;
    if (idx >= total) return;
    const int i = idx % half;
    const int h = (idx / half) % H;
    const int which = (idx / (half * H)) & 1;
    const int t = idx / (half * H * 2);
    float* v = qkv + static_cast<size_t>(t) * (3 * E) + static_cast<size_t>(which) * E + static_cast<size_t>(h) * D;
    const float c = __ldg(cs + static_cast<size_t>(t) * half + i);
    const float s = __ldg(sn + static_cast<size_t>(t) * half + i);
    const float a = v[i];
    const float b = v[i + half];
    v[i] = a * c - b * s;
    v[i + half] = b * c + a * s;
}

// Online-softmax bidirectional multi-head attention: 1 warp per (token t, head h), D <= 128.
__global__ void vis_attn_full_k(const float* __restrict__ qkv, int P, int E, int H, int D,
                                float scale, float* __restrict__ out) {
    const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (warp >= P * H) return;
    const int t = warp / H;
    const int h = warp % H;
    const float* q = qkv + static_cast<size_t>(t) * (3 * E) + static_cast<size_t>(h) * D;
    float* o = out + static_cast<size_t>(t) * E + static_cast<size_t>(h) * D;

    constexpr int MAX_ITEMS = 4;  // supports D <= 128 (qwen3vl_merger uses D = 72)
    float qv[MAX_ITEMS];
    float acc[MAX_ITEMS];
#pragma unroll
    for (int i = 0; i < MAX_ITEMS; ++i) {
        const int d = lane + i * 32;
        qv[i] = (d < D) ? __ldg(q + d) : 0.0f;
        acc[i] = 0.0f;
    }
    float mx = -1e30f;
    float denom = 0.0f;
    for (int j = 0; j < P; ++j) {
        const float* k = qkv + static_cast<size_t>(j) * (3 * E) + E + static_cast<size_t>(h) * D;
        const float* v = qkv + static_cast<size_t>(j) * (3 * E) + 2 * E + static_cast<size_t>(h) * D;
        float dot = 0.0f;
#pragma unroll
        for (int i = 0; i < MAX_ITEMS; ++i) {
            const int d = lane + i * 32;
            if (d < D) dot = fmaf(qv[i], __ldg(k + d), dot);
        }
        for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, off);
        dot *= scale;
        const float mx_new = fmaxf(mx, dot);
        const float corr = expf(mx - mx_new);
        const float w = expf(dot - mx_new);
        denom = denom * corr + w;
#pragma unroll
        for (int i = 0; i < MAX_ITEMS; ++i) {
            const int d = lane + i * 32;
            if (d < D) acc[i] = acc[i] * corr + w * __ldg(v + d);
        }
        mx = mx_new;
    }
    const float inv = 1.0f / denom;
#pragma unroll
    for (int i = 0; i < MAX_ITEMS; ++i) {
        const int d = lane + i * 32;
        if (d < D) o[d] = acc[i] * inv;
    }
}

__global__ void vis_gelu_tanh_k(float* __restrict__ x, size_t n) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float v = x[i];
    x[i] = 0.5f * v * (1.0f + tanhf(0.79788456080286535588f * v * (1.0f + 0.044715f * v * v)));
}

__global__ void vis_add_inplace_k(float* __restrict__ x, const float* __restrict__ y, size_t n) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    x[i] += y[i];
}

inline size_t align256(size_t n) { return (n + 255u) & ~size_t(255u); }

class CudaVisionBackend final : public VisionTowerBackend {
public:
    CudaVisionBackend(int fallback_threads, uint64_t reserve_bytes)
        : fallback_threads_(std::max(1, fallback_threads)), reserve_bytes_(reserve_bytes) {}

    bool encode(const vision::Projector& pj, const vision::Prepared& img, std::vector<float>* out) override {
        const vision::Hparams& hp = pj.hp();
        const int E = hp.embd, P = img.px * img.py, H = hp.heads, D = hp.head_dim(), F = hp.ffn;
        const int half = D / 2, quarter = half / 2;
        const int M = P / 4, K4 = 4 * E;
        if (D > 128 || P <= 0 || (P % 4) != 0) {
            return vision::encode_ref(pj, img, fallback_threads_, out, &last_err_);
        }

        // Largest single BF16 weight matrix across all layers + merger.
        size_t max_w_elems = 0;
        for (const vision::Layer& y : pj.layers()) {
            max_w_elems = std::max(max_w_elems, static_cast<size_t>(y.qkv.n) * y.qkv.k);
            max_w_elems = std::max(max_w_elems, static_cast<size_t>(y.out.n) * y.out.k);
            max_w_elems = std::max(max_w_elems, static_cast<size_t>(y.up.n) * y.up.k);
            max_w_elems = std::max(max_w_elems, static_cast<size_t>(y.down.n) * y.down.k);
        }
        max_w_elems = std::max(max_w_elems, static_cast<size_t>(pj.mm0.n) * pj.mm0.k);
        max_w_elems = std::max(max_w_elems, static_cast<size_t>(pj.mm2.n) * pj.mm2.k);

        const size_t w_bytes = align256(max_w_elems * sizeof(uint16_t));
        const size_t x_bytes = align256(size_t(P) * E * sizeof(float));
        const size_t qkv_bytes = align256(size_t(P) * 3 * E * sizeof(float));
        const size_t hid_bytes = align256(size_t(P) * std::max(F, K4) * sizeof(float));
        const size_t out_bytes = align256(size_t(M) * hp.out_dim * sizeof(float));
        const size_t cs_bytes = align256(size_t(P) * half * sizeof(float));
        const size_t max_bias_bytes = align256(size_t(std::max({3 * E, F, K4, hp.out_dim})) * sizeof(float));
        const size_t max_ln_bytes = align256(size_t(E) * sizeof(float));
        const size_t total_slab = w_bytes + 3 * x_bytes + qkv_bytes + hid_bytes + out_bytes +
                                  2 * cs_bytes + max_bias_bytes + 2 * max_ln_bytes;

        size_t free_b = 0, total_b = 0;
        if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess || free_b < total_slab + reserve_bytes_) {
            if (!warned_fallback_) {
                std::fprintf(stderr,
                             "vision_gpu: insufficient free VRAM (need %.1f MiB + %.1f MiB reserve, free %.1f MiB); falling back to CPU\n",
                             double(total_slab) / 1048576.0, double(reserve_bytes_) / 1048576.0, double(free_b) / 1048576.0);
                warned_fallback_ = true;
            }
            return vision::encode_ref(pj, img, fallback_threads_, out, &last_err_);
        }

        // Reuse exact CPU patch embedding + bilinear pos_embd (tiny compared to 27 layers + merger).
        std::vector<float> x_host;
        if (!vision::embed_patches_ref(pj, img, fallback_threads_, &x_host, &last_err_)) return false;

        std::vector<float> cs_host(size_t(P) * half), sn_host(size_t(P) * half);
        for (int t = 0; t < P; ++t) {
            const int g = t / 4, w = t % 4;
            const int py_ = (g / img.nx) * 2 + w / 2;
            const int px_ = (g % img.nx) * 2 + w % 2;
            for (int i = 0; i < half; ++i) {
                const int pos = i < quarter ? py_ : px_;
                const double th = double(pos) * std::pow(10000.0, -2.0 * double(i % quarter) / double(half));
                cs_host[size_t(t) * half + i] = static_cast<float>(std::cos(th));
                sn_host[size_t(t) * half + i] = static_cast<float>(std::sin(th));
            }
        }

        uint8_t* slab = nullptr;
        if (cudaMalloc(&slab, total_slab) != cudaSuccess) {
            cudaGetLastError();
            return vision::encode_ref(pj, img, fallback_threads_, out, &last_err_);
        }
        cudaStream_t s = nullptr;
        if (cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking) != cudaSuccess) {
            cudaFree(slab);
            cudaGetLastError();
            return vision::encode_ref(pj, img, fallback_threads_, out, &last_err_);
        }

        struct Guard {
            uint8_t* slab;
            cudaStream_t s;
            ~Guard() {
                if (s) cudaStreamDestroy(s);
                if (slab) cudaFree(slab);
            }
        } guard{slab, s};

        uint8_t* p = slab;
        auto take = [&](size_t bytes) -> uint8_t* {
            uint8_t* r = p;
            p += bytes;
            return r;
        };
        auto* d_w = reinterpret_cast<uint16_t*>(take(w_bytes));
        auto* d_x = reinterpret_cast<float*>(take(x_bytes));
        auto* d_xn = reinterpret_cast<float*>(take(x_bytes));
        auto* d_tmp = reinterpret_cast<float*>(take(x_bytes));
        auto* d_qkv = reinterpret_cast<float*>(take(qkv_bytes));
        auto* d_hid = reinterpret_cast<float*>(take(hid_bytes));
        auto* d_out = reinterpret_cast<float*>(take(out_bytes));
        auto* d_cs = reinterpret_cast<float*>(take(cs_bytes));
        auto* d_sn = reinterpret_cast<float*>(take(cs_bytes));
        auto* d_bias = reinterpret_cast<float*>(take(max_bias_bytes));
        auto* d_lnw = reinterpret_cast<float*>(take(max_ln_bytes));
        auto* d_lnb = reinterpret_cast<float*>(take(max_ln_bytes));

        auto ok = [&](cudaError_t e) { return e == cudaSuccess; };
        auto run_gemm = [&](const float* a, int rows, int K, const vision::Mat& w, const float* bias_h, float* y) -> bool {
            const size_t wb = static_cast<size_t>(w.n) * w.k * sizeof(uint16_t);
            if (!ok(cudaMemcpyAsync(d_w, w.p, wb, cudaMemcpyHostToDevice, s))) return false;
            const float* bp = nullptr;
            if (bias_h) {
                if (!ok(cudaMemcpyAsync(d_bias, bias_h, static_cast<size_t>(w.n) * sizeof(float), cudaMemcpyHostToDevice, s)))
                    return false;
                bp = d_bias;
            }
            const dim3 grid(static_cast<unsigned>((w.n + 15) / 16), static_cast<unsigned>((rows + 15) / 16));
            const dim3 block(16, 16);
            vis_gemm_bf16_k<<<grid, block, 0, s>>>(a, rows, K, d_w, static_cast<int>(w.n), bp, y);
            return ok(cudaGetLastError());
        };
        auto run_ln = [&](const float* a, int rows, const float* w_h, const float* b_h, float* y) -> bool {
            if (!ok(cudaMemcpyAsync(d_lnw, w_h, static_cast<size_t>(E) * sizeof(float), cudaMemcpyHostToDevice, s))) return false;
            if (!ok(cudaMemcpyAsync(d_lnb, b_h, static_cast<size_t>(E) * sizeof(float), cudaMemcpyHostToDevice, s))) return false;
            vis_layer_norm_k<<<static_cast<unsigned>(rows), 256, 0, s>>>(a, rows, E, d_lnw, d_lnb, hp.eps, y);
            return ok(cudaGetLastError());
        };

        if (!ok(cudaMemcpyAsync(d_x, x_host.data(), size_t(P) * E * sizeof(float), cudaMemcpyHostToDevice, s)) ||
            !ok(cudaMemcpyAsync(d_cs, cs_host.data(), size_t(P) * half * sizeof(float), cudaMemcpyHostToDevice, s)) ||
            !ok(cudaMemcpyAsync(d_sn, sn_host.data(), size_t(P) * half * sizeof(float), cudaMemcpyHostToDevice, s))) {
            return vision::encode_ref(pj, img, fallback_threads_, out, &last_err_);
        }

        const float scale = 1.0f / std::sqrt(static_cast<float>(D));
        const int rope_total = P * 2 * H * half;
        const unsigned rope_grid = static_cast<unsigned>((rope_total + 255) / 256);
        const unsigned attn_grid = static_cast<unsigned>((P * H + 7) / 8);
        const size_t x_n = size_t(P) * E;
        const unsigned x_grid = static_cast<unsigned>((x_n + 255) / 256);
        const size_t hid_n = size_t(P) * F;
        const unsigned hid_grid = static_cast<unsigned>((hid_n + 255) / 256);

        for (const vision::Layer& y : pj.layers()) {
            if (!run_ln(d_x, P, y.ln1_w, y.ln1_b, d_xn)) return false;
            if (!run_gemm(d_xn, P, E, y.qkv, y.qkv_b, d_qkv)) return false;
            vis_rope_2d_k<<<rope_grid, 256, 0, s>>>(d_qkv, d_cs, d_sn, P, E, H, D);
            vis_attn_full_k<<<attn_grid, 256, 0, s>>>(d_qkv, P, E, H, D, scale, d_tmp);
            if (!run_gemm(d_tmp, P, E, y.out, y.out_b, d_xn)) return false;
            vis_add_inplace_k<<<x_grid, 256, 0, s>>>(d_x, d_xn, x_n);
            if (!run_ln(d_x, P, y.ln2_w, y.ln2_b, d_xn)) return false;
            if (!run_gemm(d_xn, P, E, y.up, y.up_b, d_hid)) return false;
            vis_gelu_tanh_k<<<hid_grid, 256, 0, s>>>(d_hid, hid_n);
            if (!run_gemm(d_hid, P, F, y.down, y.down_b, d_tmp)) return false;
            vis_add_inplace_k<<<x_grid, 256, 0, s>>>(d_x, d_tmp, x_n);
        }
        if (!run_ln(d_x, P, pj.post_w, pj.post_b, d_xn)) return false;
        if (!run_gemm(d_xn, M, K4, pj.mm0, pj.mm0_b, d_hid)) return false;
        const size_t m0_n = size_t(M) * K4;
        vis_gelu_tanh_k<<<static_cast<unsigned>((m0_n + 255) / 256), 256, 0, s>>>(d_hid, m0_n);
        if (!run_gemm(d_hid, M, K4, pj.mm2, pj.mm2_b, d_out)) return false;

        out->assign(size_t(M) * hp.out_dim, 0.0f);
        if (!ok(cudaMemcpyAsync(out->data(), d_out, out->size() * sizeof(float), cudaMemcpyDeviceToHost, s)) ||
            !ok(cudaStreamSynchronize(s))) {
            return false;
        }
        return true;
    }

private:
    int fallback_threads_ = 1;
    uint64_t reserve_bytes_ = 64ull << 20;
    bool warned_fallback_ = false;
    std::string last_err_;
};

}  // namespace

VisionTowerBackend* make_cuda_vision_backend(int fallback_threads, uint64_t min_free_reserve_bytes) {
    return new CudaVisionBackend(fallback_threads, min_free_reserve_bytes);
}

}  // namespace limbo::cuda
