// Copyright (c) 2026 ITERFORM. SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-ITERFORM-Commercial
// tests/cuda_kernel_contract_test.cu — Mandatory CUDA kernel contract gate (no model file required).
//
// Enforces Limbo's arithmetic and safety invariants across EVERY supported CUDA weight format so no PR
// can ever ship a partial fast path, a C>5 parity cliff, a gemv_dual mismatch, an OOB write, a stride
// bug, or an expert-grouping / DMA-share regression:
//
//  1. Batch-size bit-identity across C = 1, 2, 3, 4, 5, 6, 7, 8, 12, 16 at large fast-path shape
//     (n_out = 2048, n_in = 2048) — both without FragScratch (FP32) and with FragScratch reserved
//     (real server execution): every column of gemv_many(C) / gemv_cols(C) MUST equal gemv(T=1)
//     bit-for-bit, and match the CPU FP64 quants::dequant_row oracle.
//  2. gemv_dual vs gemv bit-identity at large shape (n_out = 2048, n_in = 2048) — with and without
//     FragScratch.
//  3. Accumulate mode (accumulate = true) bit-identity across C = 1, 5, 6, 8.
//  4. Odd / non-multiple-of-16 n_out boundaries (1025, 1039, 2047) with trailing canary guard bytes
//     (catches OOB writes and warp-divergence deadlocks in __shfl_xor_sync).
//  5. Non-trivial x_stride / y_stride (x_stride > n_in, y_stride > n_out) with padding canary checks.
//  6. MoE fast expert kernels (gemv_experts_gate_up + gemv_experts_down_fast) for NVFP4 (n_ff = 512
//     and 640, with per-expert global scales) and IQ2_S/IQ3_S: DeviceExpertGrouper order bit-identity,
//     slots_per_row=1 (PCIe DMA share path) parity, and CPU FP64 SwiGLU+down oracle check.
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "limbo/check.hpp"
#include "limbo/cuda/gemm.hpp"
#include "limbo/cuda/gemv.hpp"
#include "limbo/cuda/run_table.hpp"
#include "limbo/quants.hpp"
#include "limbo/types.hpp"

namespace {

using limbo::Type;
namespace cu = limbo::cuda;

template <typename T>
class DevBuf {
  public:
    DevBuf() = default;
    ~DevBuf() { reset(); }
    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;

    bool alloc(size_t count) {
        reset();
        if (count == 0) return true;
        if (cudaMalloc(&ptr_, count * sizeof(T)) != cudaSuccess) {
            ptr_ = nullptr;
            return false;
        }
        count_ = count;
        return true;
    }

    bool upload(const T* src, size_t count) {
        if (!alloc(count)) return false;
        if (count == 0) return true;
        return cudaMemcpy(ptr_, src, count * sizeof(T), cudaMemcpyHostToDevice) == cudaSuccess &&
               cudaDeviceSynchronize() == cudaSuccess;
    }

    bool download(T* dst, size_t count) const {
        return count == 0 || cudaMemcpy(dst, ptr_, count * sizeof(T), cudaMemcpyDeviceToHost) == cudaSuccess;
    }

    void reset() {
        if (ptr_) {
            (void)cudaFree(ptr_);
            ptr_ = nullptr;
        }
        count_ = 0;
    }

    T* get() const { return ptr_; }
    size_t size() const { return count_; }

  private:
    T* ptr_ = nullptr;
    size_t count_ = 0;
};

struct StreamGuard {
    cudaStream_t s = nullptr;
    bool frag = false;
    ~StreamGuard() {
        if (frag && s) cu::frag_release(s);
        if (s) (void)cudaStreamDestroy(s);
    }
};

struct Fmt {
    uint32_t type;
    const char* name;
};

// Every format supported by src/cuda/gemv.cu (checked via gemv_supported()).
const Fmt kAllFormats[] = {
    {static_cast<uint32_t>(Type::F32), "F32"},
    {static_cast<uint32_t>(Type::F16), "F16"},
    {static_cast<uint32_t>(Type::BF16), "BF16"},
    {static_cast<uint32_t>(Type::Q8_0), "Q8_0"},
    {static_cast<uint32_t>(Type::Q2_K), "Q2_K"},
    {static_cast<uint32_t>(Type::Q3_K), "Q3_K"},
    {static_cast<uint32_t>(Type::Q4_K), "Q4_K"},
    {static_cast<uint32_t>(Type::Q5_K), "Q5_K"},
    {static_cast<uint32_t>(Type::Q6_K), "Q6_K"},
    {static_cast<uint32_t>(Type::IQ2_S), "IQ2_S"},
    {static_cast<uint32_t>(Type::IQ3_S), "IQ3_S"},
    {static_cast<uint32_t>(Type::IQ4_XS), "IQ4_XS"},
    {static_cast<uint32_t>(Type::IQ2_XXS), "IQ2_XXS"},
    {static_cast<uint32_t>(Type::IQ2_XS), "IQ2_XS"},
    {static_cast<uint32_t>(Type::IQ3_XXS), "IQ3_XXS"},
    {static_cast<uint32_t>(Type::IQ1_S), "IQ1_S"},
    {static_cast<uint32_t>(Type::IQ1_M), "IQ1_M"},
    {static_cast<uint32_t>(Type::Q2_0), "Q2_0"},
    {static_cast<uint32_t>(Type::IQ4_NL), "IQ4_NL"},
    {static_cast<uint32_t>(Type::MXFP4), "MXFP4"},
    {static_cast<uint32_t>(Type::NVFP4), "NVFP4"},
};

// Formats with fast/specialized paths exercised heavily by accumulate/boundary/stride checks.
const Fmt kFastFormats[] = {
    {static_cast<uint32_t>(Type::Q5_K), "Q5_K"},
    {static_cast<uint32_t>(Type::Q6_K), "Q6_K"},
    {static_cast<uint32_t>(Type::Q4_K), "Q4_K"},
    {static_cast<uint32_t>(Type::Q8_0), "Q8_0"},
    {static_cast<uint32_t>(Type::BF16), "BF16"},
    {static_cast<uint32_t>(Type::F16), "F16"},
    {static_cast<uint32_t>(Type::NVFP4), "NVFP4"},
    {static_cast<uint32_t>(Type::IQ3_S), "IQ3_S"},
    {static_cast<uint32_t>(Type::IQ2_S), "IQ2_S"},
};

std::vector<float> make_x(int n, uint32_t seed) {
    std::vector<float> x(static_cast<size_t>(n));
    uint32_t s = seed * 2654435761u + 12345u;
    for (int i = 0; i < n; ++i) {
        s = s * 1664525u + 1013904223u;
        const float u = static_cast<float>(s >> 8) / 16777216.0f;
        s = s * 1664525u + 1013904223u;
        const float v = static_cast<float>(s >> 8) / 16777216.0f;
        float g = (u + v - 1.0f) * 2.1f;
        if (i % 89 == 0) g *= 6.0f;
        x[static_cast<size_t>(i)] = g;
    }
    return x;
}

// Synthetic finite weights of any GGUF format (F32/F16/BF16/Q*/IQ*/MXFP4/NVFP4).
std::vector<uint8_t> synth_weights(uint32_t type, int n_in, int n_out, uint32_t salt = 0) {
    const uint64_t rb = limbo::type_bytes(type, static_cast<uint64_t>(n_in));
    std::vector<uint8_t> host(static_cast<size_t>(n_out) * rb);
    uint32_t st = (0x9e3779b9u ^ type) + salt * 0x85ebca6bu;
    if (type == static_cast<uint32_t>(Type::F32)) {
        auto* fp = reinterpret_cast<float*>(host.data());
        for (size_t i = 0; i < static_cast<size_t>(n_out) * static_cast<size_t>(n_in); ++i) {
            st = st * 1664525u + 1013904223u;
            fp[i] = (static_cast<float>(st >> 8) / 16777216.0f - 0.5f) * 0.5f;
        }
        return host;
    }
    if (type == static_cast<uint32_t>(Type::F16) || type == static_cast<uint32_t>(Type::BF16)) {
        auto* hp = reinterpret_cast<uint16_t*>(host.data());
        for (size_t i = 0; i < static_cast<size_t>(n_out) * static_cast<size_t>(n_in); ++i) {
            st = st * 1664525u + 1013904223u;
            const float v = (static_cast<float>(st >> 8) / 16777216.0f - 0.5f) * 0.5f;
            if (type == static_cast<uint32_t>(Type::BF16)) {
                uint32_t bits = 0;
                std::memcpy(&bits, &v, 4);
                hp[i] = static_cast<uint16_t>(bits >> 16);
            } else {
                const __half h = __float2half_rn(v);
                std::memcpy(&hp[i], &h, 2);
            }
        }
        return host;
    }
    for (uint8_t& b : host) {
        st = st * 1664525u + 1013904223u;
        b = static_cast<uint8_t>(st >> 24);
    }
    const uint64_t sbb = limbo::type_bytes(type, 256);
    for (size_t b = 0; b + sbb <= host.size(); b += sbb) {
        uint8_t* p = host.data() + b;
        switch (type) {
            case static_cast<uint32_t>(Type::Q2_K):
                p[80] = 0x00; p[81] = 0x30; p[82] = 0x00; p[83] = 0x28;
                break;
            case static_cast<uint32_t>(Type::Q3_K):
                p[108] = 0x00; p[109] = 0x30;
                break;
            case static_cast<uint32_t>(Type::Q4_K):
            case static_cast<uint32_t>(Type::Q5_K):
                p[0] = 0x00; p[1] = 0x30; p[2] = 0x00; p[3] = 0x28;
                break;
            case static_cast<uint32_t>(Type::Q6_K):
                p[208] = 0x00; p[209] = 0x30;
                break;
            case static_cast<uint32_t>(Type::Q8_0):
                for (size_t o = 0; o + 34 <= sbb; o += 34) { p[o] = 0x00; p[o + 1] = 0x30; }
                break;
            case static_cast<uint32_t>(Type::Q2_0):
            case static_cast<uint32_t>(Type::IQ4_NL):
                for (size_t o = 0; o + 18 <= sbb; o += 18) { p[o] = 0x00; p[o + 1] = 0x30; }
                break;
            case static_cast<uint32_t>(Type::MXFP4):
                for (size_t o = 0; o + 17 <= sbb; o += 17) p[o] = 0x7c;
                break;
            case static_cast<uint32_t>(Type::NVFP4):
                for (size_t o = 0; o + 36 <= sbb; o += 36) { p[o] = 0x38; p[o + 1] = 0x38; p[o + 2] = 0x38; p[o + 3] = 0x38; }
                break;
            default:
                p[0] = 0x00; p[1] = 0x30;
                break;
        }
    }
    return host;
}

double cpu_row_dot(uint32_t type, const uint8_t* row, const float* x, int n, double* l1, bool* finite) {
    std::vector<float> w(static_cast<size_t>(n));
    if (!limbo::quants::dequant_row(type, row, w.data(), static_cast<uint64_t>(n))) {
        *finite = false;
        return 0.0;
    }
    double dot = 0.0, a = 0.0;
    bool fin = true;
    for (int i = 0; i < n; ++i) {
        const double wi = static_cast<double>(w[static_cast<size_t>(i)]);
        const double p = wi * static_cast<double>(x[i]);
        fin = fin && std::isfinite(wi);
        dot += p;
        a += std::fabs(p);
    }
    *l1 = a;
    *finite = fin;
    return dot;
}

float canary_val() {
    const uint32_t bits = 0x7a5a5a5au;  // finite distinct sentinel float
    float v = 0.0f;
    std::memcpy(&v, &bits, 4);
    return v;
}

bool bits_equal(const float* a, const float* b, size_t n, size_t* first_bad = nullptr, float* max_abs = nullptr) {
    bool ok = true;
    float hi = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        if (std::memcmp(&a[i], &b[i], sizeof(float)) != 0) {
            if (ok && first_bad) *first_bad = i;
            ok = false;
            const float d = std::fabs(a[i] - b[i]);
            if (d > hi || !std::isfinite(d)) hi = d;
        }
    }
    if (max_abs) *max_abs = hi;
    return ok;
}

// ---- 1. Batch-size bit-identity (C = 1..16) & CPU oracle at large fast-path shape (2048 x 2048) ----------------
void test_batch_size_contract(cudaStream_t s, const char* mode_label, bool frag_mode) {
    std::printf("-- contract 1: batch-size bit-identity C=1..16 (%s, 2048x2048)\n", mode_label);
    constexpr int kOut = 2048, kIn = 2048, kMaxC = 16;
    const int kCs[] = {1, 2, 3, 4, 5, 6, 7, 8, 12, 16};

    std::vector<float> hx(static_cast<size_t>(kMaxC) * kIn);
    for (int c = 0; c < kMaxC; ++c) {
        auto col = make_x(kIn, 0x1000u + static_cast<uint32_t>(c));
        std::copy(col.begin(), col.end(), hx.begin() + static_cast<size_t>(c) * kIn);
    }
    DevBuf<float> dx, dy_ref, dy_got;
    CHECK(dx.upload(hx.data(), hx.size()), "upload x");
    CHECK(dy_ref.alloc(static_cast<size_t>(kMaxC) * kOut), "alloc y_ref");
    CHECK(dy_got.alloc(static_cast<size_t>(kMaxC) * kOut), "alloc y_got");
    if (!dx.get() || !dy_ref.get() || !dy_got.get()) return;

    std::vector<float> ref(static_cast<size_t>(kMaxC) * kOut);
    std::vector<float> got(static_cast<size_t>(kMaxC) * kOut);

    for (const Fmt& f : kAllFormats) {
        if (!cu::gemv_supported(f.type)) continue;
        const uint64_t rb = limbo::type_bytes(f.type, kIn);
        const std::vector<uint8_t> hw = synth_weights(f.type, kIn, kOut, 1);
        DevBuf<uint8_t> dW;
        if (!dW.upload(hw.data(), hw.size())) {
            CHECK(false, "upload W");
            return;
        }
        // Reference: 16 independent single-column gemv() calls.
        bool ref_ok = true;
        for (int c = 0; c < kMaxC && ref_ok; ++c)
            ref_ok = cu::gemv(f.type, dW.get(), dx.get() + static_cast<size_t>(c) * kIn,
                              dy_ref.get() + static_cast<size_t>(c) * kOut, kOut, kIn, false, s);
        ref_ok = ref_ok && cudaStreamSynchronize(s) == cudaSuccess && dy_ref.download(ref.data(), ref.size());
        char msg[256];
        std::snprintf(msg, sizeof msg, "%s [%s]: single-column gemv(T=1) reference launches", f.name, mode_label);
        CHECK(ref_ok, msg);
        if (!ref_ok) continue;

        // Spot-check CPU FP64 oracle on 8 rows of column 0 (covers first, mid, last rows).
        double worst_rel = 0.0;
        bool all_fin = true;
        for (int r : {0, 1, 15, 16, 511, 1024, 2046, 2047}) {
            double l1 = 0.0;
            bool fin = false;
            const double cpu = cpu_row_dot(f.type, hw.data() + static_cast<size_t>(r) * rb, hx.data(), kIn, &l1, &fin);
            all_fin = all_fin && fin && std::isfinite(ref[static_cast<size_t>(r)]);
            const double rel = std::fabs(static_cast<double>(ref[static_cast<size_t>(r)]) - cpu) / std::max(1.0, l1);
            worst_rel = std::max(worst_rel, rel);
        }
        const double tol = frag_mode ? 2e-4 : 5e-5;
        std::snprintf(msg, sizeof msg, "%s [%s]: CPU FP64 oracle worst rel %.2e <= %.0e", f.name, mode_label, worst_rel, tol);
        CHECK(all_fin && worst_rel <= tol, msg);

        // Every C in {1, 2, 3, 4, 5, 6, 7, 8, 12, 16} via gemv_many MUST match gemv(T=1) bit-for-bit.
        bool all_c_exact = true;
        int bad_c = 0;
        float bad_diff = 0.0f;
        for (int C : kCs) {
            const bool ok = cu::gemv_many(f.type, dW.get(), dx.get(), kIn, dy_got.get(), kOut, kOut, kIn, C, false, s) &&
                            cudaStreamSynchronize(s) == cudaSuccess &&
                            dy_got.download(got.data(), static_cast<size_t>(C) * kOut);
            float hi = 0.0f;
            if (!ok || !bits_equal(got.data(), ref.data(), static_cast<size_t>(C) * kOut, nullptr, &hi)) {
                all_c_exact = false;
                bad_c = C;
                bad_diff = hi;
                break;
            }
        }
        std::snprintf(msg, sizeof msg, "%s [%s]: gemv_many(C=1..16) bit-identical to gemv(T=1) (bad C=%d, max|d|=%.2e)",
                      f.name, mode_label, bad_c, bad_diff);
        CHECK(all_c_exact, msg);
    }
}

// ---- 2. gemv_dual vs gemv bit-identity at large shape (2048 x 2048) --------------------------------------------
void test_gemv_dual_contract(cudaStream_t s, const char* mode_label) {
    std::printf("-- contract 2: gemv_dual vs gemv bit-identity (%s, 2048x2048)\n", mode_label);
    constexpr int kOut = 2048, kIn = 2048;
    const std::vector<float> hx = make_x(kIn, 0x2000u);
    DevBuf<float> dx, dy0, dy1, dr0, dr1;
    CHECK(dx.upload(hx.data(), hx.size()), "dual upload x");
    CHECK(dy0.alloc(kOut) && dy1.alloc(kOut) && dr0.alloc(kOut) && dr1.alloc(kOut), "dual alloc y");
    if (!dx.get() || !dy0.get() || !dy1.get() || !dr0.get() || !dr1.get()) return;

    std::vector<float> h0(kOut), h1(kOut), r0(kOut), r1(kOut);
    for (const Fmt& f : kAllFormats) {
        if (!cu::gemv_supported(f.type)) continue;
        const std::vector<uint8_t> hw0 = synth_weights(f.type, kIn, kOut, 11);
        const std::vector<uint8_t> hw1 = synth_weights(f.type, kIn, kOut, 29);
        DevBuf<uint8_t> dW0, dW1;
        if (!dW0.upload(hw0.data(), hw0.size()) || !dW1.upload(hw1.data(), hw1.size())) {
            CHECK(false, "dual upload W");
            return;
        }
        const bool ok = cu::gemv(f.type, dW0.get(), dx.get(), dr0.get(), kOut, kIn, false, s) &&
                        cu::gemv(f.type, dW1.get(), dx.get(), dr1.get(), kOut, kIn, false, s) &&
                        cu::gemv_dual(f.type, dW0.get(), dW1.get(), dx.get(), dy0.get(), dy1.get(), kOut, kIn, s) &&
                        cudaStreamSynchronize(s) == cudaSuccess &&
                        dr0.download(r0.data(), kOut) && dr1.download(r1.data(), kOut) &&
                        dy0.download(h0.data(), kOut) && dy1.download(h1.data(), kOut);
        float d0 = 0.0f, d1 = 0.0f;
        const bool eq = ok && bits_equal(h0.data(), r0.data(), kOut, nullptr, &d0) &&
                        bits_equal(h1.data(), r1.data(), kOut, nullptr, &d1);
        char msg[256];
        std::snprintf(msg, sizeof msg, "%s [%s]: gemv_dual bit-identical to gemv (max|d0|=%.2e, max|d1|=%.2e)",
                      f.name, mode_label, d0, d1);
        CHECK(eq, msg);
    }
}

// ---- 3. Accumulate mode (accumulate = true) bit-identity across C = 1, 5, 6, 8 ---------------------------------
void test_accumulate_contract(cudaStream_t s) {
    std::printf("-- contract 3: accumulate=true bit-identity (C=1, 5, 6, 8; 2048x2048)\n");
    constexpr int kOut = 2048, kIn = 2048, kMaxC = 8;
    std::vector<float> hx(static_cast<size_t>(kMaxC) * kIn);
    std::vector<float> y_init(static_cast<size_t>(kMaxC) * kOut);
    for (int c = 0; c < kMaxC; ++c) {
        auto col = make_x(kIn, 0x3000u + static_cast<uint32_t>(c));
        std::copy(col.begin(), col.end(), hx.begin() + static_cast<size_t>(c) * kIn);
        auto yi = make_x(kOut, 0x3100u + static_cast<uint32_t>(c));
        std::copy(yi.begin(), yi.end(), y_init.begin() + static_cast<size_t>(c) * kOut);
    }
    DevBuf<float> dx, dy_ref, dy_got;
    CHECK(dx.upload(hx.data(), hx.size()), "acc upload x");
    CHECK(dy_ref.alloc(y_init.size()) && dy_got.alloc(y_init.size()), "acc alloc y");
    if (!dx.get() || !dy_ref.get() || !dy_got.get()) return;

    std::vector<float> ref(y_init.size()), got(y_init.size());
    for (const Fmt& f : kFastFormats) {
        const std::vector<uint8_t> hw = synth_weights(f.type, kIn, kOut, 3);
        DevBuf<uint8_t> dW;
        if (!dW.upload(hw.data(), hw.size())) { CHECK(false, "acc upload W"); return; }

        bool ok = cudaMemcpy(dy_ref.get(), y_init.data(), y_init.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess;
        for (int c = 0; c < kMaxC && ok; ++c)
            ok = cu::gemv(f.type, dW.get(), dx.get() + static_cast<size_t>(c) * kIn,
                          dy_ref.get() + static_cast<size_t>(c) * kOut, kOut, kIn, true, s);
        ok = ok && cudaStreamSynchronize(s) == cudaSuccess && dy_ref.download(ref.data(), ref.size());

        bool all_ok = ok;
        int bad_c = 0;
        for (int C : {1, 5, 6, 8}) {
            if (!all_ok) break;
            const bool cok =
                cudaMemcpy(dy_got.get(), y_init.data(), static_cast<size_t>(C) * kOut * sizeof(float), cudaMemcpyHostToDevice) ==
                    cudaSuccess &&
                cu::gemv_cols(f.type, dW.get(), dx.get(), kIn, dy_got.get(), kOut, kOut, kIn, C, true, s) &&
                cudaStreamSynchronize(s) == cudaSuccess &&
                dy_got.download(got.data(), static_cast<size_t>(C) * kOut);
            if (!cok || !bits_equal(got.data(), ref.data(), static_cast<size_t>(C) * kOut)) {
                all_ok = false;
                bad_c = C;
            }
        }
        char msg[256];
        std::snprintf(msg, sizeof msg, "%s: accumulate=true bit-identical across C=1,5,6,8 (bad C=%d)", f.name, bad_c);
        CHECK(all_ok, msg);
    }
}

// ---- 4. Odd n_out boundaries + trailing canary guard (no OOB writes, no warp-divergence hangs) -----------------
void test_odd_nout_and_canary(cudaStream_t s) {
    std::printf("-- contract 4: odd n_out boundaries (1025, 1039, 2047) + trailing canary\n");
    constexpr int kIn = 2048, kMaxC = 8, kPad = 32;
    const float kCanary = canary_val();
    std::vector<float> hx(static_cast<size_t>(kMaxC) * kIn);
    for (int c = 0; c < kMaxC; ++c) {
        auto col = make_x(kIn, 0x4000u + static_cast<uint32_t>(c));
        std::copy(col.begin(), col.end(), hx.begin() + static_cast<size_t>(c) * kIn);
    }
    DevBuf<float> dx;
    CHECK(dx.upload(hx.data(), hx.size()), "odd upload x");
    if (!dx.get()) return;

    for (const Fmt& f : kFastFormats) {
        bool fmt_ok = true;
        int bad_nout = 0, bad_c = 0;
        for (int n_out : {1025, 1039, 2047}) {
            const int y_stride = n_out + kPad;
            const std::vector<uint8_t> hw = synth_weights(f.type, kIn, n_out, static_cast<uint32_t>(n_out));
            DevBuf<uint8_t> dW;
            DevBuf<float> dy_ref, dy_got;
            if (!dW.upload(hw.data(), hw.size()) ||
                !dy_ref.alloc(static_cast<size_t>(kMaxC) * y_stride) ||
                !dy_got.alloc(static_cast<size_t>(kMaxC) * y_stride)) {
                fmt_ok = false;
                break;
            }
            std::vector<float> init_y(static_cast<size_t>(kMaxC) * y_stride, kCanary);
            std::vector<float> ref(init_y.size()), got(init_y.size());
            bool ok = cudaMemcpy(dy_ref.get(), init_y.data(), init_y.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess;
            for (int c = 0; c < kMaxC && ok; ++c)
                ok = cu::gemv(f.type, dW.get(), dx.get() + static_cast<size_t>(c) * kIn,
                              dy_ref.get() + static_cast<size_t>(c) * y_stride, n_out, kIn, false, s);
            ok = ok && cudaStreamSynchronize(s) == cudaSuccess && dy_ref.download(ref.data(), ref.size());
            for (int C : {1, 5, 8}) {
                if (!ok) { fmt_ok = false; bad_nout = n_out; bad_c = C; break; }
                const bool cok =
                    cudaMemcpy(dy_got.get(), init_y.data(), static_cast<size_t>(C) * y_stride * sizeof(float),
                               cudaMemcpyHostToDevice) == cudaSuccess &&
                    cu::gemv_cols(f.type, dW.get(), dx.get(), kIn, dy_got.get(), y_stride, n_out, kIn, C, false, s) &&
                    cudaStreamSynchronize(s) == cudaSuccess &&
                    dy_got.download(got.data(), static_cast<size_t>(C) * y_stride);
                if (!cok) { fmt_ok = false; bad_nout = n_out; bad_c = C; break; }
                for (int c = 0; c < C; ++c) {
                    const float* gc = got.data() + static_cast<size_t>(c) * y_stride;
                    const float* rc = ref.data() + static_cast<size_t>(c) * y_stride;
                    if (!bits_equal(gc, rc, static_cast<size_t>(n_out))) {
                        fmt_ok = false; bad_nout = n_out; bad_c = C; break;
                    }
                    for (int p = 0; p < kPad; ++p) {
                        if (std::memcmp(&gc[n_out + p], &kCanary, sizeof(float)) != 0 ||
                            std::memcmp(&rc[n_out + p], &kCanary, sizeof(float)) != 0) {
                            fmt_ok = false; bad_nout = n_out; bad_c = C; break;
                        }
                    }
                    if (!fmt_ok) break;
                }
                if (!fmt_ok) break;
            }
            if (!fmt_ok) break;
        }
        char msg[256];
        std::snprintf(msg, sizeof msg, "%s: odd n_out (1025/1039/2047) bit-exact & canary intact (bad n_out=%d C=%d)",
                      f.name, bad_nout, bad_c);
        CHECK(fmt_ok, msg);
    }
}

// ---- 5. Non-trivial x_stride / y_stride contract ---------------------------------------------------------------
void test_strided_contract(cudaStream_t s) {
    std::printf("-- contract 5: non-trivial x_stride / y_stride (C=2, 5, 6, 8)\n");
    constexpr int kOut = 1536, kIn = 2048, kMaxC = 8;
    constexpr int kXStride = kIn + 16;   // 16-byte aligned, > n_in
    constexpr int kYStride = kOut + 17;  // odd stride > n_out
    const float kCanary = canary_val();

    std::vector<float> hx(static_cast<size_t>(kMaxC) * kXStride, kCanary);
    for (int c = 0; c < kMaxC; ++c) {
        auto col = make_x(kIn, 0x5000u + static_cast<uint32_t>(c));
        std::copy(col.begin(), col.end(), hx.begin() + static_cast<size_t>(c) * kXStride);
    }
    DevBuf<float> dx, dy_ref, dy_got;
    CHECK(dx.upload(hx.data(), hx.size()), "strided upload x");
    CHECK(dy_ref.alloc(static_cast<size_t>(kMaxC) * kYStride) && dy_got.alloc(static_cast<size_t>(kMaxC) * kYStride),
          "strided alloc y");
    if (!dx.get() || !dy_ref.get() || !dy_got.get()) return;

    std::vector<float> init_y(static_cast<size_t>(kMaxC) * kYStride, kCanary);
    std::vector<float> ref(init_y.size()), got(init_y.size());
    for (const Fmt& f : kFastFormats) {
        const std::vector<uint8_t> hw = synth_weights(f.type, kIn, kOut, 5);
        DevBuf<uint8_t> dW;
        if (!dW.upload(hw.data(), hw.size())) { CHECK(false, "strided upload W"); return; }

        bool ok = cudaMemcpy(dy_ref.get(), init_y.data(), init_y.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess;
        for (int c = 0; c < kMaxC && ok; ++c)
            ok = cu::gemv(f.type, dW.get(), dx.get() + static_cast<size_t>(c) * kXStride,
                          dy_ref.get() + static_cast<size_t>(c) * kYStride, kOut, kIn, false, s);
        ok = ok && cudaStreamSynchronize(s) == cudaSuccess && dy_ref.download(ref.data(), ref.size());

        bool all_ok = ok;
        int bad_c = 0;
        for (int C : {2, 5, 6, 8}) {
            if (!all_ok) break;
            const bool cok =
                cudaMemcpy(dy_got.get(), init_y.data(), static_cast<size_t>(C) * kYStride * sizeof(float),
                           cudaMemcpyHostToDevice) == cudaSuccess &&
                cu::gemv_cols(f.type, dW.get(), dx.get(), kXStride, dy_got.get(), kYStride, kOut, kIn, C, false, s) &&
                cudaStreamSynchronize(s) == cudaSuccess &&
                dy_got.download(got.data(), static_cast<size_t>(C) * kYStride);
            if (!cok || !bits_equal(got.data(), ref.data(), static_cast<size_t>(C) * kYStride)) {
                all_ok = false;
                bad_c = C;
            }
        }
        char msg[256];
        std::snprintf(msg, sizeof msg, "%s: strided x_stride=%d y_stride=%d bit-exact (bad C=%d)",
                      f.name, kXStride, kYStride, bad_c);
        CHECK(all_ok, msg);
    }
}

// ---- 6. MoE fast expert kernels (NVFP4 512/640 + IQ2_S/IQ3_S): DeviceExpertGrouper & DMA-share parity ----------
void test_moe_expert_contract(cudaStream_t s) {
    std::printf("-- contract 6: MoE fast experts (NVFP4 512/640, IQ2_S/IQ3_S), DeviceExpertGrouper & DMA-share\n");
    constexpr int kE = 2048, kNExp = 6, kRows = 4, kNu = 4, kPairs = kRows * kNu;

    struct ExpCase {
        uint32_t gu_type, dn_type;
        int nff;
        bool use_scales;
        const char* name;
    };
    const ExpCase cases[] = {
        {static_cast<uint32_t>(Type::NVFP4), static_cast<uint32_t>(Type::NVFP4), 512, true, "NVFP4 nff=512 (scales)"},
        {static_cast<uint32_t>(Type::NVFP4), static_cast<uint32_t>(Type::NVFP4), 640, true, "NVFP4 nff=640 (scales)"},
        {static_cast<uint32_t>(Type::IQ2_S), static_cast<uint32_t>(Type::IQ3_S), 512, false, "IQ2_S/IQ3_S nff=512"},
    };

    std::vector<float> hx(static_cast<size_t>(kRows) * kE);
    for (int r = 0; r < kRows; ++r) {
        auto row = make_x(kE, 0x6000u + static_cast<uint32_t>(r));
        std::copy(row.begin(), row.end(), hx.begin() + static_cast<size_t>(r) * kE);
    }
    // Deliberately repeated & unsorted expert slots across rows + -1 (miss) entries.
    const std::vector<int32_t> h_slots = {3, 1, -1, 5, 1, 3, 2, -1, 5, 0, 3, 1, 2, -1, 0, 5};
    const std::vector<int32_t> h_tids = {3, 1, 4, 5, 1, 3, 2, 0, 5, 0, 3, 1, 2, 4, 0, 5};
    const std::vector<float> h_gsc = {1.1f, 0.85f, 1.25f, 0.9f, 1.05f, 0.75f};
    const std::vector<float> h_usc = {0.95f, 1.15f, 0.8f, 1.2f, 0.9f, 1.1f};
    const std::vector<float> h_dsc = {1.05f, 0.9f, 1.1f, 0.85f, 1.2f, 0.95f};

    // Gathered x for slots_per_row=1 (PCIe DMA share layout: one x row per pair).
    std::vector<float> hx_dma(static_cast<size_t>(kPairs) * kE);
    for (int p = 0; p < kPairs; ++p) {
        const int r = p / kNu;
        std::copy(hx.begin() + static_cast<size_t>(r) * kE,
                  hx.begin() + static_cast<size_t>(r + 1) * kE,
                  hx_dma.begin() + static_cast<size_t>(p) * kE);
    }

    DevBuf<float> dx, dx_dma, d_gsc, d_usc, d_dsc;
    DevBuf<int32_t> d_slots, d_tids;
    CHECK(dx.upload(hx.data(), hx.size()) && dx_dma.upload(hx_dma.data(), hx_dma.size()) &&
          d_slots.upload(h_slots.data(), h_slots.size()) && d_tids.upload(h_tids.data(), h_tids.size()) &&
          d_gsc.upload(h_gsc.data(), h_gsc.size()) && d_usc.upload(h_usc.data(), h_usc.size()) &&
          d_dsc.upload(h_dsc.data(), h_dsc.size()),
          "moe upload inputs");
    if (!dx.get() || !dx_dma.get() || !d_slots.get()) return;

    cu::DeviceExpertGrouper grouper;
    CHECK(grouper.build_order(d_slots.get(), kPairs, s), "DeviceExpertGrouper::build_order");
    const int32_t* d_ord = grouper.order();

    for (const ExpCase& ec : cases) {
        const uint64_t ge_b = limbo::type_bytes(ec.gu_type, kE) * static_cast<uint64_t>(ec.nff);
        const uint64_t de_b = limbo::type_bytes(ec.dn_type, static_cast<uint64_t>(ec.nff)) * static_cast<uint64_t>(kE);
        const uint64_t blob = 2 * ge_b + de_b;
        std::vector<uint8_t> slab(static_cast<size_t>(kNExp) * blob);
        for (int ex = 0; ex < kNExp; ++ex) {
            auto wg = synth_weights(ec.gu_type, kE, ec.nff, 100u + static_cast<uint32_t>(ex));
            auto wu = synth_weights(ec.gu_type, kE, ec.nff, 200u + static_cast<uint32_t>(ex));
            auto wd = synth_weights(ec.dn_type, ec.nff, kE, 300u + static_cast<uint32_t>(ex));
            uint8_t* dst = slab.data() + static_cast<size_t>(ex) * blob;
            std::memcpy(dst, wg.data(), ge_b);
            std::memcpy(dst + ge_b, wu.data(), ge_b);
            std::memcpy(dst + 2 * ge_b, wd.data(), de_b);
        }
        DevBuf<uint8_t> d_slab;
        DevBuf<float> dh_ref, dh_ord, dh_dma, dy_ref, dy_ord, dy_dma;
        if (!d_slab.upload(slab.data(), slab.size()) ||
            !dh_ref.alloc(static_cast<size_t>(kPairs) * ec.nff) ||
            !dh_ord.alloc(static_cast<size_t>(kPairs) * ec.nff) ||
            !dh_dma.alloc(static_cast<size_t>(kPairs) * ec.nff) ||
            !dy_ref.alloc(static_cast<size_t>(kPairs) * kE) ||
            !dy_ord.alloc(static_cast<size_t>(kPairs) * kE) ||
            !dy_dma.alloc(static_cast<size_t>(kPairs) * kE)) {
            CHECK(false, "moe alloc slab");
            return;
        }
        // Zero outputs so skipped (-1) slots stay deterministic 0.
        (void)cudaMemsetAsync(dy_ref.get(), 0, dy_ref.size() * sizeof(float), s);
        (void)cudaMemsetAsync(dy_ord.get(), 0, dy_ord.size() * sizeof(float), s);
        (void)cudaMemsetAsync(dy_dma.get(), 0, dy_dma.size() * sizeof(float), s);

        const float* gs = ec.use_scales ? d_gsc.get() : nullptr;
        const float* us = ec.use_scales ? d_usc.get() : nullptr;
        const float* ds = ec.use_scales ? d_dsc.get() : nullptr;
        const int32_t* tids = ec.use_scales ? d_tids.get() : nullptr;

        const bool ok_ref =
            cu::gemv_experts_gate_up(ec.gu_type, d_slab.get(), d_slab.get() + ge_b, blob, d_slots.get(), kPairs,
                                     dx.get(), dh_ref.get(), ec.nff, kE, s, kNu, kE, tids, gs, us, nullptr) &&
            cu::gemv_experts_down_fast(ec.dn_type, d_slab.get() + 2 * ge_b, blob, d_slots.get(), kPairs,
                                       dh_ref.get(), dy_ref.get(), kE, ec.nff, s, tids, ds, nullptr);
        const bool ok_ord =
            cu::gemv_experts_gate_up(ec.gu_type, d_slab.get(), d_slab.get() + ge_b, blob, d_slots.get(), kPairs,
                                     dx.get(), dh_ord.get(), ec.nff, kE, s, kNu, kE, tids, gs, us, d_ord) &&
            cu::gemv_experts_down_fast(ec.dn_type, d_slab.get() + 2 * ge_b, blob, d_slots.get(), kPairs,
                                       dh_ord.get(), dy_ord.get(), kE, ec.nff, s, tids, ds, d_ord);
        const bool ok_dma =
            cu::gemv_experts_gate_up(ec.gu_type, d_slab.get(), d_slab.get() + ge_b, blob, d_slots.get(), kPairs,
                                     dx_dma.get(), dh_dma.get(), ec.nff, kE, s, 1, kE, tids, gs, us, nullptr) &&
            cu::gemv_experts_down_fast(ec.dn_type, d_slab.get() + 2 * ge_b, blob, d_slots.get(), kPairs,
                                       dh_dma.get(), dy_dma.get(), kE, ec.nff, s, tids, ds, nullptr);

        std::vector<float> y_ref(dy_ref.size()), y_ord(dy_ord.size()), y_dma(dy_dma.size());
        const bool synced = ok_ref && ok_ord && ok_dma && cudaStreamSynchronize(s) == cudaSuccess &&
                            dy_ref.download(y_ref.data(), y_ref.size()) &&
                            dy_ord.download(y_ord.data(), y_ord.size()) &&
                            dy_dma.download(y_dma.data(), y_dma.size());
        float d_ord_max = 0.0f, d_dma_max = 0.0f;
        const bool eq_ord = synced && bits_equal(y_ord.data(), y_ref.data(), y_ref.size(), nullptr, &d_ord_max);
        const bool eq_dma = synced && bits_equal(y_dma.data(), y_ref.data(), y_ref.size(), nullptr, &d_dma_max);
        char msg[256];
        std::snprintf(msg, sizeof msg, "%s: DeviceExpertGrouper order bit-identical (max|d|=%.2e)", ec.name, d_ord_max);
        CHECK(eq_ord, msg);
        std::snprintf(msg, sizeof msg, "%s: PCIe DMA-share slots_per_row=1 bit-identical (max|d|=%.2e)", ec.name, d_dma_max);
        CHECK(eq_dma, msg);

        // Verify pair 0 (slot 3, row 0) against CPU FP64 SwiGLU + down reference on 4 output elements.
        if (synced) {
            const int ex = h_slots[0];
            const uint8_t* eb = slab.data() + static_cast<size_t>(ex) * blob;
            const uint64_t grb = limbo::type_bytes(ec.gu_type, kE);
            const uint64_t drb = limbo::type_bytes(ec.dn_type, static_cast<uint64_t>(ec.nff));
            std::vector<float> h_cpu(static_cast<size_t>(ec.nff));
            const double g_s = ec.use_scales ? h_gsc[static_cast<size_t>(ex)] : 1.0;
            const double u_s = ec.use_scales ? h_usc[static_cast<size_t>(ex)] : 1.0;
            const double d_s = ec.use_scales ? h_dsc[static_cast<size_t>(ex)] : 1.0;
            bool fin = true;
            for (int i = 0; i < ec.nff; ++i) {
                double l1 = 0.0;
                bool f1 = false, f2 = false;
                const double g = cpu_row_dot(ec.gu_type, eb + static_cast<size_t>(i) * grb, hx.data(), kE, &l1, &f1) * g_s;
                const double u = cpu_row_dot(ec.gu_type, eb + ge_b + static_cast<size_t>(i) * grb, hx.data(), kE, &l1, &f2) * u_s;
                fin = fin && f1 && f2;
                h_cpu[static_cast<size_t>(i)] = static_cast<float>((g / (1.0 + std::exp(-g))) * u);
            }
            double worst_rel = 0.0;
            for (int r : {0, 17, 511, 2047}) {
                double l1 = 0.0;
                bool f3 = false;
                const double ycpu = cpu_row_dot(ec.dn_type, eb + 2 * ge_b + static_cast<size_t>(r) * drb,
                                                h_cpu.data(), ec.nff, &l1, &f3) * d_s;
                fin = fin && f3 && std::isfinite(y_ref[static_cast<size_t>(r)]);
                const double rel = std::fabs(static_cast<double>(y_ref[static_cast<size_t>(r)]) - ycpu) / std::max(1.0, l1 * d_s);
                worst_rel = std::max(worst_rel, rel);
            }
            std::snprintf(msg, sizeof msg, "%s: CPU FP64 SwiGLU+down oracle worst rel %.2e <= 2e-4", ec.name, worst_rel);
            CHECK(fin && worst_rel <= 2e-4, msg);
        }
    }
}

}  // namespace

int main() {
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev == 0) {
        std::printf("SKIP cuda_kernel_contract_test: no CUDA device\n");
        return 0;
    }
    std::string err;
    if (!cu::init_tables(&err) || !cu::exp_init(&err)) {
        std::printf("FAIL init: %s\n", err.c_str());
        return 1;
    }

    // Stream 1: FP32 path (no FragScratch reserved).
    StreamGuard plain;
    if (cudaStreamCreateWithFlags(&plain.s, cudaStreamNonBlocking) != cudaSuccess) {
        std::printf("FAIL cudaStreamCreate (plain)\n");
        return 1;
    }
    test_batch_size_contract(plain.s, "fp32", false);
    test_gemv_dual_contract(plain.s, "fp32");
    test_accumulate_contract(plain.s);
    test_odd_nout_and_canary(plain.s);
    test_strided_contract(plain.s);
    test_moe_expert_contract(plain.s);

    // Stream 2: FragScratch reserved (real server execution path — catches frag_cols vs fast-path splits!).
    if (cu::gemm_init(&err)) {
        StreamGuard frag;
        if (cudaStreamCreateWithFlags(&frag.s, cudaStreamNonBlocking) == cudaSuccess &&
            cu::frag_reserve(frag.s, &err, false)) {
            frag.frag = true;
            test_batch_size_contract(frag.s, "frag", true);
            test_gemv_dual_contract(frag.s, "frag");
        }
    }

    return limbo::test::finish("cuda_kernel_contract_test");
}
