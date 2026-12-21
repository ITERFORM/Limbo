// Copyright (c) 2026 ITERFORM. SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-ITERFORM-Commercial
// tests/cuda_mxfp4_test.cu — OCP MXFP4 (32 elements in 17 bytes: one UE8M0 scale, then 16 bytes of two E2M1 codes, the low nibbles the first
// 16 elements and the high nibbles the last 16) on the GPU, against a decode written here from the format's definition and not from
// src/quants.cpp: the host decoder, the device GEMV and the batched int8 product (the MMQ path, three activation planes) on random blocks
// whose scales span 2^-10 .. 2^1 and whose codes cover all sixteen values with both signs. Needs no model file. SKIP (exit 0) without a
// CUDA device.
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
#include "limbo/quants.hpp"
#include "limbo/types.hpp"

namespace cu = limbo::cuda;

namespace {

constexpr double kE2M1[8] = {0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0};

uint32_t g_seed = 20261203u;
uint32_t rnd() {
    g_seed = g_seed * 1664525u + 1013904223u;
    return g_seed >> 8;
}
float frand() { return float(rnd() & 0xffff) / 65536.0f - 0.5f; }

// Element j (0..31) of one 17-byte block, from the definition: the code is the low nibble of byte 1 + j for j < 16 and the high nibble of
// byte 1 + (j - 16) after that; bit 3 is the sign, bits 0..2 index {0, .5, 1, 1.5, 2, 3, 4, 6}; the scale is 2^(e - 127).
double spec_value(const uint8_t* blk, int j) {
    const uint32_t q = blk[1 + (j & 15)];
    const uint32_t nib = j < 16 ? (q & 15u) : (q >> 4);
    const double mag = kE2M1[nib & 7u];
    return std::ldexp((nib & 8u) ? -mag : mag, int(blk[0]) - 127);
}

bool cuda_ok(cudaError_t e, const char* what) {
    if (e == cudaSuccess) return true;
    std::printf("  %s: %s\n", what, cudaGetErrorString(e));
    return false;
}

}  // namespace

int main() {
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev == 0) {
        return limbo::test::cuda_skip("cuda_mxfp4_test", "no CUDA device");
    }
    const uint32_t type = static_cast<uint32_t>(limbo::Type::MXFP4);
    constexpr int n_in = 1024, n_out = 256, T = 16, nt = 3;
    const size_t row_bytes = size_t(n_in / 32) * 17;

    std::vector<uint8_t> w(size_t(n_out) * row_bytes);
    for (size_t r = 0; r < size_t(n_out); ++r)
        for (int b = 0; b < n_in / 32; ++b) {
            uint8_t* blk = w.data() + r * row_bytes + size_t(b) * 17;
            for (int i = 0; i < 17; ++i) blk[i] = uint8_t(rnd() >> 4);
            blk[0] = uint8_t(117 + rnd() % 12);  // 2^-10 .. 2^1
        }
    std::vector<float> x(size_t(T) * n_in);
    for (float& v : x) v = frand() * 2.0f;

    // the reference: the definition's decode, products in double
    std::vector<double> ref(size_t(T) * n_out, 0.0);
    double ref_max = 0;
    for (int r = 0; r < n_out; ++r) {
        std::vector<double> row(n_in);
        for (int b = 0; b < n_in / 32; ++b)
            for (int j = 0; j < 32; ++j) row[size_t(b) * 32 + size_t(j)] = spec_value(w.data() + size_t(r) * row_bytes + size_t(b) * 17, j);
        for (int t = 0; t < T; ++t) {
            double acc = 0;
            for (int k = 0; k < n_in; ++k) acc += row[size_t(k)] * double(x[size_t(t) * n_in + size_t(k)]);
            ref[size_t(t) * n_out + size_t(r)] = acc;
            ref_max = std::max(ref_max, std::fabs(acc));
        }
    }

    // the host decoder
    {
        size_t bad = 0;
        std::vector<float> dec(n_in);
        for (int r = 0; r < n_out; ++r) {
            if (!limbo::quants::dequant_row(type, w.data() + size_t(r) * row_bytes, dec.data(), n_in)) { ++bad; continue; }
            for (int b = 0; b < n_in / 32; ++b)
                for (int j = 0; j < 32; ++j) {
                    const double want = spec_value(w.data() + size_t(r) * row_bytes + size_t(b) * 17, j);
                    const double got = double(dec[size_t(b) * 32 + size_t(j)]);
                    if (std::fabs(got - want) > 1e-6 * std::fabs(want)) ++bad;
                }
        }
        CHECK(bad == 0, "dequant_row decodes MXFP4 as the definition says (values, signs, scale, nibble order)");
    }

    CHECK(cu::gemv_supported(type), "gemv takes MXFP4");
    CHECK(cu::gemm_supported(type), "gemm takes MXFP4");
    std::string err;
    CHECK(cu::gemm_init(&err), "the int8 tables reach the device");

    uint8_t* dw = nullptr;
    float *dx = nullptr, *dy = nullptr, *dsc = nullptr;
    int8_t* dq = nullptr;
    bool ok = cuda_ok(cudaMalloc(&dw, w.size()), "malloc weights") && cuda_ok(cudaMalloc(&dx, x.size() * 4), "malloc x") &&
              cuda_ok(cudaMalloc(&dy, size_t(T) * n_out * 4), "malloc y") && cuda_ok(cudaMalloc(&dq, size_t(nt) * T * n_in), "malloc planes") &&
              cuda_ok(cudaMalloc(&dsc, size_t(T) * (n_in / 32) * 4), "malloc scales") &&
              cuda_ok(cudaMemcpy(dw, w.data(), w.size(), cudaMemcpyHostToDevice), "upload weights") &&
              cuda_ok(cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "upload x");
    CHECK(ok, "device buffers");
    if (!ok) return limbo::test::finish("cuda_mxfp4");

    std::vector<float> y(size_t(T) * n_out);
    auto worst = [&]() {
        double m = 0;
        for (size_t i = 0; i < y.size(); ++i) m = std::max(m, std::fabs(double(y[i]) - ref[i]));
        return m / std::max(ref_max, 1e-30);
    };

    // GEMV, one activation row at a time
    {
        double w_rel = 0;
        for (int t = 0; t < T; ++t) {
            CHECK(cu::gemv(type, dw, dx + size_t(t) * n_in, dy + size_t(t) * n_out, n_out, n_in, false, nullptr), "gemv launches");
        }
        cudaDeviceSynchronize();
        cuda_ok(cudaMemcpy(y.data(), dy, y.size() * 4, cudaMemcpyDeviceToHost), "read y");
        w_rel = worst();
        std::printf("     gemv: worst |d| / max|y| %.3e\n", w_rel);
        CHECK(w_rel < 1e-5, "gemv matches the definition's decode");
    }

    // the batched int8 product: activations in 3 planes, the weights decoded in the MMQ kernel
    {
        std::fill(y.begin(), y.end(), 0.0f);
        cudaMemset(dy, 0, y.size() * 4);
        CHECK(cu::act_quant(dx, T, n_in, nt, dq, dsc, nullptr), "act_quant launches");
        CHECK(cu::gemm(type, dw, dq, dsc, nt, T, dy, n_out, n_in, false, nullptr), "gemm launches (the MMQ path)");
        cudaDeviceSynchronize();
        cuda_ok(cudaMemcpy(y.data(), dy, y.size() * 4, cudaMemcpyDeviceToHost), "read y");
        const double w_rel = worst();
        std::printf("     gemm, %d planes, %d rows: worst |d| / max|y| %.3e\n", nt, T, w_rel);
        CHECK(w_rel < 1e-4, "gemm (MMQ) matches the definition's decode");
    }

    cudaFree(dw);
    cudaFree(dx);
    cudaFree(dy);
    cudaFree(dq);
    cudaFree(dsc);
    return limbo::test::finish("cuda_mxfp4");
}
