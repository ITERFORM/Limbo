// Copyright (c) 2026 ITERFORM. SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-ITERFORM-Commercial
// tests/cuda_tq_parity_test.cu — the device decode of the TQ trellis formats against src/quants.cpp, bit for bit.
//
// gemv.cu's sb_bytes() table is the list of what the device kernels decode; of the six TQ forms only TQP6 is
// on it. This suite synthesises random TQP6 blocks rather than reading a real file: the packs that carry TQ
// weights are tens of GiB and are not kept on this box, and a decoder's parity does not depend on which file
// its blocks came from. The blocks go through embed_row / embed_rows -- decode8 with nothing after it -- and
// every value is compared with the CPU reference (limbo::quants::dequant_row_ref, i.e. deq_tqp with k = 6)
// bit for bit, not "close": a trellis decode is a lookup, so a differing bit is a bug, never rounding.
//
// The same blocks then run through gemv() and gemv_experts(), held to the GEMV suite's bar:
//     |y_gpu - y_cpu| <= 1e-5 * sum_i |w_i * x_i|   per row
// and gemv_experts_gate_up / _down_fast are checked to refuse TQP6 (they carry IQ2_S / IQ3_S / NVFP4 only) --
// gpu_q4e.cu falls back to gemv_experts when they do, so a refusal must be a refusal and not a wrong product.
//
// The five TQ forms the device does not decode are REPORTED, not skipped silently: a dispatch case that a
// later format needs is exactly the kind of hole this file exists to make visible.
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cmath>
#include <random>
#include <vector>

#include "limbo/check.hpp"
#include "limbo/cuda/gemv.hpp"
#include "limbo/quants.hpp"
#include "limbo/types.hpp"

namespace {

using limbo::Type;
namespace cu = limbo::cuda;

constexpr int kRows = 6;            // rows of the synthetic embedding table
constexpr int kNIn = 512;           // two super-blocks a row: all 32 lanes of both warps decode
constexpr int kExperts = 8;         // expert stack for the MoE form
constexpr int kExpertOut = 2;       // rows an expert contributes
constexpr size_t kTqp6Block = 50;   // 2 B f16 scale + 48 B circular stream

#define CUDA_OK(call)                                                              \
    do {                                                                           \
        cudaError_t e_ = (call);                                                   \
        if (e_ != cudaSuccess) {                                                   \
            std::printf("FAIL %s: %s (%s:%d)\n", #call, cudaGetErrorString(e_), __FILE__, __LINE__); \
            ++limbo::test::failures();                                             \
            return;                                                                \
        }                                                                          \
    } while (0)

// Random blocks. The f16 scale is deliberately NOT random: it is taken from a set that covers +0, -0, the
// smallest subnormal, the largest finite f16 and ordinary magnitudes, so the scale's decode is exercised at
// its edges as well as in the middle. Every bit pattern is a valid block.
std::vector<uint8_t> make_blocks(size_t n_bytes, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> byte_dist(0, 255);
    std::vector<uint8_t> src(n_bytes);
    for (auto& b : src) b = uint8_t(byte_dist(rng));

    constexpr uint16_t scales[] = {0x0000, 0x8000, 0x0001, 0x0002, 0x7bff, 0xfbff, 0x3c00, 0xbc00,
                                   0x4000, 0x2f00, 0x5b00, 0x0301};
    const size_t n_blk = n_bytes / kTqp6Block;
    for (size_t b = 0; b < n_blk; ++b) {
        const uint16_t s = scales[b % (sizeof scales / sizeof scales[0])];
        src[b * kTqp6Block + 0] = uint8_t(s & 0xffu);
        src[b * kTqp6Block + 1] = uint8_t(s >> 8);
    }
    return src;
}

// A deterministic input with a realistic spread, as cuda_gemv_test.cu builds it: mostly unit-scale, outliers
// every 97th element.
std::vector<float> make_x(int n, uint32_t seed) {
    std::vector<float> x(static_cast<size_t>(n));
    uint32_t s = seed * 2654435761u + 12345u;
    for (int i = 0; i < n; ++i) {
        s = s * 1664525u + 1013904223u;
        const float u = static_cast<float>(s >> 8) / 16777216.0f;
        s = s * 1664525u + 1013904223u;
        const float v = static_cast<float>(s >> 8) / 16777216.0f;
        float g = (u + v - 1.0f) * 2.4f;
        if (i % 97 == 0) g *= 8.0f;
        x[static_cast<size_t>(i)] = g;
    }
    return x;
}

// CPU reference: dequant_row_ref -> deq_tqp (k = 6) for TQP6.
std::vector<float> cpu_decode(uint32_t type, const uint8_t* src, uint64_t n) {
    std::vector<float> out(static_cast<size_t>(n));
    CHECK(limbo::quants::dequant_row_ref(type, src, out.data(), n), "CPU reference decodes the blocks");
    return out;
}

double cpu_row_dot(const uint8_t* row, const float* x, int n, double* l1) {
    std::vector<float> w(static_cast<size_t>(n));
    limbo::quants::dequant_row_ref(static_cast<uint32_t>(Type::TQP6), row, w.data(), static_cast<uint64_t>(n));
    double dot = 0, a = 0;
    for (int i = 0; i < n; ++i) {
        const double p = double(w[static_cast<size_t>(i)]) * double(x[i]);
        dot += p;
        a += std::fabs(p);
    }
    *l1 = a;
    return dot;
}

// ---- decode parity: decode8<TQP6> on the device vs deq_tqp on the CPU, bit for bit ------------------
void test_decode_bit_exact() {
    std::printf("-- TQP6 decode, bit for bit\n");
    const uint32_t type = static_cast<uint32_t>(Type::TQP6);
    const uint64_t rb = limbo::type_bytes(type, static_cast<uint64_t>(kNIn));
    CHECK(rb == kTqp6Block * (kNIn / 128), "TQP6 row bytes are 4 blocks of 50 B");

    const std::vector<uint8_t> host = make_blocks(static_cast<size_t>(kRows) * rb, 0x71310u);
    const std::vector<float> ref = cpu_decode(type, host.data(), static_cast<uint64_t>(kRows) * kNIn);

    void* dW = nullptr;
    float* dOut = nullptr;
    int32_t* dTok = nullptr;
    CUDA_OK(cudaMalloc(&dW, host.size()));
    CUDA_OK(cudaMalloc(&dOut, sizeof(float) * static_cast<size_t>(kRows) * kNIn));
    CUDA_OK(cudaMalloc(&dTok, sizeof(int32_t) * static_cast<size_t>(kRows)));
    CUDA_OK(cudaMemcpy(dW, host.data(), host.size(), cudaMemcpyHostToDevice));

    // One row at a time: embed_kernel, one warp per super-block, lane L owns [8L, 8L+8).
    std::vector<float> got(static_cast<size_t>(kRows) * kNIn, 0.0f);
    int mism_rows = 0;
    for (int r = 0; r < kRows; ++r) {
        const int32_t tok = r;
        CUDA_OK(cudaMemcpy(dTok, &tok, sizeof(int32_t), cudaMemcpyHostToDevice));
        CHECK(cu::embed_row(type, dW, dTok, dOut, kNIn, nullptr), "embed_row launches for TQP6");
        CUDA_OK(cudaDeviceSynchronize());
        CUDA_OK(cudaMemcpy(got.data() + static_cast<size_t>(r) * kNIn, dOut, sizeof(float) * static_cast<size_t>(kNIn),
                           cudaMemcpyDeviceToHost));
        uint64_t bad = 0;
        for (int i = 0; i < kNIn; ++i) {
            uint32_t a, b;
            std::memcpy(&a, &ref[static_cast<size_t>(r) * kNIn + i], 4);
            std::memcpy(&b, &got[static_cast<size_t>(r) * kNIn + i], 4);
            if (a != b) ++bad;
        }
        if (bad) {
            std::printf("FAIL row %d: %llu / %d values differ\n", r,
                        static_cast<unsigned long long>(bad), kNIn);
            ++limbo::test::failures();
            ++mism_rows;
        }
    }
    if (mism_rows == 0)
        std::printf("     embed_row: %d rows x %d values bit-identical to deq_tqp\n", kRows, kNIn);

    // The batched form: every row in one launch, tokens from device memory.
    std::vector<int32_t> toks(static_cast<size_t>(kRows));
    for (int r = 0; r < kRows; ++r) toks[static_cast<size_t>(r)] = r;
    CUDA_OK(cudaMemcpy(dTok, toks.data(), sizeof(int32_t) * static_cast<size_t>(kRows), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemset(dOut, 0, sizeof(float) * static_cast<size_t>(kRows) * kNIn));
    CHECK(cu::embed_rows(type, dW, dTok, kRows, dOut, kNIn, nullptr), "embed_rows launches for TQP6");
    CUDA_OK(cudaDeviceSynchronize());
    CUDA_OK(cudaMemcpy(got.data(), dOut, sizeof(float) * static_cast<size_t>(kRows) * kNIn, cudaMemcpyDeviceToHost));
    uint64_t bad_all = 0;
    for (uint64_t i = 0; i < static_cast<uint64_t>(kRows) * kNIn; ++i) {
        uint32_t a, b;
        std::memcpy(&a, &ref[i], 4);
        std::memcpy(&b, &got[i], 4);
        if (a != b) ++bad_all;
    }
    if (bad_all) std::printf("FAIL embed_rows: %llu values differ\n", static_cast<unsigned long long>(bad_all));
    else std::printf("     embed_rows: batched decode bit-identical to embed_row and to deq_tqp\n");

    cudaFree(dW);
    cudaFree(dOut);
    cudaFree(dTok);
}

// ---- product parity: gemv() and gemv_experts() on the same blocks -----------------------------------
void test_products() {
    std::printf("-- TQP6 products\n");
    const uint32_t type = static_cast<uint32_t>(Type::TQP6);
    const uint64_t rb = limbo::type_bytes(type, static_cast<uint64_t>(kNIn));
    const std::vector<float> x = make_x(kNIn, type);

    void* dW = nullptr;
    float *dx = nullptr, *dy = nullptr;
    CUDA_OK(cudaMalloc(&dW, static_cast<size_t>(kRows) * rb));
    CUDA_OK(cudaMalloc(&dx, sizeof(float) * static_cast<size_t>(kNIn)));
    CUDA_OK(cudaMalloc(&dy, sizeof(float) * static_cast<size_t>(kRows)));
    CUDA_OK(cudaMemcpy(dx, x.data(), sizeof(float) * x.size(), cudaMemcpyHostToDevice));

    // Plain matrix: kRows rows of kNIn.
    const std::vector<uint8_t> host = make_blocks(static_cast<size_t>(kRows) * rb, 0x11c7u);
    CUDA_OK(cudaMemcpy(dW, host.data(), host.size(), cudaMemcpyHostToDevice));
    CHECK(cu::gemv(type, dW, dx, dy, kRows, kNIn, false, nullptr), "gemv launches for TQP6");
    CUDA_OK(cudaDeviceSynchronize());
    std::vector<float> y(static_cast<size_t>(kRows));
    CUDA_OK(cudaMemcpy(y.data(), dy, sizeof(float) * y.size(), cudaMemcpyDeviceToHost));
    double worst = 0;
    for (int r = 0; r < kRows; ++r) {
        double l1 = 0;
        const double cpu = cpu_row_dot(host.data() + static_cast<size_t>(r) * rb, x.data(), kNIn, &l1);
        const double rel = l1 > 0 ? std::fabs(double(y[static_cast<size_t>(r)]) - cpu) / l1 : 0.0;
        worst = std::max(worst, rel);
    }
    CHECK(worst <= 1e-5, "gemv within 1e-5 of the CPU dot, per row");
    std::printf("     gemv [%d x %d]: worst rel err %.3e\n", kRows, kNIn, worst);

    // The MoE form gpu_q4e.cu uses for resident experts: a stack, ids from device memory, one shared x.
    const uint64_t expert_bytes = rb * kExpertOut;
    std::vector<uint8_t> stack(static_cast<size_t>(kExperts) * expert_bytes);
    const std::vector<uint8_t> blk = make_blocks(static_cast<size_t>(kExperts) * expert_bytes, 0x2b7u);
    std::memcpy(stack.data(), blk.data(), stack.size());
    std::vector<int32_t> ids = {5, 0, 7, 2, 7, -1, 1, 4};   // a -1 slot must leave its output alone
    CUDA_OK(cudaMalloc(&dW, stack.size()));
    CUDA_OK(cudaMemcpy(dW, stack.data(), stack.size(), cudaMemcpyHostToDevice));
    int32_t* dIds = nullptr;
    CUDA_OK(cudaMalloc(&dIds, sizeof(int32_t) * ids.size()));
    CUDA_OK(cudaMemcpy(dIds, ids.data(), sizeof(int32_t) * ids.size(), cudaMemcpyHostToDevice));
    float* dY = nullptr;
    CUDA_OK(cudaMalloc(&dY, sizeof(float) * ids.size() * kExpertOut));
    CUDA_OK(cudaMemset(dY, 0xff, sizeof(float) * ids.size() * kExpertOut));   // NaN pattern: a skipped slot must stay
    CHECK(cu::gemv_experts(type, dW, expert_bytes, dIds, int(ids.size()), dx, 0, dY, kExpertOut, kNIn, nullptr),
          "gemv_experts launches for TQP6");
    CUDA_OK(cudaDeviceSynchronize());
    std::vector<float> ye(ids.size() * kExpertOut);
    CUDA_OK(cudaMemcpy(ye.data(), dY, sizeof(float) * ye.size(), cudaMemcpyDeviceToHost));
    double worst_e = 0;
    int skipped_ok = 0;
    for (size_t e = 0; e < ids.size(); ++e) {
        if (ids[e] < 0) {
            for (int r = 0; r < kExpertOut; ++r)
                if (std::isnan(double(ye[e * kExpertOut + r]))) ++skipped_ok;
            continue;
        }
        for (int r = 0; r < kExpertOut; ++r) {
            double l1 = 0;
            const double cpu = cpu_row_dot(stack.data() + static_cast<size_t>(ids[e]) * expert_bytes +
                                           static_cast<size_t>(r) * rb, x.data(), kNIn, &l1);
            const double rel = l1 > 0 ? std::fabs(double(ye[e * kExpertOut + r]) - cpu) / l1 : 0.0;
            worst_e = std::max(worst_e, rel);
        }
    }
    CHECK(skipped_ok == kExpertOut, "a negative id leaves its slot untouched");
    CHECK(worst_e <= 1e-5, "gemv_experts within 1e-5 of the CPU dot, per slot row");
    std::printf("     gemv_experts [%d slots, %d experts, %d x %d]: worst rel err %.3e\n", int(ids.size()), kExperts,
                kExpertOut, kNIn, worst_e);

    // The fused expert fast paths carry IQ2_S / IQ3_S / NVFP4 only: for TQP6 they must refuse, having launched
    // nothing, so gpu_q4e.cu's fallback to gemv_experts is the product -- not a silently different one.
    float* dH = nullptr;
    CUDA_OK(cudaMalloc(&dH, sizeof(float) * ids.size() * kExpertOut));
    CHECK(!cu::gemv_experts_gate_up(type, dW, dW, expert_bytes, dIds, int(ids.size()), dx, dH, kExpertOut, kNIn, nullptr),
          "gemv_experts_gate_up refuses TQP6 (falls back to gemv_experts)");
    CHECK(!cu::gemv_experts_down_fast(type, dW, expert_bytes, dIds, int(ids.size()), dx, dH, kExpertOut, kNIn, nullptr),
          "gemv_experts_down_fast refuses TQP6 (falls back to gemv_experts)");
    cudaFree(dH);
    cudaFree(dY);
    cudaFree(dIds);
    cudaFree(dW);
    cudaFree(dx);
    cudaFree(dy);
}

// ---- what the device does not decode ---------------------------------------------------------------
void test_unsupported_forms() {
    std::printf("-- TQ forms on the CPU only\n");
    struct Form { Type t; const char* name; size_t block; };
    constexpr Form forms[] = {
        {Type::TQ2_T, "TQ2_T", 34},
        {Type::TQK6,  "TQK6",  26},
        {Type::TQK7,  "TQK7",  30},
        {Type::TQP5,  "TQP5",  42},
        {Type::TQP7,  "TQP7",  58},
    };
    for (const auto& f : forms) {
        const uint32_t type = static_cast<uint32_t>(f.t);
        const uint64_t rb = limbo::type_bytes(type, static_cast<uint64_t>(kNIn));
        CHECK(rb == f.block * (kNIn / 128), "row bytes match the format's block size");
        CHECK(!cu::gemv_supported(type), "the device reports this format unsupported");
        std::vector<uint8_t> host(f.block * (kNIn / 128) * kRows);
        std::mt19937 rng(0x51u + uint32_t(f.t));
        std::uniform_int_distribution<int> d(0, 255);
        for (auto& b : host) b = uint8_t(d(rng));
        const std::vector<float> ref = cpu_decode(type, host.data(), static_cast<uint64_t>(kRows) * kNIn);
        CHECK(ref.size() == static_cast<size_t>(kRows) * kNIn, "the CPU reference produced every value");
        std::printf("     %-7s CPU-only: %zu B a block, %d rows decoded by dequant_row_ref\n", f.name, f.block, kRows);
    }
}

}  // namespace

int main() {
    int dev = 0;
    if (cudaGetDeviceCount(&dev) != cudaSuccess || dev == 0) {
        std::printf("SKIP cuda_tq_parity_test: no CUDA device\n");
        return 0;
    }
    size_t free_b = 0, total_b = 0;
    cudaMemGetInfo(&free_b, &total_b);
    if (free_b < 64u << 20) {
        std::printf("SKIP cuda_tq_parity_test: %.0f MB free of %.0f MB, need 64 MB\n",
                    double(free_b) / 1e6, double(total_b) / 1e6);
        return 0;
    }

    std::string err;
    if (!cu::init_tables(&err)) {
        std::printf("FAIL init_tables: %s\n", err.c_str());
        return 1;
    }
    CHECK(cu::gemv_supported(static_cast<uint32_t>(Type::TQP6)), "gemv_supported(TQP6) is true");

    test_decode_bit_exact();
    test_products();
    test_unsupported_forms();

    return limbo::test::finish("cuda_tq_parity_test");
}
