// Copyright (c) 2026 ITERFORM. SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-ITERFORM-Commercial
// tests/cuda_iq_expert_correctness_test.cu — PR #35 correctness gate: IQ expert GEMV kernels
// (gemv_experts_gate_up, gemv_experts_down_fast) against an independent CPU FP64 oracle.
//
// Synthetic weights (random bytes with valid f16 scales) are generated on the host, uploaded to the
// device, and compared against a pure-CPU FP64 dot-product oracle that uses dequant_row for the
// weight decode. No real GGUF file is needed.
//
// Mutation sub-tests prove the oracle is sensitive to input perturbation.
// No GPU or insufficient VRAM: SKIP, exit 0.

#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "../src/cuda/dec_ops.hpp"
#include "limbo/check.hpp"
#include "limbo/cuda/gemv.hpp"
#include "limbo/quants.hpp"
#include "limbo/types.hpp"

using limbo::Type;
namespace cu = limbo::cuda;
namespace q = limbo::quants;

namespace {

// ---- deterministic RNG --------------------------------------------------------------------------------------------
uint32_t g_seed = 0xD00D2026u;
[[maybe_unused]] uint32_t urand() { g_seed = g_seed * 1664525u + 1013904223u; return g_seed >> 8; }
float frand() {
    g_seed = g_seed * 1664525u + 1013904223u;
    return static_cast<float>(g_seed >> 8) / 16777216.0f * 2.f - 1.f;
}

// ---- format metadata ------------------------------------------------------------------------------------------------
struct FormatInfo {
    uint32_t type_id;
    const char* name;
    int block_bytes;   // bytes per 256-element super-block
    int grid_size;     // codebook grid size (for reference)
};

// Gate/up formats (n_in=2048, n_out multiple of 32)
constexpr FormatInfo kGateUpFormats[] = {
    {22, "IQ2_S",   82, 1024},
    {21, "IQ3_S",  110,  512},
    {16, "IQ2_XXS", 66,  256},
    {17, "IQ2_XS",  74,  512},
    {18, "IQ3_XXS", 98,  256},
    {19, "IQ1_S",   50, 2048},
    {29, "IQ1_M",   56, 2048},
};
constexpr int kNumGateUpFormats = 7;

// Down formats (n_in=512, n_out multiple of 64)
constexpr FormatInfo kDownFormats[] = {
    {21, "IQ3_S",  110,  512},
    {22, "IQ2_S",   82, 1024},
    {16, "IQ2_XXS", 66,  256},
    {17, "IQ2_XS",  74,  512},
    {18, "IQ3_XXS", 98,  256},
};
constexpr int kNumDownFormats = 5;

// ---- error metrics --------------------------------------------------------------------------------------------------
struct ErrMetrics {
    double max_abs = 0.0;
    double max_scale_norm = 0.0;
    int n_checked = 0;
    int n_nan_inf = 0;
};

ErrMetrics compare_outputs(const float* gpu, const std::vector<double>& ref, double scale) {
    ErrMetrics m;
    for (size_t i = 0; i < ref.size(); ++i) {
        double g = gpu[i];
        double r = ref[i];
        if (std::isnan(g) || std::isinf(g)) { m.n_nan_inf++; continue; }
        if (std::isnan(r) || std::isinf(r)) { m.n_nan_inf++; continue; }
        double a = std::fabs(g - r);
        m.max_abs = std::max(m.max_abs, a);
        m.max_scale_norm = std::max(m.max_scale_norm, a / (std::fabs(r) + 1e-12));
        m.n_checked++;
    }
    (void)scale;
    return m;
}

// ---- synthetic block generation ---------------------------------------------------------------------------------------
void fill_block(uint8_t* block, int fmt_block_bytes, uint32_t& rng) {
    for (int i = 0; i < fmt_block_bytes; ++i) {
        rng = rng * 1664525u + 1013904223u;
        block[i] = uint8_t(rng >> 16);
    }
    // Set d to a valid f16 for formats that store it at offset 0 (all except IQ1_M, block_bytes=56)
    if (fmt_block_bytes != 56) {
        block[0] = 0x3D; block[1] = 0x2D;  // f16 ~ 0.05
    } else {
        // IQ1_M: set scale words at offset 48 for valid super-scale
        // sc[0]=0x3001 -> top nibble 3
        // sc[1]=0x4002 -> contributes to exponent
        // sc[2]=0x1003 -> contributes to mantissa
        // sc[3]=0x2004 -> contributes to mantissa
        block[48] = 0x01; block[49] = 0x30;
        block[50] = 0x02; block[51] = 0x40;
        block[52] = 0x03; block[53] = 0x10;
        block[54] = 0x04; block[55] = 0x20;
    }
}

// Generate n_blocks synthetic super-blocks into a buffer.
void generate_weights(uint8_t* dst, int n_blocks, int fmt_block_bytes) {
    uint32_t rng = g_seed;
    for (int b = 0; b < n_blocks; ++b) {
        fill_block(dst + b * fmt_block_bytes, fmt_block_bytes, rng);
    }
}

// Compute total bytes for n_out rows of n_in elements of a given type.
[[maybe_unused]] uint64_t expert_bytes_for(uint32_t type, int n_out, int n_in) {
    // Each row has n_in elements. The type has 256 elements per super-block.
    // bytes = type_bytes(type, n_in) per row * n_out rows.
    return limbo::type_bytes(type, static_cast<uint64_t>(n_in)) * static_cast<uint64_t>(n_out);
}

// ---- FP64 oracle -----------------------------------------------------------------------------------------------------
// Dequantize one row and compute dot product in double precision.
double dot_row_fp64(uint32_t type, const uint8_t* weight_row, const float* input, int n_in) {
    std::vector<float> dequanted(n_in);
    if (!q::dequant_row(type, weight_row, dequanted.data(), static_cast<uint64_t>(n_in))) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    double dot = 0.0;
    for (int i = 0; i < n_in; ++i) {
        double wv = dequanted[i];
        double xv = input[i];
        if (std::isnan(wv) || std::isinf(wv) || std::isnan(xv) || std::isinf(xv)) {
            return std::numeric_limits<double>::quiet_NaN();
        }
        dot += wv * xv;
    }
    return dot;
}

double silu(double x) {
    return x / (1.0 + std::exp(-x));
}

// ---- test: gate/up for a single format --------------------------------------------------------------------------------
void test_gate_up_format(const FormatInfo& fmt) {
    const int n_in = 2048;
    const int n_out = 32;
    const int n_exp = 4;
    const int n_sel = 4;
    const double abs_tol = 1e-1;  // FP32 dot of 2048 elements + SwiGLU amplification

    // Nontrivial expert IDs (not just 0..3)
    int32_t host_ids[4] = {2, 0, 3, 1};

    // Weights: n_exp experts, each n_out rows of n_in elements
    int n_blocks_per_row = n_in / 256;
    uint64_t row_bytes = n_blocks_per_row * fmt.block_bytes;
    uint64_t total_gate_bytes = row_bytes * n_out * n_exp;
    uint64_t total_up_bytes = total_gate_bytes;

    std::vector<uint8_t> gate_w(total_gate_bytes);
    std::vector<uint8_t> up_w(total_up_bytes);
    generate_weights(gate_w.data(), n_blocks_per_row * n_out * n_exp, fmt.block_bytes);
    g_seed ^= 0xDEADBEEFu;  // different seed for up weights
    generate_weights(up_w.data(), n_blocks_per_row * n_out * n_exp, fmt.block_bytes);
    g_seed ^= 0xDEADBEEFu;  // restore seed

    // Input x: 1 row of n_in floats (shared across all slots)
    std::vector<float> x(n_in);
    for (auto& v : x) v = frand();

    // Device allocations
    uint8_t* d_gate = nullptr;
    uint8_t* d_up = nullptr;
    float* d_x = nullptr;
    float* d_h = nullptr;
    int32_t* d_ids = nullptr;

    cudaMalloc(&d_gate, total_gate_bytes);
    cudaMalloc(&d_up, total_up_bytes);
    cudaMalloc(&d_x, 2 * n_in * sizeof(float));  // 2 rows for per-row layout test
    cudaMalloc(&d_h, (n_sel + 4) * n_out * sizeof(float));  // extra space for n_sel=8 test
    cudaMalloc(&d_ids, 8 * sizeof(int32_t));  // enough for n_sel=8 test

    cudaMemcpy(d_gate, gate_w.data(), total_gate_bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(d_up, up_w.data(), total_up_bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(d_x, x.data(), n_in * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_ids, host_ids, n_sel * sizeof(int32_t), cudaMemcpyHostToDevice);
    cudaMemset(d_h, 0, n_sel * n_out * sizeof(float));

    // Launch
    bool launched = cu::gemv_experts_gate_up(
        fmt.type_id, d_gate, d_up, row_bytes * n_out,
        d_ids, n_sel, d_x, d_h, n_out, n_in, /*stream=*/0);

    if (!launched) {
        CHECK(false, (std::string(fmt.name) + " gate_up: dispatch returned false (expected true)").c_str());
        cudaFree(d_gate); cudaFree(d_up); cudaFree(d_x); cudaFree(d_h); cudaFree(d_ids);
        return;
    }
    cudaDeviceSynchronize();

    // Read back
    std::vector<float> gpu_h(n_sel * n_out);
    cudaMemcpy(gpu_h.data(), d_h, gpu_h.size() * sizeof(float), cudaMemcpyDeviceToHost);

    // FP64 oracle
    std::vector<double> ref(n_sel * n_out);
    for (int slot = 0; slot < n_sel; ++slot) {
        int eid = host_ids[slot];
        for (int r = 0; r < n_out; ++r) {
            uint64_t gate_offset = (uint64_t(eid) * n_out + r) * row_bytes;
            uint64_t up_offset = (uint64_t(eid) * n_out + r) * row_bytes;
            double gdot = dot_row_fp64(fmt.type_id, gate_w.data() + gate_offset, x.data(), n_in);
            double udot = dot_row_fp64(fmt.type_id, up_w.data() + up_offset, x.data(), n_in);
            // Skip if either is NaN/Inf
            if (std::isnan(gdot) || std::isinf(gdot) || std::isnan(udot) || std::isinf(udot)) {
                ref[slot * n_out + r] = std::numeric_limits<double>::quiet_NaN();
                continue;
            }
            ref[slot * n_out + r] = silu(gdot) * udot;
        }
    }

    // Compare
    ErrMetrics em = compare_outputs(gpu_h.data(), ref, 1.0);
    char buf[512];
    std::snprintf(buf, sizeof buf,
                  "%s gate_up: max_abs=%.3e max_scale_norm=%.3e (tol %.1e, %d checked, %d nan/inf)",
                  fmt.name, em.max_abs, em.max_scale_norm, abs_tol, em.n_checked, em.n_nan_inf);
    bool pass = (em.n_nan_inf == 0) && (em.max_abs < abs_tol);
    CHECK(pass, buf);

    // Repeated IDs sub-test
    {
        int32_t rep_ids[4] = {1, 1, 1, 1};  // all same expert
        cudaMemcpy(d_ids, rep_ids, n_sel * sizeof(int32_t), cudaMemcpyHostToDevice);
        cudaMemset(d_h, 0, n_sel * n_out * sizeof(float));
        bool ok = cu::gemv_experts_gate_up(
            fmt.type_id, d_gate, d_up, row_bytes * n_out,
            d_ids, n_sel, d_x, d_h, n_out, n_in, 0);
        cudaDeviceSynchronize();
        CHECK(ok, (std::string(fmt.name) + " gate_up repeated_ids: dispatch launched").c_str());

        std::vector<float> gpu_rep(n_sel * n_out);
        cudaMemcpy(gpu_rep.data(), d_h, gpu_rep.size() * sizeof(float), cudaMemcpyDeviceToHost);

        // Oracle: all slots use expert 1
        std::vector<double> ref_rep(n_sel * n_out);
        for (int slot = 0; slot < n_sel; ++slot) {
            for (int r = 0; r < n_out; ++r) {
                uint64_t gate_offset = (uint64_t(1) * n_out + r) * row_bytes;
                uint64_t up_offset = (uint64_t(1) * n_out + r) * row_bytes;
                double gdot = dot_row_fp64(fmt.type_id, gate_w.data() + gate_offset, x.data(), n_in);
                double udot = dot_row_fp64(fmt.type_id, up_w.data() + up_offset, x.data(), n_in);
                if (std::isnan(gdot) || std::isinf(gdot) || std::isnan(udot) || std::isinf(udot)) {
                    ref_rep[slot * n_out + r] = std::numeric_limits<double>::quiet_NaN();
                    continue;
                }
                ref_rep[slot * n_out + r] = silu(gdot) * udot;
            }
        }
        ErrMetrics em2 = compare_outputs(gpu_rep.data(), ref_rep, 1.0);
        std::snprintf(buf, sizeof buf,
                      "%s gate_up repeated_ids: max_abs=%.3e (%d checked)",
                      fmt.name, em2.max_abs, em2.n_checked);
        CHECK(em2.n_nan_inf == 0 && em2.max_abs < abs_tol, buf);
    }

    // Per-row layout sub-test (slots_per_row=2, 2 groups of different x)
    {
        // n_sel=4 with slots_per_row=2: slots 0,1 use x row 0; slots 2,3 use x row 1
        std::vector<float> x2(2 * n_in);
        for (auto& v : x2) v = frand();
        cudaMemcpy(d_x, x2.data(), 2 * n_in * sizeof(float), cudaMemcpyHostToDevice);

        int32_t prow_ids[4] = {0, 1, 2, 3};
        cudaMemcpy(d_ids, prow_ids, n_sel * sizeof(int32_t), cudaMemcpyHostToDevice);
        cudaMemset(d_h, 0, n_sel * n_out * sizeof(float));

        bool ok = cu::gemv_experts_gate_up(
            fmt.type_id, d_gate, d_up, row_bytes * n_out,
            d_ids, n_sel, d_x, d_h, n_out, n_in, 0,
            /*slots_per_row=*/2, /*x_stride=*/n_in);
        cudaDeviceSynchronize();
        CHECK(ok, (std::string(fmt.name) + " gate_up per_row_layout: dispatch launched").c_str());

        std::vector<float> gpu_prow(n_sel * n_out);
        cudaMemcpy(gpu_prow.data(), d_h, gpu_prow.size() * sizeof(float), cudaMemcpyDeviceToHost);

        std::vector<double> ref_prow(n_sel * n_out);
        for (int slot = 0; slot < n_sel; ++slot) {
            int eid = prow_ids[slot];
            const float* x_row = x2.data() + (slot / 2) * n_in;
            for (int r = 0; r < n_out; ++r) {
                uint64_t gate_offset = (uint64_t(eid) * n_out + r) * row_bytes;
                uint64_t up_offset = (uint64_t(eid) * n_out + r) * row_bytes;
                double gdot = dot_row_fp64(fmt.type_id, gate_w.data() + gate_offset, x_row, n_in);
                double udot = dot_row_fp64(fmt.type_id, up_w.data() + up_offset, x_row, n_in);
                if (std::isnan(gdot) || std::isinf(gdot) || std::isnan(udot) || std::isinf(udot)) {
                    ref_prow[slot * n_out + r] = std::numeric_limits<double>::quiet_NaN();
                    continue;
                }
                ref_prow[slot * n_out + r] = silu(gdot) * udot;
            }
        }
        ErrMetrics em3 = compare_outputs(gpu_prow.data(), ref_prow, 1.0);
        std::snprintf(buf, sizeof buf,
                      "%s gate_up per_row_layout: max_abs=%.3e (%d checked)",
                      fmt.name, em3.max_abs, em3.n_checked);
        CHECK(em3.n_nan_inf == 0 && em3.max_abs < abs_tol, buf);

        // Restore single-row x for subsequent tests
        cudaMemcpy(d_x, x.data(), n_in * sizeof(float), cudaMemcpyHostToDevice);
    }

    // Multiple slots (n_sel=8)
    {
        int32_t many_ids[8] = {0, 1, 2, 3, 1, 0, 3, 2};
        int n_sel8 = 8;
        cudaMemcpy(d_ids, many_ids, n_sel8 * sizeof(int32_t), cudaMemcpyHostToDevice);
        cudaMemset(d_h, 0, n_sel8 * n_out * sizeof(float));

        bool ok = cu::gemv_experts_gate_up(
            fmt.type_id, d_gate, d_up, row_bytes * n_out,
            d_ids, n_sel8, d_x, d_h, n_out, n_in, 0);
        cudaDeviceSynchronize();
        CHECK(ok, (std::string(fmt.name) + " gate_up n_sel=8: dispatch launched").c_str());

        std::vector<float> gpu8(n_sel8 * n_out);
        cudaMemcpy(gpu8.data(), d_h, gpu8.size() * sizeof(float), cudaMemcpyDeviceToHost);

        std::vector<double> ref8(n_sel8 * n_out);
        for (int slot = 0; slot < n_sel8; ++slot) {
            int eid = many_ids[slot];
            for (int r = 0; r < n_out; ++r) {
                uint64_t gate_offset = (uint64_t(eid) * n_out + r) * row_bytes;
                uint64_t up_offset = (uint64_t(eid) * n_out + r) * row_bytes;
                double gdot = dot_row_fp64(fmt.type_id, gate_w.data() + gate_offset, x.data(), n_in);
                double udot = dot_row_fp64(fmt.type_id, up_w.data() + up_offset, x.data(), n_in);
                if (std::isnan(gdot) || std::isinf(gdot) || std::isnan(udot) || std::isinf(udot)) {
                    ref8[slot * n_out + r] = std::numeric_limits<double>::quiet_NaN();
                    continue;
                }
                ref8[slot * n_out + r] = silu(gdot) * udot;
            }
        }
        ErrMetrics em4 = compare_outputs(gpu8.data(), ref8, 1.0);
        std::snprintf(buf, sizeof buf,
                      "%s gate_up n_sel=8: max_abs=%.3e (%d checked)",
                      fmt.name, em4.max_abs, em4.n_checked);
        CHECK(em4.n_nan_inf == 0 && em4.max_abs < abs_tol, buf);

    }

    cudaFree(d_gate); cudaFree(d_up); cudaFree(d_x); cudaFree(d_h); cudaFree(d_ids);
}

// ---- test: down for a single format -----------------------------------------------------------------------------------
void test_down_format(const FormatInfo& fmt) {
    const int n_in = 512;
    const int n_out = 64;
    const int n_exp = 4;
    const int n_sel = 4;
    const double abs_tol = 1e-4;  // FP32 dot of 512 elements

    int32_t host_ids[4] = {3, 1, 2, 0};  // nontrivial IDs

    int n_blocks_per_row = n_in / 256;
    uint64_t row_bytes = n_blocks_per_row * fmt.block_bytes;
    uint64_t total_bytes = row_bytes * n_out * n_exp;

    std::vector<uint8_t> down_w(total_bytes);
    generate_weights(down_w.data(), n_blocks_per_row * n_out * n_exp, fmt.block_bytes);

    // Input h: n_sel rows of n_in floats (each slot uses its own h row)
    std::vector<float> h(n_sel * n_in);
    for (auto& v : h) v = frand();

    // Device allocations
    uint8_t* d_down = nullptr;
    float* d_h = nullptr;
    float* d_y = nullptr;
    int32_t* d_ids = nullptr;

    cudaMalloc(&d_down, total_bytes);
    cudaMalloc(&d_h, h.size() * sizeof(float));
    cudaMalloc(&d_y, n_sel * n_out * sizeof(float));
    cudaMalloc(&d_ids, 8 * sizeof(int32_t));  // enough for n_sel=8 test

    cudaMemcpy(d_down, down_w.data(), total_bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(d_h, h.data(), h.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_ids, host_ids, n_sel * sizeof(int32_t), cudaMemcpyHostToDevice);
    cudaMemset(d_y, 0, n_sel * n_out * sizeof(float));

    bool launched = cu::gemv_experts_down_fast(
        fmt.type_id, d_down, row_bytes * n_out,
        d_ids, n_sel, d_h, d_y, n_out, n_in, /*stream=*/0);

    if (!launched) {
        CHECK(false, (std::string(fmt.name) + " down: dispatch returned false (expected true)").c_str());
        cudaFree(d_down); cudaFree(d_h); cudaFree(d_y); cudaFree(d_ids);
        return;
    }
    cudaDeviceSynchronize();

    std::vector<float> gpu_y(n_sel * n_out);
    cudaMemcpy(gpu_y.data(), d_y, gpu_y.size() * sizeof(float), cudaMemcpyDeviceToHost);

    // FP64 oracle
    std::vector<double> ref(n_sel * n_out);
    for (int slot = 0; slot < n_sel; ++slot) {
        int eid = host_ids[slot];
        const float* h_row = h.data() + slot * n_in;
        for (int r = 0; r < n_out; ++r) {
            uint64_t offset = (uint64_t(eid) * n_out + r) * row_bytes;
            double dot = dot_row_fp64(fmt.type_id, down_w.data() + offset, h_row, n_in);
            ref[slot * n_out + r] = dot;
        }
    }

    ErrMetrics em = compare_outputs(gpu_y.data(), ref, 1.0);
    char buf[512];
    std::snprintf(buf, sizeof buf,
                  "%s down: max_abs=%.3e max_scale_norm=%.3e (tol %.1e, %d checked, %d nan/inf)",
                  fmt.name, em.max_abs, em.max_scale_norm, abs_tol, em.n_checked, em.n_nan_inf);
    bool pass = (em.n_nan_inf == 0) && (em.max_abs < abs_tol);
    CHECK(pass, buf);

    // Repeated IDs sub-test
    {
        int32_t rep_ids[4] = {2, 2, 2, 2};
        cudaMemcpy(d_ids, rep_ids, n_sel * sizeof(int32_t), cudaMemcpyHostToDevice);
        cudaMemset(d_y, 0, n_sel * n_out * sizeof(float));
        bool ok = cu::gemv_experts_down_fast(
            fmt.type_id, d_down, row_bytes * n_out,
            d_ids, n_sel, d_h, d_y, n_out, n_in, 0);
        cudaDeviceSynchronize();
        CHECK(ok, (std::string(fmt.name) + " down repeated_ids: dispatch launched").c_str());

        std::vector<float> gpu_rep(n_sel * n_out);
        cudaMemcpy(gpu_rep.data(), d_y, gpu_rep.size() * sizeof(float), cudaMemcpyDeviceToHost);

        std::vector<double> ref_rep(n_sel * n_out);
        for (int slot = 0; slot < n_sel; ++slot) {
            for (int r = 0; r < n_out; ++r) {
                uint64_t offset = (uint64_t(2) * n_out + r) * row_bytes;
                const float* h_row = h.data() + slot * n_in;
                double dot = dot_row_fp64(fmt.type_id, down_w.data() + offset, h_row, n_in);
                ref_rep[slot * n_out + r] = dot;
            }
        }
        ErrMetrics em2 = compare_outputs(gpu_rep.data(), ref_rep, 1.0);
        std::snprintf(buf, sizeof buf,
                      "%s down repeated_ids: max_abs=%.3e (%d checked)",
                      fmt.name, em2.max_abs, em2.n_checked);
        CHECK(em2.n_nan_inf == 0 && em2.max_abs < abs_tol, buf);
    }

    cudaFree(d_down); cudaFree(d_h); cudaFree(d_y); cudaFree(d_ids);
}

// ---- test: sid < 0 skip -----------------------------------------------------------------------------------------------
void test_sid_skip() {
    const int n_in = 2048;
    const int n_out = 32;
    const int n_sel = 4;
    

    FormatInfo fmt = kGateUpFormats[0];  // IQ2_S
    int n_blocks_per_row = n_in / 256;
    uint64_t row_bytes = n_blocks_per_row * fmt.block_bytes;
    uint64_t total_gate_bytes = row_bytes * n_out * 4;
    uint64_t total_up_bytes = total_gate_bytes;

    std::vector<uint8_t> gate_w(total_gate_bytes);
    std::vector<uint8_t> up_w(total_up_bytes);
    generate_weights(gate_w.data(), n_blocks_per_row * n_out * 4, fmt.block_bytes);
    g_seed ^= 0xABCD1234u;
    generate_weights(up_w.data(), n_blocks_per_row * n_out * 4, fmt.block_bytes);
    g_seed ^= 0xABCD1234u;

    std::vector<float> x(n_in);
    for (auto& v : x) v = frand();

    // ids with some -1 entries
    int32_t host_ids[4] = {1, -1, 0, -1};

    uint8_t* d_gate = nullptr;
    uint8_t* d_up = nullptr;
    float* d_x = nullptr;
    float* d_h = nullptr;
    int32_t* d_ids = nullptr;

    cudaMalloc(&d_gate, total_gate_bytes);
    cudaMalloc(&d_up, total_up_bytes);
    cudaMalloc(&d_x, 2 * n_in * sizeof(float));  // 2 rows for per-row layout test
    cudaMalloc(&d_h, (n_sel + 4) * n_out * sizeof(float));  // extra space for n_sel=8 test
    cudaMalloc(&d_ids, 8 * sizeof(int32_t));  // enough for n_sel=8 test

    cudaMemcpy(d_gate, gate_w.data(), total_gate_bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(d_up, up_w.data(), total_up_bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(d_x, x.data(), n_in * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_ids, host_ids, n_sel * sizeof(int32_t), cudaMemcpyHostToDevice);

    // Pre-fill output with sentinel value 42.0f
    float sentinel = 42.0f;
    cudaMemset(d_h, 0, n_sel * n_out * sizeof(float));
    // Use a kernel-free approach: set bytes to represent 42.0f
    float sentinel_bits_arr[n_sel * n_out];
    for (auto& v : sentinel_bits_arr) v = sentinel;
    cudaMemcpy(d_h, sentinel_bits_arr, n_sel * n_out * sizeof(float), cudaMemcpyHostToDevice);

    bool ok = cu::gemv_experts_gate_up(
        fmt.type_id, d_gate, d_up, row_bytes * n_out,
        d_ids, n_sel, d_x, d_h, n_out, n_in, 0);
    cudaDeviceSynchronize();
    CHECK(ok, "sid_skip: dispatch launched");

    std::vector<float> gpu_h(n_sel * n_out);
    cudaMemcpy(gpu_h.data(), d_h, gpu_h.size() * sizeof(float), cudaMemcpyDeviceToHost);

    // Verify sentinel positions (slots 1 and 3 should be unchanged)
    bool sentinel_ok = true;
    for (int r = 0; r < n_out; ++r) {
        if (gpu_h[1 * n_out + r] != sentinel) { sentinel_ok = false; break; }
        if (gpu_h[3 * n_out + r] != sentinel) { sentinel_ok = false; break; }
    }
    CHECK(sentinel_ok, "sid_skip: sentinel positions unchanged (slots with id < 0 not written)");

    // Verify non-sentinel slots produce reasonable values (not sentinel)
    bool computed_ok = true;
    for (int r = 0; r < n_out; ++r) {
        if (gpu_h[0 * n_out + r] == sentinel) { computed_ok = false; break; }
        if (gpu_h[2 * n_out + r] == sentinel) { computed_ok = false; break; }
    }
    CHECK(computed_ok, "sid_skip: valid slots were written (not left as sentinel)");

    cudaFree(d_gate); cudaFree(d_up); cudaFree(d_x); cudaFree(d_h); cudaFree(d_ids);
}

// ---- test: unsupported type causes clean fallback (returns false) -----------------------------------------------------
void test_unsupported_type_fallback() {
    const int n_in = 2048;
    const int n_out = 32;
    const int n_sel = 1;

    // F32 = 0 — not an IQ type, should return false for gate_up
    uint32_t f32_type = static_cast<uint32_t>(Type::F32);
    uint64_t row_bytes = static_cast<uint64_t>(n_in) * 4;  // 4 bytes per float

    uint8_t* d_w = nullptr;
    float* d_x = nullptr;
    float* d_h = nullptr;
    int32_t* d_ids = nullptr;

    cudaMalloc(&d_w, row_bytes * n_out);
    cudaMalloc(&d_x, 2 * n_in * sizeof(float));  // 2 rows for per-row layout test
    cudaMalloc(&d_h, (n_sel + 4) * n_out * sizeof(float));  // extra space for n_sel=8 test
    cudaMalloc(&d_ids, 8 * sizeof(int32_t));  // enough for n_sel=8 test

    int32_t ids[1] = {0};
    cudaMemcpy(d_ids, ids, sizeof(ids), cudaMemcpyHostToDevice);

    bool result = cu::gemv_experts_gate_up(
        f32_type, d_w, d_w, row_bytes, d_ids, n_sel,
        d_x, d_h, n_out, n_in, 0);
    CHECK(!result, "unsupported_type_fallback: F32 gate_up returns false (clean fallback)");

    // Also test down with unsupported type
    int n_in_down = 512;
    int n_out_down = 64;
    uint64_t row_bytes_down = static_cast<uint64_t>(n_in_down) * 4;
    cudaFree(d_w); cudaFree(d_h); cudaFree(d_x);
    cudaMalloc(&d_w, row_bytes_down * n_out_down);
    cudaMalloc(&d_x, n_in_down * sizeof(float));
    cudaMalloc(&d_h, n_sel * n_out_down * sizeof(float));

    result = cu::gemv_experts_down_fast(
        f32_type, d_w, row_bytes_down, d_ids, n_sel,
        d_x, d_h, n_out_down, n_in_down, 0);
    CHECK(!result, "unsupported_type_fallback: F32 down_fast returns false (clean fallback)");

    cudaFree(d_w); cudaFree(d_x); cudaFree(d_h); cudaFree(d_ids);
}

// ---- test: scale metadata causes fallback ------------------------------------------------------------------------------
void test_scale_metadata_fallback() {
    const int n_in = 2048;
    const int n_out = 32;
    const int n_sel = 1;

    FormatInfo fmt = kGateUpFormats[0];  // IQ2_S
    int n_blocks_per_row = n_in / 256;
    uint64_t row_bytes = n_blocks_per_row * fmt.block_bytes;

    uint8_t* d_gate = nullptr;
    uint8_t* d_up = nullptr;
    float* d_x = nullptr;
    float* d_h = nullptr;
    float* d_scale = nullptr;
    int32_t* d_ids = nullptr;

    cudaMalloc(&d_gate, row_bytes * n_out);
    cudaMalloc(&d_up, row_bytes * n_out);
    cudaMalloc(&d_x, 2 * n_in * sizeof(float));  // 2 rows for per-row layout test
    cudaMalloc(&d_h, (n_sel + 4) * n_out * sizeof(float));  // extra space for n_sel=8 test
    cudaMalloc(&d_scale, n_out * sizeof(float));
    cudaMalloc(&d_ids, 8 * sizeof(int32_t));  // enough for n_sel=8 test

    int32_t ids[1] = {0};
    cudaMemcpy(d_ids, ids, sizeof(ids), cudaMemcpyHostToDevice);

    // Pass non-null g_scale — should cause fallback (return false)
    bool result = cu::gemv_experts_gate_up(
        fmt.type_id, d_gate, d_up, row_bytes, d_ids, n_sel,
        d_x, d_h, n_out, n_in, 0,
        0, 0, nullptr, d_scale, nullptr);
    CHECK(!result, "scale_metadata_fallback: non-null g_scale causes gate_up to return false");

    // Pass non-null u_scale — should cause fallback (return false)
    result = cu::gemv_experts_gate_up(
        fmt.type_id, d_gate, d_up, row_bytes, d_ids, n_sel,
        d_x, d_h, n_out, n_in, 0,
        0, 0, nullptr, nullptr, d_scale);
    CHECK(!result, "scale_metadata_fallback: non-null u_scale causes gate_up to return false");

    cudaFree(d_gate); cudaFree(d_up); cudaFree(d_x); cudaFree(d_h); cudaFree(d_scale); cudaFree(d_ids);
}

// ---- test: mutation sensitivity ----------------------------------------------------------------------------------------
void test_mutation_sensitivity() {
    const int n_in = 2048;
    const int n_out = 32;
    const int n_sel = 2;

    FormatInfo fmt = kGateUpFormats[0];  // IQ2_S
    int n_blocks_per_row = n_in / 256;
    uint64_t row_bytes = n_blocks_per_row * fmt.block_bytes;
    uint64_t total_bytes = row_bytes * n_out * 4;

    std::vector<uint8_t> gate_w(total_bytes);
    std::vector<uint8_t> up_w(total_bytes);
    generate_weights(gate_w.data(), n_blocks_per_row * n_out * 4, fmt.block_bytes);
    g_seed ^= 0xFEEDFACEu;
    generate_weights(up_w.data(), n_blocks_per_row * n_out * 4, fmt.block_bytes);
    g_seed ^= 0xFEEDFACEu;

    std::vector<float> x(n_in);
    for (auto& v : x) v = frand();

    int32_t host_ids[2] = {0, 1};

    uint8_t* d_gate = nullptr;
    uint8_t* d_up = nullptr;
    float* d_x = nullptr;
    float* d_h = nullptr;
    int32_t* d_ids = nullptr;

    cudaMalloc(&d_gate, total_bytes);
    cudaMalloc(&d_up, total_bytes);
    cudaMalloc(&d_x, 2 * n_in * sizeof(float));  // 2 rows for per-row layout test
    cudaMalloc(&d_h, (n_sel + 4) * n_out * sizeof(float));  // extra space for n_sel=8 test
    cudaMalloc(&d_ids, 8 * sizeof(int32_t));  // enough for n_sel=8 test

    cudaMemcpy(d_gate, gate_w.data(), total_bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(d_up, up_w.data(), total_bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(d_x, x.data(), n_in * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_ids, host_ids, n_sel * sizeof(int32_t), cudaMemcpyHostToDevice);

    // Run with original input
    cu::gemv_experts_gate_up(fmt.type_id, d_gate, d_up, row_bytes * n_out,
                             d_ids, n_sel, d_x, d_h, n_out, n_in, 0);
    cudaDeviceSynchronize();
    std::vector<float> gpu_orig(n_sel * n_out);
    cudaMemcpy(gpu_orig.data(), d_h, gpu_orig.size() * sizeof(float), cudaMemcpyDeviceToHost);

    // Compute FP64 oracle with original input
    std::vector<double> ref_orig(n_sel * n_out);
    for (int slot = 0; slot < n_sel; ++slot) {
        int eid = host_ids[slot];
        for (int r = 0; r < n_out; ++r) {
            uint64_t gate_offset = (uint64_t(eid) * n_out + r) * row_bytes;
            uint64_t up_offset = (uint64_t(eid) * n_out + r) * row_bytes;
            double gdot = dot_row_fp64(fmt.type_id, gate_w.data() + gate_offset, x.data(), n_in);
            double udot = dot_row_fp64(fmt.type_id, up_w.data() + up_offset, x.data(), n_in);
            ref_orig[slot * n_out + r] = (std::isnan(gdot) || std::isinf(gdot) || std::isnan(udot) || std::isinf(udot))
                ? std::numeric_limits<double>::quiet_NaN()
                : silu(gdot) * udot;
        }
    }

    // Perturb input: multiply all by 1.1
    std::vector<float> x_mut(n_in);
    for (int i = 0; i < n_in; ++i) x_mut[i] = x[i] * 1.1f;
    cudaMemcpy(d_x, x_mut.data(), n_in * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemset(d_h, 0, n_sel * n_out * sizeof(float));

    cu::gemv_experts_gate_up(fmt.type_id, d_gate, d_up, row_bytes * n_out,
                             d_ids, n_sel, d_x, d_h, n_out, n_in, 0);
    cudaDeviceSynchronize();
    std::vector<float> gpu_mut(n_sel * n_out);
    cudaMemcpy(gpu_mut.data(), d_h, gpu_mut.size() * sizeof(float), cudaMemcpyDeviceToHost);

    // Compute FP64 oracle with perturbed input
    std::vector<double> ref_mut(n_sel * n_out);
    for (int slot = 0; slot < n_sel; ++slot) {
        int eid = host_ids[slot];
        for (int r = 0; r < n_out; ++r) {
            uint64_t gate_offset = (uint64_t(eid) * n_out + r) * row_bytes;
            uint64_t up_offset = (uint64_t(eid) * n_out + r) * row_bytes;
            double gdot = dot_row_fp64(fmt.type_id, gate_w.data() + gate_offset, x_mut.data(), n_in);
            double udot = dot_row_fp64(fmt.type_id, up_w.data() + up_offset, x_mut.data(), n_in);
            ref_mut[slot * n_out + r] = (std::isnan(gdot) || std::isinf(gdot) || std::isnan(udot) || std::isinf(udot))
                ? std::numeric_limits<double>::quiet_NaN()
                : silu(gdot) * udot;
        }
    }

    // The perturbation should move the oracle away from the original result
    double oracle_shift = 0;
    for (size_t i = 0; i < ref_orig.size(); ++i) {
        if (std::isnan(ref_orig[i]) || std::isnan(ref_mut[i])) continue;
        oracle_shift = std::max(oracle_shift, std::fabs(ref_mut[i] - ref_orig[i]));
    }

    char buf[256];
    std::snprintf(buf, sizeof buf,
                  "mutation_sensitivity: perturbing input by 1.1x moves oracle by %.3e (proves the test reads x)",
                  oracle_shift);
    CHECK(oracle_shift > 1e-4, buf);

    // The device should also move by a similar amount (proving it reads x, not just some constant)
    double device_shift = 0;
    for (size_t i = 0; i < gpu_orig.size(); ++i) {
        if (std::isnan(gpu_orig[i]) || std::isnan(gpu_mut[i]) || std::isinf(gpu_orig[i]) || std::isinf(gpu_mut[i])) continue;
        device_shift = std::max(device_shift, std::fabs(double(gpu_mut[i] - gpu_orig[i])));
    }
    std::snprintf(buf, sizeof buf,
                  "mutation_sensitivity: device output moves by %.3e under perturbation",
                  device_shift);
    CHECK(device_shift > 1e-4, buf);

    cudaFree(d_gate); cudaFree(d_up); cudaFree(d_x); cudaFree(d_h); cudaFree(d_ids);
}

// ---- run all gate_up format tests --------------------------------------------------------------------------------------
void test_gate_up_all_formats() {
    for (int i = 0; i < kNumGateUpFormats; ++i) {
        test_gate_up_format(kGateUpFormats[i]);
    }
}

// ---- run all down format tests ------------------------------------------------------------------------------------------
void test_down_all_formats() {
    for (int i = 0; i < kNumDownFormats; ++i) {
        test_down_format(kDownFormats[i]);
    }
}

}  // namespace

int main() {
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev == 0) {
        std::printf("SKIP cuda_iq_expert_correctness_test: no CUDA device\n");
        return 0;
    }
    size_t free_b = 0, total_b = 0;
    cudaMemGetInfo(&free_b, &total_b);
    if (free_b < (64ull << 20)) {
        std::printf("SKIP cuda_iq_expert_correctness_test: %.2f GB free (need 64 MB)\n", double(free_b) / 1e9);
        return 0;
    }

    // Initialize codebook tables
    std::string err;
    if (!cu::init_tables(&err)) {
        std::printf("FAIL cuda_iq_expert_correctness_test: init_tables: %s\n", err.c_str());
        return 1;
    }

    test_gate_up_all_formats();
    test_down_all_formats();
    test_sid_skip();
    test_unsupported_type_fallback();
    test_scale_metadata_fallback();
    test_mutation_sensitivity();

    return limbo::test::finish("cuda_iq_expert_correctness_test");
}