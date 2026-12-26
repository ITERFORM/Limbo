// Copyright (c) 2026 ITERFORM. SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-ITERFORM-Commercial
// tests/cuda_arch_caps_test.cpp — host unit tests for DeviceCaps across GTX 10 to RTX 50.
#define LIMBO_ARCH_CAPS_HOST_ONLY 1
#include "limbo/cuda/arch_caps.hpp"
#include "limbo/check.hpp"

using limbo::cuda::DeviceCaps;

int main() {
    // GTX 10 series (Pascal GP100 sm_60 vs GP104 sm_61)
    {
        const auto p100 = DeviceCaps::from_raw(0, 6, 0, 49152, 0, 56, "Tesla P100-PCIE-16GB");
        CHECK(p100.sm() == 60, "P100 sm == 60");
        CHECK(!p100.has_native_dp4a(), "P100 lacks native dp4a");
        CHECK(!p100.has_tensor_cores, "P100 has no Tensor Cores");
        CHECK(!p100.has_cp_async(), "P100 lacks cp.async");
        CHECK(!p100.has_l2_persist(), "P100 lacks L2 persistence");
        CHECK(p100.ptx_mma_is_safe(), "P100 uses software MMA fallback safely");
        CHECK(!p100.can_fit_smem(50176), "P100 rejects 49 KB smem");

        const auto gtx1080 = DeviceCaps::from_raw(0, 6, 1, 49152, 0, 20, "NVIDIA GeForce GTX 1080");
        CHECK(gtx1080.sm() == 61, "GTX 1080 sm == 61");
        CHECK(gtx1080.has_native_dp4a(), "GTX 1080 has native dp4a");
        CHECK(!gtx1080.has_fp16_tc() && !gtx1080.has_bf16_tc(), "GTX 1080 has no TC");
        CHECK(gtx1080.ptx_mma_is_safe(), "GTX 1080 uses software MMA fallback safely");
    }

    // Volta (V100 sm_70)
    {
        const auto v100 = DeviceCaps::from_raw(0, 7, 0, 98304, 0, 80, "Tesla V100-SXM2-16GB");
        CHECK(v100.has_tensor_cores && v100.has_fp16_tc(), "V100 has FP16 TC");
        CHECK(!v100.has_bf16_tc(), "V100 lacks BF16 TC");
        CHECK(!v100.has_cp_async(), "V100 lacks cp.async");
        CHECK(v100.ptx_mma_is_safe(), "V100 ptx_mma_is_safe");
    }

    // GTX 16 series (Turing TU116/TU117 sm_75 WITHOUT Tensor Cores)
    {
        const auto gtx1660s = DeviceCaps::from_raw(0, 7, 5, 65536, 0, 22, "NVIDIA GeForce GTX 1660 SUPER");
        CHECK(gtx1660s.sm() == 75, "GTX 1660S sm == 75");
        CHECK(!gtx1660s.has_tensor_cores, "GTX 1660S detected as NO Tensor Cores");
        CHECK(!gtx1660s.has_fp16_tc() && !gtx1660s.has_bf16_tc(), "GTX 1660S has no FP16/BF16 TC");
        CHECK(!gtx1660s.ptx_mma_is_safe(), "GTX 1660S refuses sm_75 mma.sync/ldmatrix");
        CHECK(gtx1660s.can_fit_smem(65536), "GTX 1660S fits 64 KB smem");
        CHECK(!gtx1660s.can_fit_smem(67712), "GTX 1660S rejects 66 KB smem");

        CHECK(DeviceCaps::is_turing_no_tc_name("GeForce GTX 1650 Ti"), "GTX 1650 Ti matched");
        CHECK(DeviceCaps::is_turing_no_tc_name("TU116-400"), "TU116 matched");
        CHECK(DeviceCaps::is_turing_no_tc_name("tu117"), "tu117 matched case-insensitively");
        CHECK(!DeviceCaps::is_turing_no_tc_name("NVIDIA GeForce RTX 2080 Ti"), "RTX 2080 Ti not flagged");
        CHECK(!DeviceCaps::is_turing_no_tc_name(nullptr), "null name safe");
    }

    // RTX 20 series (Turing sm_75 WITH Tensor Cores)
    {
        const auto rtx2080 = DeviceCaps::from_raw(0, 7, 5, 65536, 0, 46, "NVIDIA GeForce RTX 2080");
        CHECK(rtx2080.has_tensor_cores && rtx2080.has_fp16_tc(), "RTX 2080 has FP16 TC");
        CHECK(!rtx2080.has_bf16_tc(), "RTX 2080 lacks BF16 TC");
        CHECK(!rtx2080.has_cp_async() && !rtx2080.has_l2_persist(), "RTX 2080 lacks Ampere features");
        CHECK(rtx2080.ptx_mma_is_safe(), "RTX 2080 ptx_mma_is_safe");
    }

    // RTX 30 / RTX 40 / RTX 50 series (Ampere sm_86, Ada sm_89, Blackwell sm_120)
    {
        const auto rtx3090 = DeviceCaps::from_raw(0, 8, 6, 101376, 4194304, 82, "NVIDIA GeForce RTX 3090");
        const auto rtx4060ti = DeviceCaps::from_raw(0, 8, 9, 101376, 16777216, 34, "NVIDIA GeForce RTX 4060 Ti");
        const auto rtx5090 = DeviceCaps::from_raw(0, 12, 0, 101376, 33554432, 170, "NVIDIA GeForce RTX 5090");
        for (const auto& c : {rtx3090, rtx4060ti, rtx5090}) {
            CHECK(c.has_tensor_cores && c.has_fp16_tc() && c.has_bf16_tc(), "Ampere+ has FP16/BF16 TC");
            CHECK(c.has_cp_async() && c.has_l2_persist(), "Ampere+ has cp.async & L2 persist");
            CHECK(c.ptx_mma_is_safe(), "Ampere+ ptx_mma_is_safe");
            CHECK(c.can_fit_smem(101376), "Consumer Ampere/Ada/Blackwell fits 99 KB");
            CHECK(!c.can_fit_smem(102400), "Consumer Ampere/Ada/Blackwell rejects 100 KB");
        }
        CHECK(rtx5090.sm() == 120, "RTX 5090 sm == 120");
    }

    return limbo::test::finish("cuda_arch_caps_test");
}
