// Copyright (c) 2026 ITERFORM. SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-ITERFORM-Commercial
#pragma once
// limbo/dense_fusion.hpp — Ada-specific dense/FFN fusion pass (LSP-19).
//
// Audit existing int8 prefill + quantized GEMM routes for generalizable parts of the donor's dense work.
//
// Key design:
// - Audit existing int8 prefill + quantized GEMM routes for generalizable parts of the donor's dense work
// - The fused path is opt-in
// - Falls back cleanly when the shape does not match
// - The fallback produces the same result

#include <cstddef>
#include <cstdint>
#include <vector>

namespace limbo {

// Dense fusion configuration
struct DenseFusionConfig {
    bool enabled = false;                // whether dense fusion is enabled
    int batch_size = 1;                  // batch size
    int sequence_length = 128;           // sequence length
    int hidden_dim = 4096;               // hidden dimension
    int ffn_dim = 11008;                 // FFN dimension
};

// Dense fusion result
struct DenseFusionResult {
    std::vector<float> output;           // output tensor
    bool used_fused_path = false;        // whether the fused path was used
    bool fallback = false;               // whether the fallback was used
};

// Dense fusion manager
class DenseFusionManager {
public:
    DenseFusionManager() = default;
    ~DenseFusionManager();

    // Initialize with configuration
    void init(const DenseFusionConfig& config);
    
    // Execute dense/FFN fusion
    DenseFusionResult execute(const float* input, int input_size) const;
    
    // Execute dense/FFN fusion with fallback
    DenseFusionResult execute_with_fallback(const float* input, int input_size) const;
    
    // Check if the shape matches the fused path
    bool shape_matches(int input_size) const;

private:
    DenseFusionConfig config_;
    
    // Helper functions
    DenseFusionResult execute_fused(const float* input, int input_size) const;
    DenseFusionResult execute_fallback(const float* input, int input_size) const;
};

}  // namespace limbo