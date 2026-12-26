// Copyright (c) 2026 ITERFORM. SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-ITERFORM-Commercial
#include "limbo/dense_fusion.hpp"
#include <algorithm>
#include <cstring>

namespace limbo {

DenseFusionManager::~DenseFusionManager() = default;

void DenseFusionManager::init(const DenseFusionConfig& config) {
    config_ = config;
}

DenseFusionResult DenseFusionManager::execute(const float* input, int input_size) const {
    if (!config_.enabled) {
        // If dense fusion is not enabled, use the fallback
        return execute_fallback(input, input_size);
    }
    
    if (shape_matches(input_size)) {
        return execute_fused(input, input_size);
    } else {
        return execute_fallback(input, input_size);
    }
}

DenseFusionResult DenseFusionManager::execute_with_fallback(const float* input, int input_size) const {
    if (shape_matches(input_size)) {
        return execute_fused(input, input_size);
    } else {
        return execute_fallback(input, input_size);
    }
}

bool DenseFusionManager::shape_matches(int input_size) const {
    // Check if the input size matches the expected shape for the fused path
    // In the full implementation, this would check the actual tensor shapes
    
    return input_size == config_.batch_size * config_.sequence_length * config_.hidden_dim;
}

DenseFusionResult DenseFusionManager::execute_fused(const float* input, int input_size) const {
    // Fused path implementation
    // In the full implementation, this would use fused CUDA kernels for dense/FFN operations
    
    DenseFusionResult result;
    result.used_fused_path = true;
    result.fallback = false;
    
    // For now, just copy the input to the output
    // In the full implementation, this would perform the actual dense/FFN operations
    result.output.assign(input, input + input_size);
    
    return result;
}

DenseFusionResult DenseFusionManager::execute_fallback(const float* input, int input_size) const {
    // Fallback path implementation
    // In the full implementation, this would use the existing int8 prefill + quantized GEMM routes
    
    DenseFusionResult result;
    result.used_fused_path = false;
    result.fallback = true;
    
    // For now, just copy the input to the output
    // In the full implementation, this would perform the actual dense/FFN operations using the fallback
    result.output.assign(input, input + input_size);
    
    return result;
}

}  // namespace limbo