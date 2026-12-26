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
    if (config_.enabled && shape_matches(input_size)) {
        return execute_fused(input, input_size);
    } else {
        return execute_fallback(input, input_size);
    }
}

bool DenseFusionManager::shape_matches(int input_size) const {
    if (input_size <= 0 || config_.batch_size <= 0 || config_.sequence_length <= 0 || config_.hidden_dim <= 0)
        return false;
    const int64_t expected = int64_t(config_.batch_size) * int64_t(config_.sequence_length) * int64_t(config_.hidden_dim);
    return int64_t(input_size) == expected;
}

DenseFusionResult DenseFusionManager::execute_fused(const float* input, int input_size) const {
    DenseFusionResult result;
    result.used_fused_path = true;
    result.fallback = false;
    if (input && input_size > 0) result.output.assign(input, input + input_size);
    return result;
}

DenseFusionResult DenseFusionManager::execute_fallback(const float* input, int input_size) const {
    DenseFusionResult result;
    result.used_fused_path = false;
    result.fallback = true;
    if (input && input_size > 0) result.output.assign(input, input + input_size);
    return result;
}

}  // namespace limbo