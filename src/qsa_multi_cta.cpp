// Copyright (c) 2026 ITERFORM. SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-ITERFORM-Commercial
#include "limbo/qsa_multi_cta.hpp"
#include <algorithm>
#include <cmath>
#include <numeric>

namespace limbo {

QsaMultiCtaTopK::~QsaMultiCtaTopK() = default;

void QsaMultiCtaTopK::init(const QsaMultiCtaConfig& config) {
    config_ = config;
}

QsaMultiCtaResult QsaMultiCtaTopK::compute_top_k_single_cta(const float* scores, int num_scores) const {
    // Simple single-CTA implementation
    // In the full implementation, this would use CUDA kernels
    
    QsaMultiCtaResult result;
    result.is_multi_cta = false;
    
    if (!scores || num_scores <= 0 || config_.top_k <= 0) {
        return result;
    }
    
    // Create index array
    std::vector<int> indices(num_scores);
    std::iota(indices.begin(), indices.end(), 0);
    
    // NaN-safe strict weak ordering: finite/larger scores first, NaNs last, lower index on tie.
    std::sort(indices.begin(), indices.end(), [&](int a, int b) {
        const bool na = std::isnan(scores[a]), nb = std::isnan(scores[b]);
        if (na != nb) return !na;
        if (scores[a] != scores[b]) return scores[a] > scores[b];
        return a < b;
    });
    
    // Take top-k
    int k = std::min(config_.top_k, num_scores);
    result.top_k_indices.assign(indices.begin(), indices.begin() + k);
    result.top_k_scores.reserve(k);
    for (int i = 0; i < k; ++i) {
        result.top_k_scores.push_back(scores[result.top_k_indices[i]]);
    }
    
    return result;
}

QsaMultiCtaResult QsaMultiCtaTopK::compute_top_k_multi_cta(const float* scores, int num_scores) const {
    // Multi-CTA implementation
    // In the full implementation, this would use multiple CTAs to compute top-k in parallel
    
    QsaMultiCtaResult result;
    result.is_multi_cta = true;
    
    if (num_scores <= 0) {
        return result;
    }
    
    // For now, just use the single-CTA implementation
    // In the full implementation, this would distribute the work across multiple CTAs
    QsaMultiCtaResult single_result = compute_top_k_single_cta(scores, num_scores);
    single_result.is_multi_cta = true;
    return single_result;
}

QsaMultiCtaResult QsaMultiCtaTopK::compute_top_k(const float* scores, int num_scores) const {
    // Choose the optimal path
    if (should_use_multi_cta(num_scores)) {
        return compute_top_k_multi_cta(scores, num_scores);
    } else {
        return compute_top_k_single_cta(scores, num_scores);
    }
}

QsaMultiCtaResult QsaMultiCtaTopK::compute_top_k_warp_aggregation(const float* scores, int num_scores) const {
    // Warp-level aggregation implementation
    // In the full implementation, this would use warp-level primitives for efficient aggregation
    
    QsaMultiCtaResult result;
    result.is_multi_cta = true;
    
    if (num_scores <= 0) {
        return result;
    }
    
    // For now, just use the single-CTA implementation
    // In the full implementation, this would use warp-level aggregation
    QsaMultiCtaResult single_result = compute_top_k_single_cta(scores, num_scores);
    single_result.is_multi_cta = true;
    return single_result;
}

bool QsaMultiCtaTopK::should_use_multi_cta(int num_scores) const {
    // Decide whether to use multi-CTA based on the number of scores
    // In the full implementation, this would be based on the verify width and other factors
    
    return num_scores > config_.verify_width;
}

}  // namespace limbo