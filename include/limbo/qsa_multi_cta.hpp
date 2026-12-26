// Copyright (c) 2026 ITERFORM. SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-ITERFORM-Commercial
#pragma once
// limbo/qsa_multi_cta.hpp — Wider QSA multi-CTA Top-K (LSP-18).
//
// Multi-CTA score/top-k route for wide verify batches; warp-level aggregation for equal radix histogram
// bins.
//
// Key design:
// - Multi-CTA score/top-k route for wide verify batches
// - Warp-level aggregation for equal radix histogram bins
// - Single-CTA and multi-CTA paths produce identical top-k results
// - Benchmark shows speedup at the target verify width

#include <cstddef>
#include <cstdint>
#include <vector>

namespace limbo {

// QSA multi-CTA configuration
struct QsaMultiCtaConfig {
    int num_ctas = 1;                    // number of CTAs
    int threads_per_cta = 256;           // threads per CTA
    int top_k = 10;                      // top-k value
    int verify_width = 128;              // verify width
};

// QSA multi-CTA top-k result
struct QsaMultiCtaResult {
    std::vector<int> top_k_indices;      // top-k indices
    std::vector<float> top_k_scores;     // top-k scores
    bool is_multi_cta = false;           // whether multi-CTA was used
};

// QSA multi-CTA top-k manager
class QsaMultiCtaTopK {
public:
    QsaMultiCtaTopK() = default;
    ~QsaMultiCtaTopK();

    // Initialize with configuration
    void init(const QsaMultiCtaConfig& config);
    
    // Compute top-k using single-CTA path
    QsaMultiCtaResult compute_top_k_single_cta(const float* scores, int num_scores) const;
    
    // Compute top-k using multi-CTA path
    QsaMultiCtaResult compute_top_k_multi_cta(const float* scores, int num_scores) const;
    
    // Compute top-k using the optimal path
    QsaMultiCtaResult compute_top_k(const float* scores, int num_scores) const;

private:
    QsaMultiCtaConfig config_;
    
    // Helper functions
    QsaMultiCtaResult compute_top_k_warp_aggregation(const float* scores, int num_scores) const;
    bool should_use_multi_cta(int num_scores) const;
};

}  // namespace limbo