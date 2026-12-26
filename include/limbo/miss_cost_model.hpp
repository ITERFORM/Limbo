// Copyright (c) 2026 ITERFORM. SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-ITERFORM-Commercial
#pragma once
// limbo/miss_cost_model.hpp — GPU/CPU miss cost model for speculation (LSP-17).
//
// Union of experts across draft rows when estimating speculative-window cost.
//
// Key design:
// - Planner uses the union model; over-optimistic per-row estimates removed
// - Calculate the union of experts across all draft rows
// - Estimate cost based on the union, not per-row sums
// - Account for GPU and CPU miss handling costs

#include <cstddef>
#include <cstdint>
#include <vector>
#include <unordered_set>
#include <mutex>

namespace limbo {

// Expert miss cost configuration
struct MissCostConfig {
    double pcie_bandwidth_gbps = 10.0;     // PCIe bandwidth in GB/s
    double cpu_gflops = 100.0;             // CPU GFLOPs
    size_t expert_bytes = 1024 * 1024;     // bytes per expert
    double gpu_overlap_factor = 0.5;       // factor for GPU overlap
    double cpu_overlap_factor = 0.3;       // factor for CPU overlap
};

// Speculative window cost estimate
struct SpeculativeWindowCost {
    int draft_rows = 0;
    int unique_experts = 0;                // union of experts across all draft rows
    double gpu_time_ms = 0.0;              // estimated GPU time
    double cpu_time_ms = 0.0;              // estimated CPU time
    double total_time_ms = 0.0;            // total estimated time
    double pcie_time_ms = 0.0;             // estimated PCIe transfer time
    bool use_cpu_lane = false;             // should we use CPU lane?
};

// Expert union calculator
class ExpertUnionCalculator {
public:
    ExpertUnionCalculator() = default;
    ~ExpertUnionCalculator();

    // Calculate the union of experts across multiple draft rows
    // Returns the set of unique expert IDs
    std::unordered_set<int> calculate_union(const std::vector<std::vector<int>>& draft_rows) const;

private:
    mutable std::mutex mutex_;
};

// Miss cost estimator
class MissCostEstimator {
public:
    MissCostEstimator() = default;
    ~MissCostEstimator();

    // Initialize the estimator with configuration
    void init(const MissCostConfig& config);

    // Estimate the cost of a speculative window
    // draft_rows: expert IDs for each draft row
    // resident_experts: set of experts currently resident in cache
    SpeculativeWindowCost estimate(const std::vector<std::vector<int>>& draft_rows,
                                   const std::unordered_set<int>& resident_experts) const;

    // Estimate the cost based on the union of experts
    SpeculativeWindowCost estimate_union(const std::unordered_set<int>& union_experts,
                                         const std::unordered_set<int>& resident_experts) const;

    // Calculate GPU time for missing experts
    double calculate_gpu_time(size_t missing_experts) const;

    // Calculate CPU time for missing experts
    double calculate_cpu_time(size_t missing_experts) const;

    // Calculate PCIe time for missing experts
    double calculate_pcie_time(size_t missing_experts) const;

    // Decide whether to use CPU lane
    bool should_use_cpu_lane(double gpu_time, double cpu_time) const;

private:
    MissCostConfig config_;
    ExpertUnionCalculator union_calculator_;
    bool initialized_ = false;
    mutable std::mutex mutex_;
};

}  // namespace limbo