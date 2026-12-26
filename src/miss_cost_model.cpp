// Copyright (c) 2026 ITERFORM. SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-ITERFORM-Commercial
// src/miss_cost_model.cpp — GPU/CPU miss cost model for speculation implementation (LSP-17).
#include "limbo/miss_cost_model.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <mutex>

namespace limbo {

ExpertUnionCalculator::~ExpertUnionCalculator() = default;

std::unordered_set<int> ExpertUnionCalculator::calculate_union(const std::vector<std::vector<int>>& draft_rows) const {
    std::lock_guard<std::mutex> lock(mutex_);
    
    std::unordered_set<int> union_experts;
    
    for (const auto& row : draft_rows) {
        for (int expert_id : row) {
            union_experts.insert(expert_id);
        }
    }
    
    return union_experts;
}

MissCostEstimator::~MissCostEstimator() = default;

void MissCostEstimator::init(const MissCostConfig& config) {
    std::lock_guard<std::mutex> lock(mutex_);
    
    config_ = config;
    initialized_ = true;
}

SpeculativeWindowCost MissCostEstimator::estimate(const std::vector<std::vector<int>>& draft_rows,
                                                   const std::unordered_set<int>& resident_experts) const {
    // Calculate the union of experts across all draft rows
    std::unordered_set<int> union_experts = union_calculator_.calculate_union(draft_rows);
    return estimate_union(union_experts, resident_experts);
}

SpeculativeWindowCost MissCostEstimator::estimate_union(const std::unordered_set<int>& union_experts,
                                                         const std::unordered_set<int>& resident_experts) const {
    std::lock_guard<std::mutex> lock(mutex_);
    
    SpeculativeWindowCost cost;
    cost.unique_experts = union_experts.size();
    
    // Count missing experts (not in resident set)
    size_t missing_experts = 0;
    for (int expert_id : union_experts) {
        if (resident_experts.find(expert_id) == resident_experts.end()) {
            ++missing_experts;
        }
    }
    
    // Calculate GPU and CPU times
    cost.gpu_time_ms = calculate_gpu_time(missing_experts);
    cost.cpu_time_ms = calculate_cpu_time(missing_experts);
    cost.pcie_time_ms = calculate_pcie_time(missing_experts);
    
    // Apply overlap factors
    cost.gpu_time_ms *= config_.gpu_overlap_factor;
    cost.cpu_time_ms *= config_.cpu_overlap_factor;
    
    // Decide whether to use CPU lane
    cost.use_cpu_lane = should_use_cpu_lane(cost.gpu_time_ms, cost.cpu_time_ms);
    
    // Total time is the minimum of GPU and CPU paths
    cost.total_time_ms = cost.use_cpu_lane ? cost.cpu_time_ms : cost.gpu_time_ms;
    
    return cost;
}

double MissCostEstimator::calculate_gpu_time(size_t missing_experts) const {
    // GPU time: assume each expert requires a certain amount of compute
    // This is a simplified model; in reality, it would depend on the expert's complexity
    double time_per_expert = 0.1;  // 0.1 ms per expert (simplified)
    return missing_experts * time_per_expert;
}

double MissCostEstimator::calculate_cpu_time(size_t missing_experts) const {
    // CPU time: assume each expert requires a certain amount of compute
    // This is a simplified model; in reality, it would depend on the expert's complexity
    double time_per_expert = 0.5;  // 0.5 ms per expert (simplified, CPU is slower)
    return missing_experts * time_per_expert;
}

double MissCostEstimator::calculate_pcie_time(size_t missing_experts) const {
    if (config_.pcie_bandwidth_gbps <= 0.0 || !std::isfinite(config_.pcie_bandwidth_gbps)) {
        return missing_experts == 0 ? 0.0 : std::numeric_limits<double>::infinity();
    }
    const double total_bytes = static_cast<double>(missing_experts) * static_cast<double>(config_.expert_bytes);
    const double bandwidth_bytes_per_ms = (config_.pcie_bandwidth_gbps * 1e9) / 1000.0;  // GB/s to bytes/ms
    return total_bytes / bandwidth_bytes_per_ms;
}

bool MissCostEstimator::should_use_cpu_lane(double gpu_time, double cpu_time) const {
    // Use CPU lane if it's faster than GPU
    // In a real implementation, this would consider other factors like power, thermal, etc.
    return cpu_time < gpu_time;
}

}  // namespace limbo