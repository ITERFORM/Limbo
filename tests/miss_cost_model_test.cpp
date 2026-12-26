// Copyright (c) 2026 ITERFORM. SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-ITERFORM-Commercial
// tests/miss_cost_model_test.cpp — test the GPU/CPU miss cost model (LSP-17).
#include "limbo/miss_cost_model.hpp"
#include "limbo/check.hpp"
#include <cstdio>

using namespace limbo;

namespace {

void test_miss_cost_model_init() {
    MissCostEstimator estimator;
    
    MissCostConfig config;
    config.pcie_bandwidth_gbps = 10.0;
    config.cpu_gflops = 100.0;
    config.expert_bytes = 1024 * 1024;
    
    estimator.init(config);
    
    // Should not crash
    CHECK(true, "init miss cost model");
}

void test_expert_union_calculator() {
    ExpertUnionCalculator calculator;
    
    std::vector<std::vector<int>> draft_rows = {
        {100, 101, 102},
        {101, 102, 103},
        {102, 103, 104}
    };
    
    std::unordered_set<int> union_experts = calculator.calculate_union(draft_rows);
    
    CHECK(union_experts.size() == 5, "union has 5 unique experts");
    CHECK(union_experts.count(100) == 1, "expert 100 in union");
    CHECK(union_experts.count(101) == 1, "expert 101 in union");
    CHECK(union_experts.count(102) == 1, "expert 102 in union");
    CHECK(union_experts.count(103) == 1, "expert 103 in union");
    CHECK(union_experts.count(104) == 1, "expert 104 in union");
}

void test_miss_cost_estimation() {
    MissCostEstimator estimator;
    
    MissCostConfig config;
    config.pcie_bandwidth_gbps = 10.0;
    config.cpu_gflops = 100.0;
    config.expert_bytes = 1024 * 1024;
    
    estimator.init(config);
    
    std::vector<std::vector<int>> draft_rows = {
        {100, 101},
        {100, 102}
    };
    
    std::unordered_set<int> resident_experts = {100};
    
    SpeculativeWindowCost cost = estimator.estimate(draft_rows, resident_experts);
    
    CHECK(cost.unique_experts == 3, "3 unique experts in union");
    CHECK(cost.gpu_time_ms > 0.0, "GPU time is positive");
    CHECK(cost.cpu_time_ms > 0.0, "CPU time is positive");
    CHECK(cost.pcie_time_ms > 0.0, "PCIe time is positive");
}

void test_miss_cost_union_vs_per_row() {
    MissCostEstimator estimator;
    
    MissCostConfig config;
    config.pcie_bandwidth_gbps = 10.0;
    config.cpu_gflops = 100.0;
    config.expert_bytes = 1024 * 1024;
    
    estimator.init(config);
    
    // Two draft rows with overlapping experts
    std::vector<std::vector<int>> draft_rows = {
        {100, 101},
        {100, 101}  // same experts
    };
    
    std::unordered_set<int> resident_experts;  // no experts resident
    
    SpeculativeWindowCost cost = estimator.estimate(draft_rows, resident_experts);
    
    // Should use union (2 unique experts), not per-row sum (4 total)
    CHECK(cost.unique_experts == 2, "uses union model, not per-row sum");
}

void test_miss_cost_cpu_lane_decision() {
    MissCostEstimator estimator;
    
    MissCostConfig config;
    config.pcie_bandwidth_gbps = 10.0;
    config.cpu_gflops = 100.0;
    config.expert_bytes = 1024 * 1024;
    
    estimator.init(config);
    
    // Test with many missing experts (CPU might be faster)
    std::vector<std::vector<int>> draft_rows = {
        {100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112, 113, 114, 115, 116, 117, 118, 119},
        {100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112, 113, 114, 115, 116, 117, 118, 119}
    };
    
    std::unordered_set<int> resident_experts;
    
    SpeculativeWindowCost cost = estimator.estimate(draft_rows, resident_experts);
    
    // Just check that the decision is made (either use CPU lane or not)
    CHECK(cost.gpu_time_ms > 0.0, "GPU time calculated");
    CHECK(cost.cpu_time_ms > 0.0, "CPU time calculated");
}

void test_miss_cost_all_resident() {
    MissCostEstimator estimator;
    
    MissCostConfig config;
    config.pcie_bandwidth_gbps = 10.0;
    config.cpu_gflops = 100.0;
    config.expert_bytes = 1024 * 1024;
    
    estimator.init(config);
    
    std::vector<std::vector<int>> draft_rows = {
        {100, 101},
        {100, 101}
    };
    
    std::unordered_set<int> resident_experts = {100, 101};
    
    SpeculativeWindowCost cost = estimator.estimate(draft_rows, resident_experts);
    
    // All experts are resident, so no misses
    CHECK(cost.gpu_time_ms == 0.0, "no GPU time when all resident");
    CHECK(cost.cpu_time_ms == 0.0, "no CPU time when all resident");
}

}  // namespace

int main() {
    test_miss_cost_model_init();
    test_expert_union_calculator();
    test_miss_cost_estimation();
    test_miss_cost_union_vs_per_row();
    test_miss_cost_cpu_lane_decision();
    test_miss_cost_all_resident();
    
    return limbo::test::finish("miss_cost_model_test");
}