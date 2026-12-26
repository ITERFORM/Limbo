// Copyright (c) 2026 ITERFORM. SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-ITERFORM-Commercial
// src/expert_trace.cpp — Expert access trace and marginal residency planner implementation (LSP-14).
#include "limbo/expert_trace.hpp"
#include <algorithm>
#include <cmath>
#include <mutex>
#include <set>

namespace limbo {

ExpertTraceRecorder::~ExpertTraceRecorder() = default;

void ExpertTraceRecorder::start_trace(int layer_id) {
    std::lock_guard<std::mutex> lock(mutex_);
    
    LayerTrace trace;
    trace.layer_id = layer_id;
    traces_[layer_id] = std::move(trace);
}

void ExpertTraceRecorder::record_event(int layer_id, int verify_row, int expert_id, bool hit, size_t bytes) {
    std::lock_guard<std::mutex> lock(mutex_);
    
    auto it = traces_.find(layer_id);
    if (it == traces_.end()) {
        return;  // trace not started
    }
    
    LayerTrace& trace = it->second;
    
    ExpertAccessEvent event;
    event.layer_id = layer_id;
    event.verify_row = verify_row;
    event.expert_id = expert_id;
    event.hit = hit;
    event.bytes = bytes;
    event.timestamp = trace.events.size();  // use event count as timestamp
    
    trace.events.push_back(event);
    
    // Update statistics
    if (hit) {
        ++trace.stats.total_hits;
        ++trace.expert_hit_count[expert_id];
    } else {
        ++trace.stats.total_misses;
        ++trace.expert_miss_count[expert_id];
    }
    
    trace.stats.total_bytes += bytes;
}

void ExpertTraceRecorder::end_trace(int layer_id) {
    std::lock_guard<std::mutex> lock(mutex_);
    
    auto it = traces_.find(layer_id);
    if (it == traces_.end()) {
        return;
    }
    
    LayerTrace& trace = it->second;
    
    // Calculate unique experts
    std::set<int> unique_experts;
    for (const auto& event : trace.events) {
        unique_experts.insert(event.expert_id);
    }
    trace.stats.unique_experts = unique_experts.size();
}

const LayerTrace* ExpertTraceRecorder::get_trace(int layer_id) const {
    std::lock_guard<std::mutex> lock(mutex_);
    
    auto it = traces_.find(layer_id);
    if (it == traces_.end()) {
        return nullptr;
    }
    
    return &it->second;
}

LayerTraceStats ExpertTraceRecorder::get_stats(int layer_id) const {
    std::lock_guard<std::mutex> lock(mutex_);
    
    auto it = traces_.find(layer_id);
    if (it == traces_.end()) {
        return LayerTraceStats{};
    }
    
    return it->second.stats;
}

void ExpertTraceRecorder::clear() {
    std::lock_guard<std::mutex> lock(mutex_);
    traces_.clear();
}

ResidencyPlanner::~ResidencyPlanner() = default;

LayerResidencyPlan ResidencyPlanner::analyze_layer(const LayerTrace& trace, int max_slots) {
    LayerResidencyPlan plan;
    plan.layer_id = trace.layer_id;
    
    // Analyze every expert seen in either hit or miss counts
    std::set<int> all_experts;
    for (const auto& p : trace.expert_hit_count) all_experts.insert(p.first);
    for (const auto& p : trace.expert_miss_count) all_experts.insert(p.first);
    for (int expert_id : all_experts) {
        ExpertResidencyPlan expert_plan;
        expert_plan.expert_id = expert_id;
        auto hit_it = trace.expert_hit_count.find(expert_id);
        if (hit_it != trace.expert_hit_count.end()) expert_plan.hit_count = hit_it->second;
        auto miss_it = trace.expert_miss_count.find(expert_id);
        if (miss_it != trace.expert_miss_count.end()) expert_plan.miss_count = miss_it->second;
        expert_plan.access_count = expert_plan.hit_count + expert_plan.miss_count;
        expert_plan.marginal_value = calculate_marginal_value(expert_id, trace);
        expert_plan.recommend_resident = false;
        plan.experts.push_back(expert_plan);
    }
    
    // Sort experts by marginal value (highest first)
    std::sort(plan.experts.begin(), plan.experts.end(),
              [](const ExpertResidencyPlan& a, const ExpertResidencyPlan& b) {
                  return a.marginal_value > b.marginal_value;
              });
    
    // Recommend residency only for the top max_slots experts with positive marginal value
    const int cap = std::max(0, max_slots);
    int recommended = 0;
    for (auto& expert : plan.experts) {
        if (recommended < cap && expert.marginal_value > 0.0) {
            expert.recommend_resident = true;
            ++recommended;
        }
    }
    plan.recommended_slots = recommended;
    
    // Estimate expected hit rate
    uint64_t total_hits = 0;
    uint64_t total_accesses = 0;
    for (const auto& expert : plan.experts) {
        if (expert.recommend_resident) {
            total_hits += expert.hit_count;
        }
        total_accesses += expert.access_count;
    }
    plan.expected_hit_rate = total_accesses > 0 ? (double)total_hits / total_accesses : 0.0;
    
    return plan;
}

std::vector<LayerResidencyPlan> ResidencyPlanner::analyze_all(const std::unordered_map<int, LayerTrace>& traces, int max_slots) {
    std::vector<LayerResidencyPlan> plans;
    
    for (const auto& trace_pair : traces) {
        plans.push_back(analyze_layer(trace_pair.second, max_slots));
    }
    
    return plans;
}

double ResidencyPlanner::validate_plan(const LayerResidencyPlan& plan, const LayerTrace& trace) const {
    // Simulate the plan against the trace and calculate actual hit rate
    uint64_t predicted_hits = 0;
    uint64_t total_accesses = 0;
    
    for (const auto& event : trace.events) {
        // Check if this expert would be resident under the plan
        bool is_resident = false;
        for (const auto& expert : plan.experts) {
            if (expert.expert_id == event.expert_id && expert.recommend_resident) {
                is_resident = true;
                break;
            }
        }
        
        if (is_resident && event.hit) {
            ++predicted_hits;
        }
        ++total_accesses;
    }
    
    return total_accesses > 0 ? (double)predicted_hits / total_accesses : 0.0;
}

double ResidencyPlanner::calculate_marginal_value(int expert_id, const LayerTrace& trace) const {
    // Calculate the marginal value of keeping this expert resident
    // This is a simplified model: value = (hit_count * bytes_saved) - (slot_cost)
    
    auto hit_it = trace.expert_hit_count.find(expert_id);
    
    int hit_count = (hit_it != trace.expert_hit_count.end()) ? hit_it->second : 0;
    
    // Assume each hit saves PCIe time (simplified model)
    // In a real implementation, this would use actual measured PCIe times
    double bytes_per_access = 1024;  // assume 1 KiB per access
    double total_bytes_saved = hit_count * bytes_per_access;
    double pcie_time_saved = (total_bytes_saved / (10e9)) * 1000.0;  // convert to ms (10 GB/s PCIe)
    
    // Slot cost: assume each slot costs 0.001 ms in cache management overhead
    double slot_cost = 0.001;
    
    return pcie_time_saved - slot_cost;
}

}  // namespace limbo