// Copyright (c) 2026 ITERFORM. SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-ITERFORM-Commercial
#pragma once
// limbo/expert_trace.hpp — Expert access trace and marginal residency planner (LSP-14).
//
// Per-layer/per-verify-row traces: hits, misses, unique union, bytes, evictions,
// PCIe time, CPU-lane time, overlap; choose residency from measured union density,
// not from a heuristic.
//
// Key design:
// - Trace recording: per-layer, per-verify-row expert access patterns
// - Metrics: hits, misses, unique union, bytes, evictions, PCIe time, CPU-lane time, overlap
// - Marginal residency planner: analyze traces to determine optimal cache size
// - Trace-driven decisions reproducible offline
// - Planner output validated against the trace

#include <cstddef>
#include <cstdint>
#include <vector>
#include <unordered_map>
#include <map>
#include <mutex>
#include <set>

namespace limbo {

// Expert access event for one verify row
struct ExpertAccessEvent {
    int layer_id = 0;
    int verify_row = 0;
    int expert_id = 0;
    bool hit = false;           // was this expert in cache?
    size_t bytes = 0;           // bytes accessed
    uint64_t timestamp = 0;     // timestamp for ordering
};

// Trace statistics for one layer
struct LayerTraceStats {
    uint64_t total_hits = 0;
    uint64_t total_misses = 0;
    uint64_t unique_experts = 0;     // unique union of experts accessed
    uint64_t total_bytes = 0;
    uint64_t total_evictions = 0;
    double pcie_time_ms = 0.0;       // time spent on PCIe transfers
    double cpu_lane_time_ms = 0.0;   // time spent on CPU lane
    double overlap_time_ms = 0.0;    // time where PCIe and CPU lane overlapped
    
    double hit_rate() const {
        uint64_t total = total_hits + total_misses;
        return total > 0 ? (double)total_hits / total : 0.0;
    }
};

// Trace for one layer
struct LayerTrace {
    int layer_id = 0;
    std::vector<ExpertAccessEvent> events;
    std::unordered_map<int, int> expert_hit_count;   // expert_id -> hit count
    std::unordered_map<int, int> expert_miss_count;  // expert_id -> miss count
    LayerTraceStats stats;
};

// Residency plan for one expert
struct ExpertResidencyPlan {
    int expert_id = 0;
    bool recommend_resident = false;  // should this expert be kept resident?
    double marginal_value = 0.0;      // marginal value of keeping this expert resident
    int access_count = 0;             // number of times accessed
    int hit_count = 0;                // number of hits
    int miss_count = 0;               // number of misses
};

// Marginal residency plan for one layer
struct LayerResidencyPlan {
    int layer_id = 0;
    int recommended_slots = 0;        // recommended number of cache slots
    std::vector<ExpertResidencyPlan> experts;
    double expected_hit_rate = 0.0;   // expected hit rate with this plan
    double expected_pcie_savings_ms = 0.0;  // expected PCIe time savings
};

// Expert trace recorder
class ExpertTraceRecorder {
public:
    ExpertTraceRecorder() = default;
    ~ExpertTraceRecorder();

    // Start recording a trace for a layer
    void start_trace(int layer_id);
    
    // Record an expert access event
    void record_event(int layer_id, int verify_row, int expert_id, bool hit, size_t bytes);
    
    // End recording a trace for a layer
    void end_trace(int layer_id);
    
    // Get trace for a layer
    const LayerTrace* get_trace(int layer_id) const;
    
    // Get all traces
    const std::unordered_map<int, LayerTrace>& get_all_traces() const { return traces_; }
    
    // Get statistics for a layer
    LayerTraceStats get_stats(int layer_id) const;
    
    // Clear all traces
    void clear();

private:
    std::unordered_map<int, LayerTrace> traces_;
    mutable std::mutex mutex_;
};

// Marginal residency planner
class ResidencyPlanner {
public:
    ResidencyPlanner() = default;
    ~ResidencyPlanner();

    // Analyze traces and generate a residency plan for a layer
    LayerResidencyPlan analyze_layer(const LayerTrace& trace, int max_slots);
    
    // Analyze all traces and generate plans for all layers
    std::vector<LayerResidencyPlan> analyze_all(const std::unordered_map<int, LayerTrace>& traces, int max_slots);
    
    // Validate a plan against a trace
    double validate_plan(const LayerResidencyPlan& plan, const LayerTrace& trace) const;

private:
    // Calculate marginal value of keeping an expert resident
    double calculate_marginal_value(int expert_id, const LayerTrace& trace) const;
};

}  // namespace limbo