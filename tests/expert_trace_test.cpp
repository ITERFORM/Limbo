// Copyright (c) 2026 ITERFORM. SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-ITERFORM-Commercial
// tests/expert_trace_test.cpp — test the expert access trace and residency planner (LSP-14).
#include "limbo/expert_trace.hpp"
#include "limbo/check.hpp"
#include <cstdio>

using namespace limbo;

namespace {

void test_expert_trace_recording() {
    ExpertTraceRecorder recorder;
    
    recorder.start_trace(0);
    recorder.record_event(0, 0, 100, true, 1024 * 1024);
    recorder.record_event(0, 0, 101, false, 1024 * 1024);
    recorder.record_event(0, 0, 100, true, 1024 * 1024);
    recorder.end_trace(0);
    
    const LayerTrace* trace = recorder.get_trace(0);
    CHECK(trace != nullptr, "trace exists");
    CHECK(trace->events.size() == 3, "3 events recorded");
    CHECK(trace->stats.total_hits == 2, "2 hits");
    CHECK(trace->stats.total_misses == 1, "1 miss");
    CHECK(trace->stats.total_bytes == 3 * 1024 * 1024, "total bytes");
    CHECK(trace->stats.unique_experts == 2, "2 unique experts");
}

void test_expert_trace_stats() {
    ExpertTraceRecorder recorder;
    
    recorder.start_trace(0);
    for (int i = 0; i < 10; ++i) {
        recorder.record_event(0, 0, 100, true, 1024);
    }
    for (int i = 0; i < 5; ++i) {
        recorder.record_event(0, 0, 101, false, 1024);
    }
    recorder.end_trace(0);
    
    LayerTraceStats stats = recorder.get_stats(0);
    CHECK(stats.total_hits == 10, "10 hits");
    CHECK(stats.total_misses == 5, "5 misses");
    double hit_rate = stats.hit_rate();
    CHECK(hit_rate >= 0.666 && hit_rate <= 0.667, "hit rate ~0.667");
}

void test_residency_planner() {
    ExpertTraceRecorder recorder;
    
    recorder.start_trace(0);
    // Expert 100: 10 hits, 0 misses (always resident)
    for (int i = 0; i < 10; ++i) {
        recorder.record_event(0, 0, 100, true, 1024);
    }
    // Expert 101: 5 hits, 5 misses (sometimes resident)
    for (int i = 0; i < 5; ++i) {
        recorder.record_event(0, 0, 101, true, 1024);
        recorder.record_event(0, 0, 101, false, 1024);
    }
    recorder.end_trace(0);
    
    const LayerTrace* trace = recorder.get_trace(0);
    CHECK(trace != nullptr, "trace exists");
    
    ResidencyPlanner planner;
    LayerResidencyPlan plan = planner.analyze_layer(*trace, 2);
    
    CHECK(plan.layer_id == 0, "plan for layer 0");
    CHECK(plan.experts.size() == 2, "2 experts in plan");
    CHECK(plan.recommended_slots <= 2, "recommended slots <= max");
    
    // Expert 100 should be recommended (high hit count)
    bool expert100_recommended = false;
    for (const auto& expert : plan.experts) {
        if (expert.expert_id == 100) {
            expert100_recommended = expert.recommend_resident;
        }
    }
    CHECK(expert100_recommended, "expert 100 recommended");
}

void test_residency_planner_validation() {
    ExpertTraceRecorder recorder;
    
    recorder.start_trace(0);
    for (int i = 0; i < 5; ++i) {
        recorder.record_event(0, 0, 100, true, 1024);
        recorder.record_event(0, 0, 101, false, 1024);
    }
    recorder.end_trace(0);
    
    const LayerTrace* trace = recorder.get_trace(0);
    CHECK(trace != nullptr, "trace exists");
    
    ResidencyPlanner planner;
    LayerResidencyPlan plan = planner.analyze_layer(*trace, 1);
    
    double validated_hit_rate = planner.validate_plan(plan, *trace);
    CHECK(validated_hit_rate >= 0.0 && validated_hit_rate <= 1.0, "validated hit rate in [0,1]");
}

void test_trace_clear() {
    ExpertTraceRecorder recorder;
    
    recorder.start_trace(0);
    recorder.record_event(0, 0, 100, true, 1024);
    recorder.end_trace(0);
    
    CHECK(recorder.get_trace(0) != nullptr, "trace exists before clear");
    
    recorder.clear();
    
    CHECK(recorder.get_trace(0) == nullptr, "trace removed after clear");
}

}  // namespace

int main() {
    test_expert_trace_recording();
    test_expert_trace_stats();
    test_residency_planner();
    test_residency_planner_validation();
    test_trace_clear();
    
    return limbo::test::finish("expert_trace_test");
}