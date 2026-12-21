// Copyright (c) 2026 ITERFORM. SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-ITERFORM-Commercial
#pragma once
// limbo/cuda/execution_plan.hpp — explicit execution mode and decision recording.
//
// The Q4e placement layer chooses where each expert computes (VRAM / RAM tier / file) and whether
// to prefetch the next layer's predicted experts. Adaptive mode makes those choices from a timing
// race (the 300 us prediction window): fast, but the decision can flip between runs and greedy
// output is then not reproducible across server starts. Deterministic mode replaces the race with
// a fixed budget and a stable policy, so the same token sequence produces the same placement
// decisions.
//
// The plan records the mode actually used and counts the decisions taken, so a run can be audited
// and reproduced. The mode is selected explicitly (LIMBO_Q4E_EXEC_MODE) and recorded in the run
// manifest; it must not change silently.

#include <cstdint>
#include <cstdlib>
#include <string>
#include <string_view>

namespace limbo::cuda {

enum class ExecutionMode : uint8_t {
    Adaptive = 0,      // timing race: prefetch uses the 300 us prediction window (default)
    Deterministic = 1, // fixed budget: no timing race; placement is reproducible
};

inline constexpr std::string_view execution_mode_name(ExecutionMode m) {
    switch (m) {
        case ExecutionMode::Adaptive: return "adaptive";
        case ExecutionMode::Deterministic: return "deterministic";
    }
    return "unknown";
}

// Parse a mode name (case-insensitive). Returns false if unrecognized.
inline bool execution_mode_parse(std::string_view name, ExecutionMode& out) {
    if (name == "adaptive" || name == "ADAPTIVE") { out = ExecutionMode::Adaptive; return true; }
    if (name == "deterministic" || name == "DETERMINISTIC") { out = ExecutionMode::Deterministic; return true; }
    return false;
}

// Read LIMBO_Q4E_EXEC_MODE from the environment. Returns Adaptive if unset or unrecognized.
inline ExecutionMode execution_mode_from_env() {
    const char* env = std::getenv("LIMBO_Q4E_EXEC_MODE");
    if (!env || !*env) return ExecutionMode::Adaptive;
    ExecutionMode m;
    if (execution_mode_parse(env, m)) return m;
    return ExecutionMode::Adaptive;
}

// In deterministic mode the prefetch waits a fixed, generous window instead of racing the 300 us
// adaptive window. The prediction kernel raises its flag deterministically right behind the bell,
// so a generous fixed budget always lands and the placement is reproducible. This is a budget, not
// a race: the decision no longer depends on whether the device happened to finish in time.
inline constexpr uint64_t kDeterministicPredictBudgetUs = 5000;

// Action codes for the decision log.
enum class PlacementAction : uint8_t {
    Admit = 0,                 // expert promoted into VRAM
    Evict = 1,                 // expert evicted from VRAM
    PrefetchAdaptive = 2,      // prefetch raced the prediction window
    PrefetchDeterministic = 3, // prefetch used the fixed budget
};

// The execution plan: the mode actually used, plus counters and a bounded decision log so a run's
// placement decisions can be audited and reproduced.
struct ExecutionPlan {
    ExecutionMode mode = ExecutionMode::Adaptive;

    // decision counters
    uint64_t prefetch_adaptive = 0;      // adaptive-mode prefetches (raced the prediction window)
    uint64_t prefetch_deterministic = 0; // deterministic-mode prefetches (fixed budget)
    uint64_t admissions = 0;             // experts promoted into VRAM
    uint64_t evictions = 0;              // experts evicted from VRAM

    // bounded decision log (most recent decisions), for audit/reproduction
    static constexpr uint32_t kLogCapacity = 256;
    struct Decision {
        uint32_t layer;
        int32_t expert;
        uint8_t action;
        uint64_t seq;
    };
    Decision log[kLogCapacity] = {};
    uint32_t log_head = 0;
    uint64_t seq_counter = 0;

    void record(uint32_t layer, int32_t expert, PlacementAction action) {
        log[log_head % kLogCapacity] = Decision{layer, expert, static_cast<uint8_t>(action), seq_counter++};
        ++log_head;
    }

    // human-readable summary for the run manifest
    std::string describe() const {
        std::string s;
        s += "execution mode: ";
        s += execution_mode_name(mode);
        s += "; prefetch adaptive=";
        s += std::to_string(prefetch_adaptive);
        s += " deterministic=";
        s += std::to_string(prefetch_deterministic);
        s += "; admissions=";
        s += std::to_string(admissions);
        s += " evictions=";
        s += std::to_string(evictions);
        return s;
    }
};

}  // namespace limbo::cuda