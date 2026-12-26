// Copyright (c) 2026 ITERFORM. SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-ITERFORM-Commercial
#include <limbo/memory_planner.hpp>
#include <cassert>
#include <iostream>

using namespace limbo;

void test_init() {
    MemoryPlanner planner;
    MemoryConfig config;
    config.total_vram_bytes = 16LL * 1024 * 1024 * 1024;
    config.total_host_bytes = 32LL * 1024 * 1024 * 1024;
    config.total_nvme_bytes = 1024LL * 1024 * 1024 * 1024;
    config.max_concurrent_requests = 1;
    config.max_sequence_length = 4096;
    config.max_batch_size = 1;
    
    planner.init(config);
    std::cout << "✓ test_init passed" << std::endl;
}

void test_plan() {
    MemoryPlanner planner;
    MemoryConfig config;
    config.total_vram_bytes = 16LL * 1024 * 1024 * 1024;
    config.total_host_bytes = 32LL * 1024 * 1024 * 1024;
    config.total_nvme_bytes = 1024LL * 1024 * 1024 * 1024;
    config.max_concurrent_requests = 1;
    config.max_sequence_length = 4096;
    config.max_batch_size = 1;
    
    planner.init(config);
    
    MemoryPlan plan = planner.plan();
    assert(plan.total_weight_bytes > 0);
    assert(plan.total_kv_bytes > 0);
    assert(plan.total_activation_bytes > 0);
    assert(plan.total_bytes > 0);
    
    std::cout << "✓ test_plan passed" << std::endl;
}

void test_explain() {
    MemoryPlanner planner;
    MemoryConfig config;
    config.total_vram_bytes = 16LL * 1024 * 1024 * 1024;
    config.total_host_bytes = 32LL * 1024 * 1024 * 1024;
    config.total_nvme_bytes = 1024LL * 1024 * 1024 * 1024;
    config.max_concurrent_requests = 1;
    config.max_sequence_length = 4096;
    config.max_batch_size = 1;
    
    planner.init(config);
    
    std::vector<std::string> explanation = planner.explain();
    assert(!explanation.empty());
    assert(explanation[0].find("Chosen configuration") != std::string::npos);
    
    std::cout << "✓ test_explain passed" << std::endl;
}

void test_doctor_diagnose() {
    MemoryDoctor doctor;
    
    MemoryPlan plan;
    plan.total_bytes = 20LL * 1024 * 1024 * 1024;  // 20GB
    plan.total_kv_bytes = 10LL * 1024 * 1024 * 1024;  // 10GB
    
    std::vector<std::string> issues = doctor.diagnose(plan);
    assert(!issues.empty());
    
    std::cout << "✓ test_doctor_diagnose passed" << std::endl;
}

void test_doctor_suggest_improvements() {
    MemoryDoctor doctor;
    
    MemoryPlan plan;
    plan.total_bytes = 20LL * 1024 * 1024 * 1024;
    plan.total_kv_bytes = 10LL * 1024 * 1024 * 1024;
    
    std::vector<std::string> suggestions = doctor.suggest_improvements(plan);
    assert(!suggestions.empty());
    
    std::cout << "✓ test_doctor_suggest_improvements passed" << std::endl;
}

int main() {
    std::cout << "Memory planner and doctor expansion tests:" << std::endl;
    
    test_init();
    test_plan();
    test_explain();
    test_doctor_diagnose();
    test_doctor_suggest_improvements();
    
    std::cout << "\nAll tests passed!" << std::endl;
    return 0;
}