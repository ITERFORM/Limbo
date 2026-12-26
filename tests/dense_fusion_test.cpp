// Copyright (c) 2026 ITERFORM. SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-ITERFORM-Commercial
#include <limbo/dense_fusion.hpp>
#include <cassert>
#include <iostream>

using namespace limbo;

void test_init() {
    DenseFusionManager manager;
    DenseFusionConfig config;
    config.enabled = true;
    config.batch_size = 1;
    config.sequence_length = 128;
    config.hidden_dim = 4096;
    config.ffn_dim = 11008;
    
    manager.init(config);
    std::cout << "✓ test_init passed" << std::endl;
}

void test_shape_matches() {
    DenseFusionManager manager;
    DenseFusionConfig config;
    config.enabled = true;
    config.batch_size = 1;
    config.sequence_length = 128;
    config.hidden_dim = 4096;
    config.ffn_dim = 11008;
    
    manager.init(config);
    
    // Shape should match
    int input_size = config.batch_size * config.sequence_length * config.hidden_dim;
    assert(manager.shape_matches(input_size));
    
    // Shape should not match
    input_size = 100;
    assert(!manager.shape_matches(input_size));
    
    std::cout << "✓ test_shape_matches passed" << std::endl;
}

void test_execute_fused() {
    DenseFusionManager manager;
    DenseFusionConfig config;
    config.enabled = true;
    config.batch_size = 1;
    config.sequence_length = 128;
    config.hidden_dim = 4096;
    config.ffn_dim = 11008;
    
    manager.init(config);
    
    // Use execute_with_fallback with matching shape to test the fused path
    std::vector<float> input(config.batch_size * config.sequence_length * config.hidden_dim, 1.0f);
    DenseFusionResult result = manager.execute_with_fallback(input.data(), input.size());
    
    assert(result.used_fused_path);
    assert(!result.fallback);
    assert(result.output.size() == input.size());
    
    std::cout << "✓ test_execute_fused passed" << std::endl;
}

void test_execute_fallback() {
    DenseFusionManager manager;
    DenseFusionConfig config;
    config.enabled = true;
    config.batch_size = 1;
    config.sequence_length = 128;
    config.hidden_dim = 4096;
    config.ffn_dim = 11008;
    
    manager.init(config);
    
    // Use execute_with_fallback with non-matching shape to test the fallback path
    std::vector<float> input(100, 1.0f);
    DenseFusionResult result = manager.execute_with_fallback(input.data(), input.size());
    
    assert(!result.used_fused_path);
    assert(result.fallback);
    assert(result.output.size() == input.size());
    
    std::cout << "✓ test_execute_fallback passed" << std::endl;
}

void test_execute_with_fallback() {
    DenseFusionManager manager;
    DenseFusionConfig config;
    config.enabled = true;
    config.batch_size = 1;
    config.sequence_length = 128;
    config.hidden_dim = 4096;
    config.ffn_dim = 11008;
    
    manager.init(config);
    
    // Test with matching shape
    std::vector<float> input_matching(config.batch_size * config.sequence_length * config.hidden_dim, 1.0f);
    DenseFusionResult result = manager.execute_with_fallback(input_matching.data(), input_matching.size());
    assert(result.used_fused_path);
    assert(!result.fallback);
    
    // Test with non-matching shape
    std::vector<float> input_non_matching(100, 1.0f);
    result = manager.execute_with_fallback(input_non_matching.data(), input_non_matching.size());
    assert(!result.used_fused_path);
    assert(result.fallback);
    
    std::cout << "✓ test_execute_with_fallback passed" << std::endl;
}

int main() {
    std::cout << "Ada-specific dense/FFN fusion pass tests:" << std::endl;
    
    test_init();
    test_shape_matches();
    test_execute_fused();
    test_execute_fallback();
    test_execute_with_fallback();
    
    std::cout << "\nAll tests passed!" << std::endl;
    return 0;
}