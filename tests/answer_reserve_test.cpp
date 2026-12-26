// Copyright (c) 2026 ITERFORM. SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-ITERFORM-Commercial
#include <limbo/answer_reserve.hpp>
#include <cassert>
#include <iostream>

using namespace limbo;

void test_init() {
    AnswerReserveGuard guard;
    AnswerReserveConfig reserve_config;
    reserve_config.enabled = true;
    reserve_config.reserve_tokens = 256;
    reserve_config.max_thinking_tokens = 4096;
    
    RepetitionGuardConfig guard_config;
    guard_config.enabled = true;
    guard_config.ngram_size = 4;
    guard_config.repetition_threshold = 3;
    
    guard.init(reserve_config, guard_config);
    std::cout << "✓ test_init passed" << std::endl;
}

void test_should_reserve_answer() {
    AnswerReserveGuard guard;
    AnswerReserveConfig reserve_config;
    reserve_config.enabled = true;
    reserve_config.reserve_tokens = 256;
    reserve_config.max_thinking_tokens = 4096;
    
    RepetitionGuardConfig guard_config;
    guard_config.enabled = false;
    
    guard.init(reserve_config, guard_config);
    
    // Should not reserve answer before threshold
    assert(!guard.should_reserve_answer(1, 1000));
    
    // Should reserve answer after threshold
    assert(guard.should_reserve_answer(1, 4000));
    
    std::cout << "✓ test_should_reserve_answer passed" << std::endl;
}

void test_check_repetition() {
    AnswerReserveGuard guard;
    AnswerReserveConfig reserve_config;
    reserve_config.enabled = false;
    
    RepetitionGuardConfig guard_config;
    guard_config.enabled = true;
    guard_config.ngram_size = 4;
    guard_config.repetition_threshold = 3;
    
    guard.init(reserve_config, guard_config);
    
    // Test repetitive text
    RepetitionResult result = guard.check_repetition("test test test");
    assert(result.is_repetitive);
    
    // Test non-repetitive text
    result = guard.check_repetition("this is not repetitive");
    assert(!result.is_repetitive);
    
    std::cout << "✓ test_check_repetition passed" << std::endl;
}

void test_update_token_count() {
    AnswerReserveGuard guard;
    AnswerReserveConfig reserve_config;
    reserve_config.enabled = false;
    
    RepetitionGuardConfig guard_config;
    guard_config.enabled = false;
    
    guard.init(reserve_config, guard_config);
    
    guard.update_token_count(1, 1000);
    assert(guard.get_token_count(1) == 1000);
    
    std::cout << "✓ test_update_token_count passed" << std::endl;
}

void test_clear_request() {
    AnswerReserveGuard guard;
    AnswerReserveConfig reserve_config;
    reserve_config.enabled = false;
    
    RepetitionGuardConfig guard_config;
    guard_config.enabled = false;
    
    guard.init(reserve_config, guard_config);
    
    guard.update_token_count(1, 1000);
    guard.clear_request(1);
    assert(guard.get_token_count(1) == 0);
    
    std::cout << "✓ test_clear_request passed" << std::endl;
}

int main() {
    std::cout << "Answer reserve and repetition-loop guard tests:" << std::endl;
    
    test_init();
    test_should_reserve_answer();
    test_check_repetition();
    test_update_token_count();
    test_clear_request();
    
    std::cout << "\nAll tests passed!" << std::endl;
    return 0;
}