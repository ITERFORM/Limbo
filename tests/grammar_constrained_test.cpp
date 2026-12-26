// Copyright (c) 2026 ITERFORM. SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-ITERFORM-Commercial
#include <limbo/grammar_constrained.hpp>
#include <cassert>
#include <iostream>

using namespace limbo;

void test_init_request() {
    GrammarConstrainedOutput output;
    assert(output.init_request(1));
    std::cout << "✓ test_init_request passed" << std::endl;
}

void test_process_token() {
    GrammarConstrainedOutput output;
    output.init_request(1);
    assert(output.process_token(1, 100));
    std::cout << "✓ test_process_token passed" << std::endl;
}

void test_get_allowed_tokens() {
    GrammarConstrainedOutput output;
    output.init_request(1);
    AllowedTokenMask mask = output.get_allowed_tokens(1);
    assert(!mask.is_empty());
    std::cout << "✓ test_get_allowed_tokens passed" << std::endl;
}

void test_validate_json() {
    GrammarConstrainedOutput output;
    assert(!output.validate_json(""));
    assert(!output.validate_json("invalid"));
    assert(output.validate_json("{\"key\": \"value\"}"));
    std::cout << "✓ test_validate_json passed" << std::endl;
}

void test_save_restore_state() {
    GrammarConstrainedOutput output;
    output.init_request(1);
    output.save_state(1);
    output.process_token(1, 100);
    output.restore_state(1);
    std::cout << "✓ test_save_restore_state passed" << std::endl;
}

void test_clear_request() {
    GrammarConstrainedOutput output;
    output.init_request(1);
    output.clear_request(1);
    std::cout << "✓ test_clear_request passed" << std::endl;
}

int main() {
    std::cout << "Grammar-constrained JSON / tool output tests:" << std::endl;
    
    test_init_request();
    test_process_token();
    test_get_allowed_tokens();
    test_validate_json();
    test_save_restore_state();
    test_clear_request();
    
    std::cout << "\nAll tests passed!" << std::endl;
    return 0;
}