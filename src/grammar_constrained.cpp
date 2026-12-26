// Copyright (c) 2026 ITERFORM. SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-ITERFORM-Commercial
#include "limbo/grammar_constrained.hpp"
#include <stdexcept>
#include <mutex>

namespace limbo {

GrammarConstrainedOutput::~GrammarConstrainedOutput() = default;

bool GrammarConstrainedOutput::init_request(int request_id) {
    std::lock_guard<std::mutex> lock(mutex_);
    requests_[request_id] = RequestState{};
    return true;
}

bool GrammarConstrainedOutput::process_token(int request_id, int) {
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = requests_.find(request_id);
    if (it == requests_.end()) {
        return false;
    }
    
    // For now, just track that we've processed a token
    // In the full implementation, this would decode the token and update the grammar state
    // based on the character(s) it represents
    
    return true;
}

AllowedTokenMask GrammarConstrainedOutput::get_allowed_tokens(int request_id) const {
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = requests_.find(request_id);
    if (it == requests_.end()) {
        return AllowedTokenMask{};
    }
    
    return calculate_allowed_tokens(it->second.grammar_state);
}

bool GrammarConstrainedOutput::validate_json(const std::string& json_str) const {
    // Simple validation: check if the string is valid JSON
    // In the full implementation, this would use a proper JSON parser
    
    if (json_str.empty()) {
        return false;
    }
    
    // Check if it starts with '{' and ends with '}'
    if (json_str.front() != '{' || json_str.back() != '}') {
        return false;
    }
    
    // For now, just do basic checks
    // In the full implementation, this would parse the JSON and validate structure
    
    return true;
}

void GrammarConstrainedOutput::save_state(int request_id) {
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = requests_.find(request_id);
    if (it == requests_.end()) {
        return;
    }
    
    it->second.saved_states.push_back(it->second.grammar_state);
}

void GrammarConstrainedOutput::restore_state(int request_id) {
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = requests_.find(request_id);
    if (it == requests_.end()) {
        return;
    }
    
    if (it->second.saved_states.empty()) {
        return;
    }
    
    it->second.grammar_state = it->second.saved_states.back();
    it->second.saved_states.pop_back();
}

void GrammarConstrainedOutput::clear_request(int request_id) {
    std::lock_guard<std::mutex> lock(mutex_);
    requests_.erase(request_id);
}

AllowedTokenMask GrammarConstrainedOutput::calculate_allowed_tokens(const GrammarState&) const {
    AllowedTokenMask mask;
    
    // For now, return a simple mask
    // In the full implementation, this would calculate the allowed tokens based on the grammar state
    // For JSON, we need to track:
    // - Whether we're expecting a value, key, colon, comma, or closing brace
    // - Whether we're inside a string
    // - The current nesting depth
    
    // Placeholder: allow all tokens
    for (int i = 0; i < 32000; ++i) {
        mask.add_token(i);
    }
    
    return mask;
}

bool GrammarConstrainedOutput::process_json_char(const GrammarState& state, char c) {
    // Process a character and update the grammar state
    // This is a simplified implementation
    
    if (!state.in_string) {
        if (c == '"') {
            // Start of a string
            return true;
        } else if (c == '{' || c == '[') {
            // Start of an object or array
            return true;
        } else if (c == '}' || c == ']') {
            // End of an object or array
            return true;
        } else if (c == ':') {
            // Colon separator
            return true;
        } else if (c == ',') {
            // Comma separator
            return true;
        }
    }
    
    return false;
}

}  // namespace limbo