// Copyright (c) 2026 ITERFORM. SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-ITERFORM-Commercial
#pragma once
// limbo/grammar_constrained.hpp — Grammar-constrained JSON / tool output (LSP-25).
//
// Incremental parser/grammar state per request; token-level allowed-token masking; correct interaction
// with think/tool framing/speculative verification.
//
// Key design:
// - Incremental parser/grammar state per request
// - Token-level allowed-token masking
// - Correct interaction with think/tool framing/speculative verification
// - Invalid JSON cannot be emitted
// - Grammar state survives tree speculation and branch rollback

#include <cstddef>
#include <cstdint>
#include <vector>
#include <string>
#include <unordered_set>
#include <unordered_map>
#include <mutex>

namespace limbo {

// Grammar state for JSON parsing
struct GrammarState {
    int position = 0;                    // current position in the JSON string
    int depth = 0;                       // current nesting depth
    bool in_string = false;              // inside a string literal
    bool in_escape = false;              // inside an escape sequence
    std::vector<char> buffer;            // buffer for the current JSON string
    
    // JSON structure tracking
    bool expect_value = true;            // expecting a value
    bool expect_colon = false;           // expecting a colon (after key)
    bool expect_comma_or_close = false;  // expecting comma or closing brace
    
    // Reset the grammar state
    void reset() {
        position = 0;
        depth = 0;
        in_string = false;
        in_escape = false;
        buffer.clear();
        expect_value = true;
        expect_colon = false;
        expect_comma_or_close = false;
    }
};

// Allowed token mask
struct AllowedTokenMask {
    std::unordered_set<int> allowed_tokens;
    
    // Check if a token is allowed
    bool is_allowed(int token_id) const {
        return allowed_tokens.count(token_id) > 0;
    }
    
    // Add a token to the allowed set
    void add_token(int token_id) {
        allowed_tokens.insert(token_id);
    }
    
    // Clear the allowed set
    void clear() {
        allowed_tokens.clear();
    }
    
    // Check if the mask is empty
    bool is_empty() const {
        return allowed_tokens.empty();
    }
};

// Grammar-constrained output manager
class GrammarConstrainedOutput {
public:
    GrammarConstrainedOutput() = default;
    ~GrammarConstrainedOutput();

    // Initialize for a new request
    bool init_request(int request_id);
    
    // Process a token and update the grammar state
    // Returns true if the token is valid, false otherwise
    bool process_token(int request_id, int token_id);
    
    // Get the allowed token mask for the next token
    AllowedTokenMask get_allowed_tokens(int request_id) const;
    
    // Validate a complete JSON string
    bool validate_json(const std::string& json_str) const;
    
    // Save the grammar state for speculation
    void save_state(int request_id);
    
    // Restore the grammar state after branch rollback
    void restore_state(int request_id);
    
    // Clear the state for a request
    void clear_request(int request_id);

private:
    struct RequestState {
        GrammarState grammar_state;
        std::vector<GrammarState> saved_states;  // stack for speculation
    };
    
    std::unordered_map<int, RequestState> requests_;
    mutable std::mutex mutex_;
    
    // Helper functions
    AllowedTokenMask calculate_allowed_tokens(const GrammarState& state) const;
    bool process_json_char(const GrammarState& state, char c);
};

}  // namespace limbo