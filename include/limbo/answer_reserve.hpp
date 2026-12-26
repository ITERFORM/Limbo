// Copyright (c) 2026 ITERFORM. SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-ITERFORM-Commercial
#pragma once
// limbo/answer_reserve.hpp — Thinking answer reserve and repetition-loop guard (LSP-26).
//
// Optional answer-token reserve; repeated n-gram/span detection; distinguish legitimate code
// repetition from pathological loops.
//
// Key design:
// - Optional answer-token reserve
// - Repeated n-gram/span detection
// - Distinguish legitimate code repetition from pathological loops
// - Guard can be enabled/disabled without changing the default path
// - A benchmark shows legitimate repetition is preserved

#include <cstddef>
#include <cstdint>
#include <vector>
#include <string>
#include <unordered_map>
#include <mutex>

namespace limbo {

// Answer reserve configuration
struct AnswerReserveConfig {
    bool enabled = false;                // whether answer reserve is enabled
    int reserve_tokens = 256;            // number of tokens to reserve for the answer
    int max_thinking_tokens = 4096;      // maximum tokens for thinking
};

// Repetition guard configuration
struct RepetitionGuardConfig {
    bool enabled = false;                // whether repetition guard is enabled
    int ngram_size = 4;                  // size of n-grams to detect
    int repetition_threshold = 3;        // number of repetitions to trigger guard
    int max_repetitions = 5;             // maximum allowed repetitions before stopping
};

// Repetition detection result
struct RepetitionResult {
    bool is_repetitive = false;          // whether the sequence is repetitive
    int repetition_count = 0;            // number of repetitions detected
    std::string repeated_span;           // the repeated span
    bool is_legitimate = false;          // whether the repetition is legitimate (e.g., code)
};

// Answer reserve and repetition guard manager
class AnswerReserveGuard {
public:
    AnswerReserveGuard() = default;
    ~AnswerReserveGuard();

    // Initialize with configuration
    void init(const AnswerReserveConfig& reserve_config, const RepetitionGuardConfig& guard_config);
    
    // Check if we should stop thinking and start answering
    bool should_reserve_answer(int request_id, int current_token_count) const;
    
    // Check for repetition in the generated text
    RepetitionResult check_repetition(const std::string& text) const;
    
    // Update the token count for a request
    void update_token_count(int request_id, int token_count);
    
    // Get the current token count for a request
    int get_token_count(int request_id) const;
    
    // Clear the state for a request
    void clear_request(int request_id);

private:
    struct RequestState {
        int token_count = 0;
        std::vector<std::string> generated_spans;
    };
    
    AnswerReserveConfig reserve_config_;
    RepetitionGuardConfig guard_config_;
    std::unordered_map<int, RequestState> requests_;
    mutable std::mutex mutex_;
    
    // Helper functions
    bool detect_repeated_ngrams(const std::string& text, int ngram_size, int threshold) const;
    bool is_legitimate_repetition(const std::string& span) const;
};

}  // namespace limbo