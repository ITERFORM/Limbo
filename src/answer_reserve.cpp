// Copyright (c) 2026 ITERFORM. SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-ITERFORM-Commercial
#include "limbo/answer_reserve.hpp"
#include <stdexcept>
#include <algorithm>

namespace limbo {

AnswerReserveGuard::~AnswerReserveGuard() = default;

void AnswerReserveGuard::init(const AnswerReserveConfig& reserve_config, const RepetitionGuardConfig& guard_config) {
    std::lock_guard<std::mutex> lock(mutex_);
    reserve_config_ = reserve_config;
    guard_config_ = guard_config;
}

bool AnswerReserveGuard::should_reserve_answer(int, int current_token_count) const {
    std::lock_guard<std::mutex> lock(mutex_);
    
    if (!reserve_config_.enabled) {
        return false;
    }
    
    // Check if we've exceeded the maximum thinking tokens
    if (current_token_count >= reserve_config_.max_thinking_tokens) {
        return true;
    }
    
    // Check if we're approaching the reserve limit
    if (current_token_count >= reserve_config_.max_thinking_tokens - reserve_config_.reserve_tokens) {
        return true;
    }
    
    return false;
}

RepetitionResult AnswerReserveGuard::check_repetition(const std::string& text) const {
    std::lock_guard<std::mutex> lock(mutex_);
    
    RepetitionResult result;
    
    if (!guard_config_.enabled) {
        return result;
    }
    
    // Detect repeated n-grams
    if (detect_repeated_ngrams(text, guard_config_.ngram_size, guard_config_.repetition_threshold)) {
        result.is_repetitive = true;
        
        // For now, just use a simple heuristic to detect legitimate repetition
        // In the full implementation, this would analyze the context and determine
        // if the repetition is legitimate (e.g., code) or pathological
        result.is_legitimate = is_legitimate_repetition(text);
    }
    
    return result;
}

void AnswerReserveGuard::update_token_count(int request_id, int token_count) {
    std::lock_guard<std::mutex> lock(mutex_);
    requests_[request_id].token_count = token_count;
}

int AnswerReserveGuard::get_token_count(int request_id) const {
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = requests_.find(request_id);
    if (it == requests_.end()) {
        return 0;
    }
    return it->second.token_count;
}

void AnswerReserveGuard::clear_request(int request_id) {
    std::lock_guard<std::mutex> lock(mutex_);
    requests_.erase(request_id);
}

bool AnswerReserveGuard::detect_repeated_ngrams(const std::string& text, int ngram_size, int threshold) const {
    // Simple n-gram detection
    // In the full implementation, this would use more sophisticated algorithms
    
    if (text.size() < static_cast<size_t>(ngram_size) * static_cast<size_t>(threshold)) {
        return false;
    }
    
    // Count n-gram occurrences
    std::unordered_map<std::string, int> ngram_counts;
    
    for (size_t i = 0; i <= text.size() - ngram_size; ++i) {
        std::string ngram = text.substr(i, ngram_size);
        ngram_counts[ngram]++;
    }
    
    // Check if any n-gram appears more than the threshold
    for (const auto& pair : ngram_counts) {
        if (pair.second >= threshold) {
            return true;
        }
    }
    
    return false;
}

bool AnswerReserveGuard::is_legitimate_repetition(const std::string& span) const {
    // Simple heuristic: if the span contains code-like patterns, it's legitimate
    // In the full implementation, this would analyze the context and determine
    // if the repetition is legitimate (e.g., code) or pathological
    
    // Check for code-like patterns
    if (span.find("for (") != std::string::npos ||
        span.find("while (") != std::string::npos ||
        span.find("if (") != std::string::npos ||
        span.find("function") != std::string::npos ||
        span.find("def ") != std::string::npos) {
        return true;
    }
    
    return false;
}

}  // namespace limbo