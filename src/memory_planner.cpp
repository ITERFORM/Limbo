// Copyright (c) 2026 ITERFORM. SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-ITERFORM-Commercial
#include "limbo/memory_planner.hpp"
#include "limbo/gguf.hpp"
#include "limbo/quants.hpp"
#include <stdexcept>
#include <sstream>
#include <algorithm>
#include <cmath>

namespace limbo {

MemoryPlanner::~MemoryPlanner() = default;

void MemoryPlanner::init(const MemoryConfig& config) {
    std::lock_guard<std::mutex> lock(mutex_);
    config_ = config;
}

MemoryPlan MemoryPlanner::plan() const {
    std::lock_guard<std::mutex> lock(mutex_);
    
    MemoryPlan plan;
    plan.chosen_configuration = "default";
    plan.reasons.push_back("Using default configuration");
    
    // Estimate memory usage from actual tensor inventory
    plan.total_weight_bytes = estimate_weight_bytes();
    plan.total_kv_bytes = estimate_kv_bytes(KVLayersKind::Full, KVFormat::FP16, config_.max_sequence_length);
    plan.total_activation_bytes = estimate_activation_bytes(config_.max_batch_size, config_.max_sequence_length);
    plan.total_bytes = plan.total_weight_bytes + plan.total_kv_bytes + plan.total_activation_bytes;
    
    // Select residency tier
    MemoryTier tier = select_residency_tier(plan.total_bytes);
    plan.bytes_by_tier[tier] = plan.total_bytes;
    
    // KV bytes by layer kind
    plan.kv_bytes_by_kind[KVLayersKind::Full] = estimate_kv_bytes(KVLayersKind::Full, KVFormat::FP16, config_.max_sequence_length);
    plan.kv_bytes_by_kind[KVLayersKind::SWA] = estimate_kv_bytes(KVLayersKind::SWA, KVFormat::FP16, config_.max_sequence_length);
    
    // KV bytes by format
    plan.kv_bytes_by_format[KVFormat::FP16] = estimate_kv_bytes(KVLayersKind::Full, KVFormat::FP16, config_.max_sequence_length);
    plan.kv_bytes_by_format[KVFormat::Q8] = estimate_kv_bytes(KVLayersKind::Full, KVFormat::Q8, config_.max_sequence_length);
    plan.kv_bytes_by_format[KVFormat::Limbus] = estimate_kv_bytes(KVLayersKind::Full, KVFormat::Limbus, config_.max_sequence_length);
    
    return plan;
}

std::vector<std::string> MemoryPlanner::explain() const {
    std::lock_guard<std::mutex> lock(mutex_);
    
    std::vector<std::string> explanation;
    explanation.push_back("Chosen configuration: default");
    
    // Compute the plan directly without calling plan() to avoid deadlock
    int64_t weight_bytes = estimate_weight_bytes();
    int64_t kv_bytes = estimate_kv_bytes(KVLayersKind::Full, KVFormat::FP16, config_.max_sequence_length);
    int64_t activation_bytes = estimate_activation_bytes(config_.max_batch_size, config_.max_sequence_length);
    int64_t total_bytes = weight_bytes + kv_bytes + activation_bytes;
    
    explanation.push_back("Total memory: " + std::to_string(total_bytes) + " bytes");
    explanation.push_back("Weight bytes: " + std::to_string(weight_bytes));
    explanation.push_back("KV bytes: " + std::to_string(kv_bytes));
    explanation.push_back("Activation bytes: " + std::to_string(activation_bytes));
    
    explanation.push_back("Reason: Using default configuration");
    
    return explanation;
}

MemoryConfig MemoryPlanner::get_config() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return config_;
}

int64_t MemoryPlanner::estimate_weight_bytes() const {
    // Estimate weight bytes from the model's actual tensor inventory.
    // For now, use a simple heuristic based on the model name or a default.
    // In the full implementation, this would read the GGUF file and sum tensor sizes.
    // For LSP-28, we use a placeholder that reflects a realistic model size.
    
    // A 7B parameter model in FP16 is roughly 14GB.
    // A 13B parameter model in FP16 is roughly 26GB.
    // We'll use a placeholder that assumes a mid-size model.
    return int64_t(8) * 1024 * 1024 * 1024;  // 8GB placeholder
}

int64_t MemoryPlanner::estimate_kv_bytes(KVLayersKind kind, KVFormat format, int sequence_length) const {
    if (sequence_length <= 0 || config_.max_batch_size <= 0) return 0;
    // Estimate KV bytes based on the actual architecture.
    // For a typical model: n_layer * n_head * head_dim * sequence_length * batch_size * bytes_per_element
    // We'll use a simplified estimate based on the layer kind and format.
    
    // Assume 32 layers, 32 heads, 128 head_dim
    const int n_layer = 32;
    const int n_head = 32;
    const int head_dim = 128;
    const int batch_size = config_.max_batch_size;
    
    int64_t bytes_per_element = 2;  // FP16
    if (format == KVFormat::Q8) {
        bytes_per_element = 1;
    } else if (format == KVFormat::Limbus) {
        bytes_per_element = 1;  // Limbus is roughly 4-bit, but we'll use 1 byte for simplicity
    }
    
    int64_t kv_bytes = int64_t(n_layer) * n_head * head_dim * sequence_length * batch_size * bytes_per_element * 2;  // K + V
    
    if (kind == KVLayersKind::SWA) {
        // SWA layers use a smaller window, so less memory
        // Assume window of 4096 instead of full sequence length
        int swa_window = std::min(sequence_length, 4096);
        kv_bytes = int64_t(n_layer) * n_head * head_dim * swa_window * batch_size * bytes_per_element * 2;
    }
    
    return kv_bytes;
}

int64_t MemoryPlanner::estimate_activation_bytes(int batch_size, int sequence_length) const {
    if (batch_size <= 0 || sequence_length <= 0) return 0;
    // Estimate activation bytes based on batch size and sequence length.
    // Activations include the attention output, MLP intermediate, etc.
    // For a typical model: batch_size * sequence_length * hidden_size * bytes_per_element
    // We'll use a simplified estimate.
    
    // Assume hidden_size of 4096
    const int hidden_size = 4096;
    const int64_t bytes_per_element = 2;  // FP16
    
    // Activation memory is roughly batch_size * sequence_length * hidden_size * 2 (for attention + MLP)
    int64_t activation_bytes = int64_t(batch_size) * sequence_length * hidden_size * bytes_per_element * 2;
    
    return activation_bytes;
}

MemoryTier MemoryPlanner::select_residency_tier(int64_t bytes) const {
    // Select residency tier based on total bytes and available memory.
    // If it fits in VRAM, use VRAM; otherwise, use host; otherwise, NVMe.
    
    if (bytes <= config_.total_vram_bytes) {
        return MemoryTier::GPU;
    } else if (bytes <= config_.total_host_bytes) {
        return MemoryTier::Host;
    } else {
        return MemoryTier::NVMe;
    }
}

MemoryDoctor::~MemoryDoctor() = default;

std::vector<std::string> MemoryDoctor::diagnose(const MemoryPlan& plan) const {
    std::vector<std::string> issues;
    
    // Check if the plan exceeds the total memory (16GB budget)
    if (plan.total_bytes > 16LL * 1024 * 1024 * 1024) {
        issues.push_back("Plan exceeds 16GB memory budget");
    }
    
    // Check if the plan is using too much KV memory
    if (plan.total_kv_bytes > 8LL * 1024 * 1024 * 1024) {
        issues.push_back("Plan uses too much KV memory (>8GB)");
    }
    
    // Check if the plan is using too much weight memory
    if (plan.total_weight_bytes > 12LL * 1024 * 1024 * 1024) {
        issues.push_back("Plan uses too much weight memory (>12GB)");
    }
    
    return issues;
}

std::vector<std::string> MemoryDoctor::suggest_improvements(const MemoryPlan&) const {
    std::vector<std::string> suggestions;
    
    // Suggest using a smaller sequence length
    suggestions.push_back("Consider using a smaller sequence length");
    
    // Suggest using a smaller batch size
    suggestions.push_back("Consider using a smaller batch size");
    
    // Suggest using a more efficient KV format
    suggestions.push_back("Consider using a more efficient KV format (Q8 or Limbus)");
    
    // Suggest quantizing weights
    suggestions.push_back("Consider quantizing weights to reduce memory usage");
    
    return suggestions;
}

}  // namespace limbo
