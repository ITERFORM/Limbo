// Copyright (c) 2026 ITERFORM. SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-ITERFORM-Commercial
#pragma once
// limbo/memory_planner.hpp — Memory planner and doctor expansion (LSP-28).
//
// Show actual reasons a setting was selected; weight bytes by format/residency tier; KV bytes by layer
// kind/format.
//
// Key design:
// - Show actual reasons a setting was selected
// - Weight bytes by format/residency tier
// - KV bytes by layer kind/format
// - The plan explains the chosen configuration
// - Changing one input changes the plan predictably
// - The default plan does not regress

#include <cstddef>
#include <cstdint>
#include <vector>
#include <string>
#include <unordered_map>
#include <mutex>

namespace limbo {

// Memory residency tier
enum class MemoryTier {
    GPU,        // GPU VRAM
    Host,       // Host RAM
    NVMe        // NVMe storage
};

// KV layer kind
enum class KVLayersKind {
    Full,       // Full attention layer
    SWA         // Sliding window attention layer
};

// KV format
enum class KVFormat {
    FP16,       // FP16
    Q8,         // 8-bit quantized
    Limbus       // Limbus compressed
};

// Memory configuration
struct MemoryConfig {
    int64_t total_vram_bytes = 0;            // total VRAM in bytes
    int64_t total_host_bytes = 0;            // total host RAM in bytes
    int64_t total_nvme_bytes = 0;            // total NVMe storage in bytes
    int max_concurrent_requests = 1;     // maximum concurrent requests
    int max_sequence_length = 4096;      // maximum sequence length
    int max_batch_size = 1;              // maximum batch size
};

// Memory plan result
struct MemoryPlan {
    std::string chosen_configuration;    // the chosen configuration
    std::vector<std::string> reasons;    // reasons for the chosen configuration
    int64_t total_weight_bytes = 0;          // total weight bytes
    int64_t total_kv_bytes = 0;              // total KV bytes
    int64_t total_activation_bytes = 0;      // total activation bytes
    int64_t total_bytes = 0;                 // total bytes
    std::unordered_map<MemoryTier, int64_t> bytes_by_tier;  // bytes by residency tier
    std::unordered_map<KVLayersKind, int64_t> kv_bytes_by_kind;  // KV bytes by layer kind
    std::unordered_map<KVFormat, int64_t> kv_bytes_by_format;    // KV bytes by format
};

// Memory planner
class MemoryPlanner {
public:
    MemoryPlanner() = default;
    ~MemoryPlanner();

    // Initialize with configuration
    void init(const MemoryConfig& config);
    
    // Plan the memory configuration
    MemoryPlan plan() const;
    
    // Explain the chosen configuration
    std::vector<std::string> explain() const;
    
    // Get the memory configuration
    const MemoryConfig& get_config() const;

private:
    MemoryConfig config_;
    mutable std::mutex mutex_;
    
    // Helper functions
    int64_t estimate_weight_bytes() const;
    int64_t estimate_kv_bytes(KVLayersKind kind, KVFormat format, int sequence_length) const;
    int64_t estimate_activation_bytes(int batch_size, int sequence_length) const;
    MemoryTier select_residency_tier(int bytes) const;
};

// Memory doctor
class MemoryDoctor {
public:
    MemoryDoctor() = default;
    ~MemoryDoctor();

    // Diagnose memory issues
    std::vector<std::string> diagnose(const MemoryPlan& plan) const;
    
    // Suggest improvements
    std::vector<std::string> suggest_improvements(const MemoryPlan& plan) const;
};

}  // namespace limbo