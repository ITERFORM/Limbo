// Copyright (c) 2026 ITERFORM. SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-ITERFORM-Commercial
#pragma once
// limbo/prefill_staging.hpp — Double-buffered layer staging for prefill (LSP-15).
//
// Two bounded staging buffers; stage L+1 while layer L computes; whole-layer vs per-expert
// granularity from measured union density.
//
// Key design:
// - Double buffer = exactly 2 banks (bank = layer & 1)
// - Each bank has ready/done events
// - The other bank is prefetched while the current computes
// - Banks are VMM heaps when available, else device buffers
// - All copies on a dedicated copy stream, no host sync in the layer loop
// - Prefill staging is whole-layer (the layer's entire miss set), not per-expert
// - Per-expert granularity exists only on the decode side

#include <cstddef>
#include <cstdint>
#include <vector>
#include <unordered_map>
#include <mutex>

namespace limbo {

// Staging bank configuration
struct StagingBankConfig {
    int bank_id = 0;                // bank ID (0 or 1)
    size_t buffer_size = 0;         // buffer size in bytes
    bool use_vmm = false;           // use VMM heap if available
    void* buffer_ptr = nullptr;     // buffer pointer
    uint64_t ready_event = 0;       // event indicating bank is ready
    uint64_t done_event = 0;        // event indicating bank is done
};

// Staging layer request
struct StagingRequest {
    int layer_id = 0;
    std::vector<int> expert_ids;    // expert IDs to stage
    size_t total_bytes = 0;         // total bytes to stage
    int bank_id = 0;                // target bank (0 or 1)
};

// Staging bank status
enum class BankStatus {
    Empty,       // bank is empty
    Ready,       // bank is ready for compute
    Busy,        // bank is being filled
    Done         // bank is done and can be reused
};

// Double-buffered layer staging system
class PrefillStaging {
public:
    PrefillStaging() = default;
    ~PrefillStaging();

    // Initialize the staging system
    bool init(size_t buffer_size, bool use_vmm = false);
    
    // Stage a layer for prefill
    // Returns the bank ID that was staged
    int stage_layer(const StagingRequest& request);
    
    // Wait for a bank to be ready
    void wait_for_ready(int bank_id);
    
    // Mark a bank as done (can be reused)
    void mark_done(int bank_id);
    
    // Get the buffer pointer for a bank
    void* get_buffer(int bank_id) const;
    
    // Get the status of a bank
    BankStatus get_bank_status(int bank_id) const;
    
    // Calculate the bank ID for a layer
    static int layer_to_bank(int layer_id) { return layer_id & 1; }
    
    // Get total staging capacity
    size_t get_capacity() const { return total_capacity_; }
    
    // Check if staging is initialized
    bool is_initialized() const { return initialized_; }

private:
    StagingBankConfig banks_[2];
    size_t total_capacity_ = 0;
    bool initialized_ = false;
    mutable std::mutex mutex_;
    
    // Dedicated copy stream
    uint64_t copy_stream_ = 0;
};

}  // namespace limbo