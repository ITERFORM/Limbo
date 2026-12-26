// Copyright (c) 2026 ITERFORM. SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-ITERFORM-Commercial
#pragma once
// limbo/expert_lru.hpp — GPU-side expert LRU cache (LSP-13).
//
// Alternate execution mode beside the CPU lane, not a replacement.
// Hot experts in fixed VRAM slots; cold in bounded pinned-host tier (mmap/file colder);
// GPU-resident expert↔slot tables; device-side remap for the whole verify window
// (hits, unique misses, safe LRU victims); fill only missing tiles, dedup multi-row requests;
// CPU AVX2 lane fallback; no host sync or router round-trip in the decode graph.
//
// Key design:
// - Fixed-stride slots: expert id → id × stride, slot → slot × stride
// - Two slot pools per layer: LRU arena + fetch-scratch slots (absorb misses without evicting)
// - Residency tables on device: expert_slot[e], slot_expert[s], monotonic LRU stamp
// - Single-CTA remap kernel per window: fast path (all-hit), miss path (LRU victim selection)
// - Dedup at two levels: remap marks each distinct expert once; split_tiles_kernel reclassifies
// - Pinned-expert sentinel (~0ULL) never evicted
// - Post-window settle: async promotion of evicted-in experts

#include <cstddef>
#include <cstdint>
#include <vector>
#include <unordered_map>
#include <mutex>

namespace limbo {

// Expert cache configuration
struct ExpertCacheConfig {
    int max_experts = 1024;           // max number of experts
    int max_slots = 64;               // max number of VRAM slots per layer
    int scratch_slots = 16;           // number of scratch slots for misses
    int planes = 6;                   // number of planes per expert (K, V, aux, etc.)
    size_t stride = 0;                // bytes per expert (fixed stride)
};

// Expert residency status
enum class ExpertStatus {
    Resident,     // expert is in VRAM
    Spilled,      // expert is in host memory
    Pinned,       // expert is pinned (never evicted)
    Missing       // expert is not in cache
};

// Expert cache statistics
struct ExpertCacheStats {
    uint64_t hits = 0;                // cache hits
    uint64_t misses = 0;              // cache misses
    uint64_t evictions = 0;           // evictions
    uint64_t scratch_used = 0;        // scratch slots used
    uint64_t dropped = 0;             // dropped (no free slots)
};

// Expert cache metadata for one layer
struct ExpertLayerCache {
    int layer_id = 0;
    ExpertCacheConfig config;
    std::vector<int> expert_slot;     // expert_slot[e] = slot, or -1 if not resident
    std::vector<int> slot_expert;     // slot_expert[s] = expert, or -1 if empty
    std::vector<uint64_t> lru_stamp;  // monotonic LRU stamp per slot
    std::vector<bool> pinned;         // pinned experts (never evicted)
    ExpertCacheStats stats;
    uint64_t clock = 0;               // current clock for LRU
};

// Remap result for one verify window
struct RemapResult {
    std::vector<int> out_idx;         // out_idx[i] = slot_of[expert] for compute kernels
    std::vector<int> miss_experts;    // experts that were missed (need to be fetched)
    std::vector<int> evicted_experts; // experts that were evicted to make room
    std::vector<int> dropped;         // experts that were dropped (no free slots)
    ExpertCacheStats stats;
};

// Expert LRU cache manager
class ExpertLRUCache {
public:
    ExpertLRUCache() = default;
    ~ExpertLRUCache();

    // Initialize the cache for a layer
    bool init_layer(int layer_id, const ExpertCacheConfig& config);
    
    // Remap experts for a verify window
    // experts: list of expert ids needed for this window
    // Returns remap result with slot assignments
    RemapResult remap(int layer_id, const std::vector<int>& experts);
    
    // Update LRU stamps after a window completes
    void settle(int layer_id, const RemapResult& result);
    
    // Get cache statistics
    ExpertCacheStats get_stats(int layer_id) const;
    
    // Get expert status
    ExpertStatus get_status(int layer_id, int expert_id) const;
    
    // Pin/unpin an expert (never evict)
    void pin(int layer_id, int expert_id, bool pinned);
    
    // Evict an expert manually
    bool evict(int layer_id, int expert_id);
    
    // Get number of resident experts
    int resident_count(int layer_id) const;
    
    // Get number of free slots
    int free_slots(int layer_id) const;

private:
    std::unordered_map<int, ExpertLayerCache> layers_;
    mutable std::mutex mutex_;
};

}  // namespace limbo