// Copyright (c) 2026 ITERFORM. SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-ITERFORM-Commercial
// src/expert_lru.cpp — GPU-side expert LRU cache implementation (LSP-13).
#include "limbo/expert_lru.hpp"
#include <algorithm>
#include <cstring>
#include <mutex>

namespace limbo {

ExpertLRUCache::~ExpertLRUCache() = default;

bool ExpertLRUCache::init_layer(int layer_id, const ExpertCacheConfig& config) {
    if (config.max_experts <= 0 || config.max_slots <= 0) return false;
    std::lock_guard<std::mutex> lock(mutex_);
    
    ExpertLayerCache cache;
    cache.layer_id = layer_id;
    cache.config = config;
    
    // Initialize expert_slot: -1 means not resident
    cache.expert_slot.resize(config.max_experts, -1);
    
    // Initialize slot_expert: -1 means empty
    cache.slot_expert.resize(config.max_slots, -1);
    
    // Initialize LRU stamps
    cache.lru_stamp.resize(config.max_slots, 0);
    
    // Initialize pinned array
    cache.pinned.resize(config.max_experts, false);
    
    // Initialize stats
    cache.stats = ExpertCacheStats{};
    cache.clock = 0;
    
    layers_[layer_id] = std::move(cache);
    return true;
}

RemapResult ExpertLRUCache::remap(int layer_id, const std::vector<int>& experts) {
    std::lock_guard<std::mutex> lock(mutex_);
    
    RemapResult result;
    auto it = layers_.find(layer_id);
    if (it == layers_.end()) {
        return result;
    }
    
    ExpertLayerCache& cache = it->second;
    result.out_idx.resize(experts.size(), -1);
    
    // First pass: identify hits and deduplicated misses
    std::unordered_map<int, std::vector<size_t>> miss_positions;
    std::vector<int> unique_misses;
    
    for (size_t i = 0; i < experts.size(); ++i) {
        int expert_id = experts[i];
        if (expert_id < 0 || expert_id >= cache.config.max_experts) {
            continue;  // invalid expert id
        }
        
        if (cache.expert_slot[expert_id] >= 0) {
            // Hit: expert is already resident; refresh LRU stamp
            int slot = cache.expert_slot[expert_id];
            cache.lru_stamp[slot] = ++cache.clock;
            result.out_idx[i] = slot;
            ++cache.stats.hits;
        } else {
            // Miss: deduplicate repeated IDs so one slot serves all occurrences
            auto mit = miss_positions.find(expert_id);
            if (mit == miss_positions.end()) unique_misses.push_back(expert_id);
            miss_positions[expert_id].push_back(i);
            ++cache.stats.misses;
        }
    }
    
    // Second pass: assign misses to free slots, then evict unpinned LRU victims when full
    std::vector<int> free_slots;
    for (int s = 0; s < cache.config.max_slots; ++s) {
        if (cache.slot_expert[s] < 0) free_slots.push_back(s);
    }
    size_t free_idx = 0;
    std::vector<bool> touched(cache.config.max_slots, false);
    for (int s = 0; s < cache.config.max_slots; ++s) {
        int e = cache.slot_expert[s];
        if (e >= 0 && cache.pinned[e]) touched[s] = true;
    }
    for (size_t i = 0; i < experts.size(); ++i) {
        if (result.out_idx[i] >= 0) touched[result.out_idx[i]] = true;
    }
    
    for (int expert_id : unique_misses) {
        int slot = -1;
        if (free_idx < free_slots.size()) {
            slot = free_slots[free_idx++];
        } else {
            uint64_t best_stamp = UINT64_MAX;
            for (int s = 0; s < cache.config.max_slots; ++s) {
                if (touched[s]) continue;
                int old_e = cache.slot_expert[s];
                if (old_e >= 0 && cache.pinned[old_e]) continue;
                if (cache.lru_stamp[s] < best_stamp) {
                    best_stamp = cache.lru_stamp[s];
                    slot = s;
                }
            }
        }
        if (slot < 0) {
            result.dropped.push_back(expert_id);
            ++cache.stats.dropped;
            continue;
        }
        int old_expert = cache.slot_expert[slot];
        if (old_expert >= 0) {
            cache.expert_slot[old_expert] = -1;
            result.evicted_experts.push_back(old_expert);
            ++cache.stats.evictions;
        }
        cache.expert_slot[expert_id] = slot;
        cache.slot_expert[slot] = expert_id;
        cache.lru_stamp[slot] = ++cache.clock;
        touched[slot] = true;
        for (size_t idx : miss_positions[expert_id]) result.out_idx[idx] = slot;
        result.miss_experts.push_back(expert_id);
    }
    
    result.stats = cache.stats;
    return result;
}

void ExpertLRUCache::settle(int layer_id, const RemapResult& result) {
    std::lock_guard<std::mutex> lock(mutex_);
    
    auto it = layers_.find(layer_id);
    if (it == layers_.end()) {
        return;
    }
    
    ExpertLayerCache& cache = it->second;
    
    // Update LRU stamps for hits (mark as recently used)
    for (int expert_id : result.miss_experts) {
        if (expert_id >= 0 && expert_id < cache.config.max_experts) {
            int slot = cache.expert_slot[expert_id];
            if (slot >= 0) {
                cache.lru_stamp[slot] = ++cache.clock;
            }
        }
    }
    
    // In a real implementation, this would handle post-window promotion
    // (async copy of evicted-in experts to their slots)
}

ExpertCacheStats ExpertLRUCache::get_stats(int layer_id) const {
    std::lock_guard<std::mutex> lock(mutex_);
    
    auto it = layers_.find(layer_id);
    if (it == layers_.end()) {
        return ExpertCacheStats{};
    }
    
    return it->second.stats;
}

ExpertStatus ExpertLRUCache::get_status(int layer_id, int expert_id) const {
    std::lock_guard<std::mutex> lock(mutex_);
    
    auto it = layers_.find(layer_id);
    if (it == layers_.end()) {
        return ExpertStatus::Missing;
    }
    
    const ExpertLayerCache& cache = it->second;
    
    if (expert_id < 0 || expert_id >= cache.config.max_experts) {
        return ExpertStatus::Missing;
    }
    
    if (cache.pinned[expert_id]) {
        return ExpertStatus::Pinned;
    }
    
    if (cache.expert_slot[expert_id] >= 0) {
        return ExpertStatus::Resident;
    }
    
    // In a real implementation, we'd check if it's in host memory
    return ExpertStatus::Missing;
}

void ExpertLRUCache::pin(int layer_id, int expert_id, bool pinned) {
    std::lock_guard<std::mutex> lock(mutex_);
    
    auto it = layers_.find(layer_id);
    if (it == layers_.end()) {
        return;
    }
    
    ExpertLayerCache& cache = it->second;
    
    if (expert_id >= 0 && expert_id < cache.config.max_experts) {
        cache.pinned[expert_id] = pinned;
    }
}

bool ExpertLRUCache::evict(int layer_id, int expert_id) {
    std::lock_guard<std::mutex> lock(mutex_);
    
    auto it = layers_.find(layer_id);
    if (it == layers_.end()) {
        return false;
    }
    
    ExpertLayerCache& cache = it->second;
    
    if (expert_id < 0 || expert_id >= cache.config.max_experts) {
        return false;
    }
    
    // Don't evict pinned experts
    if (cache.pinned[expert_id]) {
        return false;
    }
    
    int slot = cache.expert_slot[expert_id];
    if (slot < 0) {
        return false;  // not resident
    }
    
    // Evict
    cache.expert_slot[expert_id] = -1;
    cache.slot_expert[slot] = -1;
    ++cache.stats.evictions;
    
    return true;
}

int ExpertLRUCache::resident_count(int layer_id) const {
    std::lock_guard<std::mutex> lock(mutex_);
    
    auto it = layers_.find(layer_id);
    if (it == layers_.end()) {
        return 0;
    }
    
    const ExpertLayerCache& cache = it->second;
    
    int count = 0;
    for (int slot = 0; slot < cache.config.max_slots; ++slot) {
        if (cache.slot_expert[slot] >= 0) {
            ++count;
        }
    }
    
    return count;
}

int ExpertLRUCache::free_slots(int layer_id) const {
    std::lock_guard<std::mutex> lock(mutex_);
    
    auto it = layers_.find(layer_id);
    if (it == layers_.end()) {
        return 0;
    }
    
    const ExpertLayerCache& cache = it->second;
    
    int count = 0;
    for (int slot = 0; slot < cache.config.max_slots; ++slot) {
        if (cache.slot_expert[slot] < 0) {
            ++count;
        }
    }
    
    return count;
}

}  // namespace limbo