// Copyright (c) 2026 ITERFORM. SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-ITERFORM-Commercial
// tests/expert_lru_test.cpp — test the GPU-side expert LRU cache (LSP-13).
#include "limbo/expert_lru.hpp"
#include "limbo/check.hpp"
#include <cstdio>

using namespace limbo;

namespace {

void test_expert_lru_init() {
    ExpertLRUCache cache;
    
    ExpertCacheConfig config;
    config.max_experts = 128;
    config.max_slots = 16;
    config.scratch_slots = 4;
    config.planes = 6;
    config.stride = 1024 * 1024;  // 1 MiB per expert
    
    CHECK(cache.init_layer(0, config), "init layer 0");
    CHECK(cache.resident_count(0) == 0, "no resident experts initially");
    CHECK(cache.free_slots(0) == 16, "16 free slots initially");
}

void test_expert_lru_remap_hits() {
    ExpertLRUCache cache;
    
    ExpertCacheConfig config;
    config.max_experts = 128;
    config.max_slots = 16;
    config.scratch_slots = 4;
    config.planes = 6;
    config.stride = 1024 * 1024;
    
    cache.init_layer(0, config);
    
    // First remap: all misses
    std::vector<int> experts1 = {0, 1, 2, 3};
    RemapResult result1 = cache.remap(0, experts1);
    CHECK(result1.miss_experts.size() == 4, "4 misses initially");
    CHECK(cache.resident_count(0) == 4, "4 experts resident");
    
    // Second remap: all hits
    std::vector<int> experts2 = {0, 1, 2, 3};
    RemapResult result2 = cache.remap(0, experts2);
    CHECK(result2.miss_experts.size() == 0, "0 misses on second remap");
    CHECK(result2.out_idx.size() == 4, "4 results");
    
    ExpertCacheStats stats = cache.get_stats(0);
    CHECK(stats.hits == 4, "4 hits");
    CHECK(stats.misses == 4, "4 misses total");
}

void test_expert_lru_eviction() {
    ExpertLRUCache cache;
    
    ExpertCacheConfig config;
    config.max_experts = 128;
    config.max_slots = 4;  // only 4 slots
    config.scratch_slots = 2;
    config.planes = 6;
    config.stride = 1024 * 1024;
    
    cache.init_layer(0, config);
    
    // Fill all slots
    std::vector<int> experts1 = {0, 1, 2, 3};
    cache.remap(0, experts1);
    CHECK(cache.resident_count(0) == 4, "4 experts resident");
    CHECK(cache.free_slots(0) == 0, "no free slots");
    
    // Add more experts: no free slots, so evict 2 unpinned LRU victims (0 and 1)
    std::vector<int> experts2 = {4, 5};
    RemapResult result2 = cache.remap(0, experts2);
    CHECK(result2.miss_experts.size() == 2, "2 misses allocated via LRU eviction");
    CHECK(result2.evicted_experts.size() == 2, "2 unpinned LRU experts evicted");
    CHECK(result2.dropped.size() == 0, "0 dropped when unpinned victims exist");
    CHECK(cache.resident_count(0) == 4, "still 4 resident (evicted 2, added 2)");
    CHECK(cache.free_slots(0) == 0, "still no free slots");
    CHECK(cache.get_status(0, 0) == ExpertStatus::Missing, "expert 0 evicted");
    CHECK(cache.get_status(0, 1) == ExpertStatus::Missing, "expert 1 evicted");
    CHECK(cache.get_status(0, 4) == ExpertStatus::Resident, "expert 4 resident");
    CHECK(cache.get_status(0, 5) == ExpertStatus::Resident, "expert 5 resident");

    // When all resident experts are pinned, new misses must be dropped
    for (int e : {2, 3, 4, 5}) cache.pin(0, e, true);
    RemapResult result3 = cache.remap(0, {6, 7});
    CHECK(result3.miss_experts.size() == 0, "0 misses when all slots are pinned");
    CHECK(result3.dropped.size() == 2, "2 dropped when all slots are pinned");
}

void test_expert_lru_pinning() {
    ExpertLRUCache cache;
    
    ExpertCacheConfig config;
    config.max_experts = 128;
    config.max_slots = 4;
    config.scratch_slots = 2;
    config.planes = 6;
    config.stride = 1024 * 1024;
    
    cache.init_layer(0, config);
    
    // Pin expert 0
    cache.pin(0, 0, true);
    CHECK(cache.get_status(0, 0) == ExpertStatus::Pinned, "expert 0 is pinned");
    
    // Try to evict pinned expert: should fail
    bool evicted = cache.evict(0, 0);
    CHECK(!evicted, "cannot evict pinned expert");
    
    // Unpin expert 0
    cache.pin(0, 0, false);
    CHECK(cache.get_status(0, 0) == ExpertStatus::Missing, "expert 0 is not resident");
}

void test_expert_lru_manual_eviction() {
    ExpertLRUCache cache;
    
    ExpertCacheConfig config;
    config.max_experts = 128;
    config.max_slots = 16;
    config.scratch_slots = 4;
    config.planes = 6;
    config.stride = 1024 * 1024;
    
    cache.init_layer(0, config);
    
    // Add expert 0
    std::vector<int> experts = {0};
    cache.remap(0, experts);
    CHECK(cache.resident_count(0) == 1, "1 expert resident");
    
    // Manually evict
    bool evicted = cache.evict(0, 0);
    CHECK(evicted, "manual eviction succeeds");
    CHECK(cache.resident_count(0) == 0, "0 experts resident after eviction");
}

void test_expert_lru_stats() {
    ExpertLRUCache cache;
    
    ExpertCacheConfig config;
    config.max_experts = 128;
    config.max_slots = 8;
    config.scratch_slots = 2;
    config.planes = 6;
    config.stride = 1024 * 1024;
    
    cache.init_layer(0, config);
    
    // First remap: 4 misses
    std::vector<int> experts1 = {0, 1, 2, 3};
    cache.remap(0, experts1);
    
    // Second remap: 2 hits, 2 misses
    std::vector<int> experts2 = {0, 1, 4, 5};
    cache.remap(0, experts2);
    
    ExpertCacheStats stats = cache.get_stats(0);
    CHECK(stats.hits == 2, "2 hits");
    CHECK(stats.misses == 6, "6 misses total");
}

void test_expert_lru_settle() {
    ExpertLRUCache cache;
    
    ExpertCacheConfig config;
    config.max_experts = 128;
    config.max_slots = 16;
    config.scratch_slots = 4;
    config.planes = 6;
    config.stride = 1024 * 1024;
    
    cache.init_layer(0, config);
    
    // Remap and settle
    std::vector<int> experts = {0, 1, 2};
    RemapResult result = cache.remap(0, experts);
    cache.settle(0, result);
    
    // After settle, experts should still be resident
    CHECK(cache.resident_count(0) == 3, "3 experts resident after settle");
}

}  // namespace

int main() {
    test_expert_lru_init();
    test_expert_lru_remap_hits();
    test_expert_lru_eviction();
    test_expert_lru_pinning();
    test_expert_lru_manual_eviction();
    test_expert_lru_stats();
    test_expert_lru_settle();
    
    return limbo::test::finish("expert_lru_test");
}