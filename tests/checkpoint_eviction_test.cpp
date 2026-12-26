// Copyright (c) 2026 ITERFORM. SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-ITERFORM-Commercial
// tests/checkpoint_eviction_test.cpp — test checkpoint-aware eviction and async parking (LSP-12).
#include "limbo/checkpoint_eviction.hpp"
#include "limbo/check.hpp"
#include <cstdio>
#include <thread>
#include <chrono>

using namespace limbo;

namespace {

void test_checkpoint_registration() {
    CheckpointEviction eviction;
    
    // Register checkpoints
    CHECK(eviction.register_checkpoint(1, CheckpointType::PromptEnd, 1024), "register checkpoint 1");
    CHECK(eviction.register_checkpoint(2, CheckpointType::MidPrompt, 2048), "register checkpoint 2");
    CHECK(eviction.register_checkpoint(3, CheckpointType::Decode, 512), "register checkpoint 3");
    
    // Duplicate registration should fail
    CHECK(!eviction.register_checkpoint(1, CheckpointType::PromptEnd, 1024), "duplicate registration fails");
    
    // Verify counts
    CHECK(eviction.total_bytes() == 1024 + 2048 + 512, "total bytes correct");
    CHECK(eviction.idle_count() == 3, "all checkpoints are idle");
}

void test_checkpoint_pinning() {
    CheckpointEviction eviction;
    
    eviction.register_checkpoint(1, CheckpointType::PromptEnd, 1024);
    eviction.register_checkpoint(2, CheckpointType::MidPrompt, 2048);
    
    // Pin checkpoint 1
    eviction.pin(1, true);
    CHECK(eviction.idle_count() == 1, "pinned checkpoint is not idle");
    
    // Unpin checkpoint 1
    eviction.pin(1, false);
    CHECK(eviction.idle_count() == 2, "unpinned checkpoint is idle again");
}

void test_checkpoint_activation() {
    CheckpointEviction eviction;
    
    eviction.register_checkpoint(1, CheckpointType::PromptEnd, 1024);
    eviction.register_checkpoint(2, CheckpointType::MidPrompt, 2048);
    
    // Activate checkpoint 1
    eviction.activate(1, true);
    CHECK(eviction.active_count() == 1, "checkpoint 1 is active");
    CHECK(eviction.idle_count() == 1, "checkpoint 2 is idle");
    
    // Deactivate checkpoint 1
    eviction.activate(1, false);
    CHECK(eviction.active_count() == 0, "no active checkpoints");
    CHECK(eviction.idle_count() == 2, "both checkpoints are idle");
}

void test_eviction_policy() {
    CheckpointEviction eviction;
    
    // Register checkpoints
    eviction.register_checkpoint(1, CheckpointType::PromptEnd, 1024);  // idle
    eviction.register_checkpoint(2, CheckpointType::MidPrompt, 2048);   // idle
    eviction.register_checkpoint(3, CheckpointType::Decode, 512);       // idle
    
    // Evict one: should pick the smallest non-prompt-end (checkpoint 3)
    EvictionResult result = eviction.evict_one();
    CHECK(result.success, "eviction succeeds");
    CHECK(result.evicted_checkpoint_id == 3, "evicts smallest non-prompt-end checkpoint");
    CHECK(result.bytes_freed == 512, "frees correct bytes");
    
    // Evict another: should pick checkpoint 2 (next smallest non-prompt-end)
    result = eviction.evict_one();
    CHECK(result.success, "second eviction succeeds");
    CHECK(result.evicted_checkpoint_id == 2, "evicts next smallest non-prompt-end");
    
    // Evict the last one (prompt-end): should succeed
    result = eviction.evict_one();
    CHECK(result.success, "third eviction succeeds");
    CHECK(result.evicted_checkpoint_id == 1, "evicts prompt-end checkpoint");
    
    // No more to evict
    result = eviction.evict_one();
    CHECK(!result.success, "no more checkpoints to evict");
}

void test_eviction_prefers_unpinned() {
    CheckpointEviction eviction;
    
    eviction.register_checkpoint(1, CheckpointType::PromptEnd, 1024);
    eviction.register_checkpoint(2, CheckpointType::MidPrompt, 512);
    
    // Pin checkpoint 2 (smaller)
    eviction.pin(2, true);
    
    // Evict: should pick checkpoint 1 (unpinned)
    EvictionResult result = eviction.evict_one();
    CHECK(result.success, "eviction succeeds");
    CHECK(result.evicted_checkpoint_id == 1, "evicts unpinned checkpoint");
}

void test_eviction_never_evicts_active_prompt_end() {
    CheckpointEviction eviction;
    
    eviction.register_checkpoint(1, CheckpointType::PromptEnd, 1024);  // active
    eviction.register_checkpoint(2, CheckpointType::MidPrompt, 512);   // idle
    eviction.register_checkpoint(3, CheckpointType::Decode, 256);      // idle
    
    // Activate checkpoint 1 (prompt-end)
    eviction.activate(1, true);
    
    // Evict: should pick checkpoint 3 (smallest idle), not checkpoint 1 (active prompt-end)
    EvictionResult result = eviction.evict_one();
    CHECK(result.success, "eviction succeeds");
    CHECK(result.evicted_checkpoint_id == 3, "evicts idle checkpoint, not active prompt-end");
    
    // Evict checkpoint 2
    result = eviction.evict_one();
    CHECK(result.success, "second eviction succeeds");
    CHECK(result.evicted_checkpoint_id == 2, "evicts second idle checkpoint");
    
    // Now only active prompt-end remains: should not evict it
    result = eviction.evict_one();
    CHECK(!result.success, "does not evict active prompt-end checkpoint");
}

void test_evict_until_freed() {
    CheckpointEviction eviction;
    
    eviction.register_checkpoint(1, CheckpointType::PromptEnd, 1024);
    eviction.register_checkpoint(2, CheckpointType::MidPrompt, 2048);
    eviction.register_checkpoint(3, CheckpointType::Decode, 512);
    
    // Evict until 1000 bytes are freed
    auto evicted = eviction.evict_until_freed(1000);
    CHECK(evicted.size() == 2, "evicts two checkpoints to free 1000 bytes");
    
    // Check that the evicted checkpoints are the smallest ones
    size_t total_freed = 0;
    for (uint64_t id : evicted) {
        CheckpointMetadata meta = eviction.get_checkpoint(id);
        total_freed += meta.bytes;
    }
    CHECK(total_freed >= 1000, "freed at least 1000 bytes");
}

void test_async_park_manager() {
    AsyncParkManager parker;
    
    // Start the park manager
    parker.start();
    
    // Queue a park job
    parker.queue_park(1, "/tmp/checkpoint_1");
    CHECK(parker.is_parking(1), "checkpoint 1 is parking");
    CHECK(parker.queue_size() >= 1, "queue has at least one job");
    
    // Wait for it to complete
    parker.wait_idle();
    CHECK(!parker.is_parking(1), "checkpoint 1 is no longer parking");
    
    // Stop the park manager
    parker.stop();
}

void test_async_park_cancel() {
    AsyncParkManager parker;
    
    parker.start();
    
    // Queue multiple jobs
    parker.queue_park(1, "/tmp/checkpoint_1");
    parker.queue_park(2, "/tmp/checkpoint_2");
    parker.queue_park(3, "/tmp/checkpoint_3");
    
    // Cancel checkpoint 2
    parker.cancel_park(2);
    CHECK(!parker.is_parking(2), "checkpoint 2 is cancelled");
    
    // Wait for remaining jobs
    parker.wait_idle();
    
    parker.stop();
}

void test_checkpoint_restore_cache_miss() {
    CheckpointRestore restorer;
    
    // Restore a non-existent checkpoint: should return cache miss
    RestoreResult result = restorer.restore(999);
    CHECK(!result.success, "restore fails for non-existent checkpoint");
    CHECK(result.cache_miss, "restore failure is a cache miss, not an error");
    CHECK(!result.error.empty(), "error message is set");
}

}  // namespace

int main() {
    test_checkpoint_registration();
    test_checkpoint_pinning();
    test_checkpoint_activation();
    test_eviction_policy();
    test_eviction_prefers_unpinned();
    test_eviction_never_evicts_active_prompt_end();
    test_evict_until_freed();
    test_async_park_manager();
    test_async_park_cancel();
    test_checkpoint_restore_cache_miss();
    
    return limbo::test::finish("checkpoint_eviction_test");
}