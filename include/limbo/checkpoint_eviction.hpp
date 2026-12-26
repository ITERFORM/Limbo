// Copyright (c) 2026 ITERFORM. SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-ITERFORM-Commercial
#pragma once
// limbo/checkpoint_eviction.hpp — checkpoint-aware eviction and async parking (LSP-12).
//
// Never evict an active request's only prompt-end checkpoint while unpinned victims or VMM headroom
// remain; no tier parking when nothing is evictable; background park jobs separated from the request
// scheduler; shutdown cancels unstarted work without waiting on disk I/O; restore failure = recoverable
// cache miss, not a dead request.
//
// Key design:
// - Checkpoint metadata: prompt-end vs mid-prompt, active vs idle, pinned vs unpinned
// - Eviction policy: prefer unpinned idle checkpoints, never evict active prompt-end if alternatives exist
// - Async parking: background jobs move checkpoints to L2/L3 without blocking request scheduler
// - Shutdown: cancel unstarted park jobs, don't wait on disk I/O
// - Restore failure: return cache miss, don't crash the request

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>
#include <unordered_map>
#include <mutex>
#include <condition_variable>
#include <thread>
#include <atomic>
#include <queue>

namespace limbo {

// Checkpoint type
enum class CheckpointType {
    PromptEnd,    // checkpoint at the end of the prompt (critical for restore)
    MidPrompt,    // checkpoint mid-prompt (less critical)
    Decode        // checkpoint during decode (least critical)
};

// Checkpoint status
enum class CheckpointStatus {
    Active,       // currently in use by a request
    Idle,         // not in use, can be evicted
    Pinned,       // explicitly pinned, cannot be evicted
    Parking,      // being moved to L2/L3
    Parked        // moved to L2/L3
};

// Checkpoint metadata
struct CheckpointMetadata {
    uint64_t checkpoint_id = 0;
    CheckpointType type = CheckpointType::Decode;
    CheckpointStatus status = CheckpointStatus::Idle;
    size_t bytes = 0;
    bool is_pinned = false;
    bool is_active = false;
    std::string l3_path;  // path in L3 cache (if parked)
};

// Park job: a background task to move a checkpoint to L2/L3
struct ParkJob {
    uint64_t checkpoint_id = 0;
    std::string l3_path;
    bool cancelled = false;
};

// Eviction result
struct EvictionResult {
    bool success = false;
    uint64_t evicted_checkpoint_id = 0;
    size_t bytes_freed = 0;
    std::string reason;  // why this checkpoint was chosen
};

// Checkpoint-aware eviction policy
class CheckpointEviction {
public:
    CheckpointEviction() = default;
    ~CheckpointEviction();

    // Register a checkpoint
    bool register_checkpoint(uint64_t checkpoint_id, CheckpointType type, size_t bytes);
    
    // Unregister a checkpoint
    void unregister_checkpoint(uint64_t checkpoint_id);
    
    // Set checkpoint status
    void set_status(uint64_t checkpoint_id, CheckpointStatus status);
    
    // Pin/unpin a checkpoint
    void pin(uint64_t checkpoint_id, bool pinned);
    
    // Activate/deactivate a checkpoint (for a request)
    void activate(uint64_t checkpoint_id, bool active);
    
    // Evict a checkpoint (returns the evicted checkpoint ID, or 0 if none)
    EvictionResult evict_one();
    
    // Evict multiple checkpoints until enough bytes are freed
    std::vector<uint64_t> evict_until_freed(size_t bytes_needed);
    
    // Get checkpoint metadata
    CheckpointMetadata get_checkpoint(uint64_t checkpoint_id) const;
    
    // Get all checkpoints
    std::vector<CheckpointMetadata> all_checkpoints() const;
    
    // Get total bytes in use
    size_t total_bytes() const;
    
    // Get number of active checkpoints
    size_t active_count() const;
    
    // Get number of idle checkpoints
    size_t idle_count() const;

private:
    std::unordered_map<uint64_t, CheckpointMetadata> checkpoints_;
    mutable std::mutex mutex_;
};

// Async park manager: background jobs to move checkpoints to L2/L3
class AsyncParkManager {
public:
    AsyncParkManager() = default;
    ~AsyncParkManager();

    // Start the background worker thread
    void start();
    
    // Stop the background worker thread (cancels unstarted jobs)
    void stop();
    
    // Queue a checkpoint for parking
    void queue_park(uint64_t checkpoint_id, const std::string& l3_path);
    
    // Cancel a queued park job
    void cancel_park(uint64_t checkpoint_id);
    
    // Check if a park job is queued
    bool is_parking(uint64_t checkpoint_id) const;
    
    // Get number of queued jobs
    size_t queue_size() const;
    
    // Wait for all jobs to complete (or be cancelled)
    void wait_idle();

private:
    void worker_thread();
    
    std::deque<ParkJob> job_queue_;
    mutable std::mutex queue_mutex_;
    std::condition_variable queue_cv_;
    std::atomic<bool> running_{false};
    std::thread worker_;
    std::unordered_map<uint64_t, ParkJob> active_jobs_;
    mutable std::mutex active_mutex_;
};

// Restore result
struct RestoreResult {
    bool success = false;
    bool cache_miss = false;  // true if restore failed (cache miss, not error)
    std::string error;        // error message (if any)
};

// Checkpoint-aware restore manager
class CheckpointRestore {
public:
    CheckpointRestore() = default;
    ~CheckpointRestore();

    // Restore a checkpoint (returns cache miss if not found)
    RestoreResult restore(uint64_t checkpoint_id);
    
    // Set the restore callback (called when a checkpoint is restored)
    void set_restore_callback(void (*callback)(uint64_t checkpoint_id, void* data, size_t bytes));
    
    // Set the L3 cache directory
    void set_l3_cache_dir(const std::string& dir) { l3_cache_dir_ = dir; }

private:
    void (*restore_callback_)(uint64_t checkpoint_id, void* data, size_t bytes) = nullptr;
    std::string l3_cache_dir_;
};

}  // namespace limbo