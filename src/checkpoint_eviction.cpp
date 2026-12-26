// Copyright (c) 2026 ITERFORM. SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-ITERFORM-Commercial
// src/checkpoint_eviction.cpp — checkpoint-aware eviction and async parking implementation (LSP-12).
#include "limbo/checkpoint_eviction.hpp"
#include <algorithm>
#include <cstring>

namespace limbo {

// CheckpointEviction implementation
CheckpointEviction::~CheckpointEviction() = default;

bool CheckpointEviction::register_checkpoint(uint64_t checkpoint_id, CheckpointType type, size_t bytes) {
    std::lock_guard<std::mutex> lock(mutex_);
    
    if (checkpoints_.find(checkpoint_id) != checkpoints_.end()) {
        return false;  // already registered
    }
    
    CheckpointMetadata meta;
    meta.checkpoint_id = checkpoint_id;
    meta.type = type;
    meta.status = CheckpointStatus::Idle;
    meta.bytes = bytes;
    meta.is_pinned = false;
    meta.is_active = false;
    
    checkpoints_[checkpoint_id] = meta;
    return true;
}

void CheckpointEviction::unregister_checkpoint(uint64_t checkpoint_id) {
    std::lock_guard<std::mutex> lock(mutex_);
    checkpoints_.erase(checkpoint_id);
}

void CheckpointEviction::set_status(uint64_t checkpoint_id, CheckpointStatus status) {
    std::lock_guard<std::mutex> lock(mutex_);
    
    auto it = checkpoints_.find(checkpoint_id);
    if (it != checkpoints_.end()) {
        it->second.status = status;
        it->second.is_active = (status == CheckpointStatus::Active);
        it->second.is_pinned = (status == CheckpointStatus::Pinned);
    }
}

void CheckpointEviction::pin(uint64_t checkpoint_id, bool pinned) {
    std::lock_guard<std::mutex> lock(mutex_);
    
    auto it = checkpoints_.find(checkpoint_id);
    if (it != checkpoints_.end()) {
        it->second.is_pinned = pinned;
        if (it->second.status != CheckpointStatus::Parked) {
            it->second.status = it->second.is_pinned ? CheckpointStatus::Pinned
                              : it->second.is_active ? CheckpointStatus::Active
                                                     : CheckpointStatus::Idle;
        }
    }
}

void CheckpointEviction::activate(uint64_t checkpoint_id, bool active) {
    std::lock_guard<std::mutex> lock(mutex_);
    
    auto it = checkpoints_.find(checkpoint_id);
    if (it != checkpoints_.end()) {
        it->second.is_active = active;
        if (it->second.status != CheckpointStatus::Parked) {
            it->second.status = it->second.is_pinned ? CheckpointStatus::Pinned
                              : it->second.is_active ? CheckpointStatus::Active
                                                     : CheckpointStatus::Idle;
        }
    }
}

EvictionResult CheckpointEviction::evict_one() {
    std::lock_guard<std::mutex> lock(mutex_);
    
    EvictionResult result;
    result.success = false;
    result.evicted_checkpoint_id = 0;
    result.bytes_freed = 0;
    
    // Find the best victim:
    // 1. Prefer unpinned idle checkpoints
    // 2. Never evict active prompt-end checkpoints if alternatives exist
    // 3. Prefer smaller checkpoints to minimize impact
    
    bool found = false;
    uint64_t best_victim = 0;
    size_t best_bytes = 0;
    CheckpointType best_type = CheckpointType::Decode;
    
    for (const auto& [id, meta] : checkpoints_) {
        // Skip pinned and active checkpoints
        if (meta.is_pinned || meta.is_active) continue;
        
        // Skip if already parked
        if (meta.status == CheckpointStatus::Parked) continue;
        
        // Prefer non-prompt-end checkpoints
        if (meta.type != CheckpointType::PromptEnd) {
            if (!found || meta.bytes < best_bytes) {
                found = true;
                best_victim = id;
                best_bytes = meta.bytes;
                best_type = meta.type;
            }
        }
    }
    
    // If no non-prompt-end alternative, try prompt-end (but only if no active prompt-end exists)
    if (!found) {
        bool has_active_prompt_end = false;
        for (const auto& [id, meta] : checkpoints_) {
            if (meta.type == CheckpointType::PromptEnd && meta.is_active) {
                has_active_prompt_end = true;
                break;
            }
        }
        
        if (!has_active_prompt_end) {
            for (const auto& [id, meta] : checkpoints_) {
                if (meta.is_pinned || meta.is_active) continue;
                if (meta.status == CheckpointStatus::Parked) continue;
                
                if (!found || meta.bytes < best_bytes) {
                    found = true;
                    best_victim = id;
                    best_bytes = meta.bytes;
                    best_type = meta.type;
                }
            }
        }
    }
    
    if (found) {
        auto it = checkpoints_.find(best_victim);
        if (it != checkpoints_.end()) {
            result.success = true;
            result.evicted_checkpoint_id = best_victim;
            result.bytes_freed = it->second.bytes;
            result.reason = (best_type == CheckpointType::PromptEnd) ? 
                "evicting idle prompt-end checkpoint" : "evicting idle checkpoint";
            
            // Mark as parked (in a real implementation, this would move to L2/L3)
            it->second.status = CheckpointStatus::Parked;
        }
    } else {
        result.reason = "no evictable checkpoints (all pinned, active, or already parked)";
    }
    
    return result;
}

std::vector<uint64_t> CheckpointEviction::evict_until_freed(size_t bytes_needed) {
    std::vector<uint64_t> evicted;
    size_t freed = 0;
    
    while (freed < bytes_needed) {
        EvictionResult result = evict_one();
        if (!result.success) break;
        
        evicted.push_back(result.evicted_checkpoint_id);
        freed += result.bytes_freed;
    }
    
    return evicted;
}

CheckpointMetadata CheckpointEviction::get_checkpoint(uint64_t checkpoint_id) const {
    std::lock_guard<std::mutex> lock(mutex_);
    
    auto it = checkpoints_.find(checkpoint_id);
    if (it != checkpoints_.end()) {
        return it->second;
    }
    
    return CheckpointMetadata{};
}

std::vector<CheckpointMetadata> CheckpointEviction::all_checkpoints() const {
    std::lock_guard<std::mutex> lock(mutex_);
    
    std::vector<CheckpointMetadata> result;
    result.reserve(checkpoints_.size());
    
    for (const auto& [id, meta] : checkpoints_) {
        result.push_back(meta);
    }
    
    return result;
}

size_t CheckpointEviction::total_bytes() const {
    std::lock_guard<std::mutex> lock(mutex_);
    
    size_t total = 0;
    for (const auto& [id, meta] : checkpoints_) {
        if (meta.status != CheckpointStatus::Parked) {
            total += meta.bytes;
        }
    }
    
    return total;
}

size_t CheckpointEviction::active_count() const {
    std::lock_guard<std::mutex> lock(mutex_);
    
    size_t count = 0;
    for (const auto& [id, meta] : checkpoints_) {
        if (meta.is_active) ++count;
    }
    
    return count;
}

size_t CheckpointEviction::idle_count() const {
    std::lock_guard<std::mutex> lock(mutex_);
    
    size_t count = 0;
    for (const auto& [id, meta] : checkpoints_) {
        if (!meta.is_active && !meta.is_pinned && meta.status != CheckpointStatus::Parked) ++count;
    }
    
    return count;
}

// AsyncParkManager implementation
AsyncParkManager::~AsyncParkManager() {
    stop();
}

void AsyncParkManager::start() {
    std::lock_guard<std::mutex> lock(queue_mutex_);
    if (running_) return;
    
    running_ = true;
    worker_ = std::thread(&AsyncParkManager::worker_thread, this);
}

void AsyncParkManager::stop() {
    {
        std::lock_guard<std::mutex> lock(queue_mutex_);
        if (!running_ && !worker_.joinable()) return;
        running_ = false;
    }
    queue_cv_.notify_all();
    
    if (worker_.joinable()) {
        worker_.join();
    }
}

void AsyncParkManager::queue_park(uint64_t checkpoint_id, const std::string& l3_path) {
    std::lock_guard<std::mutex> lock(queue_mutex_);
    
    ParkJob job;
    job.checkpoint_id = checkpoint_id;
    job.l3_path = l3_path;
    job.cancelled = false;
    
    job_queue_.push_back(job);
    queue_cv_.notify_one();
}

void AsyncParkManager::cancel_park(uint64_t checkpoint_id) {
    std::lock_guard<std::mutex> lock(queue_mutex_);
    
    // Cancel in queue
    auto it = job_queue_.begin();
    while (it != job_queue_.end()) {
        if (it->checkpoint_id == checkpoint_id) {
            it->cancelled = true;
            it = job_queue_.erase(it);
        } else {
            ++it;
        }
    }
    
    // Cancel active job
    std::lock_guard<std::mutex> active_lock(active_mutex_);
    auto active_it = active_jobs_.find(checkpoint_id);
    if (active_it != active_jobs_.end()) {
        active_it->second.cancelled = true;
    }
}

bool AsyncParkManager::is_parking(uint64_t checkpoint_id) const {
    {
        std::lock_guard<std::mutex> queue_lock(queue_mutex_);
        auto it = job_queue_.begin();
        while (it != job_queue_.end()) {
            if (it->checkpoint_id == checkpoint_id) return true;
            ++it;
        }
    }
    
    std::lock_guard<std::mutex> active_lock(active_mutex_);
    return active_jobs_.find(checkpoint_id) != active_jobs_.end();
}

size_t AsyncParkManager::queue_size() const {
    std::lock_guard<std::mutex> lock(queue_mutex_);
    return job_queue_.size();
}

void AsyncParkManager::wait_idle() {
    // Wait until queue is empty and no active jobs
    while (true) {
        {
            std::lock_guard<std::mutex> queue_lock(queue_mutex_);
            std::lock_guard<std::mutex> active_lock(active_mutex_);
            if (job_queue_.empty() && active_jobs_.empty()) break;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
}

void AsyncParkManager::worker_thread() {
    while (true) {
        ParkJob job;
        
        {
            std::unique_lock<std::mutex> lock(queue_mutex_);
            queue_cv_.wait(lock, [this] { return !job_queue_.empty() || !running_; });
            
            if (!running_) break;
            
            job = job_queue_.front();
            job_queue_.pop_front();
            
            if (job.cancelled) continue;
            
            {
                std::lock_guard<std::mutex> active_lock(active_mutex_);
                active_jobs_[job.checkpoint_id] = job;
            }
        }
        
        // Simulate parking work (in a real implementation, this would move data to L2/L3)
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
        
        // Remove from active jobs
        {
            std::lock_guard<std::mutex> active_lock(active_mutex_);
            active_jobs_.erase(job.checkpoint_id);
        }
    }
}

// CheckpointRestore implementation
CheckpointRestore::~CheckpointRestore() = default;

RestoreResult CheckpointRestore::restore(uint64_t) {
    RestoreResult result;
    result.success = false;
    result.cache_miss = false;
    
    // In a real implementation, this would load from L3 cache
    // For now, simulate a cache miss
    result.cache_miss = true;
    result.error = "checkpoint not found in L3 cache";
    
    return result;
}

void CheckpointRestore::set_restore_callback(void (*callback)(uint64_t checkpoint_id, void* data, size_t bytes)) {
    restore_callback_ = callback;
}

}  // namespace limbo