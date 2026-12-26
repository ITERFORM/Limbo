// Copyright (c) 2026 ITERFORM. SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-ITERFORM-Commercial
#pragma once
// limbo/l2_cache_policy.hpp — L2 cache policy for hot metadata (LSP-20).
//
// CUDA access-policy windows pin small repeatedly-read structures (routing metadata, PLE hot rows,
// page tables) into the persisting L2 carve-out. This class owns the *policy*: the window
// registry, the per-window size cap, the total-capacity budget and LRU eviction. The hardware
// seam (cudaStreamSetAttribute with cudaAccessPropertyPersisting) is injected through
// L2WindowBackend, so the policy logic is fully testable off-GPU and the real CUDA backend is
// registered by the pipeline when it wires up (liblimbo.a is linkable without CUDA).
//
// Invariants:
// - Disabled manager: apply/remove are no-ops; policy_applied is false; backend is never touched.
// - A window never exceeds config.window_size bytes (larger structures are clamped).
// - The registry never holds more than config.num_windows windows nor more than
//   window_size * num_windows bytes total; exceeding either evicts the oldest window (LRU)
//   through the backend before the new one is registered.
// - A structure larger than the per-window cap is clamped to it with a proportionally attenuated
//   hit ratio (CUDA window semantics); size alone never rejects a structure.
// - remove_policy is idempotent: removing an unregistered structure returns false and changes
//   nothing; a successful removal calls the backend exactly once.
// - One window per stream (the access-policy window is a CUDA stream attribute): a new window on
//   an already-windowed stream replaces the old one (clear_window then set_window).
// - Every registered window sees exactly one set_window at registration and one clear_window at
//   removal, replacement or eviction.

#include <cstddef>
#include <cstdint>
#include <mutex>
#include <vector>

namespace limbo {

// L2 cache policy configuration
struct L2CachePolicyConfig {
    bool enabled = false;                // whether L2 cache policy is enabled
    size_t window_size = 1024 * 1024;    // max bytes per window
    int num_windows = 4;                 // max concurrent windows
};

// L2 cache policy result: the registry contents after the operation
struct L2CachePolicyResult {
    std::vector<void*> windows;          // registered structures, oldest first
    size_t total_size = 0;               // total bytes under policy
    bool policy_applied = false;         // whether this call registered a window
};

// Hardware seam: one access-policy window per stream. The real CUDA implementation
// (cudaStreamSetAttribute + cudaAccessPropertyPersisting/Streaming) is registered via
// register_l2_window_backend() when the pipeline wires up; the default backend is a
// documented no-op so policy bookkeeping still works in CPU-only builds.
class L2WindowBackend {
public:
    virtual ~L2WindowBackend() = default;
    // Attach a persisting window [base, base+bytes) with the given hit ratio on stream.
    virtual bool set_window(void* stream, void* base, size_t bytes, float hit_ratio) = 0;
    // Detach whatever window stream carries.
    virtual void clear_window(void* stream) = 0;
};

// Takes ownership of backend (replaces any previous one). nullptr restores the no-op default.
void register_l2_window_backend(L2WindowBackend* backend);
// The active backend; never null.
L2WindowBackend* l2_window_backend();

// L2 cache policy manager
class L2CachePolicyManager {
public:
    L2CachePolicyManager() = default;
    ~L2CachePolicyManager();

    // Initialize with configuration
    void init(const L2CachePolicyConfig& config);

    // Apply the L2 cache policy to a structure on a stream. Evicts LRU windows if the budget
    // requires it. Returns the registry state afterwards.
    L2CachePolicyResult apply_policy(void* stream, void* structure, size_t size);

    // Remove the L2 cache policy from a structure. Idempotent.
    bool remove_policy(void* stream, void* structure);

    // Check if the policy is enabled
    bool is_enabled() const;

    // Drop every registered window (backend cleared for each). Used on shutdown/reconfig.
    void clear();

private:
    struct Window {
        void* stream = nullptr;
        void* base = nullptr;
        size_t bytes = 0;
        uint64_t seq = 0;  // registration order for LRU
    };

    L2CachePolicyConfig config_;
    std::vector<Window> windows_;  // registry, ordered by seq
    uint64_t next_seq_ = 1;
    mutable std::mutex mutex_;

    void clear_locked();  // caller holds mutex_
};

}  // namespace limbo