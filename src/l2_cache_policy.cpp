// Copyright (c) 2026 ITERFORM. SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-ITERFORM-Commercial
// src/l2_cache_policy.cpp — L2 cache policy for hot metadata (LSP-20).
//
// Policy logic is real and tested; the CUDA access-policy-window calls live behind
// L2WindowBackend (registered by the pipeline at wiring time). See the header for invariants.
#include "limbo/l2_cache_policy.hpp"

#include <algorithm>
#include <memory>

namespace limbo {

namespace {

// Default: policy bookkeeping without hardware. The pipeline registers the real CUDA backend
// (cudaStreamSetAttribute + cudaAccessPropertyPersisting) when it comes up.
class NoOpL2WindowBackend : public L2WindowBackend {
public:
    bool set_window(void*, void*, size_t, float) override { return true; }
    void clear_window(void*) override {}
};

std::mutex& slot_mutex() {
    static std::mutex m;
    return m;
}

std::unique_ptr<L2WindowBackend>& slot() {
    static std::unique_ptr<L2WindowBackend> backend;
    return backend;
}

}  // namespace

void register_l2_window_backend(L2WindowBackend* backend) {
    std::lock_guard<std::mutex> lock(slot_mutex());
    slot() = backend ? std::unique_ptr<L2WindowBackend>(backend) : std::unique_ptr<L2WindowBackend>();
}

L2WindowBackend* l2_window_backend() {
    std::lock_guard<std::mutex> lock(slot_mutex());
    if (!slot()) slot() = std::make_unique<NoOpL2WindowBackend>();
    return slot().get();
}

L2CachePolicyManager::~L2CachePolicyManager() {
    try {
        clear();
    } catch (...) {
    }
}

// Caller holds mutex_.
void L2CachePolicyManager::clear_locked() {
    L2WindowBackend* backend = l2_window_backend();
    for (const auto& w : windows_) backend->clear_window(w.stream);
    windows_.clear();
}

void L2CachePolicyManager::init(const L2CachePolicyConfig& config) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (config_.enabled != config.enabled || config_.window_size != config.window_size ||
        config_.num_windows != config.num_windows) {
        clear_locked();  // reconfig: drop windows written under the old budget
    }
    config_ = config;
}

void L2CachePolicyManager::clear() {
    std::lock_guard<std::mutex> lock(mutex_);
    clear_locked();
}

bool L2CachePolicyManager::is_enabled() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return config_.enabled;
}

L2CachePolicyResult L2CachePolicyManager::apply_policy(void* stream, void* structure, size_t size) {
    std::lock_guard<std::mutex> lock(mutex_);

    L2CachePolicyResult result;
    if (!config_.enabled || stream == nullptr || structure == nullptr || size == 0 ||
        config_.num_windows <= 0 || config_.window_size == 0) {
        // Still report the registry so callers can inspect state.
        for (const auto& w : windows_) result.windows.push_back(w.base);
        for (const auto& w : windows_) result.total_size += w.bytes;
        return result;
    }

    // Clamp to the per-window cap (CUDA semantics: hitRatio spreads the persisting proportion
    // over the part of the structure the window actually covers). Clamped bytes never exceed
    // window_size, hence never the whole budget, so an oversize structure is always registerable.
    const size_t bytes = std::min(size, config_.window_size);
    size_t budget = 0;
    if (__builtin_mul_overflow(config_.window_size, static_cast<size_t>(config_.num_windows), &budget)) {
        budget = static_cast<size_t>(-1);
    }
    const float hit_ratio = size <= config_.window_size ? 1.0f
                                                        : float(config_.window_size) / float(size);

    // CUDA: the access-policy window is a stream attribute — one window per stream. A new window
    // on an already-windowed stream replaces the old one.
    auto existing = std::find_if(windows_.begin(), windows_.end(),
                                 [&](const Window& w) { return w.stream == stream; });
    if (existing != windows_.end()) {
        l2_window_backend()->clear_window(existing->stream);
        windows_.erase(existing);
    }

    // Evict LRU windows until the new one fits (count-driven; the byte check is belt-and-braces:
    // with clamping, total <= num_windows * window_size = budget always).
    auto evict_if_needed = [&]() {
        size_t total = 0;
        for (const auto& w : windows_) total += w.bytes;
        while (!windows_.empty() &&
               (windows_.size() >= size_t(config_.num_windows) || total + bytes > budget)) {
            // Oldest = lowest seq (registry is kept sorted by seq).
            auto oldest = windows_.begin();
            total -= oldest->bytes;
            l2_window_backend()->clear_window(oldest->stream);
            windows_.erase(oldest);
        }
    };
    evict_if_needed();

    if (!l2_window_backend()->set_window(stream, structure, bytes, hit_ratio)) {
        // Backend refused: registry unchanged.
        for (const auto& w : windows_) result.windows.push_back(w.base);
        for (const auto& w : windows_) result.total_size += w.bytes;
        return result;
    }

    windows_.push_back(Window{stream, structure, bytes, next_seq_++});
    result.windows.reserve(windows_.size());
    for (const auto& w : windows_) result.windows.push_back(w.base);
    for (const auto& w : windows_) result.total_size += w.bytes;
    result.policy_applied = true;
    return result;
}

bool L2CachePolicyManager::remove_policy(void* stream, void* structure) {
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = std::find_if(windows_.begin(), windows_.end(), [&](const Window& w) {
        return w.stream == stream && w.base == structure;
    });
    if (it == windows_.end()) return false;
    l2_window_backend()->clear_window(it->stream);
    windows_.erase(it);
    return true;
}

}  // namespace limbo