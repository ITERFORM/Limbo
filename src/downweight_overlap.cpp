// Copyright (c) 2026 ITERFORM. SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-ITERFORM-Commercial
// src/downweight_overlap.cpp — Overlap down-weight fill with gate/up projection (LSP-16).
//
// The schedule logic is real and tested against a recording fake backend; the CUDA
// stream/event calls live behind StreamFillBackend (registered by the MoE decode pipeline).
// See the header for the schedule, gating and failure semantics.
#include "limbo/downweight_overlap.hpp"

#include <atomic>
#include <memory>

namespace limbo {

namespace {

// Default: no hardware. The pipeline registers the CUDA backend when it comes up.
class NoOpStreamFillBackend : public StreamFillBackend {
public:
    bool async_fill(uint64_t, void*, const void*, size_t) override { return true; }
    uint64_t create_event(uint64_t) override { return ++counter_; }
    bool record_event(uint64_t, uint64_t) override { return true; }
    bool wait_event(uint64_t, uint64_t) override { return true; }
    void destroy_event(uint64_t) override {}

private:
    std::atomic<uint64_t> counter_{0};
};

std::mutex& slot_mutex() {
    static std::mutex m;
    return m;
}

std::unique_ptr<StreamFillBackend>& slot() {
    static std::unique_ptr<StreamFillBackend> backend;
    return backend;
}

}  // namespace

void register_stream_fill_backend(StreamFillBackend* backend) {
    std::lock_guard<std::mutex> lock(slot_mutex());
    slot() = backend ? std::unique_ptr<StreamFillBackend>(backend)
                     : std::unique_ptr<StreamFillBackend>();
}

StreamFillBackend* stream_fill_backend() {
    std::lock_guard<std::mutex> lock(slot_mutex());
    if (!slot()) slot() = std::make_unique<NoOpStreamFillBackend>();
    return slot().get();
}

DownWeightOverlap::~DownWeightOverlap() {
    std::lock_guard<std::mutex> lock(mutex_);
    if (state_.fill_event) stream_fill_backend()->destroy_event(state_.fill_event);
    if (state_.down_ready_event) stream_fill_backend()->destroy_event(state_.down_ready_event);
    state_.fill_event = 0;
    state_.down_ready_event = 0;
}

bool DownWeightOverlap::init(uint64_t main_stream, uint64_t aux_stream) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (main_stream == 0) return false;

    if (initialized_) return true;  // streams are fixed at init; re-init is a no-op

    state_.main_stream = main_stream;
    state_.aux_stream = aux_stream;
    initialized_ = true;
    return true;
}

bool DownWeightOverlap::should_use_overlap(const DownWeightConfig& config, uint64_t aux_stream) {
    if (config.rows <= 1) return false;       // need multiple rows for overlap to pay off
    if (config.planes != 2) return false;     // split fill only works with 2 planes
    if (!config.fused_slab) return false;     // only the fused gate|up|down slab supports this
    if (!config.use_aux_stream) return false; // aux stream not requested
    if (aux_stream == 0) return false;        // ...and must actually exist
    if (config.use_pdl) return false;         // PDL chain disables overlap
    if (config.cache_full) return false;      // no room to split the fill
    return true;
}

void DownWeightOverlap::fill_serialized(const FillSegment* up, int n_up,
                                        const FillSegment* down, int n_down) {
    // One-stream fallback (or mid-sequence failure recovery): both fills on the main stream,
    // in order. Correct, just no overlap.
    StreamFillBackend* backend = stream_fill_backend();
    for (int i = 0; i < n_up; ++i)
        backend->async_fill(state_.main_stream, up[i].dst, up[i].src, up[i].bytes);
    for (int i = 0; i < n_down; ++i)
        backend->async_fill(state_.main_stream, down[i].dst, down[i].src, down[i].bytes);
    state_.overlap_enabled = false;
}

bool DownWeightOverlap::split_fill(const DownWeightConfig& config, const FillSegment* up, int n_up,
                                   const FillSegment* down, int n_down) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!initialized_) return false;
    if (up == nullptr || n_up <= 0 || down == nullptr || n_down <= 0) return false;
    for (int i = 0; i < n_up; ++i)
        if (up[i].dst == nullptr || up[i].src == nullptr) return false;
    for (int i = 0; i < n_down; ++i)
        if (down[i].dst == nullptr || down[i].src == nullptr) return false;

    if (!should_use_overlap(config, state_.aux_stream)) {
        fill_serialized(up, n_up, down, n_down);
        return false;
    }

    StreamFillBackend* backend = stream_fill_backend();

    // Events are created once and re-recorded (CUDA re-record semantics): no per-fill leaks.
    if (state_.fill_event == 0) {
        state_.fill_event = backend->create_event(state_.main_stream);
        if (state_.fill_event == 0) {
            fill_serialized(up, n_up, down, n_down);
            return false;
        }
    }
    if (state_.down_ready_event == 0) {
        state_.down_ready_event = backend->create_event(state_.aux_stream);
        if (state_.down_ready_event == 0) {
            fill_serialized(up, n_up, down, n_down);
            return false;
        }
    }

    // up/w13 on the main stream; the gate/up GEMM may start as soon as this fill retires.
    for (int i = 0; i < n_up; ++i) {
        if (!backend->async_fill(state_.main_stream, up[i].dst, up[i].src, up[i].bytes)) {
            fill_serialized(up, n_up, down, n_down);
            return false;
        }
    }
    if (!backend->record_event(state_.fill_event, state_.main_stream)) {
        fill_serialized(up, n_up, down, n_down);
        return false;
    }

    // down/w2 on the aux stream, concurrently with the up-GEMM; down_ready gates the down-MoE.
    for (int i = 0; i < n_down; ++i) {
        if (!backend->async_fill(state_.aux_stream, down[i].dst, down[i].src, down[i].bytes)) {
            // aux path failed: finish the schedule serialized on main — still correct. The up fill
            // may be re-issued; plane fills are idempotent writes to the same destination.
            fill_serialized(up, n_up, down, n_down);
            return false;
        }
    }
    if (!backend->record_event(state_.down_ready_event, state_.aux_stream)) {
        // aux path failed: finish the schedule serialized on main — still correct. The up fill
        // may be re-issued; plane fills are idempotent writes to the same destination.
        fill_serialized(up, n_up, down, n_down);
        return false;
    }

    state_.overlap_enabled = true;
    return true;
}

void DownWeightOverlap::wait_for_down() {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!state_.overlap_enabled || state_.down_ready_event == 0) return;  // nothing to wait for
    stream_fill_backend()->wait_event(state_.main_stream, state_.down_ready_event);
}

bool DownWeightOverlap::is_overlap_enabled() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return state_.overlap_enabled;
}

DownWeightState DownWeightOverlap::get_state() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return state_;
}

}  // namespace limbo