// Copyright (c) 2026 ITERFORM. SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-ITERFORM-Commercial
#pragma once
// limbo/downweight_overlap.hpp — Overlap down-weight fill with gate/up projection (LSP-16).
//
// Fetch the down-projection on the aux stream while gate/up runs; reuse current streams/events,
// one-stream fallback.
//
// The split-fill schedule is real, ordered logic:
//   overlap path : async_fill(main, up/w13) -> record(fill_event, main)
//                  -> async_fill(aux, down/w2) -> record(down_ready, aux)
//   fallback     : async_fill(main, up/w13) -> async_fill(main, down/w2)
//   wait         : wait_event(main, down_ready) so the down-MoE kernels see w2 only when ready.
// Events are created once and re-recorded (CUDA event re-record semantics), never leaked;
// the destructor destroys them. Any backend failure mid-sequence serializes the remaining work
// on the main stream — the schedule stays correct, only the overlap is lost.
//
// Hardware seam: StreamFillBackend. The real CUDA implementation (cudaMemcpyAsync/cudaStreamCreate
// + cudaEventRecord/cudaStreamWaitEvent) is registered by the MoE decode pipeline at wiring time;
// the default backend is a documented no-op so the schedule logic is testable off-GPU.
// A fill is a plane copy: src (host-pinned weight bytes) -> dst (plane-cache slot), issued on the
// given stream. The source pointer is part of the seam because a real fill backend has nothing to
// copy without it.
//
// Gating (all must hold for overlap): rows > 1, cache not full, exactly 2 planes, fused slab
// format, aux stream requested AND non-null, no PDL chain. Anything else: one-stream fallback.
// Additionally, merge-time kernels prefetch the next layer's dense weights with L2 bytes capped
// at L2/2 (that cap lives in the fusion pass, not here).

#include <cstddef>
#include <cstdint>
#include <mutex>

namespace limbo {

// Hardware seam: async plane fills and event record/wait on opaque stream handles.
class StreamFillBackend {
public:
    virtual ~StreamFillBackend() = default;
    // Copy `bytes` from src to dst on stream (async). False on failure.
    virtual bool async_fill(uint64_t stream, void* dst, const void* src, size_t bytes) = 0;
    // Create + record an event on stream; returns handle (0 on failure).
    virtual uint64_t create_event(uint64_t stream) = 0;
    // Re-record an existing event on stream (CUDA event re-record). False on failure.
    virtual bool record_event(uint64_t event, uint64_t stream) = 0;
    // Make stream wait for event. False on failure.
    virtual bool wait_event(uint64_t stream, uint64_t event) = 0;
    virtual void destroy_event(uint64_t event) = 0;
};

// Takes ownership of backend (replaces any previous one). nullptr restores the no-op default.
void register_stream_fill_backend(StreamFillBackend* backend);
// The active backend; never null.
StreamFillBackend* stream_fill_backend();

// One copy segment of a plane fill: [src, src + bytes) -> dst. A plane is one or more segments
// (the q4e up plane is gate + up: two host buffers into one contiguous slab).
struct FillSegment {
    const void* src = nullptr;
    void* dst = nullptr;
    size_t bytes = 0;
};

// Down-weight fill configuration
struct DownWeightConfig {
    int rows = 1;                   // number of rows (must be > 1 for overlap)
    int planes = 2;                 // number of planes (must be 2 for split fill)
    bool fused_slab = false;        // weights live in a fused gate|up|down slab the schedule splits
                                    // into an up plane and a down plane (donor: fused-s8tc format)
    bool use_aux_stream = true;     // use aux stream for down-weight fill
    bool use_pdl = false;           // PDL chain (disables overlap)
    bool cache_full = false;        // plane cache full (disables overlap: no room to split)
};

// Down-weight fill state
struct DownWeightState {
    uint64_t main_stream = 0;       // main stream for up/w13 fill
    uint64_t aux_stream = 0;        // aux stream for down/w2 fill (0 = none)
    uint64_t fill_event = 0;        // event after up/w13 fill (created once, re-recorded)
    uint64_t down_ready_event = 0;  // event when down/w2 is ready (created once, re-recorded)
    bool overlap_enabled = false;   // is overlap enabled?
};

// Down-weight overlap manager
class DownWeightOverlap {
public:
    DownWeightOverlap() = default;
    ~DownWeightOverlap();

    // Initialize the overlap system. main_stream must be non-zero; aux_stream may be 0
    // (then overlap is impossible and every split_fill falls back).
    bool init(uint64_t main_stream, uint64_t aux_stream);

    // Split fill: up/w13 on main stream, down/w2 on aux stream.
    // The up plane is `n_up` segments issued on the main stream, the down plane `n_down` segments
    // on the aux stream. Returns true if overlap is enabled, false if using one-stream fallback.
    bool split_fill(const DownWeightConfig& config, const FillSegment* up, int n_up,
                    const FillSegment* down, int n_down);

    // Wait for down-weight to be ready (main stream waits on the down_ready event).
    void wait_for_down();

    // Check if overlap is enabled
    bool is_overlap_enabled() const;

    // Get the current state
    DownWeightState get_state() const;

    // Check if overlap should be used for this configuration
    static bool should_use_overlap(const DownWeightConfig& config, uint64_t aux_stream);

private:
    // Issue the whole schedule on one stream (fallback / failure recovery).
    void fill_serialized(const FillSegment* up, int n_up, const FillSegment* down, int n_down);

    DownWeightState state_;
    bool initialized_ = false;
    mutable std::mutex mutex_;
};

}  // namespace limbo