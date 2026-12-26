// Copyright (c) 2026 ITERFORM. SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-ITERFORM-Commercial
#pragma once
// limbo/cuda/swa_ring.hpp — sliding-window attention ring overlay (LSP-09).
//
// SWA layers use a bounded circular ring instead of paged KV. The ring is a fixed-size buffer
// (default 2,048 positions for Muse-Glimmer) with logical→ring mapping: ring_pos = logical_pos % ring_size.
//
// Key design points:
// - Ring buffer is per-slot, per-layer: [n_slots][n_swa_layers][ring_size][n_head_kv][hd] floats,
//   K plane and V plane adjacent inside one slot-layer allocation (see SwaRingMeta).
// - Logical→ring mapping uses modulo: ring_pos = logical_pos % ring_size.
// - Branch verification uses stash/commit: speculative branches write to stash planes,
//   accept commits stash→ring, reject discards the stash (no copying of rollback state).
// - Head dims 128 and 256 are tested layouts (Muse uses 128, Qwen4 uses 256).
// - Full-attention layers stay paged (no change); only SWA layers use the ring.
//
// Structure:
// - swa_ring_meta / swa_ring_index / swa_ring_in_window: pure geometry (device-callable).
// - SwaRingOverlay: the stateful host-side object — layout arithmetic (the single source of
//   truth shared with the kernels), per-(slot,layer) write-head tracking, and the stash/commit
//   state machine. No CUDA: host tests exercise the whole contract without a GPU.
// - The device kernels and their launch helpers live in src/cuda/swa_ring.cu; they take plane
//   base pointers computed from SwaRingOverlay's offsets.

#include <cstddef>
#include <cstdint>
#include <vector>

// The geometry helpers are called from __global__ code; annotate them for device compilation
// without dragging cuda_runtime.h into host translation units.
#ifdef __CUDACC__
#define LIMBO_HD __host__ __device__
#else
#define LIMBO_HD
#endif

namespace limbo::cuda {

// SWA ring geometry constants
constexpr int kSwaRingDefaultWindow = 2048;  // Muse-Glimmer sliding window size
constexpr int kSwaRingMaxHeadDim = 256;       // largest head dim (Qwen4)
constexpr int kSwaRingStashRows = 128;        // max rows for branch stash (speculative window)

// Per-slot, per-layer ring buffer metadata
struct SwaRingMeta {
    int ring_size = 0;           // window size (positions)
    int n_slots = 0;             // number of slots
    int n_swa_layers = 0;        // number of SWA layers
    int n_head_kv = 0;           // KV heads
    int hd = 0;                  // head dimension
    int64_t ring_bytes_per_slot_layer = 0;  // bytes of one slot's one layer's K+V ring
    int64_t stash_bytes_per_layer = 0;      // bytes of one layer's K+V stash planes
    int64_t total_ring_bytes = 0;           // total ring buffer bytes
    int64_t total_stash_bytes = 0;          // total stash bytes
};

// Compute the ring buffer size for a given configuration
inline SwaRingMeta swa_ring_meta(int ring_size, int n_slots, int n_swa_layers, int n_head_kv, int hd) {
    SwaRingMeta m;
    m.ring_size = ring_size;
    m.n_slots = n_slots;
    m.n_swa_layers = n_swa_layers;
    m.n_head_kv = n_head_kv;
    m.hd = hd;
    
    // K ring: [ring_size][n_head_kv][hd] float (or half)
    // V ring: same, adjacent
    // Total: 2 * ring_size * n_head_kv * hd * sizeof(float)
    m.ring_bytes_per_slot_layer = 2LL * ring_size * n_head_kv * hd * sizeof(float);
    
    // Stash planes: [kSwaRingStashRows][n_head_kv][hd] for K and V
    m.stash_bytes_per_layer = 2LL * kSwaRingStashRows * n_head_kv * hd * sizeof(float);
    
    m.total_ring_bytes = m.ring_bytes_per_slot_layer * n_slots * n_swa_layers;
    m.total_stash_bytes = m.stash_bytes_per_layer * n_swa_layers;
    
    return m;
}

// Logical→ring mapping: given a logical position, return the ring index
LIMBO_HD inline int swa_ring_index(int logical_pos, int ring_size) {
    // Modulo mapping; ring_size must be > 0
    int idx = logical_pos % ring_size;
    return idx < 0 ? idx + ring_size : idx;
}

// Check if a logical position is within the ring window
LIMBO_HD inline bool swa_ring_in_window(int logical_pos, int current_pos, int ring_size) {
    // Position is in window if it's within [current_pos - ring_size + 1, current_pos]
    return logical_pos >= current_pos - ring_size + 1 && logical_pos <= current_pos;
}

// Stash/commit state for branch verification
struct SwaRingStash {
    bool active = false;           // stash is active (speculative branch in progress)
    int base_pos = 0;              // logical position of stash row 0
    int n_rows = 0;                // number of rows stashed
    int commit_pos = 0;            // logical position to commit to (on accept)
};

// SwaRingOverlay — the stateful host-side ring manager.
//
// Owns nothing on the device (the allocator/backend hands out the K/V ring and stash buffers);
// it owns the layout contract, the write heads, and the stash state machine. All offsets are in
// FLOATS from the start of the respective allocation:
//
//   ring_k / ring_v: [n_slots][n_swa_layers][ring_size][n_head_kv][hd]
//     — one allocation each, slot-major, then layer, then the circular ring.
//   stash: [n_swa_layers][2 (K,V)][kSwaRingStashRows][n_head_kv][hd]
//     — linear, not circular, and one branch at a time per layer (a second stash_begin on the
//     same layer fails while one is active). Separate stash_k / stash_v allocations sized with
//     meta().total_stash_bytes are also safe because stash_plane_offset steps by K+V per layer.
//
// Indices: slot in [0, n_slots), layer in [0, n_swa_layers). Out-of-range indices are UB
// (the engine validates at construction; tests validate the arithmetic).
class SwaRingOverlay {
public:
    struct Config {
        int ring_size = kSwaRingDefaultWindow;
        int n_slots = 0;
        int n_swa_layers = 0;
        int n_head_kv = 0;
        int hd = 0;
    };

    explicit SwaRingOverlay(const Config& cfg)
        : cfg_(cfg),
          meta_(swa_ring_meta(cfg.ring_size, cfg.n_slots, cfg.n_swa_layers, cfg.n_head_kv, cfg.hd)) {
        write_pos_.assign(static_cast<size_t>(cfg.n_slots) * cfg.n_swa_layers, 0);
        stash_.assign(cfg.n_swa_layers, SwaRingStash{});
    }

    const Config& config() const { return cfg_; }
    const SwaRingMeta& meta() const { return meta_; }

    // Logical→ring mapping and window query.
    int ring_index(int logical_pos) const { return swa_ring_index(logical_pos, cfg_.ring_size); }
    bool in_window(int logical_pos, int current_pos) const {
        return swa_ring_in_window(logical_pos, current_pos, cfg_.ring_size);
    }

    // Float offset of one slot-layer's ring plane within a K (or V) ring allocation.
    // Plane = [ring_size][n_head_kv][hd] floats; K and V rings are separate allocations of
    // the same geometry, so the same offset addresses both.
    int64_t ring_plane_offset(int slot, int layer) const {
        const int64_t plane_floats =
            static_cast<int64_t>(cfg_.ring_size) * cfg_.n_head_kv * cfg_.hd;
        return (static_cast<int64_t>(slot) * cfg_.n_swa_layers + layer) * plane_floats;
    }

    // Float offset of one row (one logical position) within a K (or V) ring allocation:
    // plane offset + the circular row for logical_pos.
    int64_t ring_row_offset(int slot, int layer, int logical_pos) const {
        return ring_plane_offset(slot, layer) +
               static_cast<int64_t>(ring_index(logical_pos)) * cfg_.n_head_kv * cfg_.hd;
    }

    // Float offset of one layer's stash plane within a K (or V) stash allocation (K+V = 2 planes per layer).
    int64_t stash_plane_offset(int layer) const {
        return static_cast<int64_t>(layer) * 2 * kSwaRingStashRows * cfg_.n_head_kv * cfg_.hd;
    }
    // Float offset of one slot-layer's stash plane within a per-slot stash allocation (K+V = 2 planes per layer).
    int64_t slot_stash_offset(int slot, int layer) const {
        return (static_cast<int64_t>(slot) * cfg_.n_swa_layers + layer) * 2 * kSwaRingStashRows * cfg_.n_head_kv * cfg_.hd;
    }
    // Float offsets of one slot-layer's stash K and V planes within a per-slot stash allocation.
    // The stash travels with its slot (like the ring planes); K and V are consecutive planes.
    int64_t slot_stash_k_offset(int slot, int layer) const {
        return slot_stash_offset(slot, layer);
    }
    int64_t slot_stash_v_offset(int slot, int layer) const {
        return slot_stash_offset(slot, layer) + int64_t(kSwaRingStashRows) * cfg_.n_head_kv * cfg_.hd;
    }
    // Float offset of one layer's stash K plane within a per-slot stash allocation (slot 0's is the
    // allocation alloc_swa_ring made; the engine passes the base pointer, so the offset is from it).
    int64_t stash_k_offset(int layer) const { return stash_plane_offset(layer); }
    int64_t stash_v_offset(int layer) const {
        return stash_plane_offset(layer) + int64_t(kSwaRingStashRows) * cfg_.n_head_kv * cfg_.hd;
    }

    // ---- write-head tracking (host mirror of the device write position) ------------------
    // Positions are LOGICAL, monotonically increasing; the ring mapping happens at write time.

    int write_pos(int slot, int layer) const {
        return write_pos_[static_cast<size_t>(slot) * cfg_.n_swa_layers + layer];
    }
    void set_write_pos(int slot, int layer, int pos) {
        write_pos_[static_cast<size_t>(slot) * cfg_.n_swa_layers + layer] = pos;
    }
    // The whole write-head row [n_swa_layers] of one slot: what select_slot swaps between the
    // outgoing and the incoming slot (the overlay's own heads are the live slot's).
    const int* write_pos_row(int slot) const {
        return write_pos_.data() + static_cast<size_t>(slot) * cfg_.n_swa_layers;
    }
    void set_write_pos_row(int slot, const int* heads) {
        int* dst = write_pos_.data() + static_cast<size_t>(slot) * cfg_.n_swa_layers;
        for (int ri = 0; ri < cfg_.n_swa_layers; ++ri) dst[ri] = heads[ri];
    }
    // Advance the write head by n_rows and return the new logical position.
    int advance_write_pos(int slot, int layer, int n_rows) {
        int& p = write_pos_[static_cast<size_t>(slot) * cfg_.n_swa_layers + layer];
        p += n_rows;
        return p;
    }

    // ---- stash/commit state machine (one active branch per layer) -------------------------

    bool stash_active(int layer) const { return stash_[layer].active; }
    const SwaRingStash& stash_state(int layer) const { return stash_[layer]; }

    // Begin stashing n_rows speculative rows starting at logical base_pos. The stash rows are
    // [base_pos, base_pos + n_rows); an accept commits them back to those positions.
    // Fails if a stash is already active on this layer, or n_rows is out of (0, kSwaRingStashRows].
    bool stash_begin(int layer, int base_pos, int n_rows) {
        if (n_rows <= 0 || n_rows > kSwaRingStashRows) return false;
        SwaRingStash& s = stash_[layer];
        if (s.active) return false;
        s.active = true;
        s.base_pos = base_pos;
        s.n_rows = n_rows;
        s.commit_pos = base_pos;
        return true;
    }

    // Accept the active stash: report where the commit kernels must write and deactivate.
    // The stash planes are reusable immediately after (the commit has been launched or will be).
    bool stash_accept(int layer, int& out_commit_pos) {
        SwaRingStash& s = stash_[layer];
        if (!s.active) return false;
        out_commit_pos = s.commit_pos;
        s = SwaRingStash{};
        return true;
    }

    // Reject the active stash: rows are dropped, the ring keeps its pre-branch contents
    // (speculative writes went to the stash planes, never to the ring).
    void stash_discard(int layer) { stash_[layer] = SwaRingStash{}; }

private:
    Config cfg_;
    SwaRingMeta meta_;
    std::vector<int> write_pos_;  // [n_slots][n_swa_layers] logical write heads
    std::vector<SwaRingStash> stash_;  // [n_swa_layers]
};

}  // namespace limbo::cuda

// Device-side launch helpers, defined in src/cuda/swa_ring.cu. Each operates on ONE
// slot-layer plane: the caller passes the plane base pointer, computed from
// SwaRingOverlay::ring_plane_offset / stash_plane_offset.
#ifdef __CUDACC__
#include <cuda_runtime.h>

namespace limbo::cuda {
namespace swa_ring {

void write_k(cudaStream_t stream, float* ring_k, int ring_size, int logical_pos,
             const float* k_new, int n_head_kv, int hd);
void write_v(cudaStream_t stream, float* ring_v, int ring_size, int logical_pos,
             const float* v_new, int n_head_kv, int hd);
void read_k(cudaStream_t stream, float* k_out, const float* ring_k, int ring_size, int logical_pos,
            int n_head_kv, int hd);
void read_v(cudaStream_t stream, float* v_out, const float* ring_v, int ring_size, int logical_pos,
            int n_head_kv, int hd);
// Stash n_rows rows from k_new/v_new (one row, [n_head_kv][hd]) into the stash planes, linearly.
void stash_k(cudaStream_t stream, float* stash_k, const float* k_new, int n_rows,
             int n_head_kv, int hd);
void stash_v(cudaStream_t stream, float* stash_v, const float* v_new, int n_rows,
             int n_head_kv, int hd);
// Commit n_rows stash rows into the ring starting at logical commit_pos.
void commit_k(cudaStream_t stream, float* ring_k, int ring_size, int commit_pos,
              const float* stash_k, int n_rows, int n_head_kv, int hd);
void commit_v(cudaStream_t stream, float* ring_v, int ring_size, int commit_pos,
              const float* stash_v, int n_rows, int n_head_kv, int hd);

}  // namespace swa_ring
}  // namespace limbo::cuda
#endif