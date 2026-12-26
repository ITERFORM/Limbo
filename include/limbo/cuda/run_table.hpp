// Copyright (c) 2026 ITERFORM. SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-ITERFORM-Commercial
#pragma once
// limbo/cuda/run_table.hpp — RAII CUDA helpers for zero-allocation batched decode:
//   - PinnedRunTable<T>: pinned host ring buffer with per-slot cudaEvent_t sync (replaces
//     per-step std::vector<ops::RunState> heap allocations in rows_run_table / q4e_run_table).
//   - DeviceExpertGrouper: single-block device-side MoE expert grouper that orders (row, slot)
//     pairs by expert_id and builds groups of up to 4 rows sharing one expert weight read.

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace limbo::cuda {

// RAII move-only pinned host staging ring for async H2D uploads of small per-step tables
// (such as ops::RunState[n_layers * max_runs]). Zero heap allocations after ensure().
template <typename T, int kRingSlots = 4>
class PinnedRunTable {
public:
    PinnedRunTable() = default;
    PinnedRunTable(const PinnedRunTable&) = delete;
    PinnedRunTable& operator=(const PinnedRunTable&) = delete;

    PinnedRunTable(PinnedRunTable&& o) noexcept
        : host_(o.host_), cap_per_slot_(o.cap_per_slot_), cursor_(o.cursor_) {
        for (int i = 0; i < kRingSlots; ++i) {
            ev_[i] = o.ev_[i];
            o.ev_[i] = nullptr;
        }
        o.host_ = nullptr;
        o.cap_per_slot_ = 0;
        o.cursor_ = 0;
    }

    PinnedRunTable& operator=(PinnedRunTable&& o) noexcept {
        if (this != &o) {
            release();
            host_ = o.host_;
            cap_per_slot_ = o.cap_per_slot_;
            cursor_ = o.cursor_;
            for (int i = 0; i < kRingSlots; ++i) {
                ev_[i] = o.ev_[i];
                o.ev_[i] = nullptr;
            }
            o.host_ = nullptr;
            o.cap_per_slot_ = 0;
            o.cursor_ = 0;
        }
        return *this;
    }

    ~PinnedRunTable() { release(); }

    bool ensure(size_t count) {
        if (count == 0) return true;
        if (host_ && cap_per_slot_ >= count) return true;
        release();
        if (cudaHostAlloc(reinterpret_cast<void**>(&host_), sizeof(T) * count * size_t(kRingSlots),
                          cudaHostAllocDefault) != cudaSuccess) {
            host_ = nullptr;
            return false;
        }
        for (int i = 0; i < kRingSlots; ++i) {
            if (cudaEventCreateWithFlags(&ev_[i], cudaEventDisableTiming) != cudaSuccess) {
                release();
                return false;
            }
        }
        cap_per_slot_ = count;
        cursor_ = 0;
        return true;
    }

    // Wait for the next ring slot's prior H2D copy to finish and return its writable host pointer.
    T* acquire(size_t count) {
        if (!ensure(count)) return nullptr;
        const int slot = cursor_ % kRingSlots;
        if (cudaEventSynchronize(ev_[slot]) != cudaSuccess) return nullptr;
        return host_ + size_t(slot) * cap_per_slot_;
    }

    // Upload `count` elements from the acquired ring slot to `dst` asynchronously and record completion.
    bool upload_async(void* dst, size_t count, cudaStream_t s) {
        if (!host_ || !dst || count > cap_per_slot_) return false;
        const int slot = cursor_++ % kRingSlots;
        const T* src = host_ + size_t(slot) * cap_per_slot_;
        return cudaMemcpyAsync(dst, src, sizeof(T) * count, cudaMemcpyHostToDevice, s) == cudaSuccess &&
               cudaEventRecord(ev_[slot], s) == cudaSuccess;
    }

    void release() {
        for (int i = 0; i < kRingSlots; ++i) {
            if (ev_[i]) {
                cudaEventDestroy(ev_[i]);
                ev_[i] = nullptr;
            }
        }
        if (host_) {
            cudaFreeHost(host_);
            host_ = nullptr;
        }
        cap_per_slot_ = 0;
        cursor_ = 0;
    }

    size_t capacity() const noexcept { return cap_per_slot_; }

private:
    T* host_ = nullptr;
    size_t cap_per_slot_ = 0;
    int cursor_ = 0;
    cudaEvent_t ev_[kRingSlots] = {};
};

// Device-side MoE expert grouper for batched decode (n_pairs <= kMaxPairs).
// Produces a permutation `order[0..n_pairs-1]` sorted by `ids[slot]` so that all pairs
// routing to the same expert execute consecutively (maximizing L2 weight reuse and enabling
// grouped multi-row kernels that read each unique expert weight once per group).
class DeviceExpertGrouper {
public:
    static constexpr int kMaxPairs = 256;

    DeviceExpertGrouper() = default;
    DeviceExpertGrouper(const DeviceExpertGrouper&) = delete;
    DeviceExpertGrouper& operator=(const DeviceExpertGrouper&) = delete;

    DeviceExpertGrouper(DeviceExpertGrouper&& o) noexcept : d_order_(o.d_order_), cap_(o.cap_) {
        o.d_order_ = nullptr;
        o.cap_ = 0;
    }

    DeviceExpertGrouper& operator=(DeviceExpertGrouper&& o) noexcept {
        if (this != &o) {
            release();
            d_order_ = o.d_order_;
            cap_ = o.cap_;
            o.d_order_ = nullptr;
            o.cap_ = 0;
        }
        return *this;
    }

    ~DeviceExpertGrouper() { release(); }

    bool ensure(int max_pairs) {
        if (max_pairs <= 0) return true;
        if (d_order_ && cap_ >= max_pairs) return true;
        release();
        if (cudaMalloc(&d_order_, sizeof(int32_t) * size_t(max_pairs)) != cudaSuccess) {
            d_order_ = nullptr;
            return false;
        }
        cap_ = max_pairs;
        return true;
    }

    void release() {
        if (d_order_) {
            cudaFree(d_order_);
            d_order_ = nullptr;
        }
        cap_ = 0;
    }

    // Launch a single-block bitonic/rank sort on GPU producing d_order_[0..n_pairs-1] sorted by ids[idx].
    // Implemented in src/cuda/gemv_exp.cu.
    bool build_order(const int32_t* d_ids, int n_pairs, cudaStream_t s);

    const int32_t* order() const noexcept { return d_order_; }
    int capacity() const noexcept { return cap_; }

private:
    int32_t* d_order_ = nullptr;
    int cap_ = 0;
};

}  // namespace limbo::cuda
