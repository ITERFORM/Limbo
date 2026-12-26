// Copyright (c) 2026 ITERFORM. SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-ITERFORM-Commercial
#pragma once
// limbo/cuda/elastic_kv.hpp — elastic KV pages via CUDA VMM (LSP-10).
//
// Reserve VA for max planned KV plane; commit physical backing per page allocation;
// unmap/decommit on eviction; graph-visible addresses stable; grow/shrink/regrow convergent.
//
// Key design:
// - cuMemAddressReserve: reserve VA space for max pages (no physical allocation)
// - cuMemCreate: create physical memory handle for a chunk of pages
// - cuMemMap: map physical handle to reserved VA
// - cuMemSetAccess: set read/write access to mapped VA
// - cuMemUnmap + cuMemRelease: unmap and release physical backing on eviction
// - Graph-visible addresses stable: VA doesn't change when physical backing is remapped
// - Grow: try warm chunks first (reservoir), fall back to fresh cuMemCreate
// - Shrink: detach tail chunks to reservoir (not unmapped) for fast re-acquire
// - Failed grow: leaves previous page table valid (no partial state)

#include <cstddef>
#include <cstdint>
#include <vector>

namespace limbo::cuda {

// CUDA VMM page size (2 MiB on most architectures, query with cuCtxGetDevAttr)
constexpr int64_t kVmmPageSize = 2LL * 1024 * 1024;  // 2 MiB
constexpr int kVmmGrowStepPages = 512;  // default grow step (donor: grow_step_pages = 512)
constexpr int kVmmMaxChunks = 4096;     // max chunks to track

// Per-chunk physical backing metadata
struct VmmChunk {
    void* va = nullptr;              // virtual address (reserved, may not be mapped)
    size_t size = 0;                 // chunk size in bytes (multiple of kVmmPageSize)
    uint64_t phys_handle = 0;        // physical memory handle (0 = not mapped)
    bool mapped = false;             // true if physical backing is mapped
    bool committed = false;          // true if physical backing is allocated (for reservoir)
};

// Elastic KV heap: manages a VMM address space with reserve/grow/shrink/trim
class ElasticKvHeap {
public:
    ElasticKvHeap();
    ~ElasticKvHeap();

    // Check if VMM is supported on this device
    static bool vmm_supported();

    // Reserve VA space for max_pages pages (no physical allocation yet)
    // Returns true on success
    bool reserve(int max_pages);

    // Grow: commit physical backing for n_pages pages
    // Returns number of pages successfully grown, or 0 on failure
    int grow(int n_pages);

    // Shrink: unmap n_pages from the tail and retain physical handles in the reservoir for fast reuse
    // Returns number of pages successfully shrunk
    int shrink(int n_pages);

    // Trim: release physical handles held in the reservoir (free physical memory)
    void trim();

    // Get the VA base address (for kernels to read)
    void* base() const { return base_va_; }

    // Get committed page count
    int committed_pages() const { return committed_pages_; }

    // Get reserved page count
    int reserved_pages() const { return reserved_pages_; }

    // Get reservoir page count (unmapped VA, physical handle retained)
    int reservoir_pages() const { return reservoir_pages_; }

    // Get total bytes committed (for planner)
    int64_t committed_bytes() const { return committed_pages_ * kv_page_size_; }

    // Set the KV page size (bytes per page, e.g., 256 * n_head_kv * hd * 2 for F16)
    void set_page_size(int64_t bytes) { kv_page_size_ = bytes; }

    // Get the KV page size
    int64_t page_size() const { return kv_page_size_; }

private:
    void* base_va_ = nullptr;           // reserved VA base
    size_t va_reserved_ = 0;            // total VA reserved in bytes
    int reserved_pages_ = 0;            // total pages reserved
    int committed_pages_ = 0;           // pages with physical backing mapped
    int reservoir_pages_ = 0;           // pages unmapped with physical backing retained
    int64_t kv_page_size_ = 0;          // bytes per KV page

    std::vector<VmmChunk> chunks_;      // chunk metadata
    std::vector<VmmChunk> reservoir_;   // detached chunks (for fast re-acquire)
};

}  // namespace limbo::cuda