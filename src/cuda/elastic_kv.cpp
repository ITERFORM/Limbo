// Copyright (c) 2026 ITERFORM. SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-ITERFORM-Commercial
// src/cuda/elastic_kv.cpp — elastic KV heap implementation (LSP-10).
#include "limbo/cuda/elastic_kv.hpp"
#include <cuda.h>
#include <cuda_runtime.h>
#include <cstring>

namespace limbo::cuda {

// Dynamic loading of VMM driver API functions
static bool vmm_supported_cached = false;
static bool vmm_checked = false;

bool ElasticKvHeap::vmm_supported() {
    if (vmm_checked) return vmm_supported_cached;
    vmm_checked = true;

    // Probe for CUDA VMM APIs via dynamic driver loading
    // cuMemCreate, cuMemMap, cuMemSetAccess, cuMemUnmap, cuMemAddressReserve
    // These are available in CUDA 11.2+ on supported GPUs (compute capability 7.0+)

    // For now, assume supported on compute capability 7.0+
    // In production, use cuDeviceGetAttribute to check compute capability
    int device = 0;
    cudaGetDevice(&device);

    int major = 0, minor = 0;
    cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device);
    cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device);

    // VMM requires compute capability 7.0+ (Volta and newer)
    vmm_supported_cached = (major >= 7);
    return vmm_supported_cached;
}

ElasticKvHeap::ElasticKvHeap() = default;

ElasticKvHeap::~ElasticKvHeap() {
    // Unmap and release all chunks
    for (auto& chunk : chunks_) {
        if (chunk.mapped && chunk.phys_handle != 0) {
            cuMemUnmap(reinterpret_cast<CUdeviceptr>(chunk.va), chunk.size);
            cuMemRelease(static_cast<CUmemGenericAllocationHandle>(chunk.phys_handle));
        }
    }

    // Release reservoir chunks
    for (auto& chunk : reservoir_) {
        if (chunk.mapped && chunk.phys_handle != 0) {
            cuMemUnmap(reinterpret_cast<CUdeviceptr>(chunk.va), chunk.size);
            cuMemRelease(static_cast<CUmemGenericAllocationHandle>(chunk.phys_handle));
        }
    }

    // Release VA reservation
    if (base_va_ != nullptr) {
        cuMemAddressFree(reinterpret_cast<CUdeviceptr>(base_va_), va_reserved_);
    }
}

bool ElasticKvHeap::reserve(int max_pages) {
    if (max_pages <= 0 || !vmm_supported()) return false;

    // Compute VA space needed: max_pages * kv_page_size
    const size_t va_bytes = static_cast<size_t>(max_pages) * kv_page_size_;

    // Reserve VA space (no physical allocation)
    CUresult res = cuMemAddressReserve(reinterpret_cast<CUdeviceptr*>(&base_va_), va_bytes, kVmmPageSize, 0, 0);
    if (res != CUDA_SUCCESS) {
        return false;
    }

    va_reserved_ = va_bytes;
    reserved_pages_ = max_pages;
    committed_pages_ = 0;
    reservoir_pages_ = 0;

    // Initialize chunk metadata (all unmapped initially)
    chunks_.resize(max_pages);
    for (int i = 0; i < max_pages; ++i) {
        chunks_[i].va = nullptr;
        chunks_[i].size = static_cast<size_t>(kv_page_size_);
        chunks_[i].phys_handle = 0;
        chunks_[i].mapped = false;
        chunks_[i].committed = false;
    }

    return true;
}

int ElasticKvHeap::grow(int n_pages) {
    if (n_pages <= 0) return 0;
    
    // Cap to available reserved pages
    const int available = reserved_pages_ - committed_pages_;
    if (available <= 0) return 0;
    const int grow_amount = (n_pages < available) ? n_pages : available;

    int grown = 0;

    // Try to acquire from reservoir first (fast path)
    while (grown < grow_amount && !reservoir_.empty()) {
        VmmChunk chunk = reservoir_.back();
        reservoir_.pop_back();

        // Map the chunk (it's already committed, just not mapped)
        CUresult res = cuMemMap(reinterpret_cast<CUdeviceptr>(chunk.va), chunk.size, 0,
                                static_cast<CUmemGenericAllocationHandle>(chunk.phys_handle), 0);
        if (res != CUDA_SUCCESS) {
            // Put it back in reservoir
            reservoir_.push_back(chunk);
            break;
        }

        // Set access
        CUdeviceptr ptr = reinterpret_cast<CUdeviceptr>(chunk.va);
        CUmemAccessDesc access_desc = {};
        cuMemSetAccess(ptr, chunk.size, &access_desc, 1);

        chunk.mapped = true;
        chunks_[committed_pages_ + grown] = chunk;
        ++grown;
        --reservoir_pages_;
    }

    // If we need more pages, create fresh physical backing
    while (grown < grow_amount) {
        const int page_idx = committed_pages_ + grown;
        if (page_idx >= reserved_pages_) break;

        // Compute VA for this page
        void* page_va = static_cast<char*>(base_va_) + page_idx * kv_page_size_;

        // Create physical memory handle
        CUmemAllocationProp prop = {};
        prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
        prop.location.id = 0;  // current device
        prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;

        // Round up to VMM page size
        size_t alloc_size = (kv_page_size_ + kVmmPageSize - 1) / kVmmPageSize * kVmmPageSize;

        CUmemGenericAllocationHandle phys_handle = 0;
        CUresult res = cuMemCreate(&phys_handle, alloc_size, &prop, 0);
        if (res != CUDA_SUCCESS) {
            // OOM: clear reservoir and retry once
            if (grown == 0 && !reservoir_.empty()) {
                trim();
                continue;  // retry
            }
            break;
        }

        // Map physical handle to VA
        res = cuMemMap(reinterpret_cast<CUdeviceptr>(page_va), alloc_size, 0, phys_handle, 0);
        if (res != CUDA_SUCCESS) {
            cuMemRelease(phys_handle);
            break;
        }

        // Set access
        CUdeviceptr ptr = reinterpret_cast<CUdeviceptr>(page_va);
        CUmemAccessDesc access_desc = {};
        cuMemSetAccess(ptr, alloc_size, &access_desc, 1);

        // Zero the page (fresh allocation)
        cudaMemset(page_va, 0, kv_page_size_);

        VmmChunk chunk;
        chunk.va = page_va;
        chunk.size = alloc_size;
        chunk.phys_handle = static_cast<uint64_t>(phys_handle);
        chunk.mapped = true;
        chunk.committed = true;

        chunks_[page_idx] = chunk;
        ++grown;
    }

    committed_pages_ += grown;
    return grown;
}

int ElasticKvHeap::shrink(int n_pages) {
    if (n_pages <= 0) return 0;
    
    // Cap to available committed pages
    const int shrink_amount = (n_pages < committed_pages_) ? n_pages : committed_pages_;

    int shrunk = 0;

    // Detach tail chunks to reservoir (don't unmap, just move to reservoir)
    while (shrunk < shrink_amount && committed_pages_ > 0) {
        const int page_idx = committed_pages_ - 1;
        VmmChunk& chunk = chunks_[page_idx];

        if (!chunk.mapped) {
            --committed_pages_;
            ++shrunk;
            continue;
        }

        // Unmap (but don't release physical handle)
        cuMemUnmap(reinterpret_cast<CUdeviceptr>(chunk.va), chunk.size);
        chunk.mapped = false;

        // Move to reservoir
        reservoir_.push_back(chunk);
        ++reservoir_pages_;

        --committed_pages_;
        ++shrunk;
    }

    return shrunk;
}

void ElasticKvHeap::trim() {
    // Unmap and release all reservoir chunks
    for (auto& chunk : reservoir_) {
        if (chunk.mapped && chunk.phys_handle != 0) {
            cuMemUnmap(reinterpret_cast<CUdeviceptr>(chunk.va), chunk.size);
            cuMemRelease(static_cast<CUmemGenericAllocationHandle>(chunk.phys_handle));
        }
    }
    reservoir_.clear();
    reservoir_pages_ = 0;
}

}  // namespace limbo::cuda