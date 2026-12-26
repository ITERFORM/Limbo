// Copyright (c) 2026 ITERFORM. SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-ITERFORM-Commercial
// src/cuda/elastic_kv.cpp — elastic KV heap implementation (LSP-10).
#include "limbo/cuda/elastic_kv.hpp"
#include <cuda.h>
#include <cuda_runtime.h>
#include <array>
#include <cstring>
#include <mutex>

namespace limbo::cuda {

static int current_cuda_dev() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        (void)cudaGetLastError();
        return 0;
    }
    return dev;
}

static size_t align_up(size_t n, size_t gran) {
    if (gran == 0) return n;
    return (n + gran - 1) / gran * gran;
}

bool ElasticKvHeap::vmm_supported() {
    const int dev_id = current_cuda_dev();
    if (cuInit(0) != CUDA_SUCCESS) return false;
    static std::mutex mu;
    static std::array<int, 16> cached{};  // 0 = unknown, 1 = no, 2 = yes
    if (dev_id >= 0 && dev_id < 16) {
        std::lock_guard<std::mutex> lock(mu);
        if (cached[size_t(dev_id)] != 0) return cached[size_t(dev_id)] == 2;
        CUdevice dev = 0;
        if (cuDeviceGet(&dev, dev_id) != CUDA_SUCCESS) return false;
        int attr = 0;
        const bool ok =
            cuDeviceGetAttribute(&attr, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, dev) == CUDA_SUCCESS &&
            attr != 0;
        cached[size_t(dev_id)] = ok ? 2 : 1;
        return ok;
    }
    CUdevice dev = 0;
    if (cuDeviceGet(&dev, dev_id) != CUDA_SUCCESS) return false;
    int attr = 0;
    return cuDeviceGetAttribute(&attr, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, dev) == CUDA_SUCCESS &&
           attr != 0;
}

ElasticKvHeap::ElasticKvHeap() = default;

ElasticKvHeap::~ElasticKvHeap() {
    for (auto& chunk : chunks_) {
        if (chunk.mapped && chunk.va != nullptr) {
            cuMemUnmap(reinterpret_cast<CUdeviceptr>(chunk.va), chunk.size);
        }
        if (chunk.phys_handle != 0) {
            cuMemRelease(static_cast<CUmemGenericAllocationHandle>(chunk.phys_handle));
        }
    }
    for (auto& chunk : reservoir_) {
        if (chunk.mapped && chunk.va != nullptr) {
            cuMemUnmap(reinterpret_cast<CUdeviceptr>(chunk.va), chunk.size);
        }
        if (chunk.phys_handle != 0) {
            cuMemRelease(static_cast<CUmemGenericAllocationHandle>(chunk.phys_handle));
        }
    }
    if (base_va_ != nullptr && va_reserved_ > 0) {
        cuMemAddressFree(reinterpret_cast<CUdeviceptr>(base_va_), va_reserved_);
    }
}

bool ElasticKvHeap::reserve(int max_pages) {
    if (max_pages <= 0 || kv_page_size_ == 0 || !vmm_supported()) return false;

    const int dev = current_cuda_dev();
    CUmemAllocationProp prop = {};
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.id = dev;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    size_t gran = kVmmPageSize;
    if (cuMemGetAllocationGranularity(&gran, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM) != CUDA_SUCCESS || gran == 0)
        return false;
    const size_t stride = align_up(kv_page_size_, gran);
    const size_t va_bytes = static_cast<size_t>(max_pages) * stride;

    CUresult res = cuMemAddressReserve(reinterpret_cast<CUdeviceptr*>(&base_va_), va_bytes, gran, 0, 0);
    if (res != CUDA_SUCCESS) return false;

    va_reserved_ = va_bytes;
    reserved_pages_ = max_pages;
    committed_pages_ = 0;
    reservoir_pages_ = 0;

    chunks_.resize(max_pages);
    for (int i = 0; i < max_pages; ++i) {
        chunks_[i].va = static_cast<char*>(base_va_) + static_cast<size_t>(i) * stride;
        chunks_[i].size = stride;
        chunks_[i].phys_handle = 0;
        chunks_[i].mapped = false;
        chunks_[i].committed = false;
    }

    return true;
}

int ElasticKvHeap::grow(int n_pages) {
    if (n_pages <= 0) return 0;

    const int available = reserved_pages_ - committed_pages_;
    if (available <= 0) return 0;
    const int grow_amount = (n_pages < available) ? n_pages : available;
    const int dev = current_cuda_dev();

    CUmemAccessDesc access_desc = {};
    access_desc.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    access_desc.location.id = dev;
    access_desc.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;

    int grown = 0;

    while (grown < grow_amount && !reservoir_.empty()) {
        VmmChunk chunk = reservoir_.back();
        reservoir_.pop_back();

        CUresult res = cuMemMap(reinterpret_cast<CUdeviceptr>(chunk.va), chunk.size, 0,
                                static_cast<CUmemGenericAllocationHandle>(chunk.phys_handle), 0);
        if (res != CUDA_SUCCESS) {
            reservoir_.push_back(chunk);
            break;
        }
        res = cuMemSetAccess(reinterpret_cast<CUdeviceptr>(chunk.va), chunk.size, &access_desc, 1);
        if (res != CUDA_SUCCESS) {
            cuMemUnmap(reinterpret_cast<CUdeviceptr>(chunk.va), chunk.size);
            reservoir_.push_back(chunk);
            break;
        }

        chunk.mapped = true;
        chunks_[committed_pages_ + grown] = chunk;
        ++grown;
        --reservoir_pages_;
    }

    bool trimmed_once = false;
    while (grown < grow_amount) {
        const int page_idx = committed_pages_ + grown;
        if (page_idx >= reserved_pages_) break;

        void* page_va = chunks_[page_idx].va;
        const size_t alloc_size = chunks_[page_idx].size;

        CUmemAllocationProp prop = {};
        prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
        prop.location.id = dev;
        prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;

        CUmemGenericAllocationHandle phys_handle = 0;
        CUresult res = cuMemCreate(&phys_handle, alloc_size, &prop, 0);
        if (res != CUDA_SUCCESS) {
            if (!trimmed_once && !reservoir_.empty()) {
                trimmed_once = true;
                trim();
                continue;
            }
            break;
        }

        res = cuMemMap(reinterpret_cast<CUdeviceptr>(page_va), alloc_size, 0, phys_handle, 0);
        if (res != CUDA_SUCCESS) {
            cuMemRelease(phys_handle);
            break;
        }

        res = cuMemSetAccess(reinterpret_cast<CUdeviceptr>(page_va), alloc_size, &access_desc, 1);
        if (res != CUDA_SUCCESS) {
            cuMemUnmap(reinterpret_cast<CUdeviceptr>(page_va), alloc_size);
            cuMemRelease(phys_handle);
            break;
        }

        if (cudaMemset(page_va, 0, alloc_size) != cudaSuccess) {
            (void)cudaGetLastError();
            (void)cuMemUnmap(reinterpret_cast<CUdeviceptr>(page_va), alloc_size);
            (void)cuMemRelease(phys_handle);
            break;
        }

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

    // Detach tail chunks to reservoir: unmap VA while retaining physical backing handle for fast reuse.
    while (shrunk < shrink_amount && committed_pages_ > 0) {
        const int page_idx = committed_pages_ - 1;
        VmmChunk& chunk = chunks_[page_idx];

        if (!chunk.mapped) {
            --committed_pages_;
            ++shrunk;
            continue;
        }

        // Unmap (but don't release physical handle)
        if (cuMemUnmap(reinterpret_cast<CUdeviceptr>(chunk.va), chunk.size) != CUDA_SUCCESS) {
            break;
        }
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
    for (auto& chunk : reservoir_) {
        if (chunk.mapped && chunk.va != nullptr) {
            cuMemUnmap(reinterpret_cast<CUdeviceptr>(chunk.va), chunk.size);
        }
        if (chunk.phys_handle != 0) {
            cuMemRelease(static_cast<CUmemGenericAllocationHandle>(chunk.phys_handle));
        }
    }
    reservoir_.clear();
    reservoir_pages_ = 0;
}

}  // namespace limbo::cuda