// Copyright (c) 2026 ITERFORM. SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-ITERFORM-Commercial
#pragma once
// limbo/cuda/ownership.hpp — move-only RAII owners for CUDA resources.
//
// Every CUDA resource (device memory, pinned host memory, streams, events, graph executions) is
// owned by exactly one object at a time. Copies are deleted; moves transfer ownership. A resource
// is released when its owner is destroyed, moved from, or explicitly released.
//
// AllocationTransaction stages a set of temporary allocations, validates them, then either
// commits (releases the replaced buffers and transfers ownership of the temporaries to the
// caller) or rolls back (releases every temporary, leaving the old configuration intact).
// A failed operation can never leave a temporary allocation behind.

#include <cuda_runtime.h>

#include <cstddef>
#include <type_traits>
#include <utility>
#include <vector>

namespace limbo::cuda {

// ---------------------------------------------------------------------------
// DeviceBuffer<T>: move-only owner of cudaMalloc'd device memory.
// ---------------------------------------------------------------------------
template <typename T>
class DeviceBuffer {
public:
    DeviceBuffer() = default;

    explicit DeviceBuffer(std::size_t n) { alloc(n); }

    ~DeviceBuffer() { release(); }

    // Move-only.
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;

    DeviceBuffer(DeviceBuffer&& o) noexcept : ptr_(o.ptr_), n_(o.n_) {
        o.ptr_ = nullptr;
        o.n_ = 0;
    }

    DeviceBuffer& operator=(DeviceBuffer&& o) noexcept {
        if (this != &o) {
            release();
            ptr_ = o.ptr_;
            n_ = o.n_;
            o.ptr_ = nullptr;
            o.n_ = 0;
        }
        return *this;
    }

    // Allocate (or re-allocate) n elements. Returns true on success.
    bool alloc(std::size_t n) {
        release();
        if (n == 0) return true;
        if (n > static_cast<std::size_t>(-1) / sizeof(T)) return false;
        if (cudaMalloc(reinterpret_cast<void**>(&ptr_), n * sizeof(T)) != cudaSuccess) {
            ptr_ = nullptr;
            n_ = 0;
            return false;
        }
        n_ = n;
        return true;
    }

    // Release ownership and free the device memory.
    void release() {
        if (ptr_) {
            cudaFree(ptr_);
            ptr_ = nullptr;
        }
        n_ = 0;
    }

    // Give up ownership without freeing: the caller becomes responsible for ptr_.
    T* promote() noexcept {
        T* p = ptr_;
        ptr_ = nullptr;
        n_ = 0;
        return p;
    }

    T* get() const noexcept { return ptr_; }
    T* operator->() const noexcept { return ptr_; }
    T& operator*() const noexcept { return *ptr_; }
    std::size_t size() const noexcept { return n_; }
    explicit operator bool() const noexcept { return ptr_ != nullptr || n_ == 0; }

private:
    T* ptr_ = nullptr;
    std::size_t n_ = 0;
};

// ---------------------------------------------------------------------------
// MappedHostBuffer<T>: move-only owner of pinned host memory mapped into the device address space.
// ---------------------------------------------------------------------------
template <typename T>
class MappedHostBuffer {
public:
    MappedHostBuffer() = default;

    explicit MappedHostBuffer(std::size_t n) { alloc(n); }

    ~MappedHostBuffer() { release(); }

    // Move-only.
    MappedHostBuffer(const MappedHostBuffer&) = delete;
    MappedHostBuffer& operator=(const MappedHostBuffer&) = delete;

    MappedHostBuffer(MappedHostBuffer&& o) noexcept
        : host_(o.host_), dev_(o.dev_), n_(o.n_) {
        o.host_ = nullptr;
        o.dev_ = nullptr;
        o.n_ = 0;
    }

    MappedHostBuffer& operator=(MappedHostBuffer&& o) noexcept {
        if (this != &o) {
            release();
            host_ = o.host_;
            dev_ = o.dev_;
            n_ = o.n_;
            o.host_ = nullptr;
            o.dev_ = nullptr;
            o.n_ = 0;
        }
        return *this;
    }

    // Allocate (or re-allocate) n elements of pinned, device-mapped host memory.
    bool alloc(std::size_t n) {
        release();
        n_ = n;
        if (n == 0) return true;
        if (cudaHostAlloc(reinterpret_cast<void**>(&host_), n * sizeof(T), cudaHostAllocMapped) != cudaSuccess) {
            n_ = 0;
            return false;
        }
        if (cudaHostGetDevicePointer(reinterpret_cast<void**>(&dev_), host_, 0) != cudaSuccess) {
            cudaFreeHost(host_);
            host_ = nullptr;
            n_ = 0;
            return false;
        }
        return true;
    }

    // Release ownership and free the pinned host memory.
    void release() {
        if (host_) {
            cudaFreeHost(host_);
            host_ = nullptr;
            dev_ = nullptr;
        }
        n_ = 0;
    }

    // Give up ownership without freeing.
    T* promote_host() noexcept {
        T* p = host_;
        host_ = nullptr;
        dev_ = nullptr;
        n_ = 0;
        return p;
    }

    T* host_ptr() const noexcept { return host_; }
    T* device_ptr() const noexcept { return dev_; }
    std::size_t size() const noexcept { return n_; }
    explicit operator bool() const noexcept { return host_ != nullptr || n_ == 0; }

private:
    T* host_ = nullptr;
    T* dev_ = nullptr;
    std::size_t n_ = 0;
};

// ---------------------------------------------------------------------------
// CudaStream: move-only owner of a CUDA stream.
// ---------------------------------------------------------------------------
class CudaStream {
public:
    explicit CudaStream(unsigned int flags = cudaStreamNonBlocking) { create(flags); }

    ~CudaStream() { release(); }

    // Move-only.
    CudaStream(const CudaStream&) = delete;
    CudaStream& operator=(const CudaStream&) = delete;

    CudaStream(CudaStream&& o) noexcept : s_(o.s_) { o.s_ = nullptr; }

    CudaStream& operator=(CudaStream&& o) noexcept {
        if (this != &o) {
            release();
            s_ = o.s_;
            o.s_ = nullptr;
        }
        return *this;
    }

    bool create(unsigned int flags = cudaStreamNonBlocking) {
        release();
        return cudaStreamCreateWithFlags(&s_, flags) == cudaSuccess;
    }

    void release() {
        if (s_) {
            cudaStreamDestroy(s_);
            s_ = nullptr;
        }
    }

    // Give up ownership without destroying.
    cudaStream_t promote() noexcept {
        cudaStream_t p = s_;
        s_ = nullptr;
        return p;
    }

    cudaStream_t get() const noexcept { return s_; }
    explicit operator cudaStream_t() const noexcept { return s_; }
    explicit operator bool() const noexcept { return s_ != nullptr; }

private:
    cudaStream_t s_ = nullptr;
};

// ---------------------------------------------------------------------------
// CudaEvent: move-only owner of a CUDA event.
// ---------------------------------------------------------------------------
class CudaEvent {
public:
    explicit CudaEvent(unsigned int flags = 0) { create(flags); }

    ~CudaEvent() { release(); }

    // Move-only.
    CudaEvent(const CudaEvent&) = delete;
    CudaEvent& operator=(const CudaEvent&) = delete;

    CudaEvent(CudaEvent&& o) noexcept : e_(o.e_) { o.e_ = nullptr; }

    CudaEvent& operator=(CudaEvent&& o) noexcept {
        if (this != &o) {
            release();
            e_ = o.e_;
            o.e_ = nullptr;
        }
        return *this;
    }

    bool create(unsigned int flags = 0) {
        release();
        return cudaEventCreateWithFlags(&e_, flags) == cudaSuccess;
    }

    void release() {
        if (e_) {
            cudaEventDestroy(e_);
            e_ = nullptr;
        }
    }

    // Give up ownership without destroying.
    cudaEvent_t promote() noexcept {
        cudaEvent_t p = e_;
        e_ = nullptr;
        return p;
    }

    cudaEvent_t get() const noexcept { return e_; }
    explicit operator cudaEvent_t() const noexcept { return e_; }
    explicit operator bool() const noexcept { return e_ != nullptr; }

    bool record(cudaStream_t stream = nullptr) const noexcept {
        return cudaEventRecord(e_, stream) == cudaSuccess;
    }

    bool synchronize() const noexcept { return cudaEventSynchronize(e_) == cudaSuccess; }

private:
    cudaEvent_t e_ = nullptr;
};

// ---------------------------------------------------------------------------
// CudaGraphExec: move-only owner of an instantiated CUDA graph execution.
// ---------------------------------------------------------------------------
class CudaGraphExec {
public:
    CudaGraphExec() = default;

    explicit CudaGraphExec(cudaGraph_t graph, unsigned long long flags = 0) { instantiate(graph, flags); }

    ~CudaGraphExec() { release(); }

    // Move-only.
    CudaGraphExec(const CudaGraphExec&) = delete;
    CudaGraphExec& operator=(const CudaGraphExec&) = delete;

    CudaGraphExec(CudaGraphExec&& o) noexcept : g_(o.g_) { o.g_ = nullptr; }

    CudaGraphExec& operator=(CudaGraphExec&& o) noexcept {
        if (this != &o) {
            release();
            g_ = o.g_;
            o.g_ = nullptr;
        }
        return *this;
    }

    bool instantiate(cudaGraph_t graph, unsigned long long flags = 0) {
        release();
        return cudaGraphInstantiate(&g_, graph, flags) == cudaSuccess;
    }

    void release() {
        if (g_) {
            cudaGraphExecDestroy(g_);
            g_ = nullptr;
        }
    }

    // Give up ownership without destroying.
    cudaGraphExec_t promote() noexcept {
        cudaGraphExec_t p = g_;
        g_ = nullptr;
        return p;
    }

    cudaGraphExec_t get() const noexcept { return g_; }
    explicit operator cudaGraphExec_t() const noexcept { return g_; }
    explicit operator bool() const noexcept { return g_ != nullptr; }

    bool launch(cudaStream_t stream) const noexcept { return cudaGraphLaunch(g_, stream) == cudaSuccess; }

private:
    cudaGraphExec_t g_ = nullptr;
};

// ---------------------------------------------------------------------------
// AllocationTransaction: stage, validate, commit-or-rollback.
//
// Tracks temporary device and pinned-host allocations. On commit(), releases the replaced
// (old) buffers and transfers ownership of the temporaries to the caller (who must free them).
// On rollback() — or destruction without commit() — releases every temporary, leaving the
// old configuration intact.
//
// Usage:
//   AllocationTransaction txn;
//   void* new_planes = txn.track_device(n_planes * sizeof(Plane));
//   if (!txn.valid()) return false;          // allocation failed -> rollback on scope exit
//   // ... initialize new_planes ...
//   txn.replace(old_planes);                  // schedule old for release on commit
//   txn.commit();                             // old released; new_planes is caller-owned
// ---------------------------------------------------------------------------
class AllocationTransaction {
public:
    AllocationTransaction() = default;

    // A pending resource release: pointer + deleter + whether it's host (cudaFreeHost) or device (cudaFree).
    struct PendingRelease {
        void* ptr;
        cudaError_t (*del)(void*);
        bool is_host;  // true = cudaFreeHost, false = cudaFree
    };

    // Move-only.
    AllocationTransaction(const AllocationTransaction&) = delete;
    AllocationTransaction& operator=(const AllocationTransaction&) = delete;

    AllocationTransaction(AllocationTransaction&& o) noexcept
        : valid_(o.valid_), committed_(o.committed_), temp_(std::move(o.temp_)), replaced_(std::move(o.replaced_)) {
        o.committed_ = true;
        o.valid_ = true;
    }

    AllocationTransaction& operator=(AllocationTransaction&& o) noexcept {
        if (this != &o) {
            rollback();
            valid_ = o.valid_;
            committed_ = o.committed_;
            temp_ = std::move(o.temp_);
            replaced_ = std::move(o.replaced_);
            o.committed_ = true;
            o.valid_ = true;
        }
        return *this;
    }

    // Destructor rolls back if not committed.
    ~AllocationTransaction() { rollback(); }

    // Allocate temporary device memory. Returns the pointer, or nullptr on failure.
    // On rollback: freed. On commit: caller is responsible.
    void* track_device(std::size_t bytes) {
        void* p = nullptr;
        if (bytes == 0 || cudaMalloc(&p, bytes) != cudaSuccess) {
            valid_ = false;
            return nullptr;
        }
        temp_.push_back(PendingRelease{p, &cudaFree, false});
        return p;
    }

    // Allocate temporary pinned host memory (device-mapped). Returns {host, device} pair.
    // On rollback: freed. On commit: caller is responsible for the host pointer.
    void* track_mapped_host(std::size_t bytes, void** device_out) {
        void* host = nullptr;
        if (bytes == 0 || cudaHostAlloc(&host, bytes, cudaHostAllocMapped) != cudaSuccess) {
            valid_ = false;
            if (device_out) *device_out = nullptr;
            return nullptr;
        }
        void* dev = nullptr;
        if (cudaHostGetDevicePointer(&dev, host, 0) != cudaSuccess) {
            cudaFreeHost(host);
            valid_ = false;
            if (device_out) *device_out = nullptr;
            return nullptr;
        }
        if (device_out) *device_out = dev;
        temp_.push_back(PendingRelease{host, &cudaFreeHost, true});
        return host;
    }

    // Schedule a device pointer for release on commit (the "old" buffer being replaced).
    void replace_device(void* old) {
        if (old) replaced_.push_back(PendingRelease{old, &cudaFree, false});
    }

    // Schedule a pinned host pointer for release on commit.
    void replace_host(void* old) {
        if (old) replaced_.push_back(PendingRelease{old, &cudaFreeHost, true});
    }

    // Check if all tracked allocations succeeded.
    bool valid() const noexcept { return valid_; }

    // Commit: release all replaced (old) buffers. Temporaries are transferred to the caller
    // (the transaction will NOT free them). Use promoted() to retrieve the pointers.
    void commit() {
        if (committed_) return;
        for (const auto& r : replaced_) r.del(r.ptr);
        replaced_.clear();
        // Temporaries: intentionally NOT freed. The caller owns them now.
        promoted_ = std::move(temp_);
        committed_ = true;
    }

    // Rollback: release all temporary allocations. Old buffers are kept.
    void rollback() {
        if (committed_) return;
        for (const auto& t : temp_) t.del(t.ptr);
        temp_.clear();
        replaced_.clear();
    }

    // After commit(), retrieve the promoted (caller-owned) temporary pointers.
    const std::vector<PendingRelease>& promoted() const noexcept { return promoted_; }

private:
    bool valid_ = true;
    bool committed_ = false;
    std::vector<PendingRelease> temp_;
    std::vector<PendingRelease> replaced_;
    std::vector<PendingRelease> promoted_;
};

}  // namespace limbo::cuda