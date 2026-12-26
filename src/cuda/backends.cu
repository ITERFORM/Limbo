// Copyright (c) 2026 ITERFORM. SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-ITERFORM-Commercial
// src/cuda/backends.cu — the real CUDA backends behind the pipeline's hardware seams.
//
// Each class is a thin, total implementation of a seam interface declared in liblimbo.a; the
// policy/schedule logic that consumes them lives in the host archive and is tested there against
// recording fakes. What is here is the hardware contract:
//
//   CudaL2WindowBackend   access-policy windows via cudaStreamSetAttribute, persisting hit /
//                         streaming miss (LSP-20). One window per stream is the CUDA semantics;
//                         the policy manager's clear-then-set replacement matches it.
//   CudaStreamFillBackend plane fills are H2D cudaMemcpyAsync from host-pinned weight buffers;
//                         events are created with DisableTiming (they gate streams, never time
//                         anything) and handed over as opaque uint64 handles (LSP-16).
//   CudaGpuMemBackend     the prefix cache's GPU tier: pinned host alloc/free + synchronous
//                         D2H/H2D copies (LSP-11). Synchronous on purpose: a restore's bytes must
//                         be on the device before restore() returns; async tiers come with the
//                         stream wiring, not here.
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdlib>

#include "limbo/cuda/arch_caps.hpp"
#include "limbo/cuda/backends.hpp"
#include "limbo/downweight_overlap.hpp"
#include "limbo/l2_cache_policy.hpp"
#include "limbo/prefix_cache.hpp"

namespace limbo::cuda {
namespace {

// ---- LSP-20: access-policy windows -----------------------------------------------------------

class CudaL2WindowBackend : public L2WindowBackend {
public:
    bool set_window(void* stream, void* base, size_t bytes, float hit_ratio) override {
        if (!stream || !base || bytes == 0) return false;
        if (!DeviceCaps::current().has_l2_persist()) return false;
        cudaStreamAttrValue attr{};
        attr.accessPolicyWindow.base_ptr = base;
        attr.accessPolicyWindow.num_bytes = bytes;
        attr.accessPolicyWindow.hitRatio = std::clamp(hit_ratio, 0.0f, 1.0f);
        attr.accessPolicyWindow.hitProp = cudaAccessPropertyPersisting;
        attr.accessPolicyWindow.missProp = cudaAccessPropertyStreaming;
        if (cudaStreamSetAttribute(reinterpret_cast<cudaStream_t>(stream),
                                   cudaStreamAttributeAccessPolicyWindow, &attr) != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }
        return true;
    }

    void clear_window(void* stream) override {
        if (!stream || !DeviceCaps::current().has_l2_persist()) return;
        cudaStreamAttrValue attr{};  // zeroed: normal hit/miss, empty range
        if (cudaStreamSetAttribute(reinterpret_cast<cudaStream_t>(stream),
                                   cudaStreamAttributeAccessPolicyWindow, &attr) != cudaSuccess) {
            (void)cudaGetLastError();
        }
    }
};

// ---- LSP-16: async plane fills + events -------------------------------------------------------

class CudaStreamFillBackend : public StreamFillBackend {
public:
    bool async_fill(uint64_t stream, void* dst, const void* src, size_t bytes) override {
        if (!dst || !src || bytes == 0) return false;
        return cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice,
                               reinterpret_cast<cudaStream_t>(stream)) == cudaSuccess;
    }

    // The seam contract is create + record: the handle comes back already recorded on the stream.
    uint64_t create_event(uint64_t stream) override {
        cudaEvent_t ev = nullptr;
        if (cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) != cudaSuccess) return 0;
        if (cudaEventRecord(ev, reinterpret_cast<cudaStream_t>(stream)) != cudaSuccess) {
            (void)cudaEventDestroy(ev);
            return 0;
        }
        return reinterpret_cast<uint64_t>(ev);
    }

    bool record_event(uint64_t event, uint64_t stream) override {
        if (!event) return false;
        return cudaEventRecord(reinterpret_cast<cudaEvent_t>(event),
                               reinterpret_cast<cudaStream_t>(stream)) == cudaSuccess;
    }

    bool wait_event(uint64_t stream, uint64_t event) override {
        if (!event) return false;
        return cudaStreamWaitEvent(reinterpret_cast<cudaStream_t>(stream),
                                   reinterpret_cast<cudaEvent_t>(event), 0) == cudaSuccess;
    }

    void destroy_event(uint64_t event) override {
        if (event) (void)cudaEventDestroy(reinterpret_cast<cudaEvent_t>(event));
    }
};

// ---- LSP-11: prefix cache GPU tier -------------------------------------------------------------

class CudaGpuMemBackend : public GpuMemBackend {
public:
    bool host_alloc(void** ptr, size_t bytes) override {
        if (!ptr || bytes == 0) return false;
        return cudaHostAlloc(ptr, bytes, cudaHostAllocDefault) == cudaSuccess;
    }

    void host_free(void* ptr) override {
        if (ptr) (void)cudaFreeHost(ptr);
    }

    bool device_to_host(void* dst, const void* src, size_t bytes) override {
        if (!dst || !src || bytes == 0) return false;
        return cudaMemcpy(dst, src, bytes, cudaMemcpyDeviceToHost) == cudaSuccess;
    }

    bool host_to_device(void* dst, const void* src, size_t bytes) override {
        if (!dst || !src || bytes == 0) return false;
        return cudaMemcpy(dst, src, bytes, cudaMemcpyHostToDevice) == cudaSuccess;
    }
};

}  // namespace

bool register_pipeline_backends() {
    // The persisting L2 carve-out, once. The only window wired today is the q4e slot map (~42 KiB),
    // so the default is the smallest sane carve: 0.5 MiB keeps that window resident without
    // starving streaming traffic, whose working set is what the rest of L2 holds. LIMBO_L2_CARVE_MIB
    // overrides: a size in MiB, or "off"/"0" to disable the carve entirely (default limit 0 -- the
    // windows then behave as plain accesses, correct, just not persisting). Devices without a
    // persisting cap (pre-Ampere) get none either way.
    // Measured 2026-12-23, 4060 Ti 16 GB, Cyber-Frost q4e, 87k-tok prompt, five 16,384-tok pieces
    // per start (scripts/l2_carve_bench.sh): off 1067 tok/s, 0.5 MiB 1068 (+0.1%), 1 MiB 981
    // (-8.1%), 16 MiB 972 (-8.9%). The old l2/2 default (16 MiB here) cost ~9% of prefill.
    constexpr size_t kDefaultCarve = 512u * 1024u;
    const DeviceCaps caps = DeviceCaps::current();
    int l2_bytes = 0;
    if (cudaDeviceGetAttribute(&l2_bytes, cudaDevAttrL2CacheSize, caps.device_id) != cudaSuccess) (void)cudaGetLastError();
    const int max_persist = caps.max_persist_l2;
    size_t carve = std::min<size_t>(size_t(max_persist), kDefaultCarve);
    if (const char* e = std::getenv("LIMBO_L2_CARVE_MIB")) {
        const long mib = std::atol(e);
        carve = mib <= 0 ? 0 : std::min<size_t>(size_t(max_persist), size_t(mib) * (1024u * 1024u));
    }
    if (max_persist > 0 && l2_bytes > 0 && carve > 0) {
        if (cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, carve) != cudaSuccess)
            (void)cudaGetLastError();  // best effort: windows still work, they just may not persist
    }
    if (std::getenv("LIMBO_V") != nullptr)
        fprintf(stderr, "l2: carve %zu MiB of %d MiB (LIMBO_L2_CARVE_MIB)\n",
                carve / (1024u * 1024u), l2_bytes / (1024 * 1024));

    // Each register_* takes ownership; a failure after the first leaves the earlier ones in place,
    // so unregister everything and report false.
    register_l2_window_backend(new CudaL2WindowBackend());
    register_stream_fill_backend(new CudaStreamFillBackend());
    register_gpu_mem_backend(new CudaGpuMemBackend());
    return true;
}

void unregister_pipeline_backends() {
    register_l2_window_backend(nullptr);
    register_stream_fill_backend(nullptr);
    register_gpu_mem_backend(nullptr);
}

}  // namespace limbo::cuda