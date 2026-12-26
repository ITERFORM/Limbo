// Copyright (c) 2026 ITERFORM. SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-ITERFORM-Commercial
#pragma once
// limbo/cuda/arch_caps.hpp — single source of truth for CUDA device capabilities (GTX 10 to RTX 50).
//
// Centralizes compute capability, hardware feature detection (including GTX 16 TU116/TU117 which share
// sm_75 with RTX 20 but physically lack Tensor Cores), per-device caching for mixed-arch multi-GPU hosts,
// and per-device dynamic shared memory configuration.

#include <array>
#include <cctype>
#include <cstddef>
#include <cstring>
#include <mutex>

#ifndef LIMBO_ARCH_CAPS_HOST_ONLY
#include <cuda_runtime.h>
#endif

namespace limbo::cuda {

constexpr int kMaxTrackedDevices = 16;
constexpr int kDefaultBlockSmemBytes = 49152;  // 48 KiB default dynamic shared memory limit

// Immutable snapshot of one CUDA device's architectural capabilities.
struct DeviceCaps {
    int device_id = 0;
    int major = 0;
    int minor = 0;
    int max_smem_optin = kDefaultBlockSmemBytes;
    int max_persist_l2 = 0;
    int sm_count = 0;
    bool has_tensor_cores = false;
    bool valid = false;

    int sm() const { return major * 10 + minor; }
    bool has_native_dp4a() const { return sm() >= 61; }
    bool has_fp16_tc() const { return has_tensor_cores && major >= 7; }
    bool has_bf16_tc() const { return has_tensor_cores && major >= 8; }
    bool has_cp_async() const { return major >= 8; }
    bool has_l2_persist() const { return max_persist_l2 > 0; }
    bool ptx_mma_is_safe() const { return has_tensor_cores || sm() < 75; }
    bool can_fit_smem(size_t bytes) const { return bytes <= static_cast<size_t>(max_smem_optin); }

    // Turing consumer GTX 16xx (TU116/TU117) report compute capability 7.5 like RTX 20,
    // but have zero physical Tensor Cores. Case-insensitive match avoids false positives.
    static bool is_turing_no_tc_name(const char* name) {
        if (!name || !*name) return false;
        auto ci_contains = [](const char* hay, const char* needle) {
            const size_t nlen = std::strlen(needle);
            for (const char* p = hay; *p; ++p) {
                size_t i = 0;
                while (i < nlen && p[i] &&
                       std::tolower(static_cast<unsigned char>(p[i])) ==
                           std::tolower(static_cast<unsigned char>(needle[i]))) {
                    ++i;
                }
                if (i == nlen) return true;
            }
            return false;
        };
        return ci_contains(name, "gtx 16") || ci_contains(name, "tu116") || ci_contains(name, "tu117");
    }

    // Pure constructor usable from host unit tests without a CUDA runtime.
    static DeviceCaps from_raw(int dev, int maj, int min, int smem_optin, int persist_l2, int sms, const char* name) {
        DeviceCaps c;
        c.device_id = dev;
        c.major = maj;
        c.minor = min;
        c.max_smem_optin = smem_optin > 0 ? smem_optin : kDefaultBlockSmemBytes;
        c.max_persist_l2 = persist_l2 > 0 ? persist_l2 : 0;
        c.sm_count = sms > 0 ? sms : 0;
        if (maj >= 8) {
            c.has_tensor_cores = true;
        } else if (maj == 7 && min == 0) {
            c.has_tensor_cores = true;  // Volta (V100)
        } else if (maj == 7 && min == 5) {
            c.has_tensor_cores = !is_turing_no_tc_name(name);  // RTX 20/Titan/Quadro vs GTX 16
        } else {
            c.has_tensor_cores = false;  // Pascal and older
        }
        c.valid = maj > 0;
        return c;
    }

#ifndef LIMBO_ARCH_CAPS_HOST_ONLY
    static DeviceCaps query_device(int dev) {
        int maj = 0, min = 0, smem = kDefaultBlockSmemBytes, persist = 0, sms = 0;
        if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess) {
            (void)cudaGetLastError();
            return DeviceCaps{};
        }
        if (cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess) (void)cudaGetLastError();
        if (cudaDeviceGetAttribute(&smem, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) != cudaSuccess) {
            (void)cudaGetLastError();
            smem = kDefaultBlockSmemBytes;
        }
        if (cudaDeviceGetAttribute(&persist, cudaDevAttrMaxPersistingL2CacheSize, dev) != cudaSuccess) {
            (void)cudaGetLastError();
            persist = 0;
        }
        if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess) {
            (void)cudaGetLastError();
            sms = 0;
        }
        cudaDeviceProp prop{};
        const char* name = "";
        if (cudaGetDeviceProperties(&prop, dev) == cudaSuccess) {
            name = prop.name;
        } else {
            (void)cudaGetLastError();
        }
        return from_raw(dev, maj, min, smem, persist, sms, name);
    }

    static DeviceCaps for_device(int dev) {
        if (dev < 0 || dev >= kMaxTrackedDevices) return query_device(dev);
        static std::mutex mu;
        static std::array<DeviceCaps, kMaxTrackedDevices> cache{};
        std::lock_guard<std::mutex> lock(mu);
        if (!cache[size_t(dev)].valid) cache[size_t(dev)] = query_device(dev);
        return cache[size_t(dev)];
    }

    static int current_device_id() {
        int dev = 0;
        if (cudaGetDevice(&dev) != cudaSuccess) {
            (void)cudaGetLastError();
            return 0;
        }
        return dev;
    }

    static DeviceCaps current() { return for_device(current_device_id()); }
#endif
};

#ifndef LIMBO_ARCH_CAPS_HOST_ONLY
// Per-device dynamic shared memory configuration cache.
// Replaces single-device `static int configured` / `static size_t set` flags that break on
// mixed-arch multi-GPU systems and leak sticky CUDA errors on failure.
class KernelSmemCache {
public:
    KernelSmemCache() {
        configured_bytes_.fill(0);
        failed_.fill(false);
    }

    template <typename KernelFn>
    bool ensure(KernelFn fn, size_t bytes, int dev = -1) {
        if (dev < 0) dev = DeviceCaps::current_device_id();
        if (bytes <= kDefaultBlockSmemBytes) return true;
        if (dev >= 0 && dev < kMaxTrackedDevices) {
            std::lock_guard<std::mutex> lock(mu_);
            if (configured_bytes_[size_t(dev)] >= bytes) return true;
            if (failed_[size_t(dev)] && failed_bytes_[size_t(dev)] <= bytes) return false;
            const DeviceCaps caps = DeviceCaps::for_device(dev);
            if (!caps.can_fit_smem(bytes)) {
                failed_[size_t(dev)] = true;
                failed_bytes_[size_t(dev)] = bytes;
                return false;
            }
            if (cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(bytes)) != cudaSuccess) {
                (void)cudaGetLastError();
                failed_[size_t(dev)] = true;
                failed_bytes_[size_t(dev)] = bytes;
                return false;
            }
            configured_bytes_[size_t(dev)] = bytes;
            return true;
        }
        const DeviceCaps caps = DeviceCaps::for_device(dev);
        if (!caps.can_fit_smem(bytes)) return false;
        if (cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(bytes)) != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }
        return true;
    }

private:
    std::mutex mu_;
    std::array<size_t, kMaxTrackedDevices> configured_bytes_{};
    std::array<size_t, kMaxTrackedDevices> failed_bytes_{};
    std::array<bool, kMaxTrackedDevices> failed_{};
};

// Per-device boolean/int slot helper for kernel dispatch caches (e.g., attn_warps).
template <typename T>
class PerDeviceSlot {
public:
    explicit PerDeviceSlot(T init = T{}) : init_(init) { vals_.fill(init); }

    T get(int dev = -1) const {
        if (dev < 0) dev = DeviceCaps::current_device_id();
        if (dev < 0 || dev >= kMaxTrackedDevices) return init_;
        std::lock_guard<std::mutex> lock(mu_);
        return vals_[size_t(dev)];
    }

    void set(T v, int dev = -1) {
        if (dev < 0) dev = DeviceCaps::current_device_id();
        if (dev < 0 || dev >= kMaxTrackedDevices) return;
        std::lock_guard<std::mutex> lock(mu_);
        vals_[size_t(dev)] = v;
    }

private:
    T init_;
    mutable std::mutex mu_;
    std::array<T, kMaxTrackedDevices> vals_{};
};
#endif

}  // namespace limbo::cuda
