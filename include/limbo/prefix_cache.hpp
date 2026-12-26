// Copyright (c) 2026 ITERFORM. SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-ITERFORM-Commercial
#pragma once
// limbo/prefix_cache.hpp — L2/L3 prefix persistence (LSP-11).
//
// L1 GPU pages/checkpoints; L2 pinned host pages + recurrent snapshots;
// L3 versioned NVMe blobs, optionally mmap-restored.
//
// Fingerprint: model bytes/revision, tokenizer/vocab, arch config, KV format, RoPE settings,
// adapter/edit state, vision inputs, cache schema. Store only complete committed prefixes;
// transactional writes with checksums + atomic rename; async restore while queued;
// mismatch/corruption -> cold prefill. Explicit prewarm for Ariadne's system prompt + tool schemas.
//
// Key design:
// - Prefix fingerprint: hash of model revision, tokenizer, arch config, KV format, RoPE, adapters, vision, schema
// - L2: pinned host memory pool (a cache, not the authority: eviction just frees the pinned
//   buffer — the data is still in L3), byte capacity + LRU eviction by insertion order
// - L3: NVMe blobs with a chunked 64-bit checksum, transactional writes (temp -> atomic rename)
// - GPU memory access goes through the GpuMemBackend seam (pinned alloc/free, D2H, H2D); the
//   default backend is documented host-only behavior (aligned alloc + memcpy) and the real CUDA
//   implementation is registered by the pipeline at wiring time. liblimbo.a is CUDA-free.
// - Async restore: a worker thread drains a queue of {fingerprint, device buffer} requests via
//   std::promise; the sync restore() path stays and is what the worker runs
// - Mismatch/corruption -> cold prefill (don't crash, don't use partial data)
// - Explicit prewarm: pull a known prefix into L2 (never touches the device buffer)

#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <future>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace limbo {

// Prefix fingerprint: identifies a KV prefix uniquely
struct PrefixFingerprint {
    std::string model_revision;      // model bytes hash or revision
    std::string tokenizer_version;   // tokenizer/vocab version
    std::string arch_config_hash;    // architecture config hash
    std::string kv_format;           // KV format (F16, Q8, Q4, Limbus)
    std::string rope_settings_hash;  // RoPE settings hash
    std::string adapter_state_hash;  // adapter/edit state hash
    std::string vision_inputs_hash;  // vision inputs hash
    std::string cache_schema_version; // cache schema version

    // Compute a single hash from all fields
    uint64_t hash() const;

    // Equality check
    bool matches(const PrefixFingerprint& other) const;
};

// Prefix metadata: describes a stored prefix
struct PrefixMetadata {
    uint64_t prefix_hash = 0;        // fingerprint hash
    size_t num_tokens = 0;           // number of tokens in prefix
    size_t num_layers = 0;           // number of layers
    size_t bytes_per_layer = 0;      // bytes per layer (K + V)
    std::string l3_path;             // L3 blob path (if persisted)
    bool is_complete = false;        // true if prefix is complete and committed
    uint64_t checksum = 0;           // checksum for integrity
};

// GPU memory seam: everything the prefix cache needs from the device side (pinned host
// allocation, D2H, H2D). The real CUDA implementation (cudaHostAlloc / cudaMemcpy) is registered
// via register_gpu_mem_backend() when the pipeline wires up; the default backend is a documented
// host-only behavior (4096-aligned allocation + memcpy) so the hierarchy logic is fully testable
// off-GPU and liblimbo.a links without CUDA.
class GpuMemBackend {
public:
    virtual ~GpuMemBackend() = default;
    // Allocate `bytes` of pinned host memory (4096-aligned). False on failure; *ptr untouched-ish.
    virtual bool host_alloc(void** ptr, size_t bytes) = 0;
    // Release memory previously returned by host_alloc().
    virtual void host_free(void* ptr) = 0;
    // Copy `bytes` from device KV cache memory into pinned host memory.
    virtual bool device_to_host(void* dst, const void* src, size_t bytes) = 0;
    // Copy `bytes` from pinned host memory into device KV cache memory.
    virtual bool host_to_device(void* dst, const void* src, size_t bytes) = 0;
};

// Takes ownership of backend (replaces any previous one). nullptr restores the default backend.
void register_gpu_mem_backend(GpuMemBackend* backend);
// The active backend; never null.
GpuMemBackend* gpu_mem_backend();

// L2 host cache: pinned host memory for fast restore. A cache, not the authority: evicted
// entries are simply freed (their data lives on in L3). Capacity is enforced in bytes; eviction
// is by insertion order (oldest seq first). Not internally synchronized: PrefixCache calls it
// under its own mutex.
class L2HostCache {
public:
    L2HostCache() = default;
    ~L2HostCache();

    // Allocate pinned host memory for a prefix, evicting the oldest allocations until it fits.
    // Fails only if a single entry is larger than the capacity (with a capacity set) or the
    // backend refuses the allocation.
    bool allocate(uint64_t prefix_hash, size_t bytes);

    // Release pinned host memory
    void release(uint64_t prefix_hash);

    // Get pointer to pinned host memory (nullptr if not allocated)
    void* get(uint64_t prefix_hash);

    // Check if allocated
    bool is_allocated(uint64_t prefix_hash) const;

    // Byte size of an entry (0 if not allocated)
    size_t entry_bytes(uint64_t prefix_hash) const;

    // Total bytes allocated
    size_t total_bytes() const { return total_bytes_; }

    // Set a byte capacity; 0 = unlimited. Enforcement happens on the next allocate().
    void set_capacity(size_t bytes) { capacity_ = bytes; }
    size_t capacity() const { return capacity_; }

private:
    struct Entry {
        void* ptr;
        size_t bytes;
        uint64_t seq;  // insertion order; lowest seq is evicted first
    };
    std::unordered_map<uint64_t, Entry> entries_;
    size_t total_bytes_ = 0;
    size_t capacity_ = 0;  // 0 = unlimited
    uint64_t next_seq_ = 0;
};

// L3 NVMe cache: versioned blobs on disk. On-disk format (unchanged):
//   header [prefix_hash u64][num_tokens u64][num_layers u64][bytes_per_layer u64][checksum u64]
//   followed by the raw payload. The checksum is a chunked 64-bit FNV-1a over the payload:
//   8 bytes at a time (unaligned u64 via memcpy), h = (h ^ chunk) * FNV_prime, with a trailing
//   partial chunk folded in big-endian byte order. Deterministic across runs and platforms of
//   the same width; it replaced an O(bytes) per-byte loop.
class L3NvmeCache {
public:
    L3NvmeCache() = default;
    ~L3NvmeCache();

    // Initialize the cache directory
    bool init(const std::string& cache_dir);

    // Store a prefix (transactional: write to temp, checksum, atomic rename)
    bool store(const PrefixMetadata& meta, const void* data, size_t bytes);

    // Load a prefix (returns nullptr if not found or corrupted). The buffer is pinned host
    // memory from the active GpuMemBackend; the caller frees it via host_free(). On success,
    // *out_bytes (if non-null) receives the payload size.
    void* load(const PrefixMetadata& meta, size_t* out_bytes = nullptr);

    // Check if a prefix exists and is valid
    bool exists(const PrefixMetadata& meta) const;

    // Delete a prefix
    bool remove(const PrefixMetadata& meta);

    // Get cache directory
    const std::string& cache_dir() const { return cache_dir_; }

    // Set maximum cache size (bytes); 0 = unlimited
    void set_max_bytes(size_t max_bytes) {
        std::lock_guard<std::mutex> lock(mutex_);
        max_bytes_ = max_bytes;
    }

    // Get total cache size (bytes)
    size_t total_bytes() const;

private:
    std::string cache_dir_;
    size_t max_bytes_ = 0;  // 0 = unlimited
    std::unordered_map<uint64_t, PrefixMetadata> metadata_;
    mutable std::mutex mutex_;
};

// Prefix cache: L1 (GPU) + L2 (host) + L3 (NVMe) hierarchy.
// One mutex guards all registry state; the async-restore worker calls the same locked paths.
class PrefixCache {
public:
    PrefixCache() = default;
    ~PrefixCache();

    // Initialize the cache
    bool init(const std::string& l3_cache_dir);

    // Set the L2 byte capacity (0 = unlimited). Enforced by L2HostCache::allocate eviction.
    void set_l2_capacity(size_t bytes) {
        std::lock_guard<std::mutex> lock(mutex_);
        l2_.set_capacity(bytes);
    }

    // Store a prefix: D2H the device KV data into a pinned L2 buffer (evicting as needed),
    // then persist the pinned copy to L3. Returns false if the D2H fails (never writes L3
    // straight from device memory) or L2 cannot admit the entry.
    bool store(const PrefixFingerprint& fp, size_t num_tokens, size_t num_layers,
               const void* gpu_data, size_t bytes_per_layer);

    // Restore a prefix. Fingerprint mismatch against the current model -> false (cold prefill).
    // L2 hit: H2D straight from the pinned buffer (data stays in L2). L2 miss: load from L3,
    // H2D, then promote into L2 (eviction allowed) and free the temporary L3 buffer.
    bool restore(const PrefixFingerprint& fp, void* gpu_data);

    // Async restore: enqueue {fp, gpu_data} for the worker thread; the future receives the
    // same result the sync restore() would produce. The worker starts lazily at the first
    // enqueue and is joined in the destructor after draining the queue. gpu_data must stay
    // alive until the future is resolved.
    std::future<bool> async_restore(const PrefixFingerprint& fp, void* gpu_data);

    // Check if a prefix is cached (any tier: L2 or L3)
    bool is_cached(const PrefixFingerprint& fp) const;

    // Prewarm: ensure the prefix is resident in L2 (pull from L3 if needed). Returns true iff
    // resident afterwards. Never touches gpu_data. Fingerprint mismatch -> false (cold prefill).
    bool prewarm(const PrefixFingerprint& fp);

    // Test/ops accessor: is the prefix resident in L2 right now?
    bool l2_resident(uint64_t prefix_hash) const;

    // Test/ops accessor: total bytes currently pinned in L2
    size_t l2_bytes() const;

    // Get fingerprint for current model/config
    PrefixFingerprint current_fingerprint() const;

    // Set current model/config for fingerprinting
    void set_current_model(const std::string& revision, const std::string& tokenizer_version,
                          const std::string& arch_config_hash, const std::string& kv_format,
                          const std::string& rope_hash, const std::string& adapter_hash,
                          const std::string& vision_hash, const std::string& schema_version);

private:
    // Caller holds mutex_.
    bool restore_locked(const PrefixFingerprint& fp, void* gpu_data);
    // Worker loop: drains jobs_, resolves each promise exactly once, exits when stopped and empty.
    void worker_main();

    struct Job {
        PrefixFingerprint fp;
        void* gpu_data;
        std::shared_ptr<std::promise<bool>> done;
    };

    L2HostCache l2_;
    L3NvmeCache l3_;
    PrefixFingerprint current_fp_;
    mutable std::mutex mutex_;
    std::condition_variable cv_;
    std::deque<Job> jobs_;
    std::thread worker_;
    bool stop_ = false;
};

}  // namespace limbo