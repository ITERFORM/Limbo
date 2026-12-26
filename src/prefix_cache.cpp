// Copyright (c) 2026 ITERFORM. SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-ITERFORM-Commercial
// src/prefix_cache.cpp — L2/L3 prefix persistence implementation (LSP-11).
//
// liblimbo.a is CUDA-free: all device-side memory access goes through the GpuMemBackend seam.
// The default backend below is documented host-only behavior (4096-aligned allocation + memcpy);
// the pipeline registers the real CUDA backend (cudaHostAlloc / cudaMemcpy) at wiring time.
#include "limbo/prefix_cache.hpp"

#include <algorithm>
#include <atomic>
#include <climits>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <filesystem>
#include <unistd.h>

namespace limbo {

namespace {

// Default backend: correct host-only behavior. "Pinned" host memory is 4096-aligned allocation
// (rounded up to the alignment, as aligned_alloc requires); the D2H/H2D copies are plain memcpy.
// Replace with the CUDA backend via register_gpu_mem_backend() when the GPU tier comes up.
class DefaultGpuMemBackend : public GpuMemBackend {
public:
    bool host_alloc(void** ptr, size_t bytes) override {
        if (bytes == 0 || ptr == nullptr || bytes > SIZE_MAX - 4095) return false;
        const size_t rounded = (bytes + 4095) / 4096 * 4096;
        *ptr = std::aligned_alloc(4096, rounded);
        return *ptr != nullptr;
    }
    void host_free(void* ptr) override { std::free(ptr); }
    bool device_to_host(void* dst, const void* src, size_t bytes) override {
        std::memcpy(dst, src, bytes);
        return true;
    }
    bool host_to_device(void* dst, const void* src, size_t bytes) override {
        std::memcpy(dst, src, bytes);
        return true;
    }
};

std::mutex& backend_mutex() {
    static std::mutex m;
    return m;
}

std::unique_ptr<GpuMemBackend>& backend_slot() {
    static std::unique_ptr<GpuMemBackend> backend;
    return backend;
}

bool checked_mul3(size_t a, size_t b, size_t c, size_t* out) {
    size_t ab = 0;
    if (__builtin_mul_overflow(a, b, &ab) || __builtin_mul_overflow(ab, c, out)) return false;
    return true;
}

// Length-framed sequential 64-bit FNV-1a (order-sensitive, no XOR cancellation, unsigned char).
uint64_t mix_string(uint64_t h, const std::string& s) {
    const uint64_t len = s.size();
    for (int i = 0; i < 8; ++i) {
        h ^= (len >> (8 * i)) & 0xFFu;
        h *= 0x100000001b3ULL;
    }
    for (unsigned char c : s) {
        h ^= static_cast<uint64_t>(c);
        h *= 0x100000001b3ULL;
    }
    return h;
}

// Chunked 64-bit FNV-1a over the payload: 8 bytes at a time (unaligned u64 read via memcpy),
// h = (h ^ chunk) * FNV_prime; a trailing partial chunk (1..7 bytes) is folded in big-endian
// byte order first. Deterministic and much faster than the old per-byte loop; the on-disk format
// is unchanged (the checksum is just a u64 field in the header).
uint64_t chunked_fnv1a(const void* data, size_t bytes) {
    const uint8_t* p = static_cast<const uint8_t*>(data);
    uint64_t h = 0xcbf29ce484222325ULL;
    size_t i = 0;
    for (; i + 8 <= bytes; i += 8) {
        uint64_t chunk;
        std::memcpy(&chunk, p + i, sizeof(chunk));
        h = (h ^ chunk) * 0x100000001b3ULL;
    }
    if (i < bytes) {
        uint64_t tail = 0;
        for (; i < bytes; ++i) tail = (tail << 8) | p[i];
        h = (h ^ tail) * 0x100000001b3ULL;
    }
    return h;
}

}  // namespace

void register_gpu_mem_backend(GpuMemBackend* backend) {
    std::lock_guard<std::mutex> lock(backend_mutex());
    backend_slot() = backend ? std::unique_ptr<GpuMemBackend>(backend) : std::unique_ptr<GpuMemBackend>();
}

GpuMemBackend* gpu_mem_backend() {
    std::lock_guard<std::mutex> lock(backend_mutex());
    if (!backend_slot()) backend_slot() = std::make_unique<DefaultGpuMemBackend>();
    return backend_slot().get();
}

uint64_t PrefixFingerprint::hash() const {
    uint64_t h = 0xcbf29ce484222325ULL;
    h = mix_string(h, model_revision);
    h = mix_string(h, tokenizer_version);
    h = mix_string(h, arch_config_hash);
    h = mix_string(h, kv_format);
    h = mix_string(h, rope_settings_hash);
    h = mix_string(h, adapter_state_hash);
    h = mix_string(h, vision_inputs_hash);
    h = mix_string(h, cache_schema_version);
    return h;
}

bool PrefixFingerprint::matches(const PrefixFingerprint& other) const {
    return model_revision == other.model_revision &&
           tokenizer_version == other.tokenizer_version &&
           arch_config_hash == other.arch_config_hash &&
           kv_format == other.kv_format &&
           rope_settings_hash == other.rope_settings_hash &&
           adapter_state_hash == other.adapter_state_hash &&
           vision_inputs_hash == other.vision_inputs_hash &&
           cache_schema_version == other.cache_schema_version;
}

// L2HostCache implementation. Not internally synchronized: PrefixCache calls these under its mutex.
L2HostCache::~L2HostCache() {
    GpuMemBackend* backend = gpu_mem_backend();
    for (auto& kv : entries_) {
        if (kv.second.ptr) backend->host_free(kv.second.ptr);
    }
}

bool L2HostCache::allocate(uint64_t prefix_hash, size_t bytes) {
    if (bytes == 0) return false;
    auto it = entries_.find(prefix_hash);
    if (it != entries_.end()) {
        if (it->second.bytes == bytes) {
            it->second.seq = next_seq_++;
            return true;
        }
        // Size changed (or hash reused with larger payload): drop the old allocation first.
        if (it->second.ptr) gpu_mem_backend()->host_free(it->second.ptr);
        total_bytes_ -= it->second.bytes;
        entries_.erase(it);
    }

    // Evict oldest (lowest seq) until the new allocation fits the capacity. L2 is a cache:
    // eviction just frees the pinned buffer — the data is still in L3.
    while (capacity_ > 0 && !entries_.empty()) {
        if (total_bytes_ <= capacity_ && bytes <= capacity_ - total_bytes_) break;
        auto oldest = entries_.begin();
        for (auto j = std::next(entries_.begin()); j != entries_.end(); ++j) {
            if (j->second.seq < oldest->second.seq) oldest = j;
        }
        gpu_mem_backend()->host_free(oldest->second.ptr);
        total_bytes_ -= oldest->second.bytes;
        entries_.erase(oldest);
    }
    // A single entry larger than the whole capacity can never fit.
    if (capacity_ > 0 && (total_bytes_ > capacity_ || bytes > capacity_ - total_bytes_)) return false;

    void* ptr = nullptr;
    if (!gpu_mem_backend()->host_alloc(&ptr, bytes)) return false;

    entries_[prefix_hash] = Entry{ptr, bytes, next_seq_++};
    total_bytes_ += bytes;
    return true;
}

void L2HostCache::release(uint64_t prefix_hash) {
    auto it = entries_.find(prefix_hash);
    if (it != entries_.end()) {
        if (it->second.ptr) gpu_mem_backend()->host_free(it->second.ptr);
        total_bytes_ -= it->second.bytes;
        entries_.erase(it);
    }
}

void* L2HostCache::get(uint64_t prefix_hash) {
    auto it = entries_.find(prefix_hash);
    return (it != entries_.end()) ? it->second.ptr : nullptr;
}

bool L2HostCache::is_allocated(uint64_t prefix_hash) const {
    return entries_.find(prefix_hash) != entries_.end();
}

size_t L2HostCache::entry_bytes(uint64_t prefix_hash) const {
    auto it = entries_.find(prefix_hash);
    return (it != entries_.end()) ? it->second.bytes : 0;
}

// L3NvmeCache implementation
L3NvmeCache::~L3NvmeCache() = default;

bool L3NvmeCache::init(const std::string& cache_dir) {
    std::lock_guard<std::mutex> lock(mutex_);
    cache_dir_ = cache_dir;

    // Create directory if it doesn't exist
    std::filesystem::create_directories(cache_dir);
    return true;
}

bool L3NvmeCache::store(const PrefixMetadata& meta, const void* data, size_t bytes) {
    std::lock_guard<std::mutex> lock(mutex_);

    if (cache_dir_.empty()) return false;

    // Check cache size limit (overflow-safe, subtracting replaced entry if present).
    if (max_bytes_ > 0) {
        size_t current_total = 0;
        for (const auto& kv : metadata_) {
            if (kv.first == meta.prefix_hash) continue;
            size_t ebytes = 0;
            if (!checked_mul3(kv.second.num_tokens, kv.second.num_layers, kv.second.bytes_per_layer, &ebytes)) return false;
            if (current_total > max_bytes_ || ebytes > max_bytes_ - current_total) return false;
            current_total += ebytes;
        }
        if (current_total > max_bytes_ || bytes > max_bytes_ - current_total) {
            return false;
        }
    }

    // Compute checksum (chunked 64-bit FNV-1a; see header comment)
    uint64_t checksum = chunked_fnv1a(data, bytes);

    // Write to a unique temp file
    static std::atomic<uint32_t> tmp_seq{0};
    std::string temp_path = cache_dir_ + "/tmp_" + std::to_string(meta.prefix_hash) + "." +
                            std::to_string(::getpid()) + "." + std::to_string(tmp_seq.fetch_add(1) + 1);
    std::string final_path = cache_dir_ + "/prefix_" + std::to_string(meta.prefix_hash);

    std::ofstream temp_file(temp_path, std::ios::binary);
    if (!temp_file) return false;

    // Write metadata header
    temp_file.write(reinterpret_cast<const char*>(&meta.prefix_hash), sizeof(meta.prefix_hash));
    temp_file.write(reinterpret_cast<const char*>(&meta.num_tokens), sizeof(meta.num_tokens));
    temp_file.write(reinterpret_cast<const char*>(&meta.num_layers), sizeof(meta.num_layers));
    temp_file.write(reinterpret_cast<const char*>(&meta.bytes_per_layer), sizeof(meta.bytes_per_layer));
    temp_file.write(reinterpret_cast<const char*>(&checksum), sizeof(checksum));

    // Write data
    temp_file.write(reinterpret_cast<const char*>(data), bytes);
    temp_file.close();

    if (!temp_file) {
        std::remove(temp_path.c_str());
        return false;
    }

    // Atomic rename
    if (std::rename(temp_path.c_str(), final_path.c_str()) != 0) {
        std::remove(temp_path.c_str());
        return false;
    }

    metadata_[meta.prefix_hash] = meta;
    return true;
}

void* L3NvmeCache::load(const PrefixMetadata& meta, size_t* out_bytes) {
    std::lock_guard<std::mutex> lock(mutex_);

    if (cache_dir_.empty()) return nullptr;

    std::string path = cache_dir_ + "/prefix_" + std::to_string(meta.prefix_hash);

    std::ifstream file(path, std::ios::binary);
    if (!file) return nullptr;

    // Read and validate metadata header
    uint64_t prefix_hash, checksum;
    size_t num_tokens, num_layers, bytes_per_layer;

    file.read(reinterpret_cast<char*>(&prefix_hash), sizeof(prefix_hash));
    file.read(reinterpret_cast<char*>(&num_tokens), sizeof(num_tokens));
    file.read(reinterpret_cast<char*>(&num_layers), sizeof(num_layers));
    file.read(reinterpret_cast<char*>(&bytes_per_layer), sizeof(bytes_per_layer));
    file.read(reinterpret_cast<char*>(&checksum), sizeof(checksum));

    if (!file) return nullptr;

    // Validate the blob identity: the file is keyed by prefix hash, and the header must carry
    // the same hash. The shape fields (num_tokens/num_layers/bytes_per_layer) are taken from
    // the header itself — callers only know the hash — and payload integrity is the checksum's
    // job, so a mangled header shows up as a short read or a checksum mismatch below.
    if (prefix_hash != meta.prefix_hash) {
        return nullptr;
    }

    // Validate the payload size against the file size before allocating (prevents overflow / OOM).
    constexpr size_t kHeaderSize = sizeof(prefix_hash) + sizeof(num_tokens) + sizeof(num_layers) +
                                   sizeof(bytes_per_layer) + sizeof(checksum);
    size_t bytes = 0;
    if (!checked_mul3(num_tokens, num_layers, bytes_per_layer, &bytes) || bytes == 0) return nullptr;
    std::error_code ec;
    const auto fsize = std::filesystem::file_size(path, ec);
    if (ec || fsize != kHeaderSize + bytes) return nullptr;

    std::vector<uint8_t> data(bytes);
    file.read(reinterpret_cast<char*>(data.data()), bytes);

    if (!file) return nullptr;

    if (chunked_fnv1a(data.data(), bytes) != checksum) {
        // Corruption detected
        return nullptr;
    }

    // Allocate pinned host memory through the backend seam and copy
    void* ptr = nullptr;
    if (!gpu_mem_backend()->host_alloc(&ptr, bytes)) return nullptr;
    std::memcpy(ptr, data.data(), bytes);

    if (out_bytes) *out_bytes = bytes;
    return ptr;
}

bool L3NvmeCache::exists(const PrefixMetadata& meta) const {
    std::lock_guard<std::mutex> lock(mutex_);

    if (cache_dir_.empty()) return false;

    std::string path = cache_dir_ + "/prefix_" + std::to_string(meta.prefix_hash);
    return std::filesystem::exists(path);
}

bool L3NvmeCache::remove(const PrefixMetadata& meta) {
    std::lock_guard<std::mutex> lock(mutex_);

    if (cache_dir_.empty()) return false;

    std::string path = cache_dir_ + "/prefix_" + std::to_string(meta.prefix_hash);
    if (std::remove(path.c_str()) != 0) return false;

    metadata_.erase(meta.prefix_hash);
    return true;
}

size_t L3NvmeCache::total_bytes() const {
    std::lock_guard<std::mutex> lock(mutex_);

    size_t total = 0;
    for (const auto& kv : metadata_) {
        size_t eb = 0;
        if (checked_mul3(kv.second.num_tokens, kv.second.num_layers, kv.second.bytes_per_layer, &eb)) total += eb;
    }
    return total;
}

// PrefixCache implementation
PrefixCache::~PrefixCache() {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        stop_ = true;
    }
    cv_.notify_all();
    if (worker_.joinable()) worker_.join();  // joins after the worker drains jobs_
}

bool PrefixCache::init(const std::string& l3_cache_dir) {
    std::lock_guard<std::mutex> lock(mutex_);
    return l3_.init(l3_cache_dir);
}

bool PrefixCache::store(const PrefixFingerprint& fp, size_t num_tokens, size_t num_layers,
                       const void* gpu_data, size_t bytes_per_layer) {
    std::lock_guard<std::mutex> lock(mutex_);

    uint64_t prefix_hash = fp.hash();
    size_t bytes = 0;
    if (!checked_mul3(num_tokens, num_layers, bytes_per_layer, &bytes) || bytes == 0 || gpu_data == nullptr) return false;

    // D2H the device KV data into a pinned L2 buffer (evicting as needed). L2 is a cache;
    // L3 is authoritative. Never write L3 straight from device memory.
    if (!l2_.allocate(prefix_hash, bytes)) return false;
    void* host_ptr = l2_.get(prefix_hash);
    if (!gpu_mem_backend()->device_to_host(host_ptr, gpu_data, bytes)) {
        l2_.release(prefix_hash);
        return false;
    }

    // Create metadata and persist the pinned copy
    PrefixMetadata meta;
    meta.prefix_hash = prefix_hash;
    meta.num_tokens = num_tokens;
    meta.num_layers = num_layers;
    meta.bytes_per_layer = bytes_per_layer;
    meta.is_complete = true;

    if (!l3_.store(meta, host_ptr, bytes)) {
        l2_.release(prefix_hash);
        return false;
    }

    meta.l3_path = l3_.cache_dir() + "/prefix_" + std::to_string(prefix_hash);
    return true;
}

// Caller holds mutex_.
bool PrefixCache::restore_locked(const PrefixFingerprint& fp, void* gpu_data) {
    // Fingerprint mismatch: cold prefill
    if (!fp.matches(current_fp_) || gpu_data == nullptr) return false;

    uint64_t prefix_hash = fp.hash();
    GpuMemBackend* backend = gpu_mem_backend();

    // L2 hit: H2D straight from the pinned buffer; the data stays in L2.
    if (l2_.is_allocated(prefix_hash)) {
        void* l2_buf = l2_.get(prefix_hash);
        size_t bytes = l2_.entry_bytes(prefix_hash);
        return backend->host_to_device(gpu_data, l2_buf, bytes);
    }

    // L2 miss: load from L3 into a temporary pinned buffer.
    PrefixMetadata meta;
    meta.prefix_hash = prefix_hash;
    size_t bytes = 0;
    void* tmp = l3_.load(meta, &bytes);
    if (!tmp || bytes == 0) return false;

    bool ok = backend->host_to_device(gpu_data, tmp, bytes);

    // Promote the verified L3 hit into L2 (eviction allowed), then free the temporary buffer.
    if (ok && l2_.allocate(prefix_hash, bytes)) {
        std::memcpy(l2_.get(prefix_hash), tmp, bytes);
    }
    backend->host_free(tmp);
    return ok;
}

bool PrefixCache::restore(const PrefixFingerprint& fp, void* gpu_data) {
    std::lock_guard<std::mutex> lock(mutex_);
    return restore_locked(fp, gpu_data);
}

std::future<bool> PrefixCache::async_restore(const PrefixFingerprint& fp, void* gpu_data) {
    auto done = std::make_shared<std::promise<bool>>();
    std::future<bool> fut = done->get_future();
    {
        std::lock_guard<std::mutex> lock(mutex_);
        // Worker starts lazily at the first enqueue.
        if (!worker_.joinable()) worker_ = std::thread(&PrefixCache::worker_main, this);
        jobs_.push_back(Job{fp, gpu_data, done});
    }
    cv_.notify_one();
    return fut;
}

void PrefixCache::worker_main() {
    for (;;) {
        Job job;
        {
            std::unique_lock<std::mutex> lock(mutex_);
            cv_.wait(lock, [this] { return stop_ || !jobs_.empty(); });
            if (jobs_.empty()) return;  // stopped and drained
            job = std::move(jobs_.front());
            jobs_.pop_front();
        }
        // Same locked path as the sync restore(); the promise is resolved exactly once.
        bool ok = restore(job.fp, job.gpu_data);
        job.done->set_value(ok);
    }
}

bool PrefixCache::is_cached(const PrefixFingerprint& fp) const {
    std::lock_guard<std::mutex> lock(mutex_);

    uint64_t prefix_hash = fp.hash();

    // Any tier counts: L2 resident or an L3 blob on disk.
    if (l2_.is_allocated(prefix_hash)) return true;

    PrefixMetadata meta;
    meta.prefix_hash = prefix_hash;
    return l3_.exists(meta);
}

bool PrefixCache::prewarm(const PrefixFingerprint& fp) {
    std::lock_guard<std::mutex> lock(mutex_);

    // Same cold-prefill semantics as restore: a mismatched fingerprint is never resident.
    if (!fp.matches(current_fp_)) return false;

    uint64_t prefix_hash = fp.hash();

    // Already resident: done.
    if (l2_.is_allocated(prefix_hash)) return true;

    // Pull from L3 into a temporary pinned buffer, promote into L2, free the temporary.
    PrefixMetadata meta;
    meta.prefix_hash = prefix_hash;
    size_t bytes = 0;
    void* tmp = l3_.load(meta, &bytes);
    if (!tmp || bytes == 0) return false;

    bool resident = l2_.allocate(prefix_hash, bytes);
    if (resident) {
        std::memcpy(l2_.get(prefix_hash), tmp, bytes);
    }
    gpu_mem_backend()->host_free(tmp);
    return resident;
}

bool PrefixCache::l2_resident(uint64_t prefix_hash) const {
    std::lock_guard<std::mutex> lock(mutex_);
    return l2_.is_allocated(prefix_hash);
}

size_t PrefixCache::l2_bytes() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return l2_.total_bytes();
}

PrefixFingerprint PrefixCache::current_fingerprint() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return current_fp_;
}

void PrefixCache::set_current_model(const std::string& revision, const std::string& tokenizer_version,
                                   const std::string& arch_config_hash, const std::string& kv_format,
                                   const std::string& rope_hash, const std::string& adapter_hash,
                                   const std::string& vision_hash, const std::string& schema_version) {
    std::lock_guard<std::mutex> lock(mutex_);

    current_fp_.model_revision = revision;
    current_fp_.tokenizer_version = tokenizer_version;
    current_fp_.arch_config_hash = arch_config_hash;
    current_fp_.kv_format = kv_format;
    current_fp_.rope_settings_hash = rope_hash;
    current_fp_.adapter_state_hash = adapter_hash;
    current_fp_.vision_inputs_hash = vision_hash;
    current_fp_.cache_schema_version = schema_version;
}

}  // namespace limbo