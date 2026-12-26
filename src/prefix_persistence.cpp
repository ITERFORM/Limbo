// Copyright (c) 2026 ITERFORM. SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-ITERFORM-Commercial
// src/prefix_persistence.cpp — L2 host + L3 NVMe prefix persistence (LSP-11).
//
// See include/limbo/prefix_persistence.hpp for the invariants. Implementation notes:
//   - L3 blob format v1: 24-byte header [magic u32 | version u32 | fingerprint hash u64 |
//     payload size u32 | payload CRC32 u32], then the payload. Fields are written individually
//     (no struct padding); the file is little-endian on the targets we ship.
//   - Atomic write: <path>.tmp.<pid>.<n> written with write(2), fsync(fd), close, rename(2) over
//     the final path, then a best-effort fsync of the directory. A crash at any point leaves the
//     old blob or the new one complete — never a torn final file.
//   - CRC32 is the IEEE 802.3 polynomial, software table generated once.
//   - I/O (L3 reads, L3 writes) happens outside mutex_ so stores and metadata reads never queue
//     behind NVMe latency; the map is only touched under the lock.
#include "limbo/prefix_persistence.hpp"

#include <fcntl.h>
#include <unistd.h>

#include <atomic>
#include <array>
#include <cerrno>
#include <chrono>
#include <cstring>
#include <filesystem>

namespace limbo {

namespace {

// ---------------------------------------------------------------- blob header

constexpr uint32_t kBlobMagic   = 0x4C504642u;  // 'L','P','F','B'
constexpr uint32_t kBlobVersion = 1u;
constexpr size_t   kBlobHeader  = 24;

void put_u32(uint8_t* p, uint32_t v) { std::memcpy(p, &v, 4); }
void put_u64(uint8_t* p, uint64_t v) { std::memcpy(p, &v, 8); }

// ---------------------------------------------------------------- CRC32 (IEEE 802.3)

const uint32_t* crc32_table() {
    static const std::array<uint32_t, 256> t = [] {
        std::array<uint32_t, 256> a{};
        for (uint32_t i = 0; i < 256; ++i) {
            uint32_t c = i;
            for (int k = 0; k < 8; ++k) c = (c & 1u) ? (0xEDB88320u ^ (c >> 1)) : (c >> 1);
            a[i] = c;
        }
        return a;
    }();
    return t.data();
}

uint32_t crc32(const void* data, size_t n) {
    const uint32_t* table = crc32_table();
    const uint8_t* p = static_cast<const uint8_t*>(data);
    uint32_t c = 0xFFFFFFFFu;
    for (size_t i = 0; i < n; ++i) c = table[(c ^ p[i]) & 0xFFu] ^ (c >> 8);
    return c ^ 0xFFFFFFFFu;
}

// ---------------------------------------------------------------- fingerprint hash (FNV-1a)

uint64_t fnv_mix(uint64_t h, const void* bytes, size_t n) {
    const uint8_t* p = static_cast<const uint8_t*>(bytes);
    for (size_t i = 0; i < n; ++i) {
        h ^= p[i];
        h *= 0x100000001B3ull;
    }
    return h;
}

// ---------------------------------------------------------------- small FS helpers

bool write_all(int fd, const void* buf, size_t n) {
    const uint8_t* p = static_cast<const uint8_t*>(buf);
    while (n > 0) {
        const ssize_t w = ::write(fd, p, n);
        if (w <= 0) {
            if (w < 0 && errno == EINTR) continue;
            return false;
        }
        p += w;
        n -= size_t(w);
    }
    return true;
}

bool fsync_dir(const std::string& dir) {
    const int fd = ::open(dir.c_str(), O_RDONLY | O_DIRECTORY);
    if (fd < 0) return false;
    const bool ok = ::fsync(fd) == 0;
    ::close(fd);
    return ok;
}

int64_t now_ms() {
    return std::chrono::duration_cast<std::chrono::milliseconds>(
               std::chrono::system_clock::now().time_since_epoch()).count();
}

}  // namespace

// ---------------------------------------------------------------- lifecycle

PrefixPersistenceManager::~PrefixPersistenceManager() { shutdown(); }

bool PrefixPersistenceManager::init(const std::string& nvme_path, size_t l2_host_bytes, size_t l3_nvme_bytes) {
    if (nvme_path.empty()) return false;
    // Stop any previous worker BEFORE acquiring mutex_ to avoid self-deadlock.
    shutdown();

    std::error_code ec;
    std::filesystem::create_directories(nvme_path, ec);
    if (ec) return false;

    std::lock_guard<std::mutex> lock(mutex_);
    nvme_path_    = nvme_path;
    l2_host_bytes_ = l2_host_bytes;
    l3_nvme_bytes_ = l3_nvme_bytes;
    l2_host_used_ = 0;
    l3_nvme_used_ = 0;
    prefixes_.clear();

    shutdown_ = false;
    restore_worker_ = std::thread(&PrefixPersistenceManager::restore_worker_func, this);
    return true;
}

void PrefixPersistenceManager::shutdown() {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        shutdown_ = true;
    }
    restore_cv_.notify_all();
    if (restore_worker_.joinable()) restore_worker_.join();
    // Queued jobs were cancelled with completion(false) by the worker; the one in-flight job
    // finished its (single, bounded) file operation before the thread exited.
}

// ---------------------------------------------------------------- fingerprint

uint64_t PrefixPersistenceManager::compute_fingerprint_hash(const PersistedPrefixFingerprint& fp) const {
    uint64_t h = 0xCBF29CE484222325ull;  // FNV-1a offset basis
    const uint64_t mlen = fp.model_id.size();
    const uint64_t vlen = fp.version.size();
    h = fnv_mix(h, &mlen, sizeof(mlen));
    h = fnv_mix(h, fp.model_id.data(), fp.model_id.size());
    h = fnv_mix(h, &vlen, sizeof(vlen));
    h = fnv_mix(h, fp.version.data(), fp.version.size());
    h = fnv_mix(h, &fp.length, sizeof(fp.length));
    h = fnv_mix(h, &fp.hash, sizeof(fp.hash));
    return h;
}

// ---------------------------------------------------------------- L3 blob I/O

std::string PrefixPersistenceManager::l3_blob_path(uint64_t hash) const {
    // Stable, guessable path so ops tooling can inspect blobs; tests use it to corrupt files.
    return nvme_path_ + "/prefix_" + std::to_string(hash) + ".bin";
}

bool PrefixPersistenceManager::write_blob_atomic(uint64_t hash, const void* data, size_t size_bytes) {
    static std::atomic<uint32_t> tmp_seq{0};

    const std::string final_path = l3_blob_path(hash);
    const std::string tmp_path   = final_path + ".tmp." + std::to_string(::getpid()) +
                                   "." + std::to_string(tmp_seq.fetch_add(1) + 1);

    uint8_t header[kBlobHeader];
    put_u32(header, kBlobMagic);
    uint32_t version = kBlobVersion;
    std::memcpy(header + 4, &version, 4);
    put_u64(header + 8, hash);
    uint32_t size32 = static_cast<uint32_t>(size_bytes);
    std::memcpy(header + 16, &size32, 4);
    uint32_t crc = crc32(data, size_bytes);
    std::memcpy(header + 20, &crc, 4);

    const int fd = ::open(tmp_path.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW, 0644);
    if (fd < 0) return false;

    bool ok = write_all(fd, header, kBlobHeader) && write_all(fd, data, size_bytes) &&
              ::fsync(fd) == 0;
    ::close(fd);

    if (!ok) {
        ::unlink(tmp_path.c_str());  // old blob (if any) is untouched
        return false;
    }
    if (::rename(tmp_path.c_str(), final_path.c_str()) != 0) {
        ::unlink(tmp_path.c_str());
        return false;
    }
    fsync_dir(nvme_path_);  // best effort: the rename itself already succeeded
    return true;
}

// Reads and verifies a blob into buffer. Returns false on any rejection: missing file, short
// header, bad magic/version, fingerprint or size mismatch, short payload, trailing bytes, CRC.
bool PrefixPersistenceManager::read_blob_verified(const std::string& path, uint64_t expected_hash,
                                                  uint32_t expected_size, void* buffer,
                                                  size_t buffer_size) {
    const int fd = ::open(path.c_str(), O_RDONLY | O_NOFOLLOW);
    if (fd < 0) return false;

    auto fail = [&]() { ::close(fd); return false; };

    uint8_t header[kBlobHeader];
    size_t got = 0;
    while (got < kBlobHeader) {
        const ssize_t r = ::read(fd, header + got, kBlobHeader - got);
        if (r < 0 && errno == EINTR) continue;
        if (r <= 0) return fail();  // short header: torn write
        got += size_t(r);
    }

    uint32_t magic = 0, version = 0;
    std::memcpy(&magic, header, 4);
    std::memcpy(&version, header + 4, 4);
    uint64_t hash = 0;
    std::memcpy(&hash, header + 8, 8);
    uint32_t size = 0, stored_crc = 0;
    std::memcpy(&size, header + 16, 4);
    std::memcpy(&stored_crc, header + 20, 4);

    if (magic != kBlobMagic || version != kBlobVersion) return fail();
    if (hash != expected_hash) return fail();
    if (size != expected_size) return fail();
    if (buffer_size < size) return fail();

    uint8_t* out = static_cast<uint8_t*>(buffer);
    got = 0;
    while (got < size) {
        const ssize_t r = ::read(fd, out + got, size - got);
        if (r < 0 && errno == EINTR) continue;
        if (r <= 0) return fail();  // short payload: torn write
        got += size_t(r);
    }

    // Reject trailing bytes: a file longer than header+payload is not the blob we wrote.
    char probe;
    if (::read(fd, &probe, 1) > 0) return fail();
    ::close(fd);

    return crc32(buffer, size) == stored_crc;
}

// ---------------------------------------------------------------- L2 admission

void PrefixPersistenceManager::l2_admit(PrefixEntry& entry, const void* data, size_t size_bytes) {
    if (!entry.l2_data.empty() || l2_host_used_ > l2_host_bytes_ || size_bytes > l2_host_bytes_ - l2_host_used_) return;
    const uint8_t* p = static_cast<const uint8_t*>(data);
    entry.l2_data.assign(p, p + size_bytes);
    l2_host_used_ += size_bytes;
    refresh_tier(entry);
}

void PrefixPersistenceManager::l2_release(PrefixEntry& entry) {
    if (entry.l2_data.empty()) return;
    l2_host_used_ -= entry.l2_data.size();
    entry.l2_data.clear();
    refresh_tier(entry);
}

// Metadata always reflects where the bytes actually are.
void PrefixPersistenceManager::refresh_tier(PrefixEntry& entry) {
    if (!entry.l2_data.empty()) {
        entry.metadata.tier = PersistenceTier::L2_Host;
        entry.metadata.is_pinned = true;
    } else if (!entry.l3_path.empty()) {
        entry.metadata.tier = PersistenceTier::L3_NVMe;
        entry.metadata.is_pinned = false;
    } else {
        entry.metadata.tier = PersistenceTier::L1_GPU;
        entry.metadata.is_pinned = false;
    }
}

// ---------------------------------------------------------------- store / restore

bool PrefixPersistenceManager::store_prefix(const PersistedPrefixFingerprint& fingerprint, const void* data,
                                            size_t size_bytes) {
    if (data == nullptr && size_bytes > 0) return false;
    if (size_bytes > UINT32_MAX) return false;

    const uint64_t hash = compute_fingerprint_hash(fingerprint);

    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (nvme_path_.empty()) return false;
        if (l3_nvme_bytes_ > 0) {
            size_t old_bytes = 0;
            auto it = prefixes_.find(hash);
            if (it != prefixes_.end() && !it->second.l3_path.empty()) old_bytes = it->second.metadata.size_bytes;
            const size_t base_used = l3_nvme_used_ >= old_bytes ? l3_nvme_used_ - old_bytes : 0;
            if (base_used > l3_nvme_bytes_ || size_bytes > l3_nvme_bytes_ - base_used) return false;
        }
    }

    // L3 is authoritative and must succeed before updating map or l3_nvme_used_.
    if (!write_blob_atomic(hash, data, size_bytes)) return false;

    std::lock_guard<std::mutex> lock(mutex_);
    PrefixEntry& entry = prefixes_[hash];
    if (!entry.l3_path.empty()) {
        l3_nvme_used_ = l3_nvme_used_ >= entry.metadata.size_bytes ? l3_nvme_used_ - entry.metadata.size_bytes : 0;
    }
    l2_release(entry);  // a replaced prefix must not serve stale bytes from L2
    entry.l3_path = l3_blob_path(hash);
    entry.metadata.fingerprint = fingerprint;
    entry.metadata.size_bytes = size_bytes;
    entry.metadata.timestamp = now_ms();
    entry.metadata.is_valid = true;
    l3_nvme_used_ += size_bytes;

    // Opportunistic L2 admission from the caller's copy (still hot in cache here).
    l2_admit(entry, data, size_bytes);
    refresh_tier(entry);  // covers the skipped-admission case: tier must say L3, not the default
    return true;
}

// Core restore used by both the sync and async paths. I/O happens without mutex_.
bool PrefixPersistenceManager::restore_impl(const PersistedPrefixFingerprint& fingerprint, void* buffer,
                                            size_t buffer_size) {
    if (buffer == nullptr && buffer_size > 0) return false;
    const uint64_t hash = compute_fingerprint_hash(fingerprint);

    std::string path;
    uint32_t size = 0;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        auto it = prefixes_.find(hash);
        if (it == prefixes_.end() || !it->second.metadata.is_valid ||
            !(it->second.metadata.fingerprint == fingerprint))
            return false;
        PrefixEntry& entry = it->second;

        if (!entry.l2_data.empty()) {
            if (buffer_size < entry.l2_data.size()) return false;
            std::memcpy(buffer, entry.l2_data.data(), entry.l2_data.size());
            return true;
        }
        if (entry.l3_path.empty()) return false;
        path = entry.l3_path;
        size = static_cast<uint32_t>(entry.metadata.size_bytes);
    }

    if (!read_blob_verified(path, hash, size, buffer, buffer_size)) return false;

    // Promote the verified L3 hit into L2 when there is room, so the next restore is a memcpy.
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = prefixes_.find(hash);
    if (it != prefixes_.end() && it->second.metadata.fingerprint == fingerprint) l2_admit(it->second, buffer, size);
    return true;
}

bool PrefixPersistenceManager::restore_prefix(const PersistedPrefixFingerprint& fingerprint, void* buffer,
                                              size_t buffer_size) {
    return restore_impl(fingerprint, buffer, buffer_size);
}

bool PrefixPersistenceManager::restore_async(const PersistedPrefixFingerprint& fingerprint, void* buffer,
                                             size_t buffer_size,
                                             std::function<void(bool)> completion) {
    if (!completion) return false;
    if (buffer == nullptr && buffer_size > 0) return false;

    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (shutdown_) return false;
        restore_queue_.push(RestoreJob{fingerprint, buffer, buffer_size, std::move(completion)});
    }
    restore_cv_.notify_one();
    return true;
}

void PrefixPersistenceManager::restore_worker_func() {
    while (true) {
        RestoreJob job;
        bool cancelled = false;
        {
            std::unique_lock<std::mutex> lock(mutex_);
            restore_cv_.wait(lock, [this] { return shutdown_ || !restore_queue_.empty(); });
            if (shutdown_ && restore_queue_.empty()) break;
            cancelled = shutdown_;
            job = std::move(restore_queue_.front());
            restore_queue_.pop();
        }
        if (cancelled) {
            job.completion(false);  // cancelled, not failed: buffer ownership returns to caller
            continue;
        }
        const bool ok = restore_impl(job.fingerprint, job.buffer, job.buffer_size);
        job.completion(ok);  // outside the lock: user code must not be able to stall the worker
    }
}

// ---------------------------------------------------------------- prewarm / park / metadata

bool PrefixPersistenceManager::prewarm_prefix(const PersistedPrefixFingerprint& fingerprint) {
    const uint64_t hash = compute_fingerprint_hash(fingerprint);

    std::string path;
    uint32_t size = 0;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        auto it = prefixes_.find(hash);
        if (it == prefixes_.end() || !it->second.metadata.is_valid ||
            !(it->second.metadata.fingerprint == fingerprint))
            return false;
        PrefixEntry& entry = it->second;
        if (!entry.l2_data.empty()) return true;  // already warm
        if (entry.l3_path.empty()) return false;
        path = entry.l3_path;
        size = static_cast<uint32_t>(entry.metadata.size_bytes);
    }

    std::vector<uint8_t> buf(size);
    if (!read_blob_verified(path, hash, size, buf.data(), buf.size())) return false;

    std::lock_guard<std::mutex> lock(mutex_);
    auto it = prefixes_.find(hash);
    if (it == prefixes_.end() || !(it->second.metadata.fingerprint == fingerprint)) return false;
    l2_admit(it->second, buf.data(), buf.size());
    return !it->second.l2_data.empty();  // false only if L2 had no room
}

bool PrefixPersistenceManager::park_prefix(const PersistedPrefixFingerprint& fingerprint) {
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = prefixes_.find(compute_fingerprint_hash(fingerprint));
    if (it == prefixes_.end() || !(it->second.metadata.fingerprint == fingerprint)) return false;
    l2_release(it->second);  // idempotent: already-parked is not an error
    return true;
}

PersistedPrefixMetadata PrefixPersistenceManager::get_prefix_metadata(const PersistedPrefixFingerprint& fingerprint) const {
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = prefixes_.find(compute_fingerprint_hash(fingerprint));
    if (it == prefixes_.end() || !(it->second.metadata.fingerprint == fingerprint)) return PersistedPrefixMetadata{};
    return it->second.metadata;
}

std::string PrefixPersistenceManager::l3_blob_path(const PersistedPrefixFingerprint& fingerprint) const {
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = prefixes_.find(compute_fingerprint_hash(fingerprint));
    if (it == prefixes_.end() || !(it->second.metadata.fingerprint == fingerprint)) return {};
    return it->second.l3_path;
}

void PrefixPersistenceManager::clear() {
    std::lock_guard<std::mutex> lock(mutex_);
    for (auto& [hash, entry] : prefixes_) {
        if (!entry.l3_path.empty()) ::unlink(entry.l3_path.c_str());
    }
    prefixes_.clear();
    l2_host_used_ = 0;
    l3_nvme_used_ = 0;
}

}  // namespace limbo