// Copyright (c) 2026 ITERFORM. SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-ITERFORM-Commercial
#pragma once
// limbo/prefix_persistence.hpp — L2 host + L3 NVMe prefix persistence (LSP-11).
//
// Tiers: GPU pages/checkpoints L1, host-resident prefix copies L2 (budgeted, non-evictable while
// resident), NVMe blobs L3 (the authoritative copy). Invariants this class must hold:
//   - L3 is authoritative: store_prefix succeeds iff the L3 write did; L2 admission is opportunistic.
//   - L3 writes are atomic: tmp file + fsync + rename (+ directory fsync), so a crash mid-write
//     leaves either the old complete blob or the new one — never a torn final file.
//   - Every blob carries a 24-byte header (magic, format version, fingerprint hash, payload size,
//     CRC32 of payload). A read that is short, mis-headed, over-long or CRC-mismatched is rejected
//     as invalid — a torn or corrupted write can never be read as valid.
//   - Restore promotes an L3 hit into L2 when there is room (the cache hierarchy works).
//   - Async restore runs I/O off the request thread; the completion callback fires exactly once,
//     with false for jobs cancelled at shutdown. The caller keeps the buffer alive until then.
//   - Parking (dropping the L2 copy) never blocks: it is a map operation plus accounting.
//   - Fingerprints hash with FNV-1a over every field; swapping model/version cannot collide.

#include <cstddef>
#include <cstdint>
#include <condition_variable>
#include <functional>
#include <mutex>
#include <queue>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace limbo {

// Persistence tier
enum class PersistenceTier {
    L1_GPU,       // GPU VRAM
    L2_Host,      // Pinned host RAM
    L3_NVMe       // NVMe storage
};

// Prefix fingerprint (named distinctly from prefix_cache.hpp's PrefixFingerprint to avoid ODR violation).
struct PersistedPrefixFingerprint {
    uint64_t hash = 0;                   // hash of the prefix
    int length = 0;                      // length of the prefix
    std::string model_id;                // model identifier
    std::string version;                 // version identifier
    bool operator==(const PersistedPrefixFingerprint& o) const {
        return hash == o.hash && length == o.length && model_id == o.model_id && version == o.version;
    }
};

// Prefix metadata
struct PersistedPrefixMetadata {
    PersistedPrefixFingerprint fingerprint;
    PersistenceTier tier = PersistenceTier::L1_GPU;
    size_t size_bytes = 0;               // size in bytes
    uint64_t timestamp = 0;              // timestamp
    bool is_valid = false;               // whether the prefix is valid
    bool is_pinned = false;              // whether the prefix is pinned in L2
};

// Prefix persistence manager
class PrefixPersistenceManager {
public:
    PrefixPersistenceManager() = default;
    ~PrefixPersistenceManager();

    // Initialize the persistence manager
    bool init(const std::string& nvme_path, size_t l2_host_bytes, size_t l3_nvme_bytes);
    
    // Store a prefix in the appropriate tier
    bool store_prefix(const PersistedPrefixFingerprint& fingerprint, const void* data, size_t size_bytes);
    
    // Restore a prefix from the appropriate tier
    bool restore_prefix(const PersistedPrefixFingerprint& fingerprint, void* buffer, size_t buffer_size);

    // Async restore: queue the restore on the background worker; completion(ok) fires exactly once
    // (false if cancelled at shutdown or the restore failed). The caller must keep buffer and
    // buffer_size valid until the callback fires. Returns false only if the request was rejected
    // (null completion, shutdown); queued-but-failed restores report false through the callback.
    bool restore_async(const PersistedPrefixFingerprint& fingerprint, void* buffer, size_t buffer_size,
                       std::function<void(bool)> completion);
    
    // Prewarm a prefix (load it into L2 or L1)
    bool prewarm_prefix(const PersistedPrefixFingerprint& fingerprint);
    
    // Park a prefix (move it to a lower tier)
    bool park_prefix(const PersistedPrefixFingerprint& fingerprint);
    
    // Get the metadata for a prefix
    PersistedPrefixMetadata get_prefix_metadata(const PersistedPrefixFingerprint& fingerprint) const;

    // Path of the L3 blob for a prefix ("" if absent). Exposed so ops tooling and tests can
    // inspect/corrupt blobs directly.
    std::string l3_blob_path(const PersistedPrefixFingerprint& fingerprint) const;
    
    // Clear all prefixes
    void clear();
    
    // Shutdown the persistence manager
    void shutdown();

private:
    struct PrefixEntry {
        PersistedPrefixMetadata metadata;
        std::vector<uint8_t> l2_data;    // L2 host-resident copy (empty if not admitted)
        std::string l3_path;             // L3 NVMe blob path ("" if never written)
    };

    struct RestoreJob {
        PersistedPrefixFingerprint fingerprint;
        void* buffer = nullptr;
        size_t buffer_size = 0;
        std::function<void(bool)> completion;
    };
    
    std::string nvme_path_;
    size_t l2_host_bytes_ = 0;
    size_t l3_nvme_bytes_ = 0;
    size_t l2_host_used_ = 0;
    size_t l3_nvme_used_ = 0;
    
    std::unordered_map<uint64_t, PrefixEntry> prefixes_;
    mutable std::mutex mutex_;
    
    // Async restore worker
    std::thread restore_worker_;
    std::queue<RestoreJob> restore_queue_;
    std::condition_variable restore_cv_;
    bool shutdown_ = false;

    // Helpers (all map access under mutex_; blob I/O outside it unless stated)
    bool write_blob_atomic(uint64_t hash, const void* data, size_t size_bytes);
    static bool read_blob_verified(const std::string& path, uint64_t expected_hash,
                                   uint32_t expected_size, void* buffer, size_t buffer_size);
    bool restore_impl(const PersistedPrefixFingerprint& fingerprint, void* buffer, size_t buffer_size);
    void l2_admit(PrefixEntry& entry, const void* data, size_t size_bytes);
    void l2_release(PrefixEntry& entry);
    void refresh_tier(PrefixEntry& entry);
    std::string l3_blob_path(uint64_t hash) const;
    void restore_worker_func();
    uint64_t compute_fingerprint_hash(const PersistedPrefixFingerprint& fingerprint) const;
};

}  // namespace limbo