// Copyright (c) 2026 ITERFORM. SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-ITERFORM-Commercial
// tests/prefix_cache_test.cpp — test the prefix cache GPU tier (LSP-11).
//
// Exercises the real hierarchy against a recording fake GpuMemBackend: store fills L2+L3,
// restore checks L2 first, L2 capacity eviction falls back to L3, corruption/mismatch -> cold
// prefill, async restore via the worker thread, prewarm residency. Device buffers are plain
// std::vector<uint8_t> the test owns; no GPU, no CUDA.
#include "limbo/prefix_cache.hpp"
#include "limbo/check.hpp"

#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <vector>

using namespace limbo;

namespace {

// Fake backend: host_alloc backed by aligned_alloc, D2H/H2D are memcpy + counters.
// "Device memory" is simulated by the test's own vectors passed in as src/dst.
class FakeGpuBackend : public GpuMemBackend {
public:
    bool host_alloc(void** ptr, size_t bytes) override {
        if (bytes == 0) return false;
        const size_t rounded = (bytes + 4095) / 4096 * 4096;
        *ptr = std::aligned_alloc(4096, rounded);
        if (*ptr) ++alloc_count;
        return *ptr != nullptr;
    }
    void host_free(void* ptr) override {
        if (ptr) { std::free(ptr); ++free_count; }
    }
    bool device_to_host(void* dst, const void* src, size_t bytes) override {
        ++d2h_calls;
        d2h_bytes += bytes;
        std::memcpy(dst, src, bytes);
        return true;
    }
    bool host_to_device(void* dst, const void* src, size_t bytes) override {
        ++h2d_calls;
        h2d_bytes += bytes;
        std::memcpy(dst, src, bytes);
        return true;
    }

    int alloc_count = 0;
    int free_count = 0;
    int d2h_calls = 0;
    int h2d_calls = 0;
    size_t d2h_bytes = 0;
    size_t h2d_bytes = 0;
};

// RAII: register the fake for the duration of a test, restore the default afterwards.
struct ScopedBackend {
    explicit ScopedBackend(FakeGpuBackend* fake) { register_gpu_mem_backend(fake); }
    ~ScopedBackend() { register_gpu_mem_backend(nullptr); }  // registry takes ownership / deletes
};

// One prefix: 4 tokens x 1 layer x 4096 bytes/layer = 16384 bytes (4096-aligned).
constexpr size_t kTokens = 4;
constexpr size_t kLayers = 1;
constexpr size_t kBytesPerLayer = 4096;
constexpr size_t kPrefixBytes = kTokens * kLayers * kBytesPerLayer;

void set_model(PrefixCache& cache, const std::string& revision) {
    cache.set_current_model(revision, "tok-v1", "arch-v1", "F16", "rope-v1",
                            "adapter-v1", "vision-v1", "schema-v1");
}

std::vector<uint8_t> pattern(size_t n, uint8_t seed) {
    std::vector<uint8_t> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = static_cast<uint8_t>((i * 7 + seed) % 251);
    return v;
}

std::string l3_path(const std::filesystem::path& dir, uint64_t prefix_hash) {
    return (dir / ("prefix_" + std::to_string(prefix_hash))).string();
}

// (a) store -> restore round-trip: D2H once at store, H2D at restore, bytes equal.
void test_store_restore_roundtrip() {
    // The registry takes ownership: heap-allocate, ScopedBackend restores the default (deletes).
    FakeGpuBackend* fake = new FakeGpuBackend();
    ScopedBackend backend(fake);

    std::string dir = (limbo::test::tmp_dir("prefix_cache_test") / "roundtrip").string();
    PrefixCache cache;
    CHECK(cache.init(dir), "prefix cache init");
    set_model(cache, "model-v1");
    PrefixFingerprint fp = cache.current_fingerprint();

    std::vector<uint8_t> device = pattern(kPrefixBytes, 1);
    CHECK(cache.store(fp, kTokens, kLayers, device.data(), kBytesPerLayer), "store succeeds");
    CHECK(fake->d2h_calls == 1, "store performed exactly one D2H");
    CHECK(cache.is_cached(fp), "prefix cached after store");

    std::vector<uint8_t> device_zeroed(kPrefixBytes, 0);
    CHECK(cache.restore(fp, device_zeroed.data()), "restore succeeds");
    CHECK(device_zeroed == device, "restored bytes match the stored pattern");
    CHECK(fake->h2d_calls == 1, "restore performed exactly one H2D");

    std::filesystem::remove_all(dir);
}

// (b) L2 hit: after store, two restores both serve from L2 — no L3 reload, data stays resident.
void test_l2_hit_no_l3_reload() {
    // The registry takes ownership: heap-allocate, ScopedBackend restores the default (deletes).
    FakeGpuBackend* fake = new FakeGpuBackend();
    ScopedBackend backend(fake);

    std::string dir = (limbo::test::tmp_dir("prefix_cache_test") / "l2hit").string();
    PrefixCache cache;
    cache.init(dir);
    set_model(cache, "model-v1");
    PrefixFingerprint fp = cache.current_fingerprint();

    std::vector<uint8_t> device = pattern(kPrefixBytes, 2);
    cache.store(fp, kTokens, kLayers, device.data(), kBytesPerLayer);

    std::vector<uint8_t> out1(kPrefixBytes, 0), out2(kPrefixBytes, 0);
    CHECK(cache.restore(fp, out1.data()), "first restore");
    CHECK(cache.l2_resident(fp.hash()), "L2 resident after first restore");
    CHECK(cache.restore(fp, out2.data()), "second restore");
    CHECK(cache.l2_resident(fp.hash()), "L2 still resident after second restore");
    CHECK(out1 == device && out2 == device, "both restores returned correct bytes");
    // The second restore must not have hit L3: exactly one D2H (the store) and the L2 entry
    // was never freed (free_count would grow on eviction / L3 temp buffers).
    CHECK(fake->d2h_calls == 1, "no extra D2H after the store");
    CHECK(fake->free_count == 0, "no L2 eviction or L3 temp buffers on the L2-hit path");

    std::filesystem::remove_all(dir);
}

// (c) L2 capacity eviction: store two prefixes under a small capacity; the evicted one still
// restores correctly via L3, and total L2 bytes stay within capacity.
void test_l2_capacity_eviction() {
    // The registry takes ownership: heap-allocate, ScopedBackend restores the default (deletes).
    FakeGpuBackend* fake = new FakeGpuBackend();
    ScopedBackend backend(fake);

    std::string dir = (limbo::test::tmp_dir("prefix_cache_test") / "eviction").string();
    PrefixCache cache;
    cache.init(dir);
    cache.set_l2_capacity(2 * kPrefixBytes - 1);  // only one 16 KiB prefix fits

    set_model(cache, "model-A");
    PrefixFingerprint fp_a = cache.current_fingerprint();
    std::vector<uint8_t> dev_a = pattern(kPrefixBytes, 3);
    CHECK(cache.store(fp_a, kTokens, kLayers, dev_a.data(), kBytesPerLayer), "store A");

    set_model(cache, "model-B");
    PrefixFingerprint fp_b = cache.current_fingerprint();
    std::vector<uint8_t> dev_b = pattern(kPrefixBytes, 4);
    CHECK(cache.store(fp_b, kTokens, kLayers, dev_b.data(), kBytesPerLayer), "store B");
    CHECK(!cache.l2_resident(fp_a.hash()), "A evicted from L2 by B");
    CHECK(cache.l2_bytes() <= 2 * kPrefixBytes - 1, "L2 bytes within capacity");

    // Restore A with its own fingerprint: L2 miss -> L3 -> promote. Still correct.
    set_model(cache, "model-A");
    std::vector<uint8_t> out(kPrefixBytes, 0);
    CHECK(cache.restore(fp_a, out.data()), "evicted prefix restores via L3");
    CHECK(out == dev_a, "restored bytes correct after L3 fallback");
    CHECK(cache.l2_bytes() <= 2 * kPrefixBytes - 1, "L2 total still within capacity");

    std::filesystem::remove_all(dir);
}

// (d) corruption: flip a byte in the L3 blob; restore (after the L2 entry is evicted) -> false.
void test_l3_corruption() {
    // The registry takes ownership: heap-allocate, ScopedBackend restores the default (deletes).
    FakeGpuBackend* fake = new FakeGpuBackend();
    ScopedBackend backend(fake);

    std::string dir = (limbo::test::tmp_dir("prefix_cache_test") / "corruption").string();
    PrefixCache cache;
    cache.init(dir);
    cache.set_l2_capacity(kPrefixBytes);  // exactly one prefix fits

    set_model(cache, "model-A");
    PrefixFingerprint fp_a = cache.current_fingerprint();
    std::vector<uint8_t> dev_a = pattern(kPrefixBytes, 5);
    cache.store(fp_a, kTokens, kLayers, dev_a.data(), kBytesPerLayer);

    set_model(cache, "model-B");
    PrefixFingerprint fp_b = cache.current_fingerprint();
    std::vector<uint8_t> dev_b = pattern(kPrefixBytes, 6);
    cache.store(fp_b, kTokens, kLayers, dev_b.data(), kBytesPerLayer);  // evicts A from L2

    // Corrupt the L3 blob past the 40-byte header.
    std::string path = l3_path(dir, fp_a.hash());
    std::ofstream file(path, std::ios::binary | std::ios::in | std::ios::out);
    file.seekp(41);
    uint8_t corrupted = 0x00;
    file.write(reinterpret_cast<char*>(&corrupted), 1);
    file.close();

    set_model(cache, "model-A");
    std::vector<uint8_t> out(kPrefixBytes, 0);
    CHECK(!cache.restore(fp_a, out.data()), "corrupted L3 blob -> restore false");
    CHECK(cache.is_cached(fp_a), "blob still exists on disk despite corruption");

    std::filesystem::remove_all(dir);
}

// (e) fingerprint mismatch: restore with a different fingerprint -> false (cold prefill).
void test_fingerprint_mismatch() {
    // The registry takes ownership: heap-allocate, ScopedBackend restores the default (deletes).
    FakeGpuBackend* fake = new FakeGpuBackend();
    ScopedBackend backend(fake);

    std::string dir = (limbo::test::tmp_dir("prefix_cache_test") / "mismatch").string();
    PrefixCache cache;
    cache.init(dir);

    set_model(cache, "model-v1");
    PrefixFingerprint fp1 = cache.current_fingerprint();
    std::vector<uint8_t> dev = pattern(kPrefixBytes, 7);
    CHECK(cache.store(fp1, kTokens, kLayers, dev.data(), kBytesPerLayer), "store with fp1");

    set_model(cache, "model-v2");
    PrefixFingerprint fp2 = cache.current_fingerprint();
    std::vector<uint8_t> out(kPrefixBytes, 0);
    CHECK(!cache.restore(fp2, out.data()), "mismatched fingerprint -> false");
    CHECK(!cache.is_cached(fp2), "fp2 not cached");
    CHECK(cache.is_cached(fp1), "fp1 still cached");

    std::filesystem::remove_all(dir);
}

// (f) async restore: enqueue, future resolves true, device buffer correct.
void test_async_restore() {
    // The registry takes ownership: heap-allocate, ScopedBackend restores the default (deletes).
    FakeGpuBackend* fake = new FakeGpuBackend();
    ScopedBackend backend(fake);

    std::string dir = (limbo::test::tmp_dir("prefix_cache_test") / "async").string();
    PrefixCache cache;
    cache.init(dir);
    set_model(cache, "model-v1");
    PrefixFingerprint fp = cache.current_fingerprint();

    std::vector<uint8_t> device = pattern(kPrefixBytes, 8);
    CHECK(cache.store(fp, kTokens, kLayers, device.data(), kBytesPerLayer), "store for async");

    std::vector<uint8_t> out(kPrefixBytes, 0);
    std::future<bool> fut = cache.async_restore(fp, out.data());
    CHECK(fut.get(), "async restore resolves true");
    CHECK(out == device, "async restore wrote correct bytes");
    CHECK(cache.l2_resident(fp.hash()), "L2 resident after async restore");

    std::filesystem::remove_all(dir);
}

// (g) prewarm: after eviction, prewarm pulls from L3 into L2; resident afterwards, and the
// device buffer is never touched (prewarm takes no gpu_data and makes no H2D call).
void test_prewarm() {
    // The registry takes ownership: heap-allocate, ScopedBackend restores the default (deletes).
    FakeGpuBackend* fake = new FakeGpuBackend();
    ScopedBackend backend(fake);

    std::string dir = (limbo::test::tmp_dir("prefix_cache_test") / "prewarm").string();
    PrefixCache cache;
    cache.init(dir);
    cache.set_l2_capacity(kPrefixBytes);

    set_model(cache, "model-A");
    PrefixFingerprint fp_a = cache.current_fingerprint();
    std::vector<uint8_t> dev_a = pattern(kPrefixBytes, 9);
    cache.store(fp_a, kTokens, kLayers, dev_a.data(), kBytesPerLayer);

    set_model(cache, "model-B");
    PrefixFingerprint fp_b = cache.current_fingerprint();
    std::vector<uint8_t> dev_b = pattern(kPrefixBytes, 10);
    cache.store(fp_b, kTokens, kLayers, dev_b.data(), kBytesPerLayer);  // evicts A

    set_model(cache, "model-A");
    CHECK(!cache.l2_resident(fp_a.hash()), "A evicted before prewarm");
    int h2d_before = fake->h2d_calls;
    CHECK(cache.prewarm(fp_a), "prewarm of an L3-resident prefix succeeds");
    CHECK(cache.l2_resident(fp_a.hash()), "A resident in L2 after prewarm");
    CHECK(fake->h2d_calls == h2d_before, "prewarm never touched device memory");
    CHECK(!cache.prewarm(fp_b), "prewarm of a non-current fingerprint -> false");

    // After prewarm, restore is an L2 hit with correct bytes.
    std::vector<uint8_t> out(kPrefixBytes, 0);
    CHECK(cache.restore(fp_a, out.data()), "restore after prewarm");
    CHECK(out == dev_a, "bytes correct after prewarm + restore");

    std::filesystem::remove_all(dir);
}

}  // namespace

int main() {
    test_store_restore_roundtrip();
    test_l2_hit_no_l3_reload();
    test_l2_capacity_eviction();
    test_l3_corruption();
    test_fingerprint_mismatch();
    test_async_restore();
    test_prewarm();

    return limbo::test::finish("prefix_cache_test");
}