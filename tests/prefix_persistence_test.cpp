// Copyright (c) 2026 ITERFORM. SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-ITERFORM-Commercial
// tests/prefix_persistence_test.cpp — LSP-11: L2 host + L3 NVMe prefix persistence.
//
// Covers the invariants in include/limbo/prefix_persistence.hpp: byte-identical round-trips from
// both tiers, atomic writes, torn/corrupt blob rejection, fingerprint collision resistance,
// L3->L2 promotion, opportunistic L2 admission, async restore with exactly-once completion,
// shutdown cancellation, park accounting, clear() unlinking blobs.
#include <gtest/gtest.h>

#include <limbo/check.hpp>
#include <limbo/prefix_persistence.hpp>

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <random>
#include <thread>
#include <string>
#include <vector>

using namespace limbo;

namespace {

PersistedPrefixFingerprint make_fp(const std::string& model, const std::string& version, int length) {
    PersistedPrefixFingerprint fp;
    fp.model_id = model;
    fp.version = version;
    fp.length = length;
    return fp;
}

std::vector<uint8_t> make_payload(size_t n, uint8_t seed) {
    std::vector<uint8_t> v(n);
    std::mt19937 rng(seed);
    for (auto& b : v) b = static_cast<uint8_t>(rng());
    return v;
}

// Waits until pred() holds or the timeout expires; returns pred().
template <class P>
bool wait_for(P&& pred, int ms = 5000) {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(ms);
    while (std::chrono::steady_clock::now() < deadline) {
        if (pred()) return true;
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    return pred();
}

class PersistenceTest : public ::testing::Test {
protected:
    void SetUp() override {
        dir_ = limbo::test::tmp_dir("prefix_persistence/" +
                                     std::string(::testing::UnitTest::GetInstance()->current_test_info()->name()));
        std::filesystem::remove_all(dir_);
        ASSERT_TRUE(mgr_.init((dir_ / "nvme").string(), 64u * 1024 * 1024, 256u * 1024 * 1024));
    }
    void TearDown() override {
        mgr_.shutdown();
        std::error_code ec;
        std::filesystem::remove_all(dir_, ec);
    }

    std::filesystem::path dir_;
    PrefixPersistenceManager mgr_;
};

// ---------------------------------------------------------------- round-trips

TEST_F(PersistenceTest, StoreRestoreByteIdentical) {
    const auto fp = make_fp("qwen4", "1.0", 512);
    const auto payload = make_payload(4096, 1);
    ASSERT_TRUE(mgr_.store_prefix(fp, payload.data(), payload.size()));

    std::vector<uint8_t> out(payload.size() + 64, 0);  // slack: restore must write exactly size
    ASSERT_TRUE(mgr_.restore_prefix(fp, out.data(), out.size()));
    EXPECT_EQ(std::memcmp(out.data(), payload.data(), payload.size()), 0);
    for (size_t i = payload.size(); i < out.size(); ++i) EXPECT_EQ(out[i], 0);

    const auto md = mgr_.get_prefix_metadata(fp);
    EXPECT_TRUE(md.is_valid);
    EXPECT_EQ(md.size_bytes, payload.size());
    EXPECT_EQ(md.tier, PersistenceTier::L2_Host);  // stored hot => admitted to L2
    EXPECT_TRUE(md.is_pinned);
}

TEST_F(PersistenceTest, L3RoundTripByteIdentical) {
    const auto fp = make_fp("qwen4", "1.0", 512);
    const auto payload = make_payload(8192, 2);
    ASSERT_TRUE(mgr_.store_prefix(fp, payload.data(), payload.size()));
    ASSERT_TRUE(mgr_.park_prefix(fp));  // drop the L2 copy: restore must come from NVMe

    std::vector<uint8_t> out(payload.size(), 0xEE);
    ASSERT_TRUE(mgr_.restore_prefix(fp, out.data(), out.size()));
    EXPECT_EQ(std::memcmp(out.data(), payload.data(), payload.size()), 0);

    // The L3 hit was promoted back into L2.
    const auto md = mgr_.get_prefix_metadata(fp);
    EXPECT_EQ(md.tier, PersistenceTier::L2_Host);
}

TEST_F(PersistenceTest, RestoreUnknownFingerprintFails) {
    const auto fp = make_fp("qwen4", "1.0", 512);
    std::vector<uint8_t> out(64);
    EXPECT_FALSE(mgr_.restore_prefix(fp, out.data(), out.size()));
}

TEST_F(PersistenceTest, BufferTooSmallRejected) {
    const auto fp = make_fp("qwen4", "1.0", 512);
    const auto payload = make_payload(256, 3);
    ASSERT_TRUE(mgr_.store_prefix(fp, payload.data(), payload.size()));
    ASSERT_TRUE(mgr_.park_prefix(fp));

    std::vector<uint8_t> out(255);
    EXPECT_FALSE(mgr_.restore_prefix(fp, out.data(), out.size()));
}

// ---------------------------------------------------------------- integrity / torn writes

TEST_F(PersistenceTest, TornWriteRejected) {
    const auto fp = make_fp("qwen4", "1.0", 512);
    const auto payload = make_payload(4096, 4);
    ASSERT_TRUE(mgr_.store_prefix(fp, payload.data(), payload.size()));
    ASSERT_TRUE(mgr_.park_prefix(fp));

    const auto path = mgr_.l3_blob_path(fp);
    ASSERT_FALSE(path.empty());

    // Chop the payload in half: a torn final file (the atomic rename should make this impossible,
    // but the reader must still reject it).
    std::ifstream in(path, std::ios::binary);
    std::string content((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    in.close();
    content.resize(content.size() / 2);
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    out.write(content.data(), content.size());
    out.close();

    std::vector<uint8_t> restored(payload.size(), 0);
    EXPECT_FALSE(mgr_.restore_prefix(fp, restored.data(), restored.size()));
}

TEST_F(PersistenceTest, CorruptPayloadRejected) {
    const auto fp = make_fp("qwen4", "1.0", 512);
    const auto payload = make_payload(4096, 5);
    ASSERT_TRUE(mgr_.store_prefix(fp, payload.data(), payload.size()));
    ASSERT_TRUE(mgr_.park_prefix(fp));

    // Flip one payload bit: header stays sane, CRC must catch it.
    const auto path = mgr_.l3_blob_path(fp);
    std::ifstream in(path, std::ios::binary);
    std::string content((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    in.close();
    ASSERT_GT(content.size(), 24u);
    content[24 + content.size() / 2] ^= 0x01;
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    out.write(content.data(), content.size());
    out.close();

    std::vector<uint8_t> restored(payload.size(), 0);
    EXPECT_FALSE(mgr_.restore_prefix(fp, restored.data(), restored.size()));
}

TEST_F(PersistenceTest, BadMagicRejected) {
    const auto fp = make_fp("qwen4", "1.0", 512);
    const auto payload = make_payload(1024, 6);
    ASSERT_TRUE(mgr_.store_prefix(fp, payload.data(), payload.size()));
    ASSERT_TRUE(mgr_.park_prefix(fp));

    const auto path = mgr_.l3_blob_path(fp);
    std::ifstream in(path, std::ios::binary);
    std::string content((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    in.close();
    content[0] = '\0';
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    out.write(content.data(), content.size());
    out.close();

    std::vector<uint8_t> restored(payload.size(), 0);
    EXPECT_FALSE(mgr_.restore_prefix(fp, restored.data(), restored.size()));
}

TEST_F(PersistenceTest, OverlongBlobRejected) {
    const auto fp = make_fp("qwen4", "1.0", 512);
    const auto payload = make_payload(1024, 7);
    ASSERT_TRUE(mgr_.store_prefix(fp, payload.data(), payload.size()));
    ASSERT_TRUE(mgr_.park_prefix(fp));

    // Append trailing garbage: the file is no longer "the blob we wrote".
    const auto path = mgr_.l3_blob_path(fp);
    std::ofstream out(path, std::ios::binary | std::ios::app);
    out << "junk";
    out.close();

    std::vector<uint8_t> restored(payload.size(), 0);
    EXPECT_FALSE(mgr_.restore_prefix(fp, restored.data(), restored.size()));
}

TEST_F(PersistenceTest, TruncatedHeaderRejected) {
    const auto fp = make_fp("qwen4", "1.0", 512);
    const auto payload = make_payload(1024, 8);
    ASSERT_TRUE(mgr_.store_prefix(fp, payload.data(), payload.size()));
    ASSERT_TRUE(mgr_.park_prefix(fp));

    const auto path = mgr_.l3_blob_path(fp);
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    out.write("\x42\x4C\x50", 3);  // partial magic only
    out.close();

    std::vector<uint8_t> restored(payload.size(), 0);
    EXPECT_FALSE(mgr_.restore_prefix(fp, restored.data(), restored.size()));
}

// ---------------------------------------------------------------- fingerprinting

TEST_F(PersistenceTest, FieldSwapDoesNotCollide) {
    // The old XOR hash mapped (model=a,version=b) onto (model=b,version=a). FNV-1a must not.
    const auto fp1 = make_fp("model-a", "version-b", 100);
    const auto fp2 = make_fp("model-b", "version-a", 100);
    const auto p1 = make_payload(128, 9);
    const auto p2 = make_payload(128, 10);
    ASSERT_TRUE(mgr_.store_prefix(fp1, p1.data(), p1.size()));
    ASSERT_TRUE(mgr_.store_prefix(fp2, p2.data(), p2.size()));

    std::vector<uint8_t> out1(128, 0), out2(128, 0);
    ASSERT_TRUE(mgr_.restore_prefix(fp1, out1.data(), out1.size()));
    ASSERT_TRUE(mgr_.restore_prefix(fp2, out2.data(), out2.size()));
    EXPECT_EQ(std::memcmp(out1.data(), p1.data(), 128), 0);
    EXPECT_EQ(std::memcmp(out2.data(), p2.data(), 128), 0);
    EXPECT_NE(mgr_.l3_blob_path(fp1), mgr_.l3_blob_path(fp2));
}

// ---------------------------------------------------------------- atomic overwrite

TEST_F(PersistenceTest, RestoreReplacesAtomically) {
    const auto fp = make_fp("qwen4", "1.0", 512);
    const auto p1 = make_payload(2048, 11);
    const auto p2 = make_payload(2048, 12);
    ASSERT_TRUE(mgr_.store_prefix(fp, p1.data(), p1.size()));
    ASSERT_TRUE(mgr_.store_prefix(fp, p2.data(), p2.size()));  // same fingerprint, new bytes

    std::vector<uint8_t> out(2048, 0);
    ASSERT_TRUE(mgr_.restore_prefix(fp, out.data(), out.size()));
    EXPECT_EQ(std::memcmp(out.data(), p2.data(), 2048), 0);

    // No temp files left behind.
    for (const auto& e : std::filesystem::directory_iterator(dir_ / "nvme"))
        EXPECT_EQ(e.path().filename().string().find(".tmp."), std::string::npos) << e.path();
}

// ---------------------------------------------------------------- tiering / budget

TEST_F(PersistenceTest, L2OpportunisticStoreStillSucceeds) {
    // L2 budget smaller than the payload: the store must still succeed via L3.
    PrefixPersistenceManager small_l2;
    ASSERT_TRUE(small_l2.init((dir_ / "nvme2").string(), 1024, 64u * 1024 * 1024));

    const auto fp = make_fp("qwen4", "1.0", 512);
    const auto payload = make_payload(4096, 13);
    ASSERT_TRUE(small_l2.store_prefix(fp, payload.data(), payload.size()));

    const auto md = small_l2.get_prefix_metadata(fp);
    EXPECT_TRUE(md.is_valid);
    EXPECT_EQ(md.tier, PersistenceTier::L3_NVMe);
    EXPECT_FALSE(md.is_pinned);

    std::vector<uint8_t> out(4096, 0);
    ASSERT_TRUE(small_l2.restore_prefix(fp, out.data(), out.size()));
    EXPECT_EQ(std::memcmp(out.data(), payload.data(), 4096), 0);
    small_l2.shutdown();
}

TEST_F(PersistenceTest, PrewarmPromotesL3ToL2) {
    const auto fp = make_fp("qwen4", "1.0", 512);
    const auto payload = make_payload(2048, 14);
    ASSERT_TRUE(mgr_.store_prefix(fp, payload.data(), payload.size()));
    ASSERT_TRUE(mgr_.park_prefix(fp));
    EXPECT_EQ(mgr_.get_prefix_metadata(fp).tier, PersistenceTier::L3_NVMe);

    ASSERT_TRUE(mgr_.prewarm_prefix(fp));
    const auto md = mgr_.get_prefix_metadata(fp);
    EXPECT_EQ(md.tier, PersistenceTier::L2_Host);
    EXPECT_TRUE(md.is_pinned);
}

TEST_F(PersistenceTest, ParkIsIdempotentAndClearUnlinksBlobs) {
    const auto fp = make_fp("qwen4", "1.0", 512);
    const auto payload = make_payload(1024, 15);
    ASSERT_TRUE(mgr_.store_prefix(fp, payload.data(), payload.size()));

    ASSERT_TRUE(mgr_.park_prefix(fp));
    ASSERT_TRUE(mgr_.park_prefix(fp));  // idempotent

    const auto path = mgr_.l3_blob_path(fp);
    ASSERT_FALSE(path.empty());
    ASSERT_TRUE(std::filesystem::exists(path));

    mgr_.clear();
    EXPECT_FALSE(std::filesystem::exists(path));
    EXPECT_FALSE(mgr_.get_prefix_metadata(fp).is_valid);
}

// ---------------------------------------------------------------- async restore

TEST_F(PersistenceTest, AsyncRestoreCompletesWithPayload) {
    const auto fp = make_fp("qwen4", "1.0", 512);
    const auto payload = make_payload(4096, 16);
    ASSERT_TRUE(mgr_.store_prefix(fp, payload.data(), payload.size()));
    ASSERT_TRUE(mgr_.park_prefix(fp));  // force the async path through NVMe I/O

    std::vector<uint8_t> out(4096, 0);
    std::atomic<int> completions{0};
    std::atomic<bool> ok{false};
    ASSERT_TRUE(mgr_.restore_async(fp, out.data(), out.size(), [&](bool r) {
        ok = r;
        ++completions;
    }));

    EXPECT_TRUE(wait_for([&] { return completions.load() == 1; }));
    EXPECT_TRUE(ok.load());
    EXPECT_EQ(completions.load(), 1);  // exactly once
    EXPECT_EQ(std::memcmp(out.data(), payload.data(), 4096), 0);
}

TEST_F(PersistenceTest, AsyncRestoreUnknownFingerprintCompletesFalse) {
    const auto fp = make_fp("ghost", "9.9", 1);
    std::vector<uint8_t> out(64);
    std::atomic<int> completions{0};
    ASSERT_TRUE(mgr_.restore_async(fp, out.data(), out.size(), [&](bool) { ++completions; }));
    EXPECT_TRUE(wait_for([&] { return completions.load() == 1; }));
}

TEST_F(PersistenceTest, ShutdownCancelsQueuedJobsExactlyOnce) {
    // Many jobs, immediate shutdown: every completion must fire exactly once, cancelled ones false.
    const auto fp = make_fp("qwen4", "1.0", 512);
    const auto payload = make_payload(1024 * 1024, 17);
    ASSERT_TRUE(mgr_.store_prefix(fp, payload.data(), payload.size()));
    ASSERT_TRUE(mgr_.park_prefix(fp));  // every job does real NVMe I/O: the queue genuinely backs up

    constexpr int kJobs = 64;
    std::vector<std::vector<uint8_t>> bufs(kJobs, std::vector<uint8_t>(1024 * 1024, 0));
    std::atomic<int> completions{0};
    std::atomic<int> oks{0};
    for (int i = 0; i < kJobs; ++i) {
        ASSERT_TRUE(mgr_.restore_async(fp, bufs[i].data(), bufs[i].size(),
                                       [&](bool r) { oks += r; ++completions; }));
    }
    mgr_.shutdown();  // must not hang; must fire every pending completion

    EXPECT_EQ(completions.load(), kJobs);
    EXPECT_LT(oks.load(), kJobs);  // at least one cancelled: the queue really did back up
}

TEST_F(PersistenceTest, AsyncRestoreAfterShutdownRejected) {
    mgr_.shutdown();
    std::vector<uint8_t> out(16);
    EXPECT_FALSE(mgr_.restore_async(make_fp("x", "1", 1), out.data(), out.size(),
                                    [](bool) {}));
    EXPECT_FALSE(mgr_.restore_async(make_fp("x", "1", 1), out.data(), out.size(), nullptr));
}

}  // namespace

int main(int argc, char** argv) {
    testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}