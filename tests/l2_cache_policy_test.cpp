// Copyright (c) 2026 ITERFORM. SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-ITERFORM-Commercial
// tests/l2_cache_policy_test.cpp — LSP-20: L2 cache policy for hot metadata.
//
// Exercises the policy logic against a recording fake backend: budget enforcement, LRU eviction,
// clamping, idempotent removal, reconfig drops, exactly-once backend calls.
#include <gtest/gtest.h>

#include <limbo/l2_cache_policy.hpp>

#include <string>
#include <vector>

using namespace limbo;

namespace {

struct BackendCall {
    std::string op;  // "set" or "clear"
    void* stream;
    void* base;
    size_t bytes;
    float hit_ratio;
};

class RecordingBackend : public L2WindowBackend {
public:
    bool set_window(void* stream, void* base, size_t bytes, float hit_ratio) override {
        calls_.push_back({"set", stream, base, bytes, hit_ratio});
        return accept_;
    }
    void clear_window(void* stream) override {
        calls_.push_back({"clear", stream, nullptr, 0, 0.0f});
    }

    const std::vector<BackendCall>& calls() const { return calls_; }
    void set_accept(bool a) { accept_ = a; }

private:
    std::vector<BackendCall> calls_;
    bool accept_ = true;
};

class L2PolicyTest : public ::testing::Test {
protected:
    void SetUp() override {
        recorded_ = new RecordingBackend();
        register_l2_window_backend(recorded_);  // the registry takes ownership
    }
    void TearDown() override {
        register_l2_window_backend(nullptr);  // registry deletes the backend
    }

    RecordingBackend* recorded_ = nullptr;
};

// A structure larger than the whole budget is rejected without eviction churn.
TEST_F(L2PolicyTest, DisabledIsNoOp) {
    L2CachePolicyManager mgr;
    mgr.init(L2CachePolicyConfig{});  // enabled=false
    EXPECT_FALSE(mgr.is_enabled());

    int dummy = 0;
    auto res = mgr.apply_policy(&dummy, &dummy, 1024);
    EXPECT_FALSE(res.policy_applied);
    EXPECT_TRUE(res.windows.empty());
    EXPECT_TRUE(recorded_->calls().empty());
}

TEST_F(L2PolicyTest, ApplyRegistersWindowWithBackendCall) {
    L2CachePolicyConfig cfg;
    cfg.enabled = true;
    cfg.window_size = 4096;
    cfg.num_windows = 2;
    L2CachePolicyManager mgr;
    mgr.init(cfg);

    int s1 = 0, s2 = 0, a = 0, b = 0;  // distinct streams: one window per stream
    auto r1 = mgr.apply_policy(&s1, &a, 2048);
    EXPECT_TRUE(r1.policy_applied);
    ASSERT_EQ(r1.windows.size(), 1u);
    EXPECT_EQ(r1.windows[0], &a);
    EXPECT_EQ(r1.total_size, 2048u);

    auto r2 = mgr.apply_policy(&s2, &b, 1024);
    EXPECT_TRUE(r2.policy_applied);
    EXPECT_EQ(r2.windows.size(), 2u);
    EXPECT_EQ(r2.total_size, 3072u);

    const auto& calls = recorded_->calls();
    ASSERT_EQ(calls.size(), 2u);
    EXPECT_EQ(calls[0].op, "set");
    EXPECT_EQ(calls[0].base, &a);
    EXPECT_EQ(calls[0].bytes, 2048u);
    EXPECT_FLOAT_EQ(calls[0].hit_ratio, 1.0f);
    EXPECT_EQ(calls[0].stream, &s1);
}

TEST_F(L2PolicyTest, WindowClampedToPerWindowCap) {
    L2CachePolicyConfig cfg;
    cfg.enabled = true;
    cfg.window_size = 1024;
    cfg.num_windows = 4;
    L2CachePolicyManager mgr;
    mgr.init(cfg);

    int s = 0, big = 0;
    auto r = mgr.apply_policy(&s, &big, 8192);  // 8x the cap
    EXPECT_TRUE(r.policy_applied);
    EXPECT_EQ(r.total_size, 1024u);  // clamped

    const auto& calls = recorded_->calls();
    ASSERT_EQ(calls.size(), 1u);
    EXPECT_EQ(calls[0].bytes, 1024u);
    EXPECT_LT(calls[0].hit_ratio, 1.0f);  // attenuated: only part of the structure is persisting
    EXPECT_GT(calls[0].hit_ratio, 0.0f);
}

TEST_F(L2PolicyTest, CountBudgetEvictsLRU) {
    L2CachePolicyConfig cfg;
    cfg.enabled = true;
    cfg.window_size = 1024 * 1024;
    cfg.num_windows = 2;
    L2CachePolicyManager mgr;
    mgr.init(cfg);

    // One window per stream: three distinct streams, budget two.
    int s1 = 0, s2 = 0, s3 = 0, a = 0, b = 0, c = 0;
    mgr.apply_policy(&s1, &a, 512);
    mgr.apply_policy(&s2, &b, 512);
    auto r = mgr.apply_policy(&s3, &c, 512);  // over count budget: evict a (oldest)

    EXPECT_TRUE(r.policy_applied);
    ASSERT_EQ(r.windows.size(), 2u);
    EXPECT_EQ(r.windows[0], &b);
    EXPECT_EQ(r.windows[1], &c);

    int clears = 0, sets = 0;
    for (const auto& call : recorded_->calls()) {
        if (call.op == "clear") ++clears;
        if (call.op == "set") ++sets;
    }
    EXPECT_EQ(sets, 3);
    EXPECT_EQ(clears, 1);  // exactly the oldest window
}

// With clamping, every window is <= window_size, so the total can never exceed
// window_size * num_windows; eviction is driven by the window count. Verify the total budget
// invariant holds across many registrations.
TEST_F(L2PolicyTest, TotalNeverExceedsBudget) {
    L2CachePolicyConfig cfg;
    cfg.enabled = true;
    cfg.window_size = 1024;
    cfg.num_windows = 4;  // total budget 4096
    L2CachePolicyManager mgr;
    mgr.init(cfg);

    int streams[6] = {};
    int bufs[6] = {};
    for (int i = 0; i < 6; ++i) {
        auto r = mgr.apply_policy(&streams[i], &bufs[i], 1024);
        EXPECT_TRUE(r.policy_applied);
        EXPECT_LE(r.windows.size(), 4u);
        EXPECT_LE(r.total_size, 4096u);
    }
    auto final_r = mgr.apply_policy(&streams[5], &bufs[5], 1024);  // replaces the newest
    ASSERT_EQ(final_r.windows.size(), 4u);
    EXPECT_EQ(final_r.total_size, 4096u);

    // 6 registrations evict the oldest 2; the 7th replaces the newest (its clear counts too).
    int clears = 0;
    for (const auto& call : recorded_->calls()) if (call.op == "clear") ++clears;
    EXPECT_EQ(clears, 3);
}

TEST_F(L2PolicyTest, SameStreamReplacesOldWindow) {
    L2CachePolicyConfig cfg;
    cfg.enabled = true;
    L2CachePolicyManager mgr;
    mgr.init(cfg);

    int s = 0, a = 0, b = 0;
    mgr.apply_policy(&s, &a, 512);
    auto r = mgr.apply_policy(&s, &b, 512);  // same stream: replaces a
    ASSERT_EQ(r.windows.size(), 1u);
    EXPECT_EQ(r.windows[0], &b);

    // The old window was cleared before the new one was set.
    const auto& calls = recorded_->calls();
    ASSERT_EQ(calls.size(), 3u);
    EXPECT_EQ(calls[0].op, "set");
    EXPECT_EQ(calls[0].base, &a);
    EXPECT_EQ(calls[1].op, "clear");
    EXPECT_EQ(calls[2].op, "set");
    EXPECT_EQ(calls[2].base, &b);
}

// Size alone never rejects: an oversize structure is clamped to the window cap and registered.
TEST_F(L2PolicyTest, OversizeIsClampedNotRejected) {
    L2CachePolicyConfig cfg;
    cfg.enabled = true;
    cfg.window_size = 1024;
    cfg.num_windows = 2;
    L2CachePolicyManager mgr;
    mgr.init(cfg);

    int s = 0, huge = 0;
    auto r = mgr.apply_policy(&s, &huge, 4096);  // 4x the per-window cap
    EXPECT_TRUE(r.policy_applied);
    ASSERT_EQ(r.windows.size(), 1u);
    EXPECT_EQ(r.windows[0], &huge);
    EXPECT_EQ(r.total_size, 1024u);  // clamped

    const auto& calls = recorded_->calls();
    ASSERT_EQ(calls.size(), 1u);
    EXPECT_EQ(calls[0].bytes, 1024u);
    EXPECT_LT(calls[0].hit_ratio, 1.0f);
}

TEST_F(L2PolicyTest, RemoveIsIdempotent) {
    L2CachePolicyConfig cfg;
    cfg.enabled = true;
    L2CachePolicyManager mgr;
    mgr.init(cfg);

    int s = 0, a = 0;
    mgr.apply_policy(&s, &a, 512);
    EXPECT_TRUE(mgr.remove_policy(&s, &a));
    EXPECT_FALSE(mgr.remove_policy(&s, &a));  // idempotent: no second backend call

    int clears = 0;
    for (const auto& call : recorded_->calls()) if (call.op == "clear") ++clears;
    EXPECT_EQ(clears, 1);
}

TEST_F(L2PolicyTest, BackendRefusalLeavesRegistryUnchanged) {
    L2CachePolicyConfig cfg;
    cfg.enabled = true;
    L2CachePolicyManager mgr;
    mgr.init(cfg);

    int s = 0, a = 0;
    recorded_->set_accept(false);
    auto r = mgr.apply_policy(&s, &a, 512);
    EXPECT_FALSE(r.policy_applied);
    EXPECT_TRUE(r.windows.empty());

    recorded_->set_accept(true);
    auto r2 = mgr.apply_policy(&s, &a, 512);
    EXPECT_TRUE(r2.policy_applied);  // retry after the backend recovers works
}

TEST_F(L2PolicyTest, ReconfigDropsOldWindows) {
    L2CachePolicyConfig cfg;
    cfg.enabled = true;
    L2CachePolicyManager mgr;
    mgr.init(cfg);

    int s = 0, a = 0;
    mgr.apply_policy(&s, &a, 512);

    cfg.window_size = 2048;  // reconfig
    mgr.init(cfg);
    auto r = mgr.apply_policy(&s, &a, 512);
    EXPECT_TRUE(r.policy_applied);
    EXPECT_EQ(r.windows.size(), 1u);  // old window was dropped, not duplicated
}

TEST_F(L2PolicyTest, ClearDropsEverything) {
    L2CachePolicyConfig cfg;
    cfg.enabled = true;
    L2CachePolicyManager mgr;
    mgr.init(cfg);

    int s1 = 0, s2 = 0, a = 0, b = 0;
    mgr.apply_policy(&s1, &a, 512);
    mgr.apply_policy(&s2, &b, 512);
    mgr.clear();

    int clears = 0;
    for (const auto& call : recorded_->calls()) if (call.op == "clear") ++clears;
    EXPECT_EQ(clears, 2);
    EXPECT_FALSE(mgr.remove_policy(&s1, &a));  // gone
}

TEST_F(L2PolicyTest, NullAndZeroInputsRejected) {
    L2CachePolicyConfig cfg;
    cfg.enabled = true;
    L2CachePolicyManager mgr;
    mgr.init(cfg);

    int s = 0, a = 0;
    EXPECT_FALSE(mgr.apply_policy(nullptr, &a, 512).policy_applied);
    EXPECT_FALSE(mgr.apply_policy(&s, nullptr, 512).policy_applied);
    EXPECT_FALSE(mgr.apply_policy(&s, &a, 0).policy_applied);
    EXPECT_TRUE(recorded_->calls().empty());
}

}  // namespace

int main(int argc, char** argv) {
    testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}