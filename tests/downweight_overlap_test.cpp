// Copyright (c) 2026 ITERFORM. SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-ITERFORM-Commercial
// tests/downweight_overlap_test.cpp — LSP-16: overlap down-weight fill with gate/up projection.
//
// Exercises the split-fill schedule against a recording fake backend: exact call ordering on the
// overlap path, one-stream fallback, the full gating matrix, event create-once/re-record reuse,
// aux-failure serialization, and event destruction at teardown.
#include <gtest/gtest.h>

#include <limbo/downweight_overlap.hpp>

#include <string>
#include <vector>

using namespace limbo;

namespace {

struct FillCall {
    std::string op;  // "fill", "create", "record", "wait", "destroy"
    uint64_t stream = 0;
    void* dst = nullptr;
    const void* src = nullptr;
    size_t bytes = 0;
    uint64_t event = 0;
};

class FakeBackend : public StreamFillBackend {
public:
    bool async_fill(uint64_t stream, void* dst, const void* src, size_t bytes) override {
        calls_.push_back({"fill", stream, dst, src, bytes, 0});
        if (fail_fill_stream_ != 0 && stream == fail_fill_stream_) return false;
        return true;
    }
    uint64_t create_event(uint64_t stream) override {
        const uint64_t h = ++next_event_;
        calls_.push_back({"create", stream, nullptr, nullptr, 0, h});  // record the returned handle
        return h;
    }
    bool record_event(uint64_t event, uint64_t stream) override {
        calls_.push_back({"record", stream, nullptr, nullptr, 0, event});
        return true;
    }
    bool wait_event(uint64_t stream, uint64_t event) override {
        calls_.push_back({"wait", stream, nullptr, nullptr, 0, event});
        return true;
    }
    void destroy_event(uint64_t event) override {
        calls_.push_back({"destroy", 0, nullptr, nullptr, 0, event});
    }

    const std::vector<FillCall>& calls() const { return calls_; }
    void fail_fill_on(uint64_t stream) { fail_fill_stream_ = stream; }

private:
    std::vector<FillCall> calls_;
    uint64_t next_event_ = 0;
    uint64_t fail_fill_stream_ = 0;
};

constexpr uint64_t kMain = 101;
constexpr uint64_t kAux = 202;

DownWeightConfig eligible_config() {
    DownWeightConfig cfg;
    cfg.rows = 4;
    cfg.planes = 2;
    cfg.fused_slab = true;
    cfg.use_aux_stream = true;
    cfg.use_pdl = false;
    cfg.cache_full = false;
    return cfg;
}

// Single-segment planes over the test's int buffers (src == dst is fine: the backend records both).
struct OneSeg {
    FillSegment up[1];
    FillSegment down[1];
    OneSeg(int& up_buf, int& down_buf, size_t n) {
        up[0] = FillSegment{&up_buf, &up_buf, n};
        down[0] = FillSegment{&down_buf, &down_buf, n};
    }
};

class DownWeightTest : public ::testing::Test {
protected:
    void SetUp() override {
        recorded_ = new FakeBackend();
        register_stream_fill_backend(recorded_);  // the registry takes ownership
    }
    void TearDown() override { register_stream_fill_backend(nullptr); }

    FakeBackend* recorded_ = nullptr;
};

TEST_F(DownWeightTest, InitRejectsZeroMainStream) {
    DownWeightOverlap ov;
    EXPECT_FALSE(ov.init(0, kAux));
    EXPECT_TRUE(ov.init(kMain, kAux));
    EXPECT_TRUE(ov.init(kMain, kAux));  // idempotent
}

TEST_F(DownWeightTest, OverlapPathExactOrdering) {
    DownWeightOverlap ov;
    ASSERT_TRUE(ov.init(kMain, kAux));

    int up_buf = 0, down_buf = 0;
    OneSeg segs(up_buf, down_buf, 2048);
    segs.up[0].bytes = 4096;
    ASSERT_TRUE(ov.split_fill(eligible_config(), segs.up, 1, segs.down, 1));
    EXPECT_TRUE(ov.is_overlap_enabled());

    const auto& calls = recorded_->calls();
    ASSERT_EQ(calls.size(), 6u);
    // Events are created up front (once), then: up fill on main, its event, down fill on aux,
    // the down_ready event.
    EXPECT_EQ(calls[0].op, "create");
    EXPECT_EQ(calls[0].stream, kMain);
    EXPECT_EQ(calls[1].op, "create");
    EXPECT_EQ(calls[1].stream, kAux);
    EXPECT_EQ(calls[2].op, "fill");
    EXPECT_EQ(calls[2].stream, kMain);
    EXPECT_EQ(calls[2].dst, &up_buf);
    EXPECT_EQ(calls[2].src, &up_buf);
    EXPECT_EQ(calls[2].bytes, 4096u);
    EXPECT_EQ(calls[3].op, "record");
    EXPECT_EQ(calls[3].stream, kMain);
    EXPECT_EQ(calls[3].event, calls[0].event);  // the fill_event handle
    EXPECT_EQ(calls[4].op, "fill");
    EXPECT_EQ(calls[4].stream, kAux);
    EXPECT_EQ(calls[4].dst, &down_buf);
    EXPECT_EQ(calls[4].src, &down_buf);
    EXPECT_EQ(calls[4].bytes, 2048u);
    EXPECT_EQ(calls[5].op, "record");
    EXPECT_EQ(calls[5].stream, kAux);
    EXPECT_EQ(calls[5].event, calls[1].event);  // the down_ready handle

    const auto st = ov.get_state();
    EXPECT_EQ(st.main_stream, kMain);
    EXPECT_EQ(st.aux_stream, kAux);
    EXPECT_EQ(st.fill_event, calls[0].event);
    EXPECT_EQ(st.down_ready_event, calls[1].event);
}

TEST_F(DownWeightTest, WaitForDownWaitsOnDownReadyEvent) {
    DownWeightOverlap ov;
    ASSERT_TRUE(ov.init(kMain, kAux));

    int up_buf = 0, down_buf = 0;
    OneSeg segs(up_buf, down_buf, 64);
    ASSERT_TRUE(ov.split_fill(eligible_config(), segs.up, 1, segs.down, 1));
    ov.wait_for_down();

    const auto& calls = recorded_->calls();
    ASSERT_FALSE(calls.empty());
    const auto& last = calls.back();
    EXPECT_EQ(last.op, "wait");
    EXPECT_EQ(last.stream, kMain);
    EXPECT_EQ(last.event, ov.get_state().down_ready_event);
}

TEST_F(DownWeightTest, WaitWithoutOverlapIsNoOp) {
    DownWeightOverlap ov;
    ASSERT_TRUE(ov.init(kMain, kAux));
    ov.wait_for_down();  // never split-filled: nothing to wait for
    EXPECT_TRUE(recorded_->calls().empty());
}

TEST_F(DownWeightTest, FallbackIsOneStreamSerial) {
    DownWeightOverlap ov;
    ASSERT_TRUE(ov.init(kMain, kAux));

    int up_buf = 0, down_buf = 0;
    DownWeightConfig cfg = eligible_config();
    cfg.rows = 1;  // gate: single row
    OneSeg segs(up_buf, down_buf, 64);
    EXPECT_FALSE(ov.split_fill(cfg, segs.up, 1, segs.down, 1));
    EXPECT_FALSE(ov.is_overlap_enabled());

    const auto& calls = recorded_->calls();
    ASSERT_EQ(calls.size(), 2u);
    EXPECT_EQ(calls[0].op, "fill");
    EXPECT_EQ(calls[0].stream, kMain);
    EXPECT_EQ(calls[0].dst, &up_buf);
    EXPECT_EQ(calls[1].op, "fill");
    EXPECT_EQ(calls[1].stream, kMain);  // both fills on main
    EXPECT_EQ(calls[1].dst, &down_buf);
}

TEST_F(DownWeightTest, GatingMatrix) {
    struct Case {
        const char* name;
        DownWeightConfig cfg;
        uint64_t aux;
    };
    auto base = eligible_config();
    auto with = [](DownWeightConfig c, auto mutate) {
        mutate(c);
        return c;
    };
    const std::vector<Case> cases = {
        {"cache_full", with(base, [](DownWeightConfig& c) { c.cache_full = true; }), kAux},
        {"planes_3", with(base, [](DownWeightConfig& c) { c.planes = 3; }), kAux},
        {"not_fused", with(base, [](DownWeightConfig& c) { c.fused_slab = false; }), kAux},
        {"no_aux_requested", with(base, [](DownWeightConfig& c) { c.use_aux_stream = false; }), kAux},
        {"pdl", with(base, [](DownWeightConfig& c) { c.use_pdl = true; }), kAux},
        {"aux_null", base, 0},
    };

    for (const auto& tc : cases) {
        // The registry owns what it is given: hand it a fresh heap backend per case and read
        // it back. TearDown's register(nullptr) deletes the last one.
        register_stream_fill_backend(new FakeBackend());
        auto* local = static_cast<FakeBackend*>(stream_fill_backend());
        DownWeightOverlap ov;
        ASSERT_TRUE(ov.init(kMain, tc.aux));
        int up_buf = 0, down_buf = 0;
        OneSeg segs(up_buf, down_buf, 64);
        EXPECT_FALSE(ov.split_fill(tc.cfg, segs.up, 1, segs.down, 1)) << tc.name;
        EXPECT_FALSE(ov.is_overlap_enabled()) << tc.name;
        // Fallback = exactly two main-stream fills, no events.
        ASSERT_EQ(local->calls().size(), 2u) << tc.name;
        EXPECT_EQ(local->calls()[0].stream, kMain) << tc.name;
        EXPECT_EQ(local->calls()[1].stream, kMain) << tc.name;
        for (const auto& call : local->calls()) EXPECT_NE(call.op, "create") << tc.name;
    }
}

TEST_F(DownWeightTest, EventsCreatedOnceAndReRecorded) {
    DownWeightOverlap ov;
    ASSERT_TRUE(ov.init(kMain, kAux));

    int up_buf = 0, down_buf = 0;
    OneSeg segs(up_buf, down_buf, 64);
    ASSERT_TRUE(ov.split_fill(eligible_config(), segs.up, 1, segs.down, 1));
    ASSERT_TRUE(ov.split_fill(eligible_config(), segs.up, 1, segs.down, 1));  // second fill
    ASSERT_TRUE(ov.split_fill(eligible_config(), segs.up, 1, segs.down, 1));  // third

    int creates = 0, records = 0;
    for (const auto& call : recorded_->calls()) {
        if (call.op == "create") ++creates;
        if (call.op == "record") ++records;
    }
    EXPECT_EQ(creates, 2);  // one fill_event + one down_ready_event, ever
    EXPECT_EQ(records, 6);  // two records per split_fill x 3
}

TEST_F(DownWeightTest, AuxFailureSerializesOnMain) {
    DownWeightOverlap ov;
    ASSERT_TRUE(ov.init(kMain, kAux));
    recorded_->fail_fill_on(kAux);  // aux fills fail

    int up_buf = 0, down_buf = 0;
    OneSeg segs(up_buf, down_buf, 64);
    EXPECT_FALSE(ov.split_fill(eligible_config(), segs.up, 1, segs.down, 1));
    EXPECT_FALSE(ov.is_overlap_enabled());

    // The down fill must still have been issued — on the main stream.
    bool down_on_main = false;
    for (const auto& call : recorded_->calls()) {
        if (call.op == "fill" && call.stream == kMain && call.dst == &down_buf) down_on_main = true;
    }
    EXPECT_TRUE(down_on_main);
}

TEST_F(DownWeightTest, DestructorDestroysEvents) {
    uint64_t fill_ev = 0, ready_ev = 0;
    {
        DownWeightOverlap ov;
        ASSERT_TRUE(ov.init(kMain, kAux));
        int up_buf = 0, down_buf = 0;
        OneSeg segs(up_buf, down_buf, 64);
        ASSERT_TRUE(ov.split_fill(eligible_config(), segs.up, 1, segs.down, 1));
        fill_ev = ov.get_state().fill_event;
        ready_ev = ov.get_state().down_ready_event;
    }  // ov destroyed here

    bool destroyed_fill = false, destroyed_ready = false;
    for (const auto& call : recorded_->calls()) {
        if (call.op == "destroy" && call.event == fill_ev) destroyed_fill = true;
        if (call.op == "destroy" && call.event == ready_ev) destroyed_ready = true;
    }
    EXPECT_TRUE(destroyed_fill);
    EXPECT_TRUE(destroyed_ready);
}

TEST_F(DownWeightTest, NotInitializedOrNullDstRejected) {
    DownWeightOverlap ov;
    int buf = 0;
    FillSegment seg[1] = {FillSegment{&buf, &buf, 64}};
    EXPECT_FALSE(ov.split_fill(eligible_config(), seg, 1, seg, 1));

    ASSERT_TRUE(ov.init(kMain, kAux));
    EXPECT_FALSE(ov.split_fill(eligible_config(), nullptr, 1, seg, 1));   // null up plane
    EXPECT_FALSE(ov.split_fill(eligible_config(), seg, 0, seg, 1));        // empty up plane
    EXPECT_FALSE(ov.split_fill(eligible_config(), seg, 1, nullptr, 1));   // null down plane
    EXPECT_FALSE(ov.split_fill(eligible_config(), seg, 1, seg, 0));        // empty down plane
    FillSegment null_dst[1] = {FillSegment{&buf, nullptr, 64}};
    EXPECT_FALSE(ov.split_fill(eligible_config(), null_dst, 1, seg, 1));  // null dst segment
    FillSegment null_src[1] = {FillSegment{nullptr, &buf, 64}};
    EXPECT_FALSE(ov.split_fill(eligible_config(), seg, 1, null_src, 1));  // null src segment
}

// The q4e shape: the up plane is two segments (gate and up are separate host buffers filling one
// contiguous slab), the down plane one. The schedule must issue both up segments on main before
// the fill_event, and the down segment on aux.
TEST_F(DownWeightTest, MultiSegmentUpPlane) {
    DownWeightOverlap ov;
    ASSERT_TRUE(ov.init(kMain, kAux));

    int gate_buf = 0, up_buf = 0, down_buf = 0;
    const FillSegment up[2] = {FillSegment{&gate_buf, &gate_buf, 64}, FillSegment{&up_buf, &up_buf, 64}};
    const FillSegment down[1] = {FillSegment{&down_buf, &down_buf, 64}};
    ASSERT_TRUE(ov.split_fill(eligible_config(), up, 2, down, 1));

    int fills = 0;
    for (const auto& call : recorded_->calls()) {
        if (call.op != "fill") continue;
        ++fills;
        if (fills <= 2) EXPECT_EQ(call.stream, kMain);
        else EXPECT_EQ(call.stream, kAux);
    }
    EXPECT_EQ(fills, 3);
    // gate segment first on main, then up, then the event, then down on aux
    int i = 0;
    for (const auto& call : recorded_->calls()) {
        if (call.op == "fill" && call.stream == kMain) {
            EXPECT_EQ(call.dst, i == 0 ? &gate_buf : &up_buf);
            ++i;
        }
    }
    EXPECT_EQ(i, 2);
}

}  // namespace

int main(int argc, char** argv) {
    testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}