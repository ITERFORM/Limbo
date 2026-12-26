// Copyright (c) 2026 ITERFORM. SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-ITERFORM-Commercial
// tests/batch_plan_test.cpp — Unit tests for limbo::batch OOP batching primitives:
//   PrefillBatchPlan, ExpertGroupPlan, LcpCoalescer, and PrefixStoreBridge.
#include <cstdint>
#include <unordered_map>
#include <vector>

#include "limbo/batch_plan.hpp"
#include "limbo/check.hpp"

namespace {

using limbo::batch::ExpertGroupPlan;
using limbo::batch::LcpCoalescer;
using limbo::batch::PrefillBatchPlan;
using limbo::batch::PrefillRun;
using limbo::batch::PrefixStoreBridge;

void test_prefill_batch_plan() {
    const int32_t t0[] = {10, 11, 12, 13};
    const int32_t t1[] = {20, 21};
    const int32_t t2[] = {30, 31, 32};
    const int32_t t3[] = {40, 41, 42, 43, 44};
    const PrefillRun runs[4] = {
        {0, t0, 4, 0},
        {1, t1, 2, 16},
        {2, t2, 3, 64},
        {3, t3, 5, 128},
    };
    const PrefillBatchPlan plan = PrefillBatchPlan::build(runs, 4, 64, 256);
    CHECK(plan.valid(), "4-slot PrefillBatchPlan valid");
    CHECK(plan.n_runs() == 4, "n_runs == 4");
    CHECK(plan.total_tokens() == 14, "total_tokens == 14");
    CHECK(plan.row_offset(0) == 0 && plan.row_offset(1) == 4 && plan.row_offset(2) == 6 && plan.row_offset(3) == 9,
          "contiguous row offsets");

    std::vector<int32_t> packed(size_t(plan.total_tokens()), -1);
    plan.pack_tokens(packed.data());
    const std::vector<int32_t> expect = {10, 11, 12, 13, 20, 21, 30, 31, 32, 40, 41, 42, 43, 44};
    CHECK(packed == expect, "pack_tokens matches exact slot order");

    // Duplicate slot rejected (prevents KV/GDN state race)
    const PrefillRun dup[2] = {{1, t0, 4, 0}, {1, t1, 2, 4}};
    CHECK(!PrefillBatchPlan::build(dup, 2, 64, 256).valid(), "duplicate slot rejected");

    // Exceeds max_tokens rejected
    CHECK(!PrefillBatchPlan::build(runs, 4, 10, 256).valid(), "over max_tokens rejected");

    // Exceeds n_ctx rejected
    CHECK(!PrefillBatchPlan::build(runs, 4, 64, 130).valid(), "over n_ctx rejected");
}

void test_expert_group_plan() {
    // 4 slots x 4 experts = 16 pairs with heavy overlap on experts 7 and 2
    const int32_t ids[16] = {
        7, 2, 15, 3,
        2, 7, 9,  7,
        7, 2, 7,  3,
        7, 9, 2,  15,
    };
    ExpertGroupPlan g;
    g.build(ids, 16);
    CHECK(g.n_pairs() == 16, "all 16 valid pairs included");
    CHECK(g.unique_experts() == 5, "5 unique experts (2, 3, 7, 9, 15)");
    CHECK(g.reuse_factor() > 3.0, "reuse factor > 3x");

    // Verify order is non-decreasing by expert_id and stable within equal expert_ids
    for (int i = 1; i < g.n_pairs(); ++i) {
        const int a = g.order()[size_t(i - 1)];
        const int b = g.order()[size_t(i)];
        CHECK(ids[a] < ids[b] || (ids[a] == ids[b] && a < b), "stable sort by expert_id");
    }

    // Expert 7 appears 6 times -> split into 2 groups (4 + 2) respecting kMaxGroupWidth
    int g7_total = 0, g7_groups = 0;
    for (const auto& grp : g.groups()) {
        CHECK(grp.count >= 1 && grp.count <= ExpertGroupPlan::kMaxGroupWidth, "group width bounded");
        if (grp.expert_id == 7) {
            g7_total += grp.count;
            ++g7_groups;
        }
    }
    CHECK(g7_total == 6 && g7_groups == 2, "expert 7 grouped into 4 + 2");
}

void test_lcp_coalescer() {
    std::vector<int32_t> base(1200);
    for (size_t i = 0; i < base.size(); ++i) base[i] = int32_t(i + 1);

    std::vector<int32_t> p_req = base;
    p_req.push_back(9999);

    struct JobView {
        bool prefilling;
        const std::vector<int32_t>* prompt;
        size_t tape_len;
    };
    struct SlotView {
        const std::vector<int32_t>* tape;
    };

    std::vector<int32_t> empty_tape;
    std::vector<JobView> inflight = {{true, &base, 256}};
    std::vector<SlotView> slots = {{&empty_tape}};

    LcpCoalescer coal(512);
    auto cand = coal.find_inflight_lender(p_req, 0, inflight, slots);
    CHECK(cand.job_index == 0 && cand.lcp == 1200, "deep shared LCP detected for in-flight prefill");

    // Once another slot already holds >= 1200 of that prefix, do not wait
    std::vector<SlotView> cached_slots = {{&base}};
    auto cand2 = coal.find_inflight_lender(p_req, 0, inflight, cached_slots);
    CHECK(cand2.job_index == -1, "no wait when another slot already caches the LCP");
}

class MockPrefixBridge final : public PrefixStoreBridge {
public:
    bool enabled() const noexcept override { return true; }
    bool save_prefix(uint64_t h, size_t n) override {
        store_[h] = n;
        return true;
    }
    bool has_prefix(uint64_t h) const override { return store_.count(h) != 0; }
    bool load_prefix(uint64_t h, size_t n) override {
        auto it = store_.find(h);
        return it != store_.end() && it->second == n;
    }
    bool prewarm_prefix(uint64_t h) override { return has_prefix(h); }

private:
    std::unordered_map<uint64_t, size_t> store_;
};

void test_prefix_store_bridge() {
    const int32_t a[] = {1, 2, 3, 4, 5, 6};
    const int32_t b[] = {1, 2, 3, 4, 5, 7};
    const uint64_t ha = PrefixStoreBridge::hash_tokens(a, 6);
    const uint64_t hb = PrefixStoreBridge::hash_tokens(b, 6);
    CHECK(ha != hb, "distinct prefixes produce distinct hashes");
    CHECK(ha == PrefixStoreBridge::hash_tokens(a, 6), "hash is deterministic");

    MockPrefixBridge bridge;
    CHECK(!bridge.has_prefix(ha), "miss before save");
    CHECK(bridge.save_prefix(ha, 6), "save succeeds");
    CHECK(bridge.has_prefix(ha) && bridge.load_prefix(ha, 6), "hit and load match");
    CHECK(!bridge.load_prefix(ha, 5), "length mismatch rejected");
}

}  // namespace

int main() {
    test_prefill_batch_plan();
    test_expert_group_plan();
    test_lcp_coalescer();
    test_prefix_store_bridge();
    return limbo::test::finish("batch_plan_test");
}
