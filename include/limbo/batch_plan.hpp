// Copyright (c) 2026 ITERFORM. SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-ITERFORM-Commercial
#pragma once
// limbo/batch_plan.hpp — High-fidelity OOP abstractions for multi-slot prefill packing,
// MoE expert deduplication/grouping, longest-common-prefix (LCP) coalescing, and
// L2/L3 prefix persistence bridging. Pure C++20 (no CUDA headers) so host services,
// CUDA backends, and CPU unit tests share the exact same contracts.

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace limbo::batch {

// One slot's contiguous prompt slice inside a packed multi-slot prefill pass.
struct PrefillRun {
    int slot = -1;
    const int32_t* tokens = nullptr;
    int n = 0;
    int pos0 = 0;
};

// Validated, immutable execution plan for a packed multi-slot prefill pass.
// Guarantees:
//   - 1 <= n_runs <= kMaxRuns
//   - Every run has distinct slot >= 0, n >= 1, pos0 >= 0, non-null tokens
//   - Sum of run lengths <= max_tokens
//   - Each run gets a contiguous row range [row_offset(k), row_offset(k) + run(k).n)
class PrefillBatchPlan {
public:
    static constexpr int kMaxRuns = 8;

    PrefillBatchPlan() = default;

    static PrefillBatchPlan build(const PrefillRun* runs, int n_runs, int max_tokens, int n_ctx = 0) {
        PrefillBatchPlan plan;
        if (!runs || n_runs < 1 || n_runs > kMaxRuns || max_tokens < 1) return plan;
        int total = 0;
        for (int k = 0; k < n_runs; ++k) {
            const PrefillRun& r = runs[k];
            if (r.slot < 0 || !r.tokens || r.n < 1 || r.pos0 < 0) return PrefillBatchPlan{};
            if (n_ctx > 0 && r.pos0 + r.n > n_ctx) return PrefillBatchPlan{};
            if (total + r.n > max_tokens) return PrefillBatchPlan{};
            // Never pack two runs for the same slot in one pass (KV/GDN state would race).
            for (int j = 0; j < k; ++j)
                if (plan.runs_[size_t(j)].slot == r.slot) return PrefillBatchPlan{};
            plan.runs_[size_t(k)] = r;
            plan.offsets_[size_t(k)] = total;
            total += r.n;
        }
        plan.n_runs_ = n_runs;
        plan.total_tokens_ = total;
        plan.valid_ = true;
        return plan;
    }

    bool valid() const noexcept { return valid_; }
    int n_runs() const noexcept { return n_runs_; }
    int total_tokens() const noexcept { return total_tokens_; }
    const PrefillRun& run(int k) const noexcept { return runs_[size_t(k)]; }
    int row_offset(int k) const noexcept { return offsets_[size_t(k)]; }

    // Pack all runs' tokens into one contiguous destination buffer of size >= total_tokens().
    void pack_tokens(int32_t* dst) const noexcept {
        for (int k = 0; k < n_runs_; ++k) {
            const PrefillRun& r = runs_[size_t(k)];
            std::copy(r.tokens, r.tokens + r.n, dst + offsets_[size_t(k)]);
        }
    }

private:
    std::array<PrefillRun, kMaxRuns> runs_{};
    std::array<int, kMaxRuns> offsets_{};
    int n_runs_ = 0;
    int total_tokens_ = 0;
    bool valid_ = false;
};

// Host-side / reference MoE expert grouper for batched decode.
// Groups (row, slot) pairs that routed to the same expert_id so each unique expert weight
// is read once per group (up to kMaxGroupWidth rows per tile) instead of once per pair.
class ExpertGroupPlan {
public:
    static constexpr int kMaxGroupWidth = 4;

    struct Group {
        int32_t expert_id = -1;
        int start = 0;  // index into order_
        int count = 0;  // number of pairs in this group (1..kMaxGroupWidth)
    };

    ExpertGroupPlan() = default;

    void build(const int32_t* ids, int n_pairs) {
        order_.clear();
        groups_.clear();
        unique_experts_ = 0;
        if (!ids || n_pairs <= 0) return;

        order_.reserve(size_t(n_pairs));
        for (int i = 0; i < n_pairs; ++i)
            if (ids[i] >= 0) order_.push_back(i);

        std::stable_sort(order_.begin(), order_.end(), [&](int a, int b) { return ids[a] < ids[b]; });

        const int m = int(order_.size());
        for (int i = 0; i < m;) {
            const int32_t eid = ids[order_[size_t(i)]];
            int j = i + 1;
            while (j < m && ids[order_[size_t(j)]] == eid) ++j;
            ++unique_experts_;
            for (int at = i; at < j; at += kMaxGroupWidth) {
                const int cnt = std::min(kMaxGroupWidth, j - at);
                groups_.push_back(Group{eid, at, cnt});
            }
            i = j;
        }
    }

    int n_pairs() const noexcept { return int(order_.size()); }
    int n_groups() const noexcept { return int(groups_.size()); }
    int unique_experts() const noexcept { return unique_experts_; }
    const std::vector<int32_t>& order() const noexcept { return order_; }
    const std::vector<Group>& groups() const noexcept { return groups_; }

    // Ratio of pairs to unique experts (>= 1.0 when non-empty; higher means more weight reuse).
    double reuse_factor() const noexcept {
        return unique_experts_ > 0 ? double(order_.size()) / double(unique_experts_) : 1.0;
    }

private:
    std::vector<int32_t> order_;
    std::vector<Group> groups_;
    int unique_experts_ = 0;
};

// Generalized Longest-Common-Prefix (LCP) coalescer for parallel request admission.
// Replaces the single-boundary `wants_opening` heuristic: if an in-flight prefill job
// is currently reading a shared prefix deeper than `min_shared` tokens (not just the first
// system message), a newly arriving request can wait for that job to reach the shared
// prefix boundary and adopt its KV pages + recurrent snapshot instead of prefilling twice.
class LcpCoalescer {
public:
    struct Candidate {
        int job_index = -1;
        size_t lcp = 0;       // shared prefix length with the candidate's full prompt
        size_t tape_len = 0;  // how far the candidate has already prefilled
    };

    explicit LcpCoalescer(size_t min_shared = 512) noexcept : min_shared_(min_shared) {}

    static size_t common_prefix_len(const std::vector<int32_t>& a, const std::vector<int32_t>& b) noexcept {
        const size_t lim = std::min(a.size(), b.size());
        size_t i = 0;
        while (i < lim && a[i] == b[i]) ++i;
        return i;
    }

    // Find the best in-flight prefilling job whose full prompt shares at least `min_shared_`
    // tokens with `prompt` and has not yet finished reading that shared prefix (nor has any
    // existing slot already cached >= that shared prefix).
    template <typename JobRange, typename SlotRange>
    Candidate find_inflight_lender(const std::vector<int32_t>& prompt, size_t own_best_keep,
                                   const JobRange& inflight_jobs, const SlotRange& slots) const {
        Candidate best;
        if (prompt.size() < min_shared_) return best;
        const size_t threshold = std::max(min_shared_, own_best_keep + min_shared_ / 2);

        for (int idx = 0; idx < int(inflight_jobs.size()); ++idx) {
            const auto& r = inflight_jobs[size_t(idx)];
            if (!r.prefilling) continue;
            const size_t lcp = common_prefix_len(prompt, *r.prompt);
            if (lcp < threshold || r.tape_len >= lcp) continue;
            // If any slot already holds >= lcp of this exact prefix, no need to wait.
            bool already_cached = false;
            for (const auto& s : slots) {
                if (s.tape && s.tape->size() >= lcp &&
                    std::equal(prompt.begin(), prompt.begin() + long(lcp), s.tape->begin())) {
                    already_cached = true;
                    break;
                }
            }
            if (already_cached) continue;
            if (lcp > best.lcp) {
                best.job_index = idx;
                best.lcp = lcp;
                best.tape_len = r.tape_len;
            }
        }
        return best;
    }

    size_t min_shared() const noexcept { return min_shared_; }

private:
    size_t min_shared_ = 512;
};

// Abstract bridge for L2 (pinned host RAM) / L3 (NVMe) prefix persistence.
// Decouples Service from the concrete PrefixCache / GpuMemBackend implementation so
// host unit tests and GPU servers share one clean polymorphic seam.
class PrefixStoreBridge {
public:
    virtual ~PrefixStoreBridge() = default;

    // FNV-1a 64-bit hash of a token prefix for cache lookup.
    static uint64_t hash_tokens(const int32_t* tokens, size_t n) noexcept {
        uint64_t h = 14695981039346656037ull;
        for (size_t i = 0; i < n; ++i) {
            const uint32_t v = static_cast<uint32_t>(tokens[i]);
            h ^= uint64_t(v & 0xffu);
            h *= 1099511628211ull;
            h ^= uint64_t((v >> 8) & 0xffu);
            h *= 1099511628211ull;
            h ^= uint64_t((v >> 16) & 0xffu);
            h *= 1099511628211ull;
            h ^= uint64_t((v >> 24) & 0xffu);
            h *= 1099511628211ull;
        }
        return h;
    }

    virtual bool enabled() const noexcept = 0;
    // Save the live slot's checkpoint state (KV + recurrent) keyed by token prefix hash.
    virtual bool save_prefix(uint64_t prefix_hash, size_t n_tokens) = 0;
    // Check whether a prefix hash is resident in L2 or L3.
    virtual bool has_prefix(uint64_t prefix_hash) const = 0;
    // Restore a cached prefix into the live slot (L2 pinned DMA or L3 NVMe -> GPU).
    virtual bool load_prefix(uint64_t prefix_hash, size_t n_tokens) = 0;
    // Asynchronously prewarm a prefix from L3 NVMe into L2 host RAM.
    virtual bool prewarm_prefix(uint64_t prefix_hash) = 0;
};

}  // namespace limbo::batch
