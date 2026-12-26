// Copyright (c) 2026 ITERFORM. SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-ITERFORM-Commercial
// tests/tree_spec_test.cpp — the general verify-tree representation (LSP-04; include/limbo/cuda/tree_spec.hpp).
//
// The contract, in one line: a tree is a set of nodes, each proposing a token at an absolute position, attending only to
// its ancestors plus the committed prefix; the accepted path is the greedy descent the target must reproduce. Checked here
// without a GPU: the linear chain is the zero-overhead special case (make_linear reproduces the current window exactly),
// tree_accept_path matches a hand-built reference on exhaustive small trees, tie-breaking is stable, and a one-token
// greedy target on a linear tree accepts exactly the longest matching prefix.
#include <cstdint>
#include <vector>

#include "limbo/check.hpp"
#include "limbo/cuda/tree_spec.hpp"

using limbo::cuda::TreeSpec;
using limbo::cuda::TreeCommit;
using limbo::cuda::kMaxTreeNodes;
using limbo::cuda::make_linear;
using limbo::cuda::tree_accept_path;
using limbo::cuda::prefix_bits;
using limbo::cuda::popcount64;
using limbo::cuda::ctz64;

namespace {

// A hand-built tree: nodes 0..n-1, node i's parent is parent_of[i] (-1 = root), token tok[i], position pos[i].
// attn_mask[i] = the ancestors of i plus i itself; child_mask built from parent_of. This is the reference the
// tree_accept_path walk must agree with.
struct Builder {
    std::vector<int> parent_of;
    std::vector<int> tok;
    std::vector<int> pos;
    TreeSpec build() const {
        TreeSpec ts{};
        const int n = static_cast<int>(parent_of.size());
        ts.num_nodes = n;
        int deepest = 0;
        std::vector<int> depth(n, 0);
        for (int i = 0; i < n; ++i) {
            ts.tokens[i] = tok[i];
            ts.pos[i] = pos[i];
            ts.parent[i] = static_cast<int8_t>(parent_of[i]);
            depth[i] = parent_of[i] < 0 ? 0 : depth[parent_of[i]] + 1;
            ts.depth[i] = static_cast<int8_t>(depth[i]);
            ts.node_to_row[i] = i;
            deepest = std::max(deepest, depth[i]);
            // attention extent: self + every ancestor
            uint64_t m = uint64_t{1} << i;
            for (int p = parent_of[i]; p >= 0; p = parent_of[p]) m |= uint64_t{1} << p;
            ts.attn_mask[i] = m;
        }
        for (int i = 0; i < n; ++i)
            if (parent_of[i] >= 0) ts.child_mask[parent_of[i]] |= uint64_t{1} << i;
        ts.max_depth = deepest;
        return ts;
    }
};

// The reference accepted-path walk, independent of tree_accept_path: a naive DFS that keeps a node only when kept[] and
// descends into kept children, returning the first root-to-leaf path of kept nodes (greedy: at most one kept child).
TreeCommit ref_accept(const TreeSpec& ts, const std::vector<char>& kept) {
    TreeCommit c{};
    int n = 0;
    // find root
    int root = -1;
    for (int i = 0; i < ts.num_nodes; ++i)
        if (ts.parent[i] < 0) { root = i; break; }
    if (root < 0) return c;
    if (!kept[root]) return c;
    c.path[n++] = root;
    int cur = root;
    for (;;) {
        int next = -1;
        for (int j = 0; j < ts.num_nodes; ++j) {
            if (ts.parent[j] == cur && kept[j]) { next = j; break; }  // first kept child, lowest index
        }
        if (next < 0) break;
        c.path[n++] = next;
        cur = next;
    }
    c.count = n;
    return c;
}

}  // namespace

int main() {
    // ---- the linear chain is the zero-overhead special case ----------------------------------------------
    {
        const int32_t tokens[5] = {10, 20, 30, 40, 50};
        const TreeSpec ts = make_linear(tokens, 5, 100);
        CHECK(ts.num_nodes == 5, "make_linear: num_nodes");
        CHECK(ts.max_depth == 4, "make_linear: max_depth");
        bool ok = true;
        for (int i = 0; i < 5; ++i) {
            ok &= ts.tokens[i] == tokens[i];
            ok &= ts.pos[i] == 100 + i;
            ok &= ts.parent[i] == (i - 1);
            ok &= ts.depth[i] == i;
            ok &= ts.attn_mask[i] == prefix_bits(i + 1);
            ok &= ts.child_mask[i] == (i + 1 < 5 ? (uint64_t{1} << (i + 1)) : 0);
            ok &= ts.node_to_row[i] == i;
        }
        CHECK(ok, "make_linear: every field of the 5-node chain");
        // dead slots are inert
        CHECK(ts.parent[5] == -1 && ts.node_to_row[5] == -1, "make_linear: dead slots inert");
        // clamping
        CHECK(make_linear(tokens, 0, 0).num_nodes == 1, "make_linear: n<1 clamps to 1");
        CHECK(make_linear(tokens, 999, 0).num_nodes == kMaxTreeNodes, "make_linear: n>cap clamps to cap");
    }

    // ---- prefix_bits / popcount64 / ctz64 ------------------------------------------------------------------
    {
        CHECK(prefix_bits(0) == 0, "prefix_bits(0) == 0");
        CHECK(prefix_bits(1) == 1, "prefix_bits(1) == 1");
        CHECK(prefix_bits(63) == ((uint64_t{1} << 63) - 1), "prefix_bits(63)");
        CHECK(prefix_bits(64) == ~uint64_t{0}, "prefix_bits(64) == all ones");
        CHECK(prefix_bits(100) == ~uint64_t{0}, "prefix_bits(>64) == all ones");
        CHECK(popcount64(0) == 0 && popcount64(~uint64_t{0}) == 64 && popcount64(0xF0F0) == 8, "popcount64");
        CHECK(ctz64(1) == 0 && ctz64(1u << 10) == 10 && ctz64(0x100) == 8, "ctz64");
    }

    // ---- tree_accept_path matches the reference on exhaustive small trees ---------------------------------
    {
        // All rooted trees on 4 nodes: root + 3 children is too few for branching; build a few shapes by hand and also
        // a full binary tree of depth 2 (7 nodes) and a caterpillar.
        struct Case { std::vector<int> parent_of; std::vector<int> tok; std::vector<int> pos; };
        std::vector<Case> cases;
        // single node
        cases.push_back({{-1}, {7}, {0}});
        // chain of 4
        cases.push_back({{-1, 0, 1, 2}, {1, 2, 3, 4}, {0, 1, 2, 3}});
        // star: root with 3 children
        cases.push_back({{-1, 0, 0, 0}, {5, 6, 7, 8}, {0, 1, 1, 1}});
        // full binary tree depth 2 (7 nodes): 0 root; 1,2 children of 0; 3,4 children of 1; 5,6 children of 2
        cases.push_back({{-1, 0, 0, 1, 1, 2, 2}, {10, 11, 12, 13, 14, 15, 16}, {0, 1, 1, 2, 2, 2, 2}});
        // caterpillar: 0-1-2-3 chain with an extra leaf 4 off node 1
        cases.push_back({{-1, 0, 1, 2, 1}, {20, 21, 22, 23, 24}, {0, 1, 2, 3, 2}});

        for (size_t ci = 0; ci < cases.size(); ++ci) {
            Builder b;
            b.parent_of = cases[ci].parent_of;
            b.tok = cases[ci].tok;
            b.pos = cases[ci].pos;
            const TreeSpec ts = b.build();
            const int n = ts.num_nodes;
            // exhaustive over all 2^n kept vectors
            for (int mask = 0; mask < (1 << n); ++mask) {
                std::vector<char> kept(n);
                for (int i = 0; i < n; ++i) kept[i] = (mask >> i) & 1;
                int cnt = -1;
                const TreeCommit got = tree_accept_path(ts, kept.data(), &cnt);
                const TreeCommit want = ref_accept(ts, kept);
                CHECK(got.count == want.count &&
                      (got.count == 0 || std::vector<int>(got.path, got.path + got.count) ==
                                             std::vector<int>(want.path, want.path + want.count)),
                      ("tree_accept_path == reference, case " + std::to_string(ci) + " mask " + std::to_string(mask)).c_str());
            }
        }
    }

    // ---- stable tie-breaking: two kept children of the same node, the lower index wins --------------------
    {
        Builder b;
        b.parent_of = {-1, 0, 0};  // root 0, children 1 and 2
        b.tok = {1, 2, 3};
        b.pos = {0, 1, 1};
        const TreeSpec ts = b.build();
        std::vector<char> kept = {1, 1, 1};
        int cnt = -1;
        const TreeCommit c = tree_accept_path(ts, kept.data(), &cnt);
        CHECK(c.count == 2 && c.path[0] == 0 && c.path[1] == 1, "tie-break: lower kept child index wins");
    }

    // ---- exact one-token greedy equivalence on a linear tree ----------------------------------------------
    {
        // A chain of 4 tokens [a,b,c,d]. The target is greedy: it accepts the longest prefix whose tokens match.
        // kept[i] = (token i matched the target's continuation). Accepting a,b but not c gives path [0,1].
        const int32_t tokens[4] = {100, 101, 102, 103};
        const TreeSpec ts = make_linear(tokens, 4, 50);
        // target kept the first two, rejected the third
        std::vector<char> kept = {1, 1, 0, 1};
        int cnt = -1;
        const TreeCommit c = tree_accept_path(ts, kept.data(), &cnt);
        CHECK(c.count == 2 && c.path[0] == 0 && c.path[1] == 1, "greedy: linear accepts longest matching prefix");
        // all rejected -> empty
        std::vector<char> none = {0, 0, 0, 0};
        CHECK(tree_accept_path(ts, none.data(), &cnt).count == 0 && cnt == 0, "greedy: all rejected -> empty");
        // all kept -> the whole chain
        std::vector<char> all = {1, 1, 1, 1};
        const TreeCommit whole = tree_accept_path(ts, all.data(), &cnt);
        CHECK(whole.count == 4 && whole.path[3] == 3, "greedy: all kept -> whole chain");
    }

    // ---- branch node does not attend to a sibling ----------------------------------------------------------
    {
        // root 0 with two children 1 and 2 at the same position. Node 1 must NOT see node 2.
        Builder b;
        b.parent_of = {-1, 0, 0};
        b.tok = {1, 2, 3};
        b.pos = {0, 1, 1};
        const TreeSpec ts = b.build();
        CHECK((ts.attn_mask[1] & (uint64_t{1} << 2)) == 0, "branch: node 1 does not attend sibling node 2");
        CHECK((ts.attn_mask[2] & (uint64_t{1} << 1)) == 0, "branch: node 2 does not attend sibling node 1");
        CHECK(ts.attn_mask[1] == (uint64_t{1} << 1 | uint64_t{1} << 0), "branch: node 1 attends self + root");
    }

    return limbo::test::finish("tree_spec_test");
}