// Copyright (c) 2026 ITERFORM. SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-ITERFORM-Commercial
#pragma once
// limbo/cuda/tree_spec.hpp — LSP-04: the general verify-tree description (docs/backlog/seppia-portlist.md §LSP-04).
//
// A model-independent description of the tokens a verify window proposes and the attention each of them may see. The
// decode agent builds one per speculation cycle; the target-verification kernels (LSP-05) read it from device memory, so
// one captured graph replays against whatever tree the cycle proposed. The linear chain (the current T = 1..8 window) is
// the zero-overhead special case: make_linear() fills every field so that the tree IS the chain.
//
// Ownership: the tree is value data. The caller owns the buffer it is copied into (host or device); nothing here
// allocates. All fields are plain data (trivially copyable, no virtuals) so the struct can be cudaMemcpy'd and read by
// __global__ kernels without a vtable.

#include <cstdint>
#include <type_traits>

namespace limbo::cuda {

// The widest tree a verify window may propose. A 64-bit mask per node addresses exactly this many nodes, so raising the
// cap means widening the masks, not just the count (LSP-05 lifts the row limit in stages up to here).
inline constexpr int kMaxTreeNodes = 64;

// The widest accepted path a tree commit may carry: one node per tree node at most, so kMaxTreeNodes is the bound; the
// constant is kept separate because the commit buffer is sized by tokens, not by nodes.
inline constexpr int kMaxCommitTokens = kMaxTreeNodes;

// The deepest a verify-tree node may sit below the committed prefix, and the widest branching factor a tree builder may
// explore. The attention masks are window-relative position bits (attn_part_tree_kernel reads bit `abs_pos - tree_pos0`),
// so a node at relative position r is only visible while r < 64: depth is capped one below the mask width. The branch cap
// bounds the per-level top-k a drafter may expand; both are clamped by tree_shape() before the kernel runs.
inline constexpr int kMaxTreeDepth = 63;
inline constexpr int kMaxTreeWidth = 16;

// A verify tree: kMaxTreeNodes nodes, each with its token, its absolute KV position, its parent, its depth, the bitmask of
// the nodes it may attend (its ancestors plus the committed prefix), the bitmask of its children, and the row of the verify
// window that verifies it. node_to_row is the identity in linear mode and the only place a tree node and a verify row are
// kept apart; every kernel indexes activations by row, so a branch node's row is NOT its node index.
struct alignas(16) TreeSpec {
    uint64_t attn_mask[kMaxTreeNodes];  // bit i set: node i is in this node's attention extent (ancestors + prefix)
    uint64_t child_mask[kMaxTreeNodes]; // bit i set: node i is a child of this node
    int32_t tokens[kMaxTreeNodes];      // the token each node proposes
    int32_t pos[kMaxTreeNodes];         // the absolute KV position each node occupies (branch nodes share ancestors')
    int8_t parent[kMaxTreeNodes];       // the node's parent, -1 for the root (the committed prefix's last node)
    int8_t depth[kMaxTreeNodes];        // the node's depth below the committed prefix (root children are depth 0)
    int32_t node_to_row[kMaxTreeNodes]; // the verify-window row that verifies this node (identity in linear mode)
    int32_t num_nodes = 0;              // how many of the kMaxTreeNodes slots are live
    int32_t max_depth = 0;              // the deepest live node's depth
    int32_t pad[2] = {};                // keep the struct a multiple of 16 bytes
};

static_assert(std::is_trivially_copyable_v<TreeSpec>);
static_assert(!std::is_polymorphic_v<TreeSpec>);
static_assert(sizeof(TreeSpec) % 16 == 0);
static_assert(alignof(TreeSpec) == 16);

// The accepted path of a tree: the nodes the target kept, in order. count is how many are live.
struct TreeCommit {
    int32_t count = 0;
    int32_t path[kMaxCommitTokens] = {};  // the accepted node indices, root-first
};

static_assert(std::is_trivially_copyable_v<TreeCommit>);

#ifdef __CUDACC__
#define LIMBO_TREE_HD __host__ __device__
#else
#define LIMBO_TREE_HD
#endif

// The low `count` bits set. count <= 0 gives 0; count >= 64 gives all ones.
LIMBO_TREE_HD inline constexpr uint64_t prefix_bits(int count) noexcept {
    if (count <= 0) return 0;
    if (count >= 64) return ~uint64_t{0};
    return (uint64_t{1} << count) - 1;
}

// A linear chain of n nodes: node i proposes tokens[i], sits at position pos0 + i, its parent is node i - 1 (node 0's
// parent is the committed prefix), its attention extent is the committed prefix plus nodes 0..i, and node i is verified by
// row i. This is the current T = 1..8 window expressed as a tree, so every kernel that already runs a chain runs this
// unchanged. n is clamped to [1, kMaxTreeNodes].
LIMBO_TREE_HD inline TreeSpec make_linear(const int32_t* tokens, int n, int pos0) noexcept {
    TreeSpec ts{};
    const int m = (n < 1) ? 1 : (n > kMaxTreeNodes ? kMaxTreeNodes : n);
    ts.num_nodes = m;
    ts.max_depth = m - 1;
    for (int i = 0; i < kMaxTreeNodes; ++i) {
        if (i < m) {
            ts.tokens[i] = tokens[i];
            ts.pos[i] = pos0 + i;
            ts.parent[i] = static_cast<int8_t>(i - 1);
            ts.depth[i] = static_cast<int8_t>(i);
            ts.attn_mask[i] = prefix_bits(i + 1);
            ts.child_mask[i] = (i + 1 < m) ? (uint64_t{1} << (i + 1)) : 0;
            ts.node_to_row[i] = i;
        } else {
            ts.parent[i] = -1;
            ts.node_to_row[i] = -1;
        }
    }
    return ts;
}

// The number of bits set in a 64-bit mask (host and device).
#ifdef __CUDA_ARCH__
__device__ inline int popcount64(uint64_t x) noexcept {
    return __popcll(x);
}
#else
inline int popcount64(uint64_t x) noexcept {
    return __builtin_popcountll(x);
}
#endif

// The index of the lowest set bit (host and device); undefined for x == 0.
#ifdef __CUDA_ARCH__
__device__ inline int ctz64(uint64_t x) noexcept {
    return __ffsll(static_cast<long long>(x)) - 1;
}
#else
inline int ctz64(uint64_t x) noexcept {
    return __builtin_ctzll(x);
}
#endif

// The CPU reference for tree traversal and accepted-path selection (LSP-04 acceptance): given the tree and, for every
// live node, whether the target kept the token that node proposed, walk from the root down the kept children and return
// the accepted node sequence. A node is kept when its token matched the target's; the path then continues into the kept
// child whose token also matched, and stops at the first mismatch or at a leaf. This is the greedy acceptance the target
// kernels must reproduce: for a linear tree it returns the longest accepted prefix of the chain, exactly one token short
// of the first rejection.
LIMBO_TREE_HD inline TreeCommit tree_accept_path(const TreeSpec& ts, const char* kept, int* count_out) noexcept {
    TreeCommit c{};
    if (!kept || !count_out || ts.num_nodes < 1 || ts.num_nodes > kMaxTreeNodes) {
        if (count_out) *count_out = 0;
        return c;
    }
    // The root is the first node with no parent. In a well-formed tree there is exactly one.
    int root = -1;
    for (int i = 0; i < ts.num_nodes; ++i)
        if (ts.parent[i] < 0) { root = i; break; }
    if (root < 0) { *count_out = 0; return c; }

    int n = 0;
    int cur = root;
    uint64_t visited = 0;
    // Walk: keep the root if it was kept, then descend into the unique kept child while children were kept.
    if (kept[cur]) {
        c.path[n++] = cur;
        visited |= uint64_t(1) << cur;
    } else {
        *count_out = 0;
        return c;
    }
    while (n < kMaxCommitTokens) {
        // Find the kept child of cur. A tree node has at most one kept child on the accepted path (the target is greedy:
        // at most one continuation is kept), so the first kept child wins and ties break to the lower node index.
        int next = -1;
        uint64_t m = ts.child_mask[cur];
        while (m) {
            int j = ctz64(m);
            m &= m - 1;
            if (j < ts.num_nodes && !(visited & (uint64_t(1) << j)) && kept[j]) { next = j; break; }
        }
        if (next < 0) break;
        c.path[n++] = next;
        visited |= uint64_t(1) << next;
        cur = next;
    }
    c.count = n;
    *count_out = n;
    return c;
}

#undef LIMBO_TREE_HD

}  // namespace limbo::cuda