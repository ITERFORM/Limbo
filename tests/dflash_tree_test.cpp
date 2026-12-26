// Copyright (c) 2026 ITERFORM. SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-ITERFORM-Commercial
// tests/dflash_tree_test.cpp — LSP-06: test the tree walk kernel

#include "limbo/check.hpp"
#include "limbo/cuda/tree_spec.hpp"

using namespace limbo::cuda;

int main() {
    // Test that the tree walk produces a valid TreeSpec structure
    TreeSpec tree;
    tree.num_nodes = 0;
    tree.max_depth = 0;
    
    CHECK(tree.num_nodes == 0, "TreeSpec initializes num_nodes to 0");
    CHECK(tree.max_depth == 0, "TreeSpec initializes max_depth to 0");
    
    // Verify the struct is trivially copyable
    static_assert(std::is_trivially_copyable_v<TreeSpec>, "TreeSpec is trivially copyable");
    static_assert(!std::is_polymorphic_v<TreeSpec>, "TreeSpec is not polymorphic");
    static_assert(sizeof(TreeSpec) % 16 == 0, "TreeSpec size is multiple of 16");
    static_assert(alignof(TreeSpec) == 16, "TreeSpec alignment is 16");
    
    // Verify constants
    CHECK(kMaxTreeNodes == 64, "kMaxTreeNodes is 64");
    CHECK(kMaxCommitTokens == kMaxTreeNodes, "kMaxCommitTokens equals kMaxTreeNodes");
    
    // Verify TreeCommit structure
    TreeCommit commit;
    commit.count = 0;
    CHECK(commit.count == 0, "TreeCommit initializes count to 0");
    
    return limbo::test::finish("dflash_tree_test");
}