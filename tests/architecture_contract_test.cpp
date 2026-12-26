// Copyright (c) 2026 ITERFORM. SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-ITERFORM-Commercial
// tests/architecture_contract_test.cpp — test the generic SWA/full-attention architecture contract (LSP-22).
#include "limbo/architecture_contract.hpp"
#include "limbo/check.hpp"
#include <cstdio>

using namespace limbo;

namespace {

void test_architecture_contract_load() {
    ArchitectureContractManager manager;
    
    std::vector<LayerDescriptor> layers = {
        {0, AttentionKind::Full, 0, 128, 8},
        {1, AttentionKind::SWA, 2048, 128, 8},
        {2, AttentionKind::Full, 0, 128, 8},
        {3, AttentionKind::SWA, 2048, 128, 8}
    };
    
    CHECK(manager.load_from_table(layers), "load from table");
    
    const ArchitectureContract* contract = manager.get_contract();
    CHECK(contract != nullptr, "contract exists");
    CHECK(contract->num_layers == 4, "4 layers");
}

void test_architecture_contract_validation() {
    ArchitectureContractManager manager;
    
    // Invalid: SWA layer with window_length == 0
    std::vector<LayerDescriptor> invalid_layers = {
        {0, AttentionKind::SWA, 0, 128, 8}
    };
    
    CHECK(!manager.load_from_table(invalid_layers), "invalid SWA layer rejected");
    
    // Invalid: full attention layer with window_length != 0
    std::vector<LayerDescriptor> invalid_layers2 = {
        {0, AttentionKind::Full, 1024, 128, 8}
    };
    
    CHECK(!manager.load_from_table(invalid_layers2), "invalid full attention layer rejected");
}

void test_architecture_contract_is_swa_layer() {
    ArchitectureContractManager manager;
    
    std::vector<LayerDescriptor> layers = {
        {0, AttentionKind::Full, 0, 128, 8},
        {1, AttentionKind::SWA, 2048, 128, 8},
        {2, AttentionKind::Full, 0, 128, 8},
        {3, AttentionKind::SWA, 2048, 128, 8}
    };
    
    manager.load_from_table(layers);
    
    CHECK(!manager.is_swa_layer(0), "layer 0 is not SWA");
    CHECK(manager.is_swa_layer(1), "layer 1 is SWA");
    CHECK(!manager.is_swa_layer(2), "layer 2 is not SWA");
    CHECK(manager.is_swa_layer(3), "layer 3 is SWA");
}

void test_architecture_contract_get_window_length() {
    ArchitectureContractManager manager;
    
    std::vector<LayerDescriptor> layers = {
        {0, AttentionKind::Full, 0, 128, 8},
        {1, AttentionKind::SWA, 2048, 128, 8}
    };
    
    manager.load_from_table(layers);
    
    CHECK(manager.get_window_length(0) == 0, "full attention layer has window_length 0");
    CHECK(manager.get_window_length(1) == 2048, "SWA layer has window_length 2048");
}

void test_architecture_contract_get_attention_kind() {
    ArchitectureContractManager manager;
    
    std::vector<LayerDescriptor> layers = {
        {0, AttentionKind::Full, 0, 128, 8},
        {1, AttentionKind::SWA, 2048, 128, 8}
    };
    
    manager.load_from_table(layers);
    
    CHECK(manager.get_attention_kind(0) == AttentionKind::Full, "layer 0 is Full");
    CHECK(manager.get_attention_kind(1) == AttentionKind::SWA, "layer 1 is SWA");
}

void test_architecture_contract_table_switching() {
    // Test that we can switch between different architectures using tables
    ArchitectureContractManager manager1;
    
    std::vector<LayerDescriptor> layers1 = {
        {0, AttentionKind::Full, 0, 128, 8},
        {1, AttentionKind::Full, 0, 128, 8}
    };
    
    manager1.load_from_table(layers1);
    CHECK(!manager1.is_swa_layer(0), "architecture 1: layer 0 is not SWA");
    CHECK(!manager1.is_swa_layer(1), "architecture 1: layer 1 is not SWA");
    
    // Switch to a different architecture
    ArchitectureContractManager manager2;
    
    std::vector<LayerDescriptor> layers2 = {
        {0, AttentionKind::SWA, 1024, 128, 8},
        {1, AttentionKind::SWA, 1024, 128, 8}
    };
    
    manager2.load_from_table(layers2);
    CHECK(manager2.is_swa_layer(0), "architecture 2: layer 0 is SWA");
    CHECK(manager2.is_swa_layer(1), "architecture 2: layer 1 is SWA");
}

// ---- Canonical architecture contract (LSP-22 consolidation) ----

void test_canonical_3to1() {
    // 3:1 sliding:full schedule — the file's own per-layer declarations, window 2048.
    CanonicalInput in;
    in.n_layer = 8;
    in.swa_pattern = {1, 1, 1, 0, 1, 1, 1, 0};
    in.sliding_window = 2048;
    CanonicalArchitecture a;
    std::string err;
    CHECK(CanonicalArchitecture::derive(in, &a, &err), "3:1 derive");
    CHECK(a.n_layer() == 8, "8 layers");
    CHECK(a.n_sliding() == 6 && a.n_full() == 2, "6 sliding, 2 full");
    CHECK(a.is_sliding(0) && a.is_sliding(2), "layers 0-2 sliding");
    CHECK(a.is_full(3) && a.is_full(7), "layers 3,7 full");
    CHECK(a.window_at(0) == 2048, "sliding window 2048");
    CHECK(a.window_at(3) == 0, "full layer has no window");
    CHECK(a.kind(-1) == LayerKind::Full && a.window_at(99) == 0, "out of range reads Full/0");
}

void test_canonical_all_swa() {
    CanonicalInput in;
    in.n_layer = 4;
    in.swa_pattern = {1, 1, 1, 1};
    in.sliding_window = 1024;
    CanonicalArchitecture a;
    std::string err;
    CHECK(CanonicalArchitecture::derive(in, &a, &err), "all-SWA derive");
    CHECK(a.n_sliding() == 4 && a.n_full() == 0, "all sliding");
    CHECK(a.window_at(3) == 1024, "window on last layer");
}

void test_canonical_all_full() {
    CanonicalInput in;
    in.n_layer = 6;
    CanonicalArchitecture a;
    std::string err;
    CHECK(CanonicalArchitecture::derive(in, &a, &err), "all-full derive");
    CHECK(a.n_full() == 6 && a.n_sliding() == 0, "all full");
    CHECK(a.kind(5) == LayerKind::Full, "last layer full");
}

void test_canonical_muse_52() {
    // Muse-Glimmer 1.5 shape: 52 layers, period-4 full-attention schedule (full at 3,7,...,51 ->
    // 13 full / 39 sliding), window 2048. The file states the pattern per layer; the contract
    // classifies, it never recomputes from an interval.
    CanonicalInput in;
    in.n_layer = 52;
    in.swa_pattern.assign(52, 1);
    for (int l = 3; l < 52; l += 4) in.swa_pattern[size_t(l)] = 0;
    in.sliding_window = 2048;
    CanonicalArchitecture a;
    std::string err;
    CHECK(CanonicalArchitecture::derive(in, &a, &err), "Muse-52 derive");
    CHECK(a.n_full() == 13 && a.n_sliding() == 39, "13 full / 39 sliding");
    CHECK(a.is_full(3) && a.is_full(51) && a.is_sliding(0) && a.is_sliding(4), "period-4 split");
    CHECK(a.window_at(0) == 2048 && a.window_at(3) == 0, "window only on sliding");

    // MTP block: whatever the pattern says, the MTP layer is classified Mtp. Layer 0 is sliding in the
    // pattern, so its reclassification leaves the sliding count.
    in.mtp_layer = 0;  // hypothetical MTP head on a sliding layer
    CanonicalArchitecture b;
    CHECK(CanonicalArchitecture::derive(in, &b, &err), "Muse-52 with MTP derive");
    CHECK(b.is_mtp(0), "MTP block classified Mtp");
    CHECK(b.n_sliding() == 38, "MTP layer leaves the sliding count");
}

void test_canonical_linear_split() {
    // Hybrid file: role-derived GDN layers are Linear and take precedence over the attention kinds.
    CanonicalInput in;
    in.n_layer = 4;
    in.linear = {0, 1, 0, 1};
    CanonicalArchitecture a;
    std::string err;
    CHECK(CanonicalArchitecture::derive(in, &a, &err), "linear derive");
    CHECK(a.is_linear(1) && a.is_linear(3), "GDN layers Linear");
    CHECK(a.is_full(0) && a.is_full(2), "attention layers Full");
    CHECK(a.n_linear() == 2, "linear count");

    // A layer both linear and sliding is a contradiction, not a preference.
    CanonicalInput bad = in;
    bad.swa_pattern = {0, 1, 0, 0};
    bad.sliding_window = 512;
    CanonicalArchitecture c;
    CHECK(!CanonicalArchitecture::derive(bad, &c, &err), "linear+sliding contradiction rejected");
}

void test_canonical_rejections() {
    std::string err;
    CanonicalArchitecture a;

    // Sliding declared without a window.
    CanonicalInput in;
    in.n_layer = 3;
    in.swa_pattern = {1, 0, 1};
    CHECK(!CanonicalArchitecture::derive(in, &a, &err), "sliding without window rejected");

    // Wrong-length pattern.
    CanonicalInput in2;
    in2.n_layer = 4;
    in2.swa_pattern = {1, 0, 0};
    in2.sliding_window = 2048;
    CHECK(!CanonicalArchitecture::derive(in2, &a, &err), "wrong-length pattern rejected");

    // Wrong-length linear mask.
    CanonicalInput in3;
    in3.n_layer = 2;
    in3.linear = {1, 0, 1};
    CHECK(!CanonicalArchitecture::derive(in3, &a, &err), "wrong-length linear mask rejected");

    // No layers at all.
    CanonicalInput in4;
    CHECK(!CanonicalArchitecture::derive(in4, &a, &err), "n_layer 0 rejected");
}

}  // namespace

int main() {
    test_architecture_contract_load();
    test_architecture_contract_validation();
    test_architecture_contract_is_swa_layer();
    test_architecture_contract_get_window_length();
    test_architecture_contract_get_attention_kind();
    test_architecture_contract_table_switching();
    test_canonical_3to1();
    test_canonical_all_swa();
    test_canonical_all_full();
    test_canonical_muse_52();
    test_canonical_linear_split();
    test_canonical_rejections();
    
    return limbo::test::finish("architecture_contract_test");
}