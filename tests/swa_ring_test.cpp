// Copyright (c) 2026 ITERFORM. SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-ITERFORM-Commercial
// tests/swa_ring_test.cpp — the SWA ring overlay host contract (LSP-09; include/limbo/cuda/swa_ring.hpp).
//
// Two layers of contract:
// 1. Pure geometry: swa_ring_meta / swa_ring_index / swa_ring_in_window (device-callable).
// 2. SwaRingOverlay: the layout arithmetic the kernels and the host must agree on, the
//    per-(slot,layer) write heads, and the stash/commit state machine. No CUDA needed.
#include <gtest/gtest.h>

#include "limbo/cuda/swa_ring.hpp"

using namespace limbo::cuda;

TEST(SwaRingMeta, Geometry) {
    SwaRingMeta m = swa_ring_meta(2048, 4, 39, 2, 128);

    EXPECT_EQ(m.ring_size, 2048);
    EXPECT_EQ(m.n_slots, 4);
    EXPECT_EQ(m.n_swa_layers, 39);
    EXPECT_EQ(m.n_head_kv, 2);
    EXPECT_EQ(m.hd, 128);

    // K ring + V ring, per slot-layer
    EXPECT_EQ(m.ring_bytes_per_slot_layer, static_cast<int64_t>(2LL * 2048 * 2 * 128 * sizeof(float)));

    // Stash planes per layer
    EXPECT_EQ(m.stash_bytes_per_layer, static_cast<int64_t>(2LL * 128 * 2 * 128 * sizeof(float)));

    // Total scales with slots and layers
    EXPECT_EQ(m.total_ring_bytes, m.ring_bytes_per_slot_layer * 4 * 39);
}

TEST(SwaRingGeometry, LogicalToRingMapping) {
    const int ring_size = 2048;

    EXPECT_EQ(swa_ring_index(0, ring_size), 0);
    EXPECT_EQ(swa_ring_index(1, ring_size), 1);
    EXPECT_EQ(swa_ring_index(2047, ring_size), 2047);

    // Wrap-around
    EXPECT_EQ(swa_ring_index(2048, ring_size), 0);
    EXPECT_EQ(swa_ring_index(2049, ring_size), 1);
    EXPECT_EQ(swa_ring_index(4095, ring_size), 2047);
    EXPECT_EQ(swa_ring_index(4096, ring_size), 0);

    // Large positions
    EXPECT_EQ(swa_ring_index(100000, ring_size), 100000 % ring_size);

    // Negative positions stay in [0, ring_size)
    EXPECT_GE(swa_ring_index(-1, ring_size), 0);
    EXPECT_LT(swa_ring_index(-1, ring_size), ring_size);
}

TEST(SwaRingGeometry, WindowCheck) {
    const int ring_size = 2048;
    const int current_pos = 5000;

    // Window is [current_pos - ring_size + 1, current_pos]
    EXPECT_TRUE(swa_ring_in_window(4999, current_pos, ring_size));
    EXPECT_TRUE(swa_ring_in_window(5000, current_pos, ring_size));
    EXPECT_FALSE(swa_ring_in_window(5001, current_pos, ring_size));   // future

    // Too old
    EXPECT_FALSE(swa_ring_in_window(2952, current_pos, ring_size));   // 5000 - 2048 + 1 = 2953

    // Exact boundary
    EXPECT_TRUE(swa_ring_in_window(2953, current_pos, ring_size));
    EXPECT_FALSE(swa_ring_in_window(2952, current_pos, ring_size));
}

TEST(SwaRingGeometry, DifferentHeadDims) {
    // Muse-Glimmer: hd=128
    SwaRingMeta m128 = swa_ring_meta(2048, 1, 39, 2, 128);
    EXPECT_EQ(m128.ring_bytes_per_slot_layer, static_cast<int64_t>(2LL * 2048 * 2 * 128 * sizeof(float)));

    // Qwen4: hd=256
    SwaRingMeta m256 = swa_ring_meta(2048, 1, 39, 2, 256);
    EXPECT_EQ(m256.ring_bytes_per_slot_layer, static_cast<int64_t>(2LL * 2048 * 2 * 256 * sizeof(float)));

    // Verify 256 is exactly 2x 128
    EXPECT_EQ(m256.ring_bytes_per_slot_layer, 2 * m128.ring_bytes_per_slot_layer);
}

// ---- SwaRingOverlay: layout arithmetic --------------------------------------------------------
//
// The kernel bug this replaces aliased every slot-layer onto the same memory (slot*0 + layer*0).
// These tests pin the stride contract: distinct (slot, layer) pairs own disjoint float ranges,
// and a row offset is plane offset + circular row.

TEST(SwaRingOverlay, PlaneOffsetsAreDisjoint) {
    SwaRingOverlay::Config cfg;
    cfg.ring_size = 64;
    cfg.n_slots = 2;
    cfg.n_swa_layers = 3;
    cfg.n_head_kv = 2;
    cfg.hd = 128;
    SwaRingOverlay ov(cfg);

    const int64_t plane_floats = 64 * 2 * 128;  // ring_size * n_head_kv * hd

    // Slot-major, then layer: offset = (slot * n_swa_layers + layer) * plane
    EXPECT_EQ(ov.ring_plane_offset(0, 0), 0);
    EXPECT_EQ(ov.ring_plane_offset(0, 1), plane_floats);
    EXPECT_EQ(ov.ring_plane_offset(0, 2), 2 * plane_floats);
    EXPECT_EQ(ov.ring_plane_offset(1, 0), 3 * plane_floats);
    EXPECT_EQ(ov.ring_plane_offset(1, 2), 5 * plane_floats);

    // Every (slot, layer) owns a disjoint range inside the K (or V) allocation
    const int64_t total_floats = ov.meta().total_ring_bytes / sizeof(float) / 2;  // K plane set only
    for (int slot = 0; slot < cfg.n_slots; ++slot) {
        for (int layer = 0; layer < cfg.n_swa_layers; ++layer) {
            const int64_t base = ov.ring_plane_offset(slot, layer);
            EXPECT_GE(base, 0);
            EXPECT_LE(base + plane_floats, total_floats);  // last plane ends exactly at the boundary
        }
    }
}

TEST(SwaRingOverlay, RowOffsetsFollowCircularMapping) {
    SwaRingOverlay::Config cfg;
    cfg.ring_size = 64;
    cfg.n_slots = 2;
    cfg.n_swa_layers = 2;
    cfg.n_head_kv = 2;
    cfg.hd = 128;
    SwaRingOverlay ov(cfg);

    const int64_t plane_floats = 64 * 2 * 128;
    const int64_t row_floats = 2 * 128;  // n_head_kv * hd

    // Row offset = plane offset + (logical_pos % ring_size) * row_floats
    EXPECT_EQ(ov.ring_row_offset(1, 1, 0), 3 * plane_floats);
    EXPECT_EQ(ov.ring_row_offset(1, 1, 5), 3 * plane_floats + 5 * row_floats);
    // Wrap: logical 70 -> ring row 6
    EXPECT_EQ(ov.ring_row_offset(1, 1, 70), 3 * plane_floats + 6 * row_floats);
    // Negative logical positions map too
    EXPECT_EQ(ov.ring_row_offset(0, 0, -1), 63 * row_floats);
}

TEST(SwaRingOverlay, StashPlaneOffsets) {
    SwaRingOverlay::Config cfg;
    cfg.ring_size = 64;
    cfg.n_slots = 1;
    cfg.n_swa_layers = 3;
    cfg.n_head_kv = 2;
    cfg.hd = 128;
    SwaRingOverlay ov(cfg);

    const int64_t one_plane_floats = kSwaRingStashRows * 2 * 128;
    const int64_t kv_pair_floats = 2 * one_plane_floats;  // K + V consecutive per layer
    EXPECT_EQ(ov.stash_plane_offset(0), 0);
    EXPECT_EQ(ov.stash_plane_offset(1), kv_pair_floats);
    EXPECT_EQ(ov.stash_plane_offset(2), 2 * kv_pair_floats);

    EXPECT_EQ(ov.stash_k_offset(0), 0);
    EXPECT_EQ(ov.stash_v_offset(0), one_plane_floats);
    EXPECT_EQ(ov.stash_k_offset(1), kv_pair_floats);
    EXPECT_EQ(ov.stash_v_offset(1), kv_pair_floats + one_plane_floats);

    const int64_t total_stash_floats = ov.meta().total_stash_bytes / sizeof(float);
    EXPECT_EQ(3 * kv_pair_floats, total_stash_floats);
}

// ---- SwaRingOverlay: write-head tracking -------------------------------------------------------

TEST(SwaRingOverlay, WriteHeadsArePerSlotLayer) {
    SwaRingOverlay::Config cfg;
    cfg.ring_size = 64;
    cfg.n_slots = 2;
    cfg.n_swa_layers = 2;
    cfg.n_head_kv = 2;
    cfg.hd = 128;
    SwaRingOverlay ov(cfg);

    EXPECT_EQ(ov.write_pos(0, 0), 0);
    EXPECT_EQ(ov.write_pos(1, 1), 0);

    EXPECT_EQ(ov.advance_write_pos(0, 1, 7), 7);
    EXPECT_EQ(ov.write_pos(0, 1), 7);
    EXPECT_EQ(ov.write_pos(1, 1), 0);  // other layer untouched

    EXPECT_EQ(ov.advance_write_pos(0, 1, 60), 67);  // logical, past one ring wrap
    ov.set_write_pos(1, 0, 100);
    EXPECT_EQ(ov.write_pos(1, 0), 100);
}

// ---- SwaRingOverlay: stash/commit state machine -------------------------------------------------

TEST(SwaRingOverlay, StashBeginAcceptDiscard) {
    SwaRingOverlay::Config cfg;
    cfg.ring_size = 64;
    cfg.n_slots = 1;
    cfg.n_swa_layers = 2;
    cfg.n_head_kv = 2;
    cfg.hd = 128;
    SwaRingOverlay ov(cfg);

    EXPECT_FALSE(ov.stash_active(0));

    // Begin
    EXPECT_TRUE(ov.stash_begin(0, 100, 8));
    EXPECT_TRUE(ov.stash_active(0));
    EXPECT_EQ(ov.stash_state(0).base_pos, 100);
    EXPECT_EQ(ov.stash_state(0).n_rows, 8);
    EXPECT_EQ(ov.stash_state(0).commit_pos, 100);

    // A second branch on the same layer fails while one is active
    EXPECT_FALSE(ov.stash_begin(0, 200, 4));
    // ...but a different layer is independent
    EXPECT_TRUE(ov.stash_begin(1, 300, 4));

    // Accept reports the commit position and deactivates
    int commit_pos = -1;
    EXPECT_TRUE(ov.stash_accept(0, commit_pos));
    EXPECT_EQ(commit_pos, 100);
    EXPECT_FALSE(ov.stash_active(0));

    // Discard deactivates without a commit position
    ov.stash_discard(1);
    EXPECT_FALSE(ov.stash_active(1));

    // Accept with nothing active fails
    commit_pos = -1;
    EXPECT_FALSE(ov.stash_accept(0, commit_pos));
}

TEST(SwaRingOverlay, StashCapacityRejected) {
    SwaRingOverlay::Config cfg;
    cfg.ring_size = 64;
    cfg.n_slots = 1;
    cfg.n_swa_layers = 1;
    cfg.n_head_kv = 2;
    cfg.hd = 128;
    SwaRingOverlay ov(cfg);

    EXPECT_FALSE(ov.stash_begin(0, 0, kSwaRingStashRows + 1));  // one over capacity
    EXPECT_FALSE(ov.stash_active(0));
    EXPECT_FALSE(ov.stash_begin(0, 0, 0));                      // zero rows
    EXPECT_FALSE(ov.stash_begin(0, 0, -3));                     // negative
    EXPECT_TRUE(ov.stash_begin(0, 0, kSwaRingStashRows));       // exactly at capacity
    EXPECT_TRUE(ov.stash_active(0));
}

int main(int argc, char** argv) {
    testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}