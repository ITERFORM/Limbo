// Copyright (c) 2026 ITERFORM. SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-ITERFORM-Commercial
// tests/cuda_swa_ring_test.cu — the SWA ring kernels against the SwaRingOverlay layout (LSP-09).
//
// The host overlay and the device kernels must agree on one layout:
//   ring_k / ring_v: [n_slots][n_swa_layers][ring_size][n_head_kv][hd] floats
//   stash_k / stash_v: [n_swa_layers][kSwaRingStashRows][n_head_kv][hd] floats
// The original host code aliased every slot-layer onto the same memory (slot*0 + layer*0);
// these tests pin the contract on the device: disjoint planes, circular mapping, stash→commit.
#include <cuda_runtime.h>
#include <cstdio>
#include <vector>

#include "limbo/cuda/swa_ring.hpp"
#include "limbo/check.hpp"

using namespace limbo::cuda;

// Abort the suite when fixture setup fails (the device allocations are prerequisites, not checks).
#define ASSERT_TRUE_MSG(cond, what) \
    do { if (!(cond)) { std::printf("FATAL %s — aborting suite\n", what); return; } } while (0)

namespace {

struct RingFixtures {
    static constexpr int kRingSize = 64;
    static constexpr int kNSlots = 2;
    static constexpr int kNSwaLayers = 2;
    static constexpr int kNHeadKv = 2;
    static constexpr int kHd = 128;

    SwaRingOverlay overlay{[] {
        SwaRingOverlay::Config c;
        c.ring_size = kRingSize;
        c.n_slots = kNSlots;
        c.n_swa_layers = kNSwaLayers;
        c.n_head_kv = kNHeadKv;
        c.hd = kHd;
        return c;
    }()};

    float* ring_k = nullptr;
    float* ring_v = nullptr;
    float* stash_k = nullptr;
    float* stash_v = nullptr;
    float* scratch = nullptr;  // [n_head_kv][hd] one row, host<->device staging
    float* out = nullptr;      // [n_head_kv][hd] read-back buffer

    bool init() {
        const SwaRingMeta& m = overlay.meta();
        if (cudaMalloc(&ring_k, m.total_ring_bytes) != cudaSuccess) return false;
        if (cudaMalloc(&ring_v, m.total_ring_bytes) != cudaSuccess) return false;
        if (cudaMalloc(&stash_k, m.total_stash_bytes) != cudaSuccess) return false;
        if (cudaMalloc(&stash_v, m.total_stash_bytes) != cudaSuccess) return false;
        const size_t row_bytes = kNHeadKv * kHd * sizeof(float);
        if (cudaMalloc(&scratch, row_bytes) != cudaSuccess) return false;
        if (cudaMalloc(&out, row_bytes) != cudaSuccess) return false;
        cudaMemset(ring_k, 0, m.total_ring_bytes);
        cudaMemset(ring_v, 0, m.total_ring_bytes);
        cudaMemset(stash_k, 0, m.total_stash_bytes);
        cudaMemset(stash_v, 0, m.total_stash_bytes);
        cudaDeviceSynchronize();
        return true;
    }

    ~RingFixtures() {
        cudaFree(ring_k); cudaFree(ring_v);
        cudaFree(stash_k); cudaFree(stash_v);
        cudaFree(scratch); cudaFree(out);
    }

    // Deterministic row pattern: value(kh, d) = (kh+1)*1000000 + 777*1000 + d
    void fill_scratch() {
        std::vector<float> row(kNHeadKv * kHd);
        for (int kh = 0; kh < kNHeadKv; ++kh)
            for (int d = 0; d < kHd; ++d)
                row[kh * kHd + d] = static_cast<float>((kh + 1) * 1000000 + 777 * 1000 + d);
        cudaMemcpy(scratch, row.data(), row.size() * sizeof(float), cudaMemcpyHostToDevice);
    }

    bool row_matches_pattern() {
        std::vector<float> got(kNHeadKv * kHd);
        cudaMemcpy(got.data(), out, got.size() * sizeof(float), cudaMemcpyDeviceToHost);
        for (int kh = 0; kh < kNHeadKv; ++kh)
            for (int d = 0; d < kHd; ++d) {
                const float want = static_cast<float>((kh + 1) * 1000000 + 777 * 1000 + d);
                if (got[kh * kHd + d] != want) return false;
            }
        return true;
    }

    // Read one logical position of one plane back into `out`.
    void read_row(int slot, int layer, int logical_pos, bool v) {
        const int64_t base = overlay.ring_plane_offset(slot, layer);
        if (v) swa_ring::read_v(nullptr, out, ring_v + base, kRingSize, logical_pos, kNHeadKv, kHd);
        else   swa_ring::read_k(nullptr, out, ring_k + base, kRingSize, logical_pos, kNHeadKv, kHd);
        cudaDeviceSynchronize();
    }

    void write_row(int slot, int layer, int logical_pos, bool v) {
        const int64_t base = overlay.ring_plane_offset(slot, layer);
        if (v) swa_ring::write_v(nullptr, ring_v + base, kRingSize, logical_pos, scratch, kNHeadKv, kHd);
        else   swa_ring::write_k(nullptr, ring_k + base, kRingSize, logical_pos, scratch, kNHeadKv, kHd);
        cudaDeviceSynchronize();
    }

    bool plane_is_zero(int slot, int layer, bool v) {
        const int64_t base = overlay.ring_plane_offset(slot, layer);
        const int64_t plane_floats = kRingSize * kNHeadKv * kHd;
        std::vector<float> buf(plane_floats);
        cudaError_t err = cudaMemcpy(buf.data(), (v ? ring_v : ring_k) + base,
                                     plane_floats * sizeof(float), cudaMemcpyDeviceToHost);
        if (err != cudaSuccess) return false;
        for (float f : buf) if (f != 0.0f) return false;
        return true;
    }
};

void test_write_read_roundtrip() {
    RingFixtures f;
    ASSERT_TRUE_MSG(f.init(), "fixtures init");

    f.fill_scratch();

    // slot 0, layer 1: logical 5 and a wrapped 70 (ring row 6)
    f.write_row(0, 1, 5, false);
    f.read_row(0, 1, 5, false);
    CHECK(f.row_matches_pattern(), "K write/read roundtrip at logical 5");

    f.write_row(0, 1, 70, false);
    f.read_row(0, 1, 70, false);
    CHECK(f.row_matches_pattern(), "K write/read roundtrip at wrapped logical 70");

    // The wrap must not have clobbered ring row 0 (logical 0): it was never written.
    f.read_row(0, 1, 0, false);
    bool zeroed = true;
    {
        std::vector<float> got(RingFixtures::kNHeadKv * RingFixtures::kHd);
        cudaMemcpy(got.data(), f.out, got.size() * sizeof(float), cudaMemcpyDeviceToHost);
        for (float x : got) if (x != 0.0f) zeroed = false;
    }
    CHECK(zeroed, "ring row 0 untouched after writes at 5 and 70");

    // V mirror
    f.write_row(0, 1, 9, true);
    f.read_row(0, 1, 9, true);
    CHECK(f.row_matches_pattern(), "V write/read roundtrip at logical 9");
}

void test_slot_layer_planes_do_not_alias() {
    RingFixtures f;
    ASSERT_TRUE_MSG(f.init(), "fixtures init");

    f.fill_scratch();
    // Write only into slot 1, layer 0.
    f.write_row(1, 0, 3, false);

    CHECK(!f.plane_is_zero(1, 0, false), "slot 1 layer 0 plane received the write");
    CHECK(f.plane_is_zero(0, 0, false), "slot 0 layer 0 plane untouched (no slot aliasing)");
    CHECK(f.plane_is_zero(0, 1, false), "slot 0 layer 1 plane untouched (no layer aliasing)");
    CHECK(f.plane_is_zero(1, 1, false), "slot 1 layer 1 plane untouched");
}

void test_stash_commit_flow() {
    RingFixtures f;
    ASSERT_TRUE_MSG(f.init(), "fixtures init");

    // Host-side branch bookkeeping on layer 0: rows [200, 204).
    CHECK(f.overlay.stash_begin(0, 200, 4), "stash_begin(0, 200, 4)");

    f.fill_scratch();
    const int n_stash_rows = 4;
    const size_t row_elems = RingFixtures::kNHeadKv * RingFixtures::kHd;
    float* branch = nullptr;
    ASSERT_TRUE_MSG(cudaMalloc(&branch, n_stash_rows * row_elems * sizeof(float)) == cudaSuccess, "alloc 4-row branch");
    for (int r = 0; r < n_stash_rows; ++r)
        cudaMemcpy(branch + r * row_elems, f.scratch, row_elems * sizeof(float), cudaMemcpyDeviceToDevice);
    const int64_t stash_base = f.overlay.stash_plane_offset(0);
    swa_ring::stash_k(nullptr, f.stash_k + stash_base, branch, n_stash_rows,
                      RingFixtures::kNHeadKv, RingFixtures::kHd);
    swa_ring::stash_v(nullptr, f.stash_v + stash_base, branch, n_stash_rows,
                      RingFixtures::kNHeadKv, RingFixtures::kHd);
    cudaDeviceSynchronize();
    cudaFree(branch);

    // Accept: commit the stash into the ring at the recorded position.
    int commit_pos = -1;
    CHECK(f.overlay.stash_accept(0, commit_pos), "stash_accept reports commit position");
    CHECK(commit_pos == 200, "commit position is the branch base");

    swa_ring::commit_k(nullptr, f.ring_k + f.overlay.ring_plane_offset(0, 0),
                       RingFixtures::kRingSize, commit_pos, f.stash_k + stash_base, 4,
                       RingFixtures::kNHeadKv, RingFixtures::kHd);
    swa_ring::commit_v(nullptr, f.ring_v + f.overlay.ring_plane_offset(0, 0),
                       RingFixtures::kRingSize, commit_pos, f.stash_v + stash_base, 4,
                       RingFixtures::kNHeadKv, RingFixtures::kHd);
    cudaDeviceSynchronize();

    // 200 % 64 = 8: rows 200..203 land on ring rows 8..11.
    for (int pos = 200; pos < 204; ++pos) {
        f.read_row(0, 0, pos, false);
        CHECK(f.row_matches_pattern(), "committed K row readable at its logical position");
    }
    f.read_row(0, 0, 202, true);
    CHECK(f.row_matches_pattern(), "committed V row readable at its logical position");

    // The row just before the branch (199 -> ring row 7) was never touched.
    f.read_row(0, 0, 199, false);
    std::vector<float> got(RingFixtures::kNHeadKv * RingFixtures::kHd);
    cudaMemcpy(got.data(), f.out, got.size() * sizeof(float), cudaMemcpyDeviceToHost);
    bool untouched = true;
    for (float x : got) if (x != 0.0f) untouched = false;
    CHECK(untouched, "ring row before the branch untouched");
}

void test_reject_discards_without_touching_ring() {
    RingFixtures f;
    ASSERT_TRUE_MSG(f.init(), "fixtures init");

    CHECK(f.overlay.stash_begin(0, 300, 2), "stash_begin for rejected branch");

    f.fill_scratch();
    const int64_t stash_base = f.overlay.stash_plane_offset(0);
    swa_ring::stash_k(nullptr, f.stash_k + stash_base, f.scratch, 2,
                      RingFixtures::kNHeadKv, RingFixtures::kHd);
    cudaDeviceSynchronize();

    // Reject: the ring must keep its pre-branch contents — the stash planes absorbed the
    // speculative writes, so discarding is a host-side state reset, nothing to undo on device.
    f.overlay.stash_discard(0);
    CHECK(!f.overlay.stash_active(0), "discard deactivates the stash");
    CHECK(f.plane_is_zero(0, 0, false), "ring untouched after a rejected branch");

    // And the layer is immediately reusable for the next branch.
    CHECK(f.overlay.stash_begin(0, 400, 2), "stash plane reusable after discard");
}

}  // namespace

int main() {
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev == 0) {
        std::printf("SKIP cuda_swa_ring_test: no CUDA device\n");
        return 0;
    }

    test_write_read_roundtrip();
    test_slot_layer_planes_do_not_alias();
    test_stash_commit_flow();
    test_reject_discards_without_touching_ring();

    return limbo::test::finish("cuda_swa_ring_test");
}