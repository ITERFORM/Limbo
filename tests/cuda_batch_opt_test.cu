// Copyright (c) 2026 ITERFORM. SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-ITERFORM-Commercial
// tests/cuda_batch_opt_test.cu — GPU verification for PinnedRunTable<T> and DeviceExpertGrouper.
// No GPU: SKIP, exit 0.
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <vector>

#include "limbo/batch_plan.hpp"
#include "limbo/check.hpp"
#include "limbo/cuda/run_table.hpp"

namespace {

using limbo::batch::ExpertGroupPlan;
using limbo::cuda::DeviceExpertGrouper;
using limbo::cuda::PinnedRunTable;

void test_pinned_run_table() {
    struct Entry {
        uint64_t a;
        int32_t b;
        int32_t c;
    };
    PinnedRunTable<Entry> tbl;
    const size_t N = 64;
    Entry* d_buf = nullptr;
    CHECK(cudaMalloc(&d_buf, sizeof(Entry) * N) == cudaSuccess, "alloc device run_table buffer");
    if (!d_buf) return;

    // Exercise > kRingSlots (4) uploads to verify ring wrap-around + event synchronization
    for (int iter = 0; iter < 10; ++iter) {
        Entry* h = tbl.acquire(N);
        CHECK(h != nullptr, "PinnedRunTable::acquire succeeded");
        if (!h) break;
        for (size_t i = 0; i < N; ++i) {
            h[i] = Entry{uint64_t(iter) * 1000ull + i, int32_t(iter), int32_t(i)};
        }
        CHECK(tbl.upload_async(d_buf, N, 0), "PinnedRunTable::upload_async succeeded");
    }
    std::vector<Entry> back(N);
    CHECK(cudaMemcpy(back.data(), d_buf, sizeof(Entry) * N, cudaMemcpyDeviceToHost) == cudaSuccess,
          "readback last ring upload");
    bool exact = true;
    for (size_t i = 0; i < N; ++i) {
        if (back[i].a != 9000ull + i || back[i].b != 9 || back[i].c != int32_t(i)) exact = false;
    }
    CHECK(exact, "PinnedRunTable ring wrap-around matches last upload exactly");
    cudaFree(d_buf);
}

void test_device_expert_grouper() {
    // Test 32 pairs (4 slots x 8 experts) and 256 pairs (32 rows x 8 experts)
    for (int n_pairs : {32, 128, 256}) {
        std::vector<int32_t> ids(static_cast<size_t>(n_pairs));
        uint32_t rng = 0x12345678u + uint32_t(n_pairs);
        for (int i = 0; i < n_pairs; ++i) {
            rng = rng * 1664525u + 1013904223u;
            ids[size_t(i)] = int32_t((rng >> 16) % 12u);  // heavy collision across 12 hot experts
        }

        ExpertGroupPlan ref;
        ref.build(ids.data(), n_pairs);

        int32_t* d_ids = nullptr;
        CHECK(cudaMalloc(&d_ids, sizeof(int32_t) * size_t(n_pairs)) == cudaSuccess, "alloc d_ids");
        if (!d_ids) return;
        CHECK(cudaMemcpy(d_ids, ids.data(), sizeof(int32_t) * size_t(n_pairs), cudaMemcpyHostToDevice) == cudaSuccess,
              "upload d_ids");

        DeviceExpertGrouper grouper;
        CHECK(grouper.build_order(d_ids, n_pairs, 0), "DeviceExpertGrouper::build_order launched");
        std::vector<int32_t> gpu_order(size_t(n_pairs), -1);
        CHECK(cudaMemcpy(gpu_order.data(), grouper.order(), sizeof(int32_t) * size_t(n_pairs), cudaMemcpyDeviceToHost) ==
                  cudaSuccess,
              "readback gpu order");

        CHECK(gpu_order == ref.order(), "DeviceExpertGrouper matches host ExpertGroupPlan stable order exactly");
        cudaFree(d_ids);
    }
}

}  // namespace

int main() {
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev == 0) {
        return limbo::test::cuda_skip("cuda_batch_opt_test", "no CUDA device");
    }
    test_pinned_run_table();
    test_device_expert_grouper();
    return limbo::test::finish("cuda_batch_opt_test");
}
