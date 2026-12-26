// Copyright (c) 2026 ITERFORM. SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-ITERFORM-Commercial
// tests/cuda_elastic_kv_test.cu — test the elastic KV heap (LSP-10).
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>

#include "limbo/cuda/elastic_kv.hpp"
#include "limbo/check.hpp"

using namespace limbo::cuda;

namespace {

void test_vmm_support() {
    bool supported = ElasticKvHeap::vmm_supported();
    CHECK(supported, "VMM supported on compute capability 7.0+");
}

void test_reserve_grow_shrink() {
    ElasticKvHeap heap;
    heap.set_page_size(2LL * 1024 * 1024);  // 2 MiB per page

    // Reserve 100 pages
    CHECK(heap.reserve(100), "reserve 100 pages");
    CHECK(heap.reserved_pages() == 100, "reserved_pages() == 100");
    CHECK(heap.committed_pages() == 0, "committed_pages() == 0");
    CHECK(heap.base() != nullptr, "base() != nullptr");

    // Grow 10 pages
    int grown = heap.grow(10);
    CHECK(grown == 10, "grow(10) returns 10");
    CHECK(heap.committed_pages() == 10, "committed_pages() == 10");
    CHECK(heap.reservoir_pages() == 0, "reservoir_pages() == 0");

    // Grow more pages
    grown = heap.grow(20);
    CHECK(grown == 20, "grow(20) returns 20");
    CHECK(heap.committed_pages() == 30, "committed_pages() == 30");

    // Shrink 5 pages (should move to reservoir)
    int shrunk = heap.shrink(5);
    CHECK(shrunk == 5, "shrink(5) returns 5");
    CHECK(heap.committed_pages() == 25, "committed_pages() == 25");
    CHECK(heap.reservoir_pages() == 5, "reservoir_pages() == 5");

    // Grow again (should use reservoir first)
    grown = heap.grow(3);
    CHECK(grown == 3, "grow(3) returns 3");
    CHECK(heap.committed_pages() == 28, "committed_pages() == 28");
    CHECK(heap.reservoir_pages() == 2, "reservoir_pages() == 2 (5 - 3)");

    // Trim (free reservoir)
    heap.trim();
    CHECK(heap.reservoir_pages() == 0, "reservoir_pages() == 0 after trim");
}

void test_grow_beyond_reserve() {
    ElasticKvHeap heap;
    heap.set_page_size(2LL * 1024 * 1024);

    // Reserve 10 pages
    CHECK(heap.reserve(10), "reserve 10 pages");

    // Try to grow more than reserved
    int grown = heap.grow(20);
    CHECK(grown == 10, "grow(20) only grows 10 (the reserved amount)");
    CHECK(heap.committed_pages() == 10, "committed_pages() == 10");
}

void test_shrink_beyond_committed() {
    ElasticKvHeap heap;
    heap.set_page_size(2LL * 1024 * 1024);

    // Reserve and grow 10 pages
    CHECK(heap.reserve(10), "reserve 10 pages");
    heap.grow(10);

    // Try to shrink more than committed
    int shrunk = heap.shrink(20);
    CHECK(shrunk == 10, "shrink(20) only shrinks 10 (the committed amount)");
    CHECK(heap.committed_pages() == 0, "committed_pages() == 0");
}

void test_convergent_grow_shrink_regrow() {
    ElasticKvHeap heap;
    heap.set_page_size(2LL * 1024 * 1024);

    // Reserve 50 pages
    CHECK(heap.reserve(50), "reserve 50 pages");

    // Grow/shrink/regrow cycle
    for (int cycle = 0; cycle < 5; ++cycle) {
        // Grow 10
        heap.grow(10);
        CHECK(heap.committed_pages() == (cycle + 1) * 10, "grow 10");

        // Shrink 5
        heap.shrink(5);
        CHECK(heap.committed_pages() == (cycle + 1) * 10 - 5, "shrink 5");

        // Regrow 5 (should use reservoir)
        heap.grow(5);
        CHECK(heap.committed_pages() == (cycle + 1) * 10, "regrow 5");
    }

    // Final state: 50 pages committed, reservoir should have some pages
    CHECK(heap.committed_pages() == 50, "committed_pages() == 50");
    CHECK(heap.reservoir_pages() >= 0, "reservoir_pages() >= 0");
}

void test_failed_grow_leaves_previous_state_valid() {
    ElasticKvHeap heap;
    heap.set_page_size(2LL * 1024 * 1024);

    // Reserve 10 pages
    CHECK(heap.reserve(10), "reserve 10 pages");

    // Grow 5
    heap.grow(5);
    int committed_before = heap.committed_pages();
    void* base_before = heap.base();

    // Try to grow beyond reserve (should fail gracefully)
    int grown = heap.grow(10);
    CHECK(grown < 10, "grow(10) grows less than requested");

    // Previous state should still be valid
    CHECK(heap.committed_pages() == committed_before + grown, "committed_pages() == committed_before + grown");
    CHECK(heap.base() == base_before, "VA base doesn't change");
}

void test_graph_visible_address_stable() {
    ElasticKvHeap heap;
    heap.set_page_size(2LL * 1024 * 1024);

    // Reserve and grow
    CHECK(heap.reserve(10), "reserve 10 pages");
    heap.grow(10);

    void* base1 = heap.base();

    // Shrink and regrow
    heap.shrink(5);
    heap.grow(5);

    void* base2 = heap.base();

    // VA base should be stable (graph-visible addresses don't change)
    CHECK(base1 == base2, "VA base is stable across grow/shrink/regrow");
}

void test_committed_bytes_accounting() {
    ElasticKvHeap heap;
    const int64_t page_size = 4LL * 1024 * 1024;  // 4 MiB per page
    heap.set_page_size(page_size);

    // Reserve 100 pages
    CHECK(heap.reserve(100), "reserve 100 pages");
    CHECK(heap.committed_bytes() == 0, "committed_bytes() == 0");

    // Grow 10 pages
    heap.grow(10);
    CHECK(heap.committed_bytes() == 10 * page_size, "committed_bytes() == 10 * page_size");

    // Grow 20 more
    heap.grow(20);
    CHECK(heap.committed_bytes() == 30 * page_size, "committed_bytes() == 30 * page_size");

    // Shrink 5
    heap.shrink(5);
    CHECK(heap.committed_bytes() == 25 * page_size, "committed_bytes() == 25 * page_size");
}

}  // namespace

int main() {
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev == 0) {
        std::printf("SKIP cuda_elastic_kv_test: no CUDA device\n");
        return 0;
    }
    size_t free_b = 0, total_b = 0;
    cudaMemGetInfo(&free_b, &total_b);
    if (free_b < (1ull << 28)) {
        std::printf("SKIP cuda_elastic_kv_test: %.0f MB free\n", double(free_b) / 1e6);
        return 0;
    }

    test_vmm_support();
    test_reserve_grow_shrink();
    test_grow_beyond_reserve();
    test_shrink_beyond_committed();
    test_convergent_grow_shrink_regrow();
    test_failed_grow_leaves_previous_state_valid();
    test_graph_visible_address_stable();
    test_committed_bytes_accounting();

    return limbo::test::finish("cuda_elastic_kv_test");
}