// Copyright (c) 2026 ITERFORM. SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-ITERFORM-Commercial
// tests/prefill_staging_test.cpp — test the double-buffered layer staging (LSP-15).
#include "limbo/prefill_staging.hpp"
#include "limbo/check.hpp"
#include <cstdio>

using namespace limbo;

namespace {

void test_prefill_staging_init() {
    PrefillStaging staging;
    
    CHECK(staging.init(1024 * 1024, false), "init staging");
    CHECK(staging.is_initialized(), "staging initialized");
    CHECK(staging.get_capacity() == 2 * 1024 * 1024, "capacity is 2 MiB");
}

void test_prefill_staging_bank_mapping() {
    CHECK(PrefillStaging::layer_to_bank(0) == 0, "layer 0 -> bank 0");
    CHECK(PrefillStaging::layer_to_bank(1) == 1, "layer 1 -> bank 1");
    CHECK(PrefillStaging::layer_to_bank(2) == 0, "layer 2 -> bank 0");
    CHECK(PrefillStaging::layer_to_bank(3) == 1, "layer 3 -> bank 1");
    CHECK(PrefillStaging::layer_to_bank(10) == 0, "layer 10 -> bank 0");
    CHECK(PrefillStaging::layer_to_bank(11) == 1, "layer 11 -> bank 1");
}

void test_prefill_staging_stage_layer() {
    PrefillStaging staging;
    staging.init(1024 * 1024, false);
    
    StagingRequest request;
    request.layer_id = 0;
    request.expert_ids = {100, 101, 102};
    request.total_bytes = 3 * 1024;
    
    int bank_id = staging.stage_layer(request);
    CHECK(bank_id == 0, "layer 0 staged to bank 0");
    
    request.layer_id = 1;
    bank_id = staging.stage_layer(request);
    CHECK(bank_id == 1, "layer 1 staged to bank 1");
}

void test_prefill_staging_bank_status() {
    PrefillStaging staging;
    staging.init(1024 * 1024, false);
    
    BankStatus status = staging.get_bank_status(0);
    CHECK(status == BankStatus::Empty, "bank 0 initially empty");
    
    status = staging.get_bank_status(1);
    CHECK(status == BankStatus::Empty, "bank 1 initially empty");
}

void test_prefill_staging_wait_and_done() {
    PrefillStaging staging;
    staging.init(1024 * 1024, false);
    
    // These are no-ops in the current implementation, but test the interface
    staging.wait_for_ready(0);
    staging.mark_done(0);
    
    // Should not crash
    CHECK(true, "wait_for_ready and mark_done complete");
}

void test_prefill_staging_get_buffer() {
    PrefillStaging staging;
    staging.init(1024 * 1024, false);
    
    void* ptr = staging.get_buffer(0);
    CHECK(ptr == nullptr, "buffer is nullptr in stub implementation");
    
    ptr = staging.get_buffer(1);
    CHECK(ptr == nullptr, "buffer is nullptr in stub implementation");
}

}  // namespace

int main() {
    test_prefill_staging_init();
    test_prefill_staging_bank_mapping();
    test_prefill_staging_stage_layer();
    test_prefill_staging_bank_status();
    test_prefill_staging_wait_and_done();
    test_prefill_staging_get_buffer();
    
    return limbo::test::finish("prefill_staging_test");
}