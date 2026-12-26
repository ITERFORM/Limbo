// Copyright (c) 2026 ITERFORM. SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-ITERFORM-Commercial
#include <limbo/performance_manifest.hpp>
#include <cassert>
#include <iostream>

using namespace limbo;

void test_init_request() {
    PerformanceManifestManager manager;
    manager.init_request(1);
    PerformanceManifest manifest = manager.get_manifest(1);
    assert(manifest.request_id == 1);
    std::cout << "✓ test_init_request passed" << std::endl;
}

void test_update_manifest() {
    PerformanceManifestManager manager;
    manager.init_request(1);
    
    PerformanceManifest manifest;
    manifest.request_id = 1;
    manifest.draft_source = "dflash";
    manifest.proposal_width = 4;
    manifest.accepted_tokens_per_round = 3;
    manifest.kv_format = "fp16";
    manifest.reused_prefix_length = 100;
    manifest.total_tokens_generated = 50;
    manifest.latency_ms = 10.5;
    manifest.throughput_tps = 100.0;
    
    manager.update_manifest(1, manifest);
    
    PerformanceManifest retrieved = manager.get_manifest(1);
    assert(retrieved.draft_source == "dflash");
    assert(retrieved.proposal_width == 4);
    assert(retrieved.accepted_tokens_per_round == 3);
    
    std::cout << "✓ test_update_manifest passed" << std::endl;
}

void test_get_all_manifests() {
    PerformanceManifestManager manager;
    manager.init_request(1);
    manager.init_request(2);
    
    PerformanceManifest manifest1;
    manifest1.request_id = 1;
    manifest1.draft_source = "dflash";
    
    PerformanceManifest manifest2;
    manifest2.request_id = 2;
    manifest2.draft_source = "mtp";
    
    manager.update_manifest(1, manifest1);
    manager.update_manifest(2, manifest2);
    
    auto manifests = manager.get_all_manifests();
    assert(manifests.size() == 2);
    
    std::cout << "✓ test_get_all_manifests passed" << std::endl;
}

void test_prometheus_metrics() {
    PerformanceManifestManager manager;
    manager.init_request(1);
    
    PerformanceManifest manifest;
    manifest.request_id = 1;
    manifest.draft_source = "dflash";
    manifest.proposal_width = 4;
    manifest.accepted_tokens_per_round = 3;
    manifest.latency_ms = 10.5;
    manifest.throughput_tps = 100.0;
    
    manager.update_manifest(1, manifest);
    
    const PrometheusMetrics& metrics = manager.get_prometheus_metrics();
    std::string metrics_str = metrics.get_metrics();
    
    assert(metrics_str.find("limbo_requests_total") != std::string::npos);
    assert(metrics_str.find("limbo_avg_proposal_width") != std::string::npos);
    
    std::cout << "✓ test_prometheus_metrics passed" << std::endl;
}

void test_manifest_to_string() {
    PerformanceManifest manifest;
    manifest.request_id = 1;
    manifest.draft_source = "dflash";
    manifest.proposal_width = 4;
    manifest.accepted_tokens_per_round = 3;
    manifest.kv_format = "fp16";
    manifest.reused_prefix_length = 100;
    manifest.total_tokens_generated = 50;
    manifest.latency_ms = 10.5;
    manifest.throughput_tps = 100.0;
    
    std::string str = manifest.to_string();
    assert(str.find("request_id=1") != std::string::npos);
    assert(str.find("draft_source=dflash") != std::string::npos);
    
    std::string json = manifest.to_json();
    assert(json.find("\"request_id\":1") != std::string::npos);
    assert(json.find("\"draft_source\":\"dflash\"") != std::string::npos);
    
    std::cout << "✓ test_manifest_to_string passed" << std::endl;
}

void test_clear_request() {
    PerformanceManifestManager manager;
    manager.init_request(1);
    manager.clear_request(1);
    
    PerformanceManifest manifest = manager.get_manifest(1);
    assert(manifest.request_id == 0);
    
    std::cout << "✓ test_clear_request passed" << std::endl;
}

int main() {
    std::cout << "Per-request performance manifest and Prometheus metrics tests:" << std::endl;
    
    test_init_request();
    test_update_manifest();
    test_get_all_manifests();
    test_prometheus_metrics();
    test_manifest_to_string();
    test_clear_request();
    
    std::cout << "\nAll tests passed!" << std::endl;
    return 0;
}