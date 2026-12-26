// Copyright (c) 2026 ITERFORM. SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-ITERFORM-Commercial
#pragma once
// limbo/performance_manifest.hpp — Per-request performance manifest and Prometheus metrics (LSP-27).
//
// Stable machine-readable request receipt: draft source, proposal width, accepted tokens per round,
// KV format, reused prefix length.
//
// Key design:
// - Stable machine-readable request receipt
// - Draft source, proposal width, accepted tokens per round, KV format, reused prefix length
// - Manifest is stable across runs for the same inputs
// - A Prometheus scrape exposes the metrics without restarting the engine

#include <cstddef>
#include <cstdint>
#include <vector>
#include <string>
#include <unordered_map>
#include <mutex>

namespace limbo {

// Performance manifest for a request
struct PerformanceManifest {
    int request_id = 0;
    std::string draft_source;            // source of the draft (e.g., "dflash", "mtp", "none")
    int proposal_width = 0;              // width of the proposal
    int accepted_tokens_per_round = 0;   // accepted tokens per round
    std::string kv_format;               // KV format (e.g., "fp16", "q8", "limbus")
    int reused_prefix_length = 0;        // length of reused prefix
    int total_tokens_generated = 0;      // total tokens generated
    double latency_ms = 0.0;             // latency in milliseconds
    double throughput_tps = 0.0;         // throughput in tokens per second
    
    // Convert to a stable machine-readable string
    std::string to_string() const;
    
    // Convert to JSON format
    std::string to_json() const;
};

// Prometheus metrics collector
class PrometheusMetrics {
public:
    PrometheusMetrics() = default;
    ~PrometheusMetrics();

    // Record a performance manifest
    void record_manifest(const PerformanceManifest& manifest);
    
    // Get the current metrics in Prometheus format
    std::string get_metrics() const;
    
    // Clear all metrics
    void clear();

private:
    std::unordered_map<int, PerformanceManifest> manifests_;
    mutable std::mutex mutex_;
    
    // Helper functions
    std::string format_metric(const std::string& name, const std::string& labels, double value) const;
};

// Performance manifest manager
class PerformanceManifestManager {
public:
    PerformanceManifestManager() = default;
    ~PerformanceManifestManager();

    // Initialize for a new request
    void init_request(int request_id);
    
    // Update the manifest for a request
    void update_manifest(int request_id, const PerformanceManifest& manifest);
    
    // Get the manifest for a request
    PerformanceManifest get_manifest(int request_id) const;
    
    // Get all manifests
    std::vector<PerformanceManifest> get_all_manifests() const;
    
    // Clear the state for a request
    void clear_request(int request_id);
    
    // Get the Prometheus metrics collector
    const PrometheusMetrics& get_prometheus_metrics() const;

private:
    std::unordered_map<int, PerformanceManifest> manifests_;
    mutable std::mutex mutex_;
    PrometheusMetrics prometheus_metrics_;
};

}  // namespace limbo