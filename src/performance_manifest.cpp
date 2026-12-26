// Copyright (c) 2026 ITERFORM. SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-ITERFORM-Commercial
#include "limbo/performance_manifest.hpp"
#include <stdexcept>
#include <sstream>
#include <algorithm>

namespace limbo {

std::string PerformanceManifest::to_string() const {
    std::ostringstream oss;
    oss << "request_id=" << request_id
        << ", draft_source=" << draft_source
        << ", proposal_width=" << proposal_width
        << ", accepted_tokens_per_round=" << accepted_tokens_per_round
        << ", kv_format=" << kv_format
        << ", reused_prefix_length=" << reused_prefix_length
        << ", total_tokens_generated=" << total_tokens_generated
        << ", latency_ms=" << latency_ms
        << ", throughput_tps=" << throughput_tps;
    return oss.str();
}

std::string PerformanceManifest::to_json() const {
    std::ostringstream oss;
    oss << "{"
        << "\"request_id\":" << request_id << ","
        << "\"draft_source\":\"" << draft_source << "\","
        << "\"proposal_width\":" << proposal_width << ","
        << "\"accepted_tokens_per_round\":" << accepted_tokens_per_round << ","
        << "\"kv_format\":\"" << kv_format << "\","
        << "\"reused_prefix_length\":" << reused_prefix_length << ","
        << "\"total_tokens_generated\":" << total_tokens_generated << ","
        << "\"latency_ms\":" << latency_ms << ","
        << "\"throughput_tps\":" << throughput_tps
        << "}";
    return oss.str();
}

PrometheusMetrics::~PrometheusMetrics() = default;

void PrometheusMetrics::record_manifest(const PerformanceManifest& manifest) {
    std::lock_guard<std::mutex> lock(mutex_);
    manifests_[manifest.request_id] = manifest;
}

std::string PrometheusMetrics::get_metrics() const {
    std::lock_guard<std::mutex> lock(mutex_);
    
    std::ostringstream oss;
    
    // Record request counts
    oss << "# TYPE limbo_requests_total counter\n";
    oss << "limbo_requests_total " << manifests_.size() << "\n";
    
    // Record average proposal width
    if (!manifests_.empty()) {
        double avg_proposal_width = 0.0;
        double avg_accepted_tokens = 0.0;
        double avg_latency = 0.0;
        double avg_throughput = 0.0;
        
        for (const auto& pair : manifests_) {
            avg_proposal_width += pair.second.proposal_width;
            avg_accepted_tokens += pair.second.accepted_tokens_per_round;
            avg_latency += pair.second.latency_ms;
            avg_throughput += pair.second.throughput_tps;
        }
        
        avg_proposal_width /= manifests_.size();
        avg_accepted_tokens /= manifests_.size();
        avg_latency /= manifests_.size();
        avg_throughput /= manifests_.size();
        
        oss << "# TYPE limbo_avg_proposal_width gauge\n";
        oss << "limbo_avg_proposal_width " << avg_proposal_width << "\n";
        
        oss << "# TYPE limbo_avg_accepted_tokens gauge\n";
        oss << "limbo_avg_accepted_tokens " << avg_accepted_tokens << "\n";
        
        oss << "# TYPE limbo_avg_latency_ms gauge\n";
        oss << "limbo_avg_latency_ms " << avg_latency << "\n";
        
        oss << "# TYPE limbo_avg_throughput_tps gauge\n";
        oss << "limbo_avg_throughput_tps " << avg_throughput << "\n";
    }
    
    return oss.str();
}

void PrometheusMetrics::clear() {
    std::lock_guard<std::mutex> lock(mutex_);
    manifests_.clear();
}

std::string PrometheusMetrics::format_metric(const std::string& name, const std::string& labels, double value) const {
    std::ostringstream oss;
    oss << name;
    if (!labels.empty()) {
        oss << "{" << labels << "}";
    }
    oss << " " << value << "\n";
    return oss.str();
}

PerformanceManifestManager::~PerformanceManifestManager() = default;

void PerformanceManifestManager::init_request(int request_id) {
    std::lock_guard<std::mutex> lock(mutex_);
    PerformanceManifest manifest;
    manifest.request_id = request_id;
    manifests_[request_id] = manifest;
}

void PerformanceManifestManager::update_manifest(int request_id, const PerformanceManifest& manifest) {
    std::lock_guard<std::mutex> lock(mutex_);
    manifests_[request_id] = manifest;
    prometheus_metrics_.record_manifest(manifest);
}

PerformanceManifest PerformanceManifestManager::get_manifest(int request_id) const {
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = manifests_.find(request_id);
    if (it == manifests_.end()) {
        return PerformanceManifest{};
    }
    return it->second;
}

std::vector<PerformanceManifest> PerformanceManifestManager::get_all_manifests() const {
    std::lock_guard<std::mutex> lock(mutex_);
    std::vector<PerformanceManifest> result;
    result.reserve(manifests_.size());
    for (const auto& pair : manifests_) {
        result.push_back(pair.second);
    }
    return result;
}

void PerformanceManifestManager::clear_request(int request_id) {
    std::lock_guard<std::mutex> lock(mutex_);
    manifests_.erase(request_id);
}

const PrometheusMetrics& PerformanceManifestManager::get_prometheus_metrics() const {
    return prometheus_metrics_;
}

}  // namespace limbo