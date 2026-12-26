// Copyright (c) 2026 ITERFORM. SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-ITERFORM-Commercial
// src/architecture_contract.cpp — Generic SWA/full-attention architecture contract implementation (LSP-22).
#include "limbo/architecture_contract.hpp"
#include <algorithm>
#include <mutex>

namespace limbo {

ArchitectureContractManager::~ArchitectureContractManager() = default;

bool ArchitectureContractManager::load_from_table(const std::vector<LayerDescriptor>& layers) {
    ArchitectureContract next;
    next.layers = layers;
    next.num_layers = static_cast<int>(layers.size());
    if (!next.is_valid()) return false;
    std::lock_guard<std::mutex> lock(mutex_);
    contract_ = std::move(next);
    loaded_ = true;
    return true;
}

const ArchitectureContract* ArchitectureContractManager::get_contract() const {
    std::lock_guard<std::mutex> lock(mutex_);
    
    if (!loaded_) {
        return nullptr;
    }
    
    return &contract_;
}

bool ArchitectureContractManager::is_swa_layer(int layer_id) const {
    std::lock_guard<std::mutex> lock(mutex_);
    
    if (!loaded_) {
        return false;
    }
    
    const LayerDescriptor* layer = contract_.get_layer(layer_id);
    if (layer == nullptr) {
        return false;
    }
    
    return layer->attention_kind == AttentionKind::SWA;
}

int ArchitectureContractManager::get_window_length(int layer_id) const {
    std::lock_guard<std::mutex> lock(mutex_);
    
    if (!loaded_) {
        return 0;
    }
    
    const LayerDescriptor* layer = contract_.get_layer(layer_id);
    if (layer == nullptr) {
        return 0;
    }
    
    return layer->window_length;
}

AttentionKind ArchitectureContractManager::get_attention_kind(int layer_id) const {
    std::lock_guard<std::mutex> lock(mutex_);
    
    if (!loaded_) {
        return AttentionKind::Full;
    }
    
    const LayerDescriptor* layer = contract_.get_layer(layer_id);
    if (layer == nullptr) {
        return AttentionKind::Full;
    }
    
    return layer->attention_kind;
}

bool CanonicalArchitecture::derive(const CanonicalInput& in, CanonicalArchitecture* out, std::string* err) {
    if (out == nullptr) {
        if (err) *err = "null output";
        return false;
    }
    if (in.n_layer <= 0) {
        if (err) *err = "n_layer <= 0";
        return false;
    }
    if (!in.swa_pattern.empty() && int(in.swa_pattern.size()) != in.n_layer) {
        if (err) *err = "swa_pattern has " + std::to_string(in.swa_pattern.size()) + " entries, expected " +
               std::to_string(in.n_layer);
        return false;
    }
    if (!in.linear.empty() && int(in.linear.size()) != in.n_layer) {
        if (err) *err = "linear mask has " + std::to_string(in.linear.size()) + " entries, expected " +
               std::to_string(in.n_layer);
        return false;
    }
    const bool any_swa =
        std::any_of(in.swa_pattern.begin(), in.swa_pattern.end(), [](uint8_t v) { return v != 0; });
    if (any_swa && in.sliding_window <= 0) {
        if (err) *err = "file declares sliding layers but no sliding window";
        return false;
    }

    CanonicalArchitecture a;
    a.kinds_.assign(size_t(in.n_layer), LayerKind::Full);
    a.window_ = in.sliding_window;
    for (int l = 0; l < in.n_layer; ++l) {
        const bool lin = !in.linear.empty() && in.linear[size_t(l)] != 0;
        const bool swa = !in.swa_pattern.empty() && in.swa_pattern[size_t(l)] != 0;
        if (lin && swa) {
            if (err) *err = "layer " + std::to_string(l) + " is declared both linear and sliding";
            return false;
        }
        LayerKind k = LayerKind::Full;
        if (l == in.mtp_layer) {
            k = LayerKind::Mtp;
        } else if (lin) {
            k = LayerKind::Linear;
        } else if (swa) {
            k = LayerKind::Sliding;
        }
        if (k == LayerKind::Full) ++a.n_full_;
        else if (k == LayerKind::Sliding) ++a.n_sliding_;
        else if (k == LayerKind::Linear) ++a.n_linear_;
        a.kinds_[size_t(l)] = k;
    }
    *out = std::move(a);
    return true;
}

}  // namespace limbo