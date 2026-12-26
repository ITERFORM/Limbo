// Copyright (c) 2026 ITERFORM. SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-ITERFORM-Commercial
#pragma once
// limbo/architecture_contract.hpp — Generic SWA/full-attention architecture contract (LSP-22).
//
// Layer descriptor declaring attention kind + window length; full layers paged KV, SWA layers ring overlay.
//
// Key design:
// - One model family switches both kinds from a table, not from code edits
// - Layer descriptor declares attention kind (full or SWA) and window length
// - Full layers use paged KV
// - SWA layers use ring overlay

#include <cstddef>
#include <cstdint>
#include <vector>
#include <string>
#include <mutex>

namespace limbo {

// Attention kind
enum class AttentionKind {
    Full,   // full attention with paged KV
    SWA     // sliding window attention with ring overlay
};

// Layer descriptor
struct LayerDescriptor {
    int layer_id = 0;
    AttentionKind attention_kind = AttentionKind::Full;
    int window_length = 0;  // for SWA layers, 0 for full attention
    
    // KV cache configuration
    size_t kv_head_dim = 128;
    int num_kv_heads = 8;
    
    // Validation
    bool is_valid() const {
        if (attention_kind == AttentionKind::SWA && window_length <= 0) {
            return false;  // SWA layers must have positive window length
        }
        if (attention_kind == AttentionKind::Full && window_length != 0) {
            return false;  // full attention layers should have window_length == 0
        }
        return true;
    }
};

// Architecture contract for a model family
struct ArchitectureContract {
    std::string model_name;
    int num_layers = 0;
    std::vector<LayerDescriptor> layers;
    
    // Validation
    bool is_valid() const {
        for (const auto& layer : layers) {
            if (!layer.is_valid()) {
                return false;
            }
        }
        return true;
    }
    
    // Get layer descriptor
    const LayerDescriptor* get_layer(int layer_id) const {
        if (layer_id < 0 || static_cast<size_t>(layer_id) >= layers.size()) {
            return nullptr;
        }
        return &layers[static_cast<size_t>(layer_id)];
    }
};

// Architecture contract manager
class ArchitectureContractManager {
public:
    ArchitectureContractManager() = default;
    ~ArchitectureContractManager();

    // Load an architecture contract from a table
    bool load_from_table(const std::vector<LayerDescriptor>& layers);
    
    // Get the architecture contract
    const ArchitectureContract* get_contract() const;
    
    // Check if a layer uses SWA
    bool is_swa_layer(int layer_id) const;
    
    // Get the window length for a layer
    int get_window_length(int layer_id) const;
    
    // Get the attention kind for a layer
    AttentionKind get_attention_kind(int layer_id) const;

private:
    ArchitectureContract contract_;
    bool loaded_ = false;
    mutable std::mutex mutex_;
};

// Canonical layer classification — the single per-layer truth every path reads (LSP-22 consolidation).
//
// Geometry exposes two predicates that answer different questions: is_swa reads the file's own
// per-layer sliding-window declarations (swa_l); is_full_attention computes the (layer+1)%interval
// full-attention period hybrid files use. Nothing forced every consumer to ask the same question of
// the same file. CanonicalArchitecture derives one verified vector at load time, from the role facts
// the file already had to satisfy, and CPU reference, GPU plane selection, the KV planner and the SWA
// ring all read it. Sliding is never inferred from the interval alone: a layer is Sliding exactly
// when the file declared it so.

enum class LayerKind : uint8_t {
    Full,    // full attention; paged KV
    Sliding, // sliding-window attention; ring overlay, window_at() > 0
    Linear,  // linear/GDN attention (hybrid files); recurrent state
    Mtp,     // the MTP draft block
};

// What Model hands the deriver: the file's own declarations, nothing inferred.
struct CanonicalInput {
    int n_layer = 0;
    int mtp_layer = -1;            // -1 when the file carries no MTP head
    std::vector<uint8_t> swa_pattern;  // per-layer sliding declarations from the file; empty = none declared
    int sliding_window = 0;        // the window those declarations name
    std::vector<uint8_t> linear;   // role-derived GDN/linear split; empty = pure-attention file
};

class CanonicalArchitecture {
public:
    CanonicalArchitecture() = default;

    // Derives the classification. false + *err when the declarations contradict each other: a sliding
    // layer without a positive window, a pattern or linear mask of the wrong length, a layer both
    // linear and sliding. Never infers sliding from full_attn_interval.
    static bool derive(const CanonicalInput& in, CanonicalArchitecture* out, std::string* err);

    LayerKind kind(int l) const {
        return (l >= 0 && size_t(l) < kinds_.size()) ? kinds_[size_t(l)] : LayerKind::Full;
    }
    bool is_full(int l) const { return kind(l) == LayerKind::Full; }
    bool is_sliding(int l) const { return kind(l) == LayerKind::Sliding; }
    bool is_linear(int l) const { return kind(l) == LayerKind::Linear; }
    bool is_mtp(int l) const { return kind(l) == LayerKind::Mtp; }

    // The ring window of a sliding layer; 0 for every other kind and out of range.
    int window_at(int l) const {
        return (l >= 0 && size_t(l) < kinds_.size() && kinds_[size_t(l)] == LayerKind::Sliding) ? window_ : 0;
    }

    int n_layer() const { return int(kinds_.size()); }
    int n_full() const { return n_full_; }
    int n_sliding() const { return n_sliding_; }
    int n_linear() const { return n_linear_; }

private:
    std::vector<LayerKind> kinds_;
    int window_ = 0;
    int n_full_ = 0, n_sliding_ = 0, n_linear_ = 0;
};

}  // namespace limbo