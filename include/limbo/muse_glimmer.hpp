// Copyright (c) 2026 ITERFORM. SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-ITERFORM-Commercial
#pragma once
// limbo/muse_glimmer.hpp — Muse-Glimmer 1.5 model family (LSP-21).
//
// Clean-room muse_glimmer: loader, GGUF parsing + CPU reference, dense forward + SWA/full distinction,
// Q3/Q4 memory plan on 16 GB.
//
// Key design:
// - Clean-room implementation (no copying from donor)
// - GGUF parsing for model weights
// - CPU reference implementation for validation
// - Dense forward pass with SWA/full attention distinction
// - Q3/Q4 memory plan for 16GB constraint

#include <cstddef>
#include <cstdint>
#include <vector>
#include <string>
#include <unordered_map>
#include <mutex>

namespace limbo {

// Muse-Glimmer model configuration
struct MuseGlimmerConfig {
    int hidden_size = 4096;
    int num_layers = 32;
    int num_heads = 32;
    int num_kv_heads = 8;
    int intermediate_size = 11008;
    int vocab_size = 32000;
    int max_position_embeddings = 4096;
    float rope_theta = 10000.0;
    bool use_swa = true;  // sliding window attention
    int swa_window_size = 2048;
};

// Muse-Glimmer layer type
enum class MuseGlimmerLayerType {
    Dense,    // dense layer with full attention
    SWA,      // sliding window attention layer
    MoE       // mixture of experts (if applicable)
};

// Muse-Glimmer layer descriptor
struct MuseGlimmerLayer {
    int layer_id = 0;
    MuseGlimmerLayerType type = MuseGlimmerLayerType::Dense;
    int window_size = 0;  // for SWA layers
    
    // Weight pointers (filled by loader)
    void* attention_weights = nullptr;
    void* mlp_weights = nullptr;
    void* layernorm_weights = nullptr;
};

// Muse-Glimmer model
class MuseGlimmer {
public:
    MuseGlimmer() = default;
    ~MuseGlimmer();

    // Load model from GGUF file
    bool load(const std::string& path);
    
    // Load model from memory
    bool load_from_memory(const void* data, size_t size);
    
    // Get model configuration
    const MuseGlimmerConfig& get_config() const { return config_; }
    
    // Get layer descriptor
    const MuseGlimmerLayer* get_layer(int layer_id) const;
    
    // Get number of layers
    int num_layers() const { return config_.num_layers; }
    
    // Forward pass (CPU reference)
    std::vector<float> forward(const std::vector<int>& input_ids);
    
    // Get memory plan for Q3/Q4 quantization
    std::unordered_map<int, size_t> get_memory_plan() const;
    
    // Check if model fits in 16GB
    bool fits_in_16gb() const;

private:
    MuseGlimmerConfig config_;
    std::vector<MuseGlimmerLayer> layers_;
    bool loaded_ = false;
    mutable std::mutex mutex_;
    
    // GGUF parsing helpers
    bool parse_gguf_header(const void* data, size_t size);
    bool parse_gguf_tensors(const void* data, size_t size);
    
    // Memory planning
    size_t calculate_weight_bytes() const;
    size_t calculate_kv_cache_bytes() const;
    size_t calculate_activation_bytes() const;
};

}  // namespace limbo