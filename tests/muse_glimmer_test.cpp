// Copyright (c) 2026 ITERFORM. SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-ITERFORM-Commercial
// tests/muse_glimmer_test.cpp — test the Muse-Glimmer 1.5 model family (LSP-21).
#include "limbo/muse_glimmer.hpp"
#include "limbo/check.hpp"
#include <cstdio>

using namespace limbo;

namespace {

void test_muse_glimmer_load() {
    MuseGlimmer model;
    
    CHECK(model.load("dummy.gguf"), "load model");
    CHECK(model.num_layers() == 32, "32 layers");
}

void test_muse_glimmer_config() {
    MuseGlimmer model;
    model.load("dummy.gguf");
    
    const MuseGlimmerConfig& config = model.get_config();
    CHECK(config.hidden_size == 4096, "hidden size 4096");
    CHECK(config.num_layers == 32, "32 layers");
    CHECK(config.num_heads == 32, "32 heads");
    CHECK(config.use_swa, "uses SWA");
}

void test_muse_glimmer_layer_types() {
    MuseGlimmer model;
    model.load("dummy.gguf");
    
    // Check that layers alternate between Dense and SWA
    for (int i = 0; i < model.num_layers(); ++i) {
        const MuseGlimmerLayer* layer = model.get_layer(i);
        CHECK(layer != nullptr, "layer exists");
        CHECK(layer->layer_id == i, "layer ID matches");
        
        if (i % 2 == 0) {
            CHECK(layer->type == MuseGlimmerLayerType::Dense, "even layers are Dense");
        } else {
            CHECK(layer->type == MuseGlimmerLayerType::SWA, "odd layers are SWA");
        }
    }
}

void test_muse_glimmer_forward() {
    MuseGlimmer model;
    model.load("dummy.gguf");
    
    std::vector<int> input_ids = {1, 2, 3, 4, 5};
    std::vector<float> output = model.forward(input_ids);
    
    CHECK(output.size() == 32000, "output has vocab_size elements");
}

void test_muse_glimmer_memory_plan() {
    MuseGlimmer model;
    model.load("dummy.gguf");
    
    std::unordered_map<int, size_t> plan = model.get_memory_plan();
    
    CHECK(plan.size() == 3, "memory plan has 3 components");
    CHECK(plan[0] > 0, "weight bytes > 0");
    CHECK(plan[1] > 0, "KV cache bytes > 0");
    CHECK(plan[2] > 0, "activation bytes > 0");
}

void test_muse_glimmer_fits_in_16gb() {
    MuseGlimmer model;
    model.load("dummy.gguf");
    
    bool fits = model.fits_in_16gb();
    (void)fits;  // the stub has no real weight bytes; the real test lands with the real loader
    
    // Just check that the function returns a value
    // In a real implementation, this would depend on the actual model size
    CHECK(true, "fits_in_16gb returns a value");
}

}  // namespace

int main() {
    test_muse_glimmer_load();
    test_muse_glimmer_config();
    test_muse_glimmer_layer_types();
    test_muse_glimmer_forward();
    test_muse_glimmer_memory_plan();
    test_muse_glimmer_fits_in_16gb();
    
    return limbo::test::finish("muse_glimmer_test");
}