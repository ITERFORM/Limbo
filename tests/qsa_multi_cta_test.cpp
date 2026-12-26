// Copyright (c) 2026 ITERFORM. SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-ITERFORM-Commercial
#include <limbo/qsa_multi_cta.hpp>
#include <cassert>
#include <iostream>
#include <random>

using namespace limbo;

void test_init() {
    QsaMultiCtaTopK topk;
    QsaMultiCtaConfig config;
    config.num_ctas = 4;
    config.threads_per_cta = 256;
    config.top_k = 10;
    config.verify_width = 128;
    
    topk.init(config);
    std::cout << "✓ test_init passed" << std::endl;
}

void test_compute_top_k_single_cta() {
    QsaMultiCtaTopK topk;
    QsaMultiCtaConfig config;
    config.top_k = 5;
    config.verify_width = 128;
    
    topk.init(config);
    
    std::vector<float> scores = {1.0f, 3.0f, 2.0f, 5.0f, 4.0f};
    QsaMultiCtaResult result = topk.compute_top_k_single_cta(scores.data(), scores.size());
    
    assert(result.top_k_indices.size() == 5);
    assert(result.top_k_scores[0] == 5.0f);
    assert(result.top_k_scores[1] == 4.0f);
    assert(!result.is_multi_cta);
    
    std::cout << "✓ test_compute_top_k_single_cta passed" << std::endl;
}

void test_compute_top_k_multi_cta() {
    QsaMultiCtaTopK topk;
    QsaMultiCtaConfig config;
    config.top_k = 5;
    config.verify_width = 128;
    
    topk.init(config);
    
    std::vector<float> scores = {1.0f, 3.0f, 2.0f, 5.0f, 4.0f};
    QsaMultiCtaResult result = topk.compute_top_k_multi_cta(scores.data(), scores.size());
    
    assert(result.top_k_indices.size() == 5);
    assert(result.top_k_scores[0] == 5.0f);
    assert(result.top_k_scores[1] == 4.0f);
    assert(result.is_multi_cta);
    
    std::cout << "✓ test_compute_top_k_multi_cta passed" << std::endl;
}

void test_compute_top_k() {
    QsaMultiCtaTopK topk;
    QsaMultiCtaConfig config;
    config.top_k = 5;
    config.verify_width = 128;
    
    topk.init(config);
    
    std::vector<float> scores = {1.0f, 3.0f, 2.0f, 5.0f, 4.0f};
    QsaMultiCtaResult result = topk.compute_top_k(scores.data(), scores.size());
    
    assert(result.top_k_indices.size() == 5);
    assert(result.top_k_scores[0] == 5.0f);
    assert(result.top_k_scores[1] == 4.0f);
    
    std::cout << "✓ test_compute_top_k passed" << std::endl;
}

void test_should_use_multi_cta() {
    QsaMultiCtaTopK topk;
    QsaMultiCtaConfig config;
    config.verify_width = 128;
    
    topk.init(config);
    
    std::vector<float> small_scores = {1.0f, 2.0f, 3.0f};
    std::vector<float> large_scores(200, 1.0f);
    
    // Small number of scores should use single-CTA
    QsaMultiCtaResult result = topk.compute_top_k_single_cta(small_scores.data(), small_scores.size());
    assert(!result.is_multi_cta);
    
    // Large number of scores should use multi-CTA
    result = topk.compute_top_k_multi_cta(large_scores.data(), large_scores.size());
    assert(result.is_multi_cta);
    
    std::cout << "✓ test_should_use_multi_cta passed" << std::endl;
}

int main() {
    std::cout << "Wider QSA multi-CTA Top-K tests:" << std::endl;
    
    test_init();
    test_compute_top_k_single_cta();
    test_compute_top_k_multi_cta();
    test_compute_top_k();
    test_should_use_multi_cta();
    
    std::cout << "\nAll tests passed!" << std::endl;
    return 0;
}