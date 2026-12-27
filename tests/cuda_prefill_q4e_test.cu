// Copyright (c) 2026 ITERFORM. SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-ITERFORM-Commercial
// tests/cuda_prefill_q4e_test.cu — qwen4exp's layer-major prompt pass (Gpu::prefill from 256 rows on) against the
// same tokens as sequential step() calls, on a pseudo-random prompt longer than one micro-batch of the pass.
//
// The pass quantises activations as wide as the hyper-connection stack (hc x n_embd) when those weights are
// quantised, and its scratch has to be sized for them: sized for the other widths only, it writes out of bounds.
//
//   1. prefill(N, head on the last row): the greedy token is the sequential one and at most a tenth of the
//      probability sits elsewhere (the pass multiplies in 2 activation planes, the single step's lane in 3 here:
//      3 to 4 % moved on a qwen3.8-flash-next file);
//   2. the state it leaves is the sequential state: one more step gives the sequential greedy token.
//
// The model must be a qwen4exp file: LIMBO_TEST_GGUF, a ':'-separated shard list. Needs 15.5 GB free on the card.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include <cuda_runtime.h>

#include "limbo/check.hpp"
#include "limbo/cuda/gpu.hpp"
#include "limbo/model.hpp"

namespace {

int top1(const std::vector<float>& l) { return int(std::max_element(l.begin(), l.end()) - l.begin()); }
double max_diff(const std::vector<float>& a, const std::vector<float>& b) {
    double m = 0;
    for (size_t i = 0; i < a.size(); ++i) m = std::max(m, std::fabs(double(a[i]) - double(b[i])));
    return m;
}

// the share of probability the two distributions disagree on (total variation distance of the softmaxes)
double moved(const std::vector<float>& a, const std::vector<float>& b) {
    auto soft = [](const std::vector<float>& l) {
        const double top = *std::max_element(l.begin(), l.end());
        std::vector<double> p(l.size());
        double z = 0;
        for (size_t i = 0; i < l.size(); ++i) z += p[i] = std::exp(double(l[i]) - top);
        for (double& v : p) v /= z;
        return p;
    };
    const std::vector<double> p = soft(a), q = soft(b);
    double d = 0;
    for (size_t i = 0; i < p.size(); ++i) d += std::fabs(p[i] - q[i]);
    return d / 2;
}

std::vector<std::string> split(const char* s) {
    std::vector<std::string> out;
    std::string cur;
    for (const char* p = s;; ++p) {
        if (*p == ':' || *p == '\0') {
            if (!cur.empty()) out.push_back(cur);
            cur.clear();
            if (*p == '\0') break;
        } else {
            cur += *p;
        }
    }
    return out;
}

}  // namespace

int main() {
    if (!std::getenv("LIMBO_Q4E_PLANES")) setenv("LIMBO_Q4E_PLANES", "3", 1);
    setenv("LIMBO_Q4E_PROMOTE", "0", 0);
    setenv("LIMBO_Q4E_PREFETCH", "0", 0);
    setenv("LIMBO_Q4E_DMA_MIN", "0", 0);
    const char* env = std::getenv("LIMBO_TEST_GGUF");
    int n_dev = 0;
    if (!env || !*env || cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev == 0) {
        std::printf("SKIP cuda_prefill_q4e_test: needs a CUDA device and LIMBO_TEST_GGUF (a qwen4exp file)\n");
        return 0;
    }
    size_t free_b = 0, total_b = 0;
    cudaMemGetInfo(&free_b, &total_b);
    if (free_b < static_cast<size_t>(15.5e9)) {
        std::printf("SKIP cuda_prefill_q4e_test: %.2f GB free of %.2f GB, need 15.5 GB\n", double(free_b) / 1e9,
                    double(total_b) / 1e9);
        return 0;
    }
    const std::vector<std::string> paths = split(env);
    std::string err;
    auto model = limbo::model::Model::open(paths, &err);
    if (!model) {
        std::printf("SKIP cuda_prefill_q4e_test: cannot open %s: %s\n", paths[0].c_str(), err.c_str());
        return 0;
    }
    auto gpu = limbo::cuda::Gpu::open(*model, 1024, static_cast<uint64_t>(14.6e9), &err, limbo::cuda::KvFormat::Q8);
    CHECK(gpu != nullptr, "the engine opens");
    if (!gpu) {
        std::printf("     %s\n", err.c_str());
        return limbo::test::finish("cuda_prefill_q4e_test");
    }
    // a model that is not qwen4exp never carved the window workspace, so the window refuses
    const int32_t one = 1000;
    gpu->reset();
    if (!gpu->q4e_step_rows(&one, 1, 0, false)) {
        std::printf("SKIP cuda_prefill_q4e_test: %s is not a qwen4exp model\n", paths[0].c_str());
        return 0;
    }
    const size_t nv = static_cast<size_t>(gpu->n_vocab());
    constexpr int N = 600;
    std::vector<int32_t> ids(N + 1);
    uint32_t s = 4242;
    for (auto& v : ids) {
        s = s * 1664525u + 1013904223u;
        v = 1000 + static_cast<int32_t>((s >> 8) % 100000u);
    }

    std::vector<float> ref(nv), ref_next(nv), got(nv), got_next(nv);
    gpu->reset();
    bool ok = true;
    for (int i = 0; i < N && ok; ++i) ok = gpu->step(ids[size_t(i)], i, i == N - 1);
    ok = ok && gpu->read_logits(ref.data()) && gpu->step(ids[N], N, true) && gpu->read_logits(ref_next.data());
    CHECK(ok, "600 sequential steps run");
    if (!ok) return limbo::test::finish("cuda_prefill_q4e_test");

    gpu->reset();
    ok = gpu->prefill(ids.data(), N, 0, true) && gpu->read_logits(got.data());
    CHECK(ok, "a 600-token prompt pass runs");
    if (!ok) return limbo::test::finish("cuda_prefill_q4e_test");
    char what[192];
    std::snprintf(what, sizeof what, "prompt pass: the greedy token is the sequential one (%d, %d; max|dlogit| %.3f, moved %.4f)",
                  top1(got), top1(ref), max_diff(got, ref), moved(got, ref));
    CHECK(top1(got) == top1(ref), what);
    CHECK(moved(got, ref) <= 0.10, "prompt pass: at most a tenth of the probability sits elsewhere");
    ok = gpu->step(ids[N], N, true) && gpu->read_logits(got_next.data());
    std::snprintf(what, sizeof what, "the state after the pass gives the sequential next token (max|dlogit| %.3f, moved %.4f)",
                  ok ? max_diff(got_next, ref_next) : -1.0, ok ? moved(got_next, ref_next) : -1.0);
    CHECK(ok && top1(got_next) == top1(ref_next) && moved(got_next, ref_next) <= 0.10, what);
    return limbo::test::finish("cuda_prefill_q4e_test");
}
