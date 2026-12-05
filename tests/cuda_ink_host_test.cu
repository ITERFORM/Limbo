// Copyright (c) 2026 ITERFORM. SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-ITERFORM-Commercial
// tests/cuda_ink_host_test.cu — host-resident experts (src/ink_host_moe.cpp) against the all-resident pass.
//
// A file bigger than the card keeps the routed experts of some layers in the model's own mapping and computes them on the CPU.
// This runs the SAME model and the SAME tokens twice through the real device pass, once with every layer resident
// (LIMBO_INK_HOST_LAYERS=none) and once with the layers in LIMBO_TEST_INK_HOST_LAYERS (default 20,21,22) on the host, and
// compares what comes out, through every entry point that reaches an expert:
//
//   step         one token at a time (the decode path)
//   step_rows    an 8-token window, the exact batched pass (the draft model's verify)
//   prefill_rows one 32-token prompt piece (the grouped-expert prompt path)
//   step_rows    again, a 4-token window right after a prompt piece (the shape of a speculative verify)
//
// The two do the same arithmetic in a different place and a different accumulation order, so the greedy token must agree at
// EVERY compared position and the logits stay within a small multiple of the measured noise where only accumulation order
// separates them (0.005 for the decode paths, measured 1e-4; 0.05 where the resident prompt pass rounds its activations to int8
// planes), and within 3.0 over a whole run (the router's top-k is the one discontinuity: once the noise crosses an expert
// margin the two runs pick different experts, as tests/cuda_ink_step_test.cu documents). Loose gates would hide a wrong scale
// or a wrong SiTU constant; these do not: see the mutation check in the commit message.
//
// The model is LIMBO_TEST_INK_GGUF or ~/models/inkling/Inkling-2-Mini-UD-IQ2_XXS.gguf. No GPU, no model, or not
// enough free VRAM for the whole model resident beside the desktop: SKIP, exit 0.
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "../src/cuda/ink_gpu.hpp"
#include "limbo/check.hpp"
#include "limbo/home_path.hpp"
#include "limbo/model.hpp"

namespace {

namespace cu = limbo::cuda;

constexpr const char* kModel = "~/models/inkling/Inkling-2-Mini-UD-IQ2_XXS.gguf";
constexpr int kCtx = 64, kN = 32;

// The oracle's prompt and the first ids of its greedy continuation (bench/oracle/inkling2-hi.jsonl), as in cuda_ink_step_test.
const int32_t kTokens[kN] = {
    1910,  198,   72,    149952, 149878, 150383, 149899, 150084, 220,   42775, 150902,
    13,    198,   72,    149952, 149878, 220,    40059,  40,     150087, 149916, 150377,
    13,    149876, 150406, 17,     13,     150028, 149900, 1202,   150480, 153457};

int32_t argmax_of(const float* v, int n) {
    int32_t best = 0;
    for (int i = 1; i < n; ++i)
        if (v[i] > v[best]) best = i;
    return best;
}

struct Run {
    // [kN][nv], [4][nv] (last row of each 8-token window), [nv], [nv] (last row of a 4-token window after a prompt piece)
    std::vector<float> step, rows, piece, window;
    int host_layers = -1;
    bool ok = true;
};

bool run_all(cu::InkGpu& g, Run& r, const char* which) {
    const int nv = g.n_vocab();
    r.host_layers = g.n_host_layers();
    // Each entry point reports itself, so a failure names the one that broke and on which pass.
    const auto stage = [&](const char* name, bool ok) {
        if (!ok) std::printf("     %s: %s failed\n", which, name);
        r.ok = ok && r.ok;
    };
    r.step.assign(size_t(kN) * nv, 0.0f);
    for (int i = 0; i < kN; ++i) stage("step", g.step(kTokens[i], i, true) && g.read_logits(&r.step[size_t(i) * nv]));
    g.reset();
    r.rows.assign(size_t(4) * nv, 0.0f);
    for (int w = 0; w < 4; ++w) stage("step_rows", g.step_rows(kTokens + 8 * w, 8, 8 * w, true) && g.read_logits(&r.rows[size_t(w) * nv]));
    g.reset();
    r.piece.assign(size_t(nv), 0.0f);
    stage("prefill_rows (32 tokens)", g.prefill_rows(kTokens, kN, 0, true) && g.read_logits(r.piece.data()));
    g.reset();
    // a window after a prompt piece: the pattern a speculative verify runs (the exact batched pass over rows that follow state
    // a prompt piece wrote). InkGpu::verify itself is the draft model's hook and needs set_capture, which this test does not use.
    r.window.assign(size_t(nv), 0.0f);
    stage("prefill_rows (16 tokens, no head)", g.prefill_rows(kTokens, 16, 0, false));
    stage("step_rows after a prompt piece", g.step_rows(kTokens + 16, 4, 16, true) && g.read_logits(r.window.data()));
    g.sync();
    return r.ok;
}

double max_abs_diff(const float* a, const float* b, int n) {
    double d = 0;
    for (int i = 0; i < n; ++i) d = std::max(d, std::fabs(double(a[i]) - double(b[i])));
    return d;
}

}  // namespace

int main() {
    int dev = 0;
    if (cudaGetDeviceCount(&dev) != cudaSuccess || dev == 0) {
        std::printf("cuda_ink_host_test: SKIP (no GPU)\n");
        return limbo::test::finish("cuda_ink_host");
    }
    const char* env = std::getenv("LIMBO_TEST_INK_GGUF");
    const std::string path = env && *env ? env : limbo::home_path(kModel);
    if (std::FILE* f = std::fopen(path.c_str(), "rb")) {
        std::fclose(f);
    } else {
        std::printf("cuda_ink_host_test: SKIP (no model at %s)\n", path.c_str());
        return limbo::test::finish("cuda_ink_host");
    }
    std::string err;
    std::unique_ptr<limbo::model::Model> m = limbo::model::Model::open({path}, &err);
    if (!m) {
        std::printf("FAIL model: %s\n", err.c_str());
        return limbo::test::finish("cuda_ink_host");
    }
    uint64_t bytes = 0;
    for (const auto* t : m->tensors()) bytes += t->nbytes;
    {
        size_t free_b = 0, total_b = 0;
        // The all-resident run needs the whole file (and its F32 copies, ~6% on this model) on the card.
        if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess || uint64_t(free_b) < bytes + bytes / 8 + (uint64_t(1) << 30)) {
            std::printf("cuda_ink_host_test: SKIP (%zu MB of VRAM free, the whole model resident needs ~%llu MB)\n", free_b >> 20,
                        (unsigned long long)((bytes + bytes / 8 + (uint64_t(1) << 30)) >> 20));
            return limbo::test::finish("cuda_ink_host");
        }
    }
    const char* hl = std::getenv("LIMBO_TEST_INK_HOST_LAYERS");
    const std::string layers = hl && *hl ? hl : "20,21,22";
    const int want_host = int(std::count(layers.begin(), layers.end(), ',')) + 1;
    std::printf("cuda_ink_host: %s, host layers %s\n", path.c_str(), layers.c_str());

    Run resident, host;
    int nv = 0;
    {
        ::setenv("LIMBO_INK_HOST_LAYERS", "none", 1);
        std::unique_ptr<cu::InkGpu> g = cu::InkGpu::open(*m, kCtx, 0, &err);
        if (!g) {
            std::printf("FAIL InkGpu (resident): %s\n", err.c_str());
            return limbo::test::finish("cuda_ink_host");
        }
        nv = g->n_vocab();
        run_all(*g, resident, "resident");
    }   // the card is freed before the second open
    {
        ::setenv("LIMBO_INK_HOST_LAYERS", layers.c_str(), 1);
        std::unique_ptr<cu::InkGpu> g = cu::InkGpu::open(*m, kCtx, 0, &err);
        if (!g) {
            std::printf("FAIL InkGpu (host layers): %s\n", err.c_str());
            return limbo::test::finish("cuda_ink_host");
        }
        run_all(*g, host, "host layers");
    }
    ::unsetenv("LIMBO_INK_HOST_LAYERS");

    CHECK(resident.ok && host.ok, "every entry point ran on both passes");
    CHECK(resident.host_layers == 0, "the resident pass keeps every layer's experts on the card");
    CHECK(host.host_layers == want_host, "the other pass really runs the named layers' experts on the CPU");
    if (!(resident.ok && host.ok)) return limbo::test::finish("cuda_ink_host");

    // ---- step: the decode path ---------------------------------------------------------------------------------
    int agree = 0;
    double d_first8 = 0, d_all = 0;
    for (int i = 0; i < kN; ++i) {
        const double d = max_abs_diff(&resident.step[size_t(i) * nv], &host.step[size_t(i) * nv], nv);
        d_all = std::max(d_all, d);
        if (i < 8) d_first8 = std::max(d_first8, d);
        if (argmax_of(&resident.step[size_t(i) * nv], nv) == argmax_of(&host.step[size_t(i) * nv], nv)) ++agree;
    }
    std::printf("     step: max |dlogit| %.2e over the first 8 positions, %.2e over all %d; greedy agrees at %d of %d\n", d_first8,
                d_all, kN, agree, kN);
    CHECK(agree == kN, "step: the greedy token agrees at every position");
    CHECK(d_first8 <= 0.005, "step: |dlogit| <= 0.005 over the first 8 positions (measured 1e-4: accumulation-order noise only)");
    CHECK(d_all <= 3.0, "step: |dlogit| <= 3.0 over the whole run");

    // ---- step_rows: the exact batched window --------------------------------------------------------------------
    agree = 0;
    d_first8 = d_all = 0;
    for (int w = 0; w < 4; ++w) {
        const double d = max_abs_diff(&resident.rows[size_t(w) * nv], &host.rows[size_t(w) * nv], nv);
        d_all = std::max(d_all, d);
        if (w == 0) d_first8 = d;
        if (argmax_of(&resident.rows[size_t(w) * nv], nv) == argmax_of(&host.rows[size_t(w) * nv], nv)) ++agree;
    }
    std::printf("     step_rows: max |dlogit| %.2e (first window), %.2e over the 4; greedy agrees at %d of 4\n", d_first8, d_all, agree);
    CHECK(agree == 4, "step_rows: the greedy token agrees at the last row of every window");
    CHECK(d_first8 <= 0.005, "step_rows: |dlogit| <= 0.005 in the first window (measured 2e-5)");
    CHECK(d_all <= 3.0, "step_rows: |dlogit| <= 3.0 over the windows");

    // ---- prefill_rows: one grouped prompt piece --------------------------------------------------------------------
    {
        const double d = max_abs_diff(resident.piece.data(), host.piece.data(), nv);
        std::printf("     prefill_rows: max |dlogit| %.2e at the last row of a %d-token piece\n", d, kN);
        CHECK(argmax_of(resident.piece.data(), nv) == argmax_of(host.piece.data(), nv), "prefill_rows: the greedy token agrees");
        CHECK(d <= 0.05, "prefill_rows: |dlogit| <= 0.05 (measured 7e-4; the planes round the resident pass's activations)");
    }

    // ---- a 4-token window after a prompt piece (the shape of a speculative verify) --------------------------------------
    {
        const double d = max_abs_diff(resident.window.data(), host.window.data(), nv);
        std::printf("     window after a piece: max |dlogit| %.2e at the last of 4 rows\n", d);
        CHECK(argmax_of(resident.window.data(), nv) == argmax_of(host.window.data(), nv), "window after a piece: the greedy token agrees");
        CHECK(d <= 0.05, "window after a piece: |dlogit| <= 0.05 (measured 1e-4)");
    }
    return limbo::test::finish("cuda_ink_host");
}
