// Copyright (c) 2026 ITERFORM. SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-ITERFORM-Commercial
// tests/cuda_ink_place_test.cu — per-expert placement (src/cuda/ink_gpu.cu, limbo/ink_placement.hpp) against the all-resident pass.
//
// A file bigger than the card can keep SOME experts of a layer on the card and the rest on the host, in any layer, the looped ones
// included. This runs the SAME model and the SAME tokens through the real device pass once with every layer resident
// (LIMBO_INK_HOST_LAYERS=none) and once per placement:
//
//   a quarter of every layer's experts on the host   (all 24 layers split, the looped ones too: the common case)
//   three quarters of them                           (the card's share is a minority: the remap's redirect carries most pairs)
//   all of them, through the same planner            (every layer whole on the host: the old path on the looped layers too)
//
// and compares what comes out through every entry point that reaches an expert: step (decode), step_rows (an 8-token window, the
// draft model's verify), prefill_rows (the grouped prompt path) and a window after a prompt piece. The two passes do the same
// arithmetic in different places and a different order of adds, so the greedy token must agree at EVERY compared position and the
// logits stay within the noise the host-experts test measures (tests/cuda_ink_host_test.cu has the argument for each bound).
//
// How far the logits may drift is not one constant. This model (an MoE with a load-balancing bias) has many near-tied routes: any
// change in the arithmetic, however exact, flips a few of them (an expert swapped for its neighbour at one token) and a flip
// moves the logits by 0.1 or more from there on. Measured on the IQ3_S GSQ-RCO file (24 layers, 116 tokens, 5,568 route
// decisions per layer-visit set): the all-resident pass with its activation planes one notch coarser (LIMBO_INK_PLANES=1, no host
// involved) flips 159 routes in every layer and moves a 32-token piece's logits by 0.87; the placements flip 15 and move it by
// 0.13, whole-layer path (the old code) included; in the short horizon, before a flip has had time to happen, they agree to 5e-4
// (decode) and 1e-3 (a 16-token piece and the window after it). So the bounds are: the greedy token at EVERY compared position,
// no exception; 0.005 on the first 8 decode positions and 0.05 on the window after a short piece; and for the last row of the
// 32-token piece, how far the SAME model moves when only its rounding changes (the planes 1 run below), because that is what a
// placement is -- a different, equally exact arithmetic -- and it may not move the model further than that.
// It also checks the routing profile: every run's counts add up to exactly what the pass routed, and each placement's flipped
// routes are reported against the resident run.
//
// The model is LIMBO_TEST_INK_GGUF or ~/models/inkling/Inkling-2-Mini-UD-IQ2_XXS.gguf. No GPU, no model, or not enough
// free VRAM for the whole model resident beside the desktop: SKIP, exit 0.
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

#include "../src/cuda/ink_gpu.hpp"
#include "limbo/check.hpp"
#include "limbo/home_path.hpp"
#include "limbo/ink_placement.hpp"
#include "limbo/model.hpp"

namespace {

namespace cu = limbo::cuda;

constexpr const char* kModel = "~/models/inkling/Inkling-2-Mini-UD-IQ2_XXS.gguf";
constexpr int kCtx = 64, kN = 32;

// The oracle's prompt and the first ids of its greedy continuation (bench/oracle/inkling2-hi.jsonl), as in cuda_ink_host_test.
const int32_t kTokens[kN] = {
    1910,  198,   72,    149952, 149878, 150383, 149899, 150084, 220,   42775, 150902,
    13,    198,   72,    149952, 149878, 220,    40059,  40,     150087, 149916, 150377,
    13,    149876, 150406, 17,     13,     150028, 149900, 1202,   150480, 153457};
// Tokens one run pushes through the pass: kN steps, 4 windows of 8, a 32-token piece, a 16-token piece and a 4-token window.
constexpr int kTokensPerRun = kN + 32 + kN + 16 + 4;

int32_t argmax_of(const float* v, int n) {
    int32_t best = 0;
    for (int i = 1; i < n; ++i)
        if (v[i] > v[best]) best = i;
    return best;
}

struct Run {
    std::vector<float> step, rows, piece, window;   // as in cuda_ink_host_test
    int host_layers = -1, split_layers = -1, host_experts = -1, n_slots = 0, segments = -1;
    bool ok = true;
};

bool run_all(cu::InkGpu& g, Run& r, const char* which) {
    const int nv = g.n_vocab();
    r.host_layers = g.n_host_layers();
    r.split_layers = g.n_split_layers();
    r.host_experts = g.n_host_experts();
    r.n_slots = g.n_slots();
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
    r.window.assign(size_t(nv), 0.0f);
    stage("prefill_rows (16 tokens, no head)", g.prefill_rows(kTokens, 16, 0, false));
    stage("step_rows after a prompt piece", g.step_rows(kTokens + 16, 4, 16, true) && g.read_logits(r.window.data()));
    g.sync();
    r.segments = g.n_graph_segments();
    return r.ok;
}

double max_abs_diff(const float* a, const float* b, int n) {
    double d = 0;
    for (int i = 0; i < n; ++i) d = std::max(d, std::fabs(double(a[i]) - double(b[i])));
    return d;
}

// One placement against the resident pass: the four entry points.
void compare(const Run& resident, const Run& other, int nv, const std::string& label, double piece_tol) {
    int agree = 0;
    double d_first8 = 0, d_all = 0;
    for (int i = 0; i < kN; ++i) {
        const double d = max_abs_diff(&resident.step[size_t(i) * nv], &other.step[size_t(i) * nv], nv);
        d_all = std::max(d_all, d);
        if (i < 8) d_first8 = std::max(d_first8, d);
        if (argmax_of(&resident.step[size_t(i) * nv], nv) == argmax_of(&other.step[size_t(i) * nv], nv)) ++agree;
    }
    std::printf("     %s step: max |dlogit| %.2e over the first 8 positions, %.2e over all %d; greedy agrees at %d of %d\n", label.c_str(),
                d_first8, d_all, kN, agree, kN);
    CHECK(agree == kN, (label + " step: the greedy token agrees at every position").c_str());
    CHECK(d_first8 <= 0.005, (label + " step: |dlogit| <= 0.005 over the first 8 positions").c_str());
    CHECK(d_all <= 3.0, (label + " step: |dlogit| <= 3.0 over the whole run").c_str());

    agree = 0;
    d_first8 = d_all = 0;
    for (int w = 0; w < 4; ++w) {
        const double d = max_abs_diff(&resident.rows[size_t(w) * nv], &other.rows[size_t(w) * nv], nv);
        d_all = std::max(d_all, d);
        if (w == 0) d_first8 = d;
        if (argmax_of(&resident.rows[size_t(w) * nv], nv) == argmax_of(&other.rows[size_t(w) * nv], nv)) ++agree;
    }
    std::printf("     %s step_rows: max |dlogit| %.2e (first window), %.2e over the 4; greedy agrees at %d of 4\n", label.c_str(), d_first8,
                d_all, agree);
    CHECK(agree == 4, (label + " step_rows: the greedy token agrees at the last row of every window").c_str());
    CHECK(d_first8 <= 0.005, (label + " step_rows: |dlogit| <= 0.005 in the first window").c_str());
    CHECK(d_all <= 3.0, (label + " step_rows: |dlogit| <= 3.0 over the windows").c_str());

    {
        const double d = max_abs_diff(resident.piece.data(), other.piece.data(), nv);
        std::printf("     %s prefill_rows: max |dlogit| %.2e at the last row of a %d-token piece (bound %.2e)\n", label.c_str(), d, kN, piece_tol);
        CHECK(argmax_of(resident.piece.data(), nv) == argmax_of(other.piece.data(), nv), (label + " prefill_rows: the greedy token agrees").c_str());
        CHECK(d <= piece_tol, (label + " prefill_rows: |dlogit| within what a one-notch change of the rounding does").c_str());
    }
    {
        const double d = max_abs_diff(resident.window.data(), other.window.data(), nv);
        std::printf("     %s window after a piece: max |dlogit| %.2e at the last of 4 rows\n", label.c_str(), d);
        CHECK(argmax_of(resident.window.data(), nv) == argmax_of(other.window.data(), nv), (label + " window after a piece: the greedy token agrees").c_str());
        CHECK(d <= 0.05, (label + " window after a piece: |dlogit| <= 0.05").c_str());
    }
}

// A run under one placement: the env that selects it, then a fresh InkGpu over the same model.
bool run_with(limbo::model::Model& m, const char* fraction, const std::string& profile, Run& out, const char* which, std::string* err,
              const char* planes = nullptr, const char* graph = nullptr, bool seg_graph = true) {
    if (planes) ::setenv("LIMBO_INK_PLANES", planes, 1);
    else ::unsetenv("LIMBO_INK_PLANES");
    if (graph) ::setenv("LIMBO_INK_GRAPH", graph, 1);
    else ::unsetenv("LIMBO_INK_GRAPH");
    // A pass with experts on the host is captured in segments only on request (LIMBO_INK_SEG_GRAPH=1): the runs here ask unless told not to.
    if (seg_graph) ::setenv("LIMBO_INK_SEG_GRAPH", "1", 1);
    else ::unsetenv("LIMBO_INK_SEG_GRAPH");
    ::setenv("LIMBO_INK_HOST_LAYERS", "none", 1);
    ::unsetenv("LIMBO_INK_HOST_EXPERTS");
    if (fraction) {
        ::unsetenv("LIMBO_INK_HOST_LAYERS");
        ::setenv("LIMBO_INK_HOST_EXPERTS", fraction, 1);
    }
    ::setenv("LIMBO_INK_PROFILE", profile.c_str(), 1);
    std::unique_ptr<cu::InkGpu> g = cu::InkGpu::open(m, kCtx, 0, err);
    if (!g) return false;
    run_all(*g, out, which);
    ::unsetenv("LIMBO_INK_PLANES");
    ::unsetenv("LIMBO_INK_GRAPH");
    ::unsetenv("LIMBO_INK_SEG_GRAPH");
    return true;   // the card is freed when g goes
}

}  // namespace

int main() {
    int dev = 0;
    if (cudaGetDeviceCount(&dev) != cudaSuccess || dev == 0) {
        std::printf("cuda_ink_place_test: SKIP (no GPU)\n");
        return limbo::test::finish("cuda_ink_place");
    }
    const char* env = std::getenv("LIMBO_TEST_INK_GGUF");
    const std::string path = env && *env ? env : limbo::home_path(kModel);
    if (std::FILE* f = std::fopen(path.c_str(), "rb")) {
        std::fclose(f);
    } else {
        std::printf("cuda_ink_place_test: SKIP (no model at %s)\n", path.c_str());
        return limbo::test::finish("cuda_ink_place");
    }
    std::string err;
    std::unique_ptr<limbo::model::Model> m = limbo::model::Model::open({path}, &err);
    if (!m) {
        std::printf("FAIL model: %s\n", err.c_str());
        return limbo::test::finish("cuda_ink_place");
    }
    uint64_t bytes = 0;
    for (const auto* t : m->tensors()) bytes += t->nbytes;
    {
        size_t free_b = 0, total_b = 0;
        if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess || uint64_t(free_b) < bytes + bytes / 8 + (uint64_t(1) << 30)) {
            std::printf("cuda_ink_place_test: SKIP (%zu MB of VRAM free, the whole model resident needs ~%llu MB)\n", free_b >> 20,
                        (unsigned long long)((bytes + bytes / 8 + (uint64_t(1) << 30)) >> 20));
            return limbo::test::finish("cuda_ink_place");
        }
    }
    const limbo::model::Geometry& geo = m->geometry();
    const int n_layer = geo.n_layer, n_expert = geo.n_expert, n_used = geo.n_expert_used;
    std::printf("cuda_ink_place: %s, %d layers of %d experts\n", path.c_str(), n_layer, n_expert);

    const std::filesystem::path dir = std::filesystem::temp_directory_path() / "limbo_cuda_ink_place_test";
    std::filesystem::remove_all(dir);
    std::filesystem::create_directories(dir);
    const auto prof = [&](const char* name) { return (dir / (std::string(name) + ".ink-routing")).string(); };

    // Every run counts its routes into its own profile (LIMBO_INK_PROFILE), so the routes can be compared, not just the logits.
    Run resident, coarse, quarter, three, all, again, quarter_eager, all_eager, quarter_default;
    if (!run_with(*m, nullptr, prof("resident"), resident, "resident", &err) ||
        !run_with(*m, nullptr, prof("coarse"), coarse, "planes 1", &err, "1") ||
        !run_with(*m, "0.25", prof("quarter"), quarter, "quarter", &err) ||
        !run_with(*m, "0.75", prof("three"), three, "three quarters", &err) || !run_with(*m, "1", prof("all"), all, "all", &err)) {
        std::printf("FAIL InkGpu: %s\n", err.c_str());
        return limbo::test::finish("cuda_ink_place");
    }
    // The second start of the quarter placement loads the profile the first one wrote and places by it (the coldest experts leave
    // the card); it must run the same, and its own counts are added to the file.
    std::filesystem::copy_file(prof("quarter"), prof("quarter1"));   // the first start's counts alone, before the second adds its own
    const bool again_ok = run_with(*m, "0.25", prof("quarter"), again, "quarter, placed by the profile", &err);
    // The same placements with every launch made one by one (no CUDA graph): the segmented graphs must not change a bit.
    const bool eager_ok = run_with(*m, "0.25", prof("quarter_eager"), quarter_eager, "quarter, launch by launch", &err, nullptr, "0") &&
                          run_with(*m, "1", prof("all_eager"), all_eager, "all, launch by launch", &err, nullptr, "0") &&
                          // ... and the default, with no request for segments: a host placement runs launch by launch
                          run_with(*m, "0.25", prof("quarter_default"), quarter_default, "quarter, default (no segments requested)", &err, nullptr, nullptr, false);
    ::unsetenv("LIMBO_INK_HOST_LAYERS");
    ::unsetenv("LIMBO_INK_HOST_EXPERTS");
    ::unsetenv("LIMBO_INK_PROFILE");
    if (!again_ok || !eager_ok) {
        std::printf("FAIL InkGpu: %s\n", err.c_str());
        return limbo::test::finish("cuda_ink_place");
    }

    CHECK(resident.ok && coarse.ok && quarter.ok && three.ok && all.ok && again.ok && quarter_eager.ok && all_eager.ok && quarter_default.ok,
          "every entry point ran under every placement");
    {
        const auto same = [](const std::vector<float>& a, const std::vector<float>& b) {
            return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
        };
        const auto bits = [&](const Run& g, const Run& e) { return same(g.step, e.step) && same(g.rows, e.rows) && same(g.piece, e.piece) && same(g.window, e.window); };
        // ... and the graphs were really used: a bit-for-bit match with launch by launch means nothing if the capture failed and fell back to it.
        std::printf("     graph segments of the decode pass: resident %d, quarter %d, all on the host %d (visit slots %d); launch by launch: %d, %d\n", resident.segments,
                    quarter.segments, all.segments, resident.n_slots, quarter_eager.segments, all_eager.segments);
        CHECK(resident.segments == 1, "the resident pass is one graph");
        CHECK(quarter.segments == quarter.n_slots + 1 && all.segments == all.n_slots + 1,
              "a pass with a host hand-off in every visit is captured as one more segment than it has visits");
        CHECK(quarter_eager.segments == 0 && all_eager.segments == 0, "LIMBO_INK_GRAPH=0 captures nothing");
        CHECK(quarter_default.segments == 0 && bits(quarter_default, quarter_eager),
              "without LIMBO_INK_SEG_GRAPH=1 a host placement is not captured, and runs as launch by launch does");
        CHECK(bits(quarter, quarter_eager), "split layers: the segmented graphs give the logits of launch-by-launch, bit for bit (step, step_rows, prefill_rows)");
        CHECK(bits(all, all_eager), "whole host layers: the segmented graphs give the logits of launch-by-launch, bit for bit (step, step_rows, prefill_rows)");
    }
    CHECK(resident.host_layers == 0 && resident.split_layers == 0 && resident.host_experts == 0, "the resident pass keeps every expert on the card");
    CHECK(quarter.split_layers == n_layer && quarter.host_layers == 0 && quarter.host_experts == n_layer * (n_expert / 4),
          "a quarter: every layer is split, the looped ones too, and a quarter of every layer's experts is on the host");
    CHECK(three.split_layers == n_layer && three.host_experts == n_layer * (n_expert * 3 / 4), "three quarters: every layer split, three quarters on the host");
    CHECK(all.host_layers == n_layer && all.split_layers == 0 && all.host_experts == n_layer * n_expert, "all: every layer whole on the host");
    CHECK(again.split_layers == n_layer && again.host_experts == quarter.host_experts, "the profiled start places the same number of experts");
    if (!(resident.ok && coarse.ok && quarter.ok && three.ok && all.ok && again.ok)) return limbo::test::finish("cuda_ink_place");

    const int nv = static_cast<int>(resident.step.size() / size_t(kN));
    // how far the SAME model moves when only its activation rounding is one notch coarser: the prompt path's allowance
    const double floor_piece = max_abs_diff(resident.piece.data(), coarse.piece.data(), nv);
    const double piece_tol = std::max(0.05, 1.5 * floor_piece);
    std::printf("     sensitivity (resident, planes 2 vs 1): %.2e on a 32-token piece -> piece bound %.2e\n", floor_piece, piece_tol);
    compare(resident, quarter, nv, "quarter", piece_tol);
    compare(resident, three, nv, "three quarters", piece_tol);
    compare(resident, all, nv, "all on the host", piece_tol);
    compare(resident, again, nv, "quarter by profile", piece_tol);

    // ---- the routing profiles ------------------------------------------------------------------------------------------------
    {
        const double want = double(kTokensPerRun) * double(resident.n_slots) * double(n_used);
        std::vector<float> base;
        const bool have_base = limbo::inkplace::load_profile(prof("resident"), n_layer, n_expert, base);
        CHECK(have_base, "the resident run wrote a routing profile of the right shape");
        const char* names[] = {"coarse", "quarter1", "three", "all"};
        for (const char* name : names) {
            std::vector<float> counts;
            const bool loaded = limbo::inkplace::load_profile(prof(name), n_layer, n_expert, counts);
            double total = 0;
            for (float v : counts) total += v;
            int cells = 0;
            if (loaded && have_base)
                for (size_t i = 0; i < counts.size(); ++i) cells += counts[i] != base[i];
            std::printf("     profile %-8s: %.0f routes counted (%.0f expected: %d tokens x %d visits x %d experts), %d (layer, expert) cells differ from the resident run\n",
                        name, total, want, kTokensPerRun, resident.n_slots, n_used, cells);
            CHECK(loaded && total == want, (std::string("the counts of the ") + name + " run add up to exactly what the pass routed").c_str());
        }
        double total_resident = 0;
        for (float v : base) total_resident += v;
        CHECK(total_resident == want, "the resident run's counts add up to exactly what the pass routed: every visit of every token");
        // the quarter file went through two starts: the second loaded the first's counts and added its own
        std::vector<float> two;
        const bool loaded = limbo::inkplace::load_profile(prof("quarter"), n_layer, n_expert, two);
        double total = 0;
        for (float v : two) total += v;
        CHECK(loaded && total == 2 * want, "a second start adds its counts to the profile of the first (the file accumulates)");
    }
    std::filesystem::remove_all(dir);
    return limbo::test::finish("cuda_ink_place");
}
