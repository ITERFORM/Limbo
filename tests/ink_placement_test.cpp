// Copyright (c) 2026 ITERFORM. SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-ITERFORM-Commercial
// tests/ink_placement_test.cpp — the expert placement planner (src/ink_placement.cpp). No GPU, no model.
//
// The planner decides which routed experts leave the card when a file does not fit. These scenarios pin the behaviour that
// matters, each against the one thing that would make it wrong:
//   uniform traffic        -> the earlier whole-layer plan: whole layers outside the loop, the cheapest few layers
//   skewed traffic         -> the cold experts only, from as few layers as the hand-off charge allows
//   cheap hand-offs        -> many layers, each giving up only the experts nothing routes to
//   a need beyond the layers outside the loop -> only then the looped layers (three visits a token)
//   an ineligible layer    -> never touched
//   more than exists       -> refused, with the shortfall
#include "limbo/check.hpp"
#include "limbo/ink_placement.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <string>
#include <vector>

using namespace limbo::inkplace;

namespace {

constexpr int kLayers = 24, kLoopBegin = 6, kLoopEnd = 18, kExperts = 128;
constexpr uint64_t kEb = uint64_t(15) << 20;   // one BF16 expert of the real layers, ~15 MiB
constexpr uint64_t kLayerBytes = uint64_t(kExperts) * kEb;

std::vector<Layer> model() {
    std::vector<Layer> v(kLayers);
    for (int l = 0; l < kLayers; ++l) {
        v[size_t(l)].visits = (l >= kLoopBegin && l < kLoopEnd) ? 3 : 1;
        v[size_t(l)].expert_bytes = kEb;
        v[size_t(l)].n_expert = kExperts;
    }
    return v;
}

int total_evicted(const Plan& p) {
    int n = 0;
    for (const auto& e : p.evict) n += int(e.size());
    return n;
}

bool in_loop(int l) { return l >= kLoopBegin && l < kLoopEnd; }

}  // namespace

int main() {
    // The mechanism scenarios below pin the model's constants: 8 experts a token, 10 GB/s on the host, 200 us a hand-off, and a
    // profile taken at its word (no prior). The shipped defaults (measured hand-off, a prior) have their own scenario further down.
    Params pr;
    pr.host_bytes_per_s = 10e9;
    pr.handoff_us = 200;
    pr.prior_routes = 0;

    // ---- nothing to free ------------------------------------------------------------------------------------------
    {
        const Plan p = plan(model(), 0, pr);
        CHECK(p.ok && p.freed == 0 && total_evicted(p) == 0 && p.layers_opened == 0, "need 0: an empty plan");
    }

    // ---- uniform traffic: the old plan -------------------------------------------------------------------------------
    {
        const uint64_t need = kLayerBytes * 5 / 2;   // two and a half layers
        const Plan p = plan(model(), need, pr);
        CHECK(p.ok, "uniform: a plan exists");
        CHECK(p.freed >= need && p.freed - need < kEb, "uniform: frees the need and no more than one expert over it");
        CHECK(p.layers_opened == 3, "uniform: three layers, the fewest that can hold two and a half");
        bool outside = true, high_ids = true;
        for (int l = 0; l < kLayers; ++l) {
            if (p.evict[size_t(l)].empty()) continue;
            if (in_loop(l)) outside = false;
            const int k = int(p.evict[size_t(l)].size());
            for (int i = 0; i < k; ++i)
                if (p.evict[size_t(l)][size_t(i)] != kExperts - k + i) high_ids = false;   // the top k ids, ascending
        }
        CHECK(outside, "uniform: no looped layer is touched while layers outside the loop can give");
        CHECK(high_ids, "uniform, no profile: the high expert ids go first, the low ones stay on the card");
    }

    // ---- skewed traffic: only the cold experts, from one layer -------------------------------------------------------------
    double uniform_cost = 0;
    {
        std::vector<Layer> m = model();
        const uint64_t need = kLayerBytes / 2;
        uniform_cost = plan(m, need, pr).cost_us;
        for (Layer& l : m) {
            l.heat.assign(size_t(kExperts), 1.0f);
            for (int e = 0; e < kExperts; e += 10) l.heat[size_t(e)] = 1000.0f;   // a tenth of the experts take ~90% of the traffic
        }
        const Plan p = plan(m, need, pr);
        CHECK(p.ok && p.freed >= need, "skewed: a plan exists");
        CHECK(p.layers_opened == 1, "skewed: one layer: a second hand-off buys nothing when the cold experts of one layer suffice");
        bool cold = true;
        for (const auto& e : p.evict)
            for (int x : e)
                if (m[0].heat[size_t(x)] != 1.0f) cold = false;
        CHECK(cold, "skewed: every expert that goes is a cold one");
        std::printf("     skewed: modelled %.0f us a token against %.0f us for the same need with no profile\n", p.cost_us, uniform_cost);
        CHECK(p.cost_us < uniform_cost * 0.2, "skewed: a profile makes the same need at least five times cheaper");
    }

    // ---- cheap hand-offs: spread over many layers, dead experts only ---------------------------------------------------------
    {
        std::vector<Layer> m = model();
        for (Layer& l : m) {
            l.heat.assign(size_t(kExperts), 100.0f);
            for (int e = 0; e < 12; ++e) l.heat[size_t(e)] = 0.0f;   // twelve experts per layer nothing routes to
        }
        Params cheap = pr;
        cheap.handoff_us = 1.0;
        const uint64_t need = uint64_t(12) * 22 * kEb;   // 22 layers' worth of dead experts
        const Plan p = plan(m, need, cheap);
        CHECK(p.ok && p.freed >= need, "dead experts: a plan exists");
        CHECK(p.layers_opened >= 20, "dead experts: spread over (nearly) every layer, not piled into the hot experts of a few");
        bool dead = true;
        for (const auto& e : p.evict)
            for (int x : e)
                if (x >= 12) dead = false;
        CHECK(dead, "dead experts: only experts nothing routes to leave the card");
        std::printf("     dead experts: %d layers opened, %d experts, modelled %.0f us a token\n", p.layers_opened, total_evicted(p), p.cost_us);
    }

    // ---- a need beyond the layers outside the loop ----------------------------------------------------------------------------
    {
        const uint64_t outside_all = kLayerBytes * uint64_t(kLayers - (kLoopEnd - kLoopBegin));
        const Plan p = plan(model(), outside_all + kEb, pr);   // every layer outside the loop, and one expert more
        CHECK(p.ok, "beyond the loop's outside: a plan exists");
        int loop_experts = 0, outside_full = 0;
        for (int l = 0; l < kLayers; ++l) {
            if (in_loop(l)) loop_experts += int(p.evict[size_t(l)].size());
            else if (int(p.evict[size_t(l)].size()) == kExperts) ++outside_full;
        }
        CHECK(outside_full == kLayers - (kLoopEnd - kLoopBegin), "beyond the loop's outside: every layer outside the loop is on the host first");
        CHECK(loop_experts == 1, "beyond the loop's outside: then exactly one looped expert, the least that meets the need");
    }

    // ---- an ineligible layer is never touched ---------------------------------------------------------------------------------
    {
        std::vector<Layer> m = model();
        for (int l = 0; l < 4; ++l) m[size_t(l)].eligible = false;
        const Plan p = plan(m, kLayerBytes * 3, pr);
        bool untouched = true;
        for (int l = 0; l < 4; ++l)
            if (!p.evict[size_t(l)].empty()) untouched = false;
        CHECK(p.ok && untouched, "ineligible layers (the host cannot decode their types) keep every expert on the card");
    }

    // ---- a short profile is not believed (the prior) -----------------------------------------------------------------------------
    // Measured on the Q8_K_XL file: a plan from the routing of ~500 tokens of one prompt, run on another, paid for the experts it
    // had called dead. The same counts read with the prior leave the plan near the uniform one; a profile a thousand times longer
    // is taken at its word. (Defaults here: the shipped Params.)
    {
        std::vector<Layer> m = model();
        for (Layer& l : m) {
            l.heat.assign(size_t(kExperts), 0.0f);
            for (int e = 0; e < 64; ++e) l.heat[size_t(e)] = 3.0f;   // 64 experts seen 3 times, 64 never: 192 routes in the layer
        }
        const uint64_t need = kLayerBytes * 3;
        const Plan trusting = plan(m, need, pr);          // no prior: the 64 unseen experts of a layer cost nothing
        const Params shipped;                             // prior_routes 8000
        const Plan sceptical = plan(m, need, shipped);
        CHECK(trusting.ok && sceptical.ok, "a short profile: both plans exist");
        CHECK(sceptical.cost_us > 3.0 * trusting.cost_us,
              "a short profile: with the prior the plan pays for the experts it cannot vouch for (>3x the trusting model)");
        std::vector<Layer> longer = m;
        for (Layer& l : longer)
            for (float& h : l.heat) h *= 1000.0f;       // the same shape over 192,000 routes a layer
        const Plan believed = plan(longer, need, shipped);
        bool dead_only = believed.ok;
        for (const auto& e : believed.evict)
            for (int x : e)
                if (x < 64) dead_only = false;
        CHECK(dead_only && believed.cost_us < 0.5 * sceptical.cost_us,
              "a long profile is taken at its word: only the experts nothing routed to leave, and the plan is cheap again");
    }

    // ---- a layer the card cannot run (BF16 experts: no grouped GEMM for them) --------------------------------------------------
    // It is on the host whole whatever the budget (a need of 0 included), its bytes count toward the need, and the rest of the
    // plan is made for what is still short. Found on the Q8_K_XL file: a split BF16 layer left BF16 experts on the card and the
    // prompt pass failed at layer 20.
    {
        std::vector<Layer> m = model();
        m[20].must_host = m[21].must_host = m[22].must_host = m[23].must_host = true;
        const Plan none = plan(m, 0, pr);
        bool whole = none.ok && none.evict[20].size() == size_t(kExperts) && none.evict[23].size() == size_t(kExperts);
        for (int l = 0; l < 20; ++l) whole = whole && none.evict[size_t(l)].empty();
        CHECK(whole && none.freed == kLayerBytes * 4 && none.layers_opened == 4,
              "a layer the card cannot run goes to the host whole even when nothing needs freeing");

        const Plan p = plan(m, kLayerBytes * 4 + kEb * 10, pr);
        int rest = 0;
        for (int l = 0; l < 20; ++l) rest += int(p.evict[size_t(l)].size());
        CHECK(p.ok && p.evict[21].size() == size_t(kExperts) && rest >= 10 && rest < 20,
              "its bytes count toward the need: only the shortfall beyond them is found elsewhere (10 experts' worth, not 4 layers + 10)");
        CHECK(p.freed >= kLayerBytes * 4 + kEb * 10, "and the plan frees at least the need");
        bool others_whole = true;
        for (int l = 20; l < 24; ++l) others_whole = others_whole && p.evict[size_t(l)].size() == size_t(kExperts);
        CHECK(others_whole, "forced layers stay whole however the rest is chosen");

        std::vector<Layer> bad = model();
        bad[7].must_host = true;
        bad[7].eligible = false;
        const Plan q = plan(bad, 0, pr);
        CHECK(!q.ok && q.why.find("layer 7") != std::string::npos && q.why.find("neither the card nor the host") != std::string::npos,
              "a layer neither side can run is refused, and named");
    }

    // ---- more than exists -----------------------------------------------------------------------------------------------------
    {
        const Plan p = plan(model(), kLayerBytes * 25, pr);
        CHECK(!p.ok && p.why.find("short") != std::string::npos, "more than the whole file: refused, with the shortfall named");
        std::vector<Layer> m = model();
        for (Layer& l : m) l.eligible = false;
        CHECK(!plan(m, 1, pr).ok, "nothing eligible: refused");
    }

    // ---- determinism --------------------------------------------------------------------------------------------------------------
    {
        std::vector<Layer> m = model();
        for (size_t i = 0; i < m.size(); ++i) {
            m[i].heat.assign(size_t(kExperts), 0.0f);
            for (int e = 0; e < kExperts; ++e) m[i].heat[size_t(e)] = float((e * 37 + int(i) * 11) % 17);   // plenty of ties
        }
        const Plan a = plan(m, kLayerBytes * 3 / 2, pr), b = plan(m, kLayerBytes * 3 / 2, pr);
        CHECK(a.ok && a.evict == b.evict && a.freed == b.freed && a.cost_us == b.cost_us, "the same input gives the same plan, ties included");
    }

    // ---- the order experts leave in -------------------------------------------------------------------------------------------------
    {
        Layer l;
        l.n_expert = 4;
        l.heat = {5.0f, 1.0f, 1.0f, 3.0f};
        const std::vector<int32_t> want = {2, 1, 3, 0};
        CHECK(coldest_first(l) == want, "coldest first, ties to the higher id");
        Layer none;
        none.n_expert = 4;
        const std::vector<int32_t> rev = {3, 2, 1, 0};
        CHECK(coldest_first(none) == rev, "no profile: the highest id first");
    }

    // ---- the profile on disk ----------------------------------------------------------------------------------------------------------
    {
        const std::filesystem::path dir = std::filesystem::temp_directory_path() / "limbo_ink_placement_test";
        std::filesystem::create_directories(dir);
        const std::string path = (dir / "x.ink-routing").string();
        std::vector<float> out(size_t(3) * 5), in;
        for (size_t i = 0; i < out.size(); ++i) out[i] = float(i) * 1.5f;
        CHECK(save_profile(path, 3, 5, out), "a profile saves");
        CHECK(load_profile(path, 3, 5, in) && in == out, "and loads back unchanged");
        std::vector<float> keep = {42.0f};
        CHECK(!load_profile(path, 4, 5, keep) && keep.size() == 1 && keep[0] == 42.0f, "another shape is refused and leaves the counts alone");
        CHECK(!load_profile((dir / "absent").string(), 3, 5, keep), "an absent file is not a profile");
        CHECK(!save_profile(path, 3, 5, std::vector<float>(7)), "a count array of the wrong size is not saved");
        {
            std::filesystem::resize_file(path, 20);   // cut inside the counts
            CHECK(!load_profile(path, 3, 5, keep), "a truncated file is refused");
        }
        std::filesystem::remove_all(dir);
    }
    return limbo::test::finish("ink_placement");
}
