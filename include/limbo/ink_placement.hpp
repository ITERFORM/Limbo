// Copyright (c) 2026 ITERFORM. SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-ITERFORM-Commercial
#pragma once
// limbo/ink_placement.hpp — which of Inkling-2's routed experts stay on the card and which run on the CPU.
//
// When a file does not fit, `need` bytes of routed experts have to leave the card. Every expert that goes costs the CPU's time
// for it each time a token routes to it, and a layer with ANY expert on the host also costs a hand-off each visit (a stream
// synchronise, three small copies, a launch gap). So the cheapest way to free `need` bytes is a trade between two things:
//
//   * which experts: the ones tokens rarely choose, when there is a routing profile of earlier runs saying which those are;
//   * how many layers: every layer opened is a fixed charge per visit, and the layers inside the loop are visited three times
//     a token, so their charges and their experts' reads weigh three times as much.
//
// With no profile every expert is as likely as any other, and the cheapest plan is the old one: whole layers outside the loop.
// With one, the plan spreads over more layers and takes only their cold experts when that is cheaper than the hand-offs.
//
// The solver is a Lagrangian relaxation: for a price `lambda` per byte freed each layer independently picks the number of its
// coldest experts k that minimises cost(k) - lambda * bytes(k); the price is bisected until the layers free enough. The result
// is then trimmed. Pure host code, no GPU, deterministic.

#include <cstdint>
#include <string>
#include <vector>

namespace limbo::inkplace {

struct Layer {
    int visits = 1;                 // times one token reads this layer's experts (3 inside the loop)
    uint64_t expert_bytes = 0;      // gate_up + down of ONE expert
    int n_expert = 0;
    bool eligible = true;           // false: the host cannot decode its expert types, so nothing of it may leave the card
    bool must_host = false;         // true: the card has no kernel for its expert types (no BF16 grouped GEMM), so ALL of it runs on
                                    // the host whatever the budget, and its bytes count toward what has to be freed
    std::vector<float> heat;        // [n_expert] routing counts of earlier runs, any scale; empty: no profile (uniform)
};

struct Params {
    int n_used = 8;                  // experts a token routes to per visit
    double host_bytes_per_s = 12e9;  // what the CPU kernel streams: its cost for an expert is expert_bytes / this (NVFP4, 8 threads: 14.9)
    double handoff_us = 450;         // a visit with any expert on the host, whatever it computes there (measured: 0.4-0.5 ms)
    // A profile of a few hundred tokens calls an expert nothing routed to "never chosen", and the next prompt chooses it. So the
    // counts are read as if `prior_routes` more routes had been spread evenly over the layer's experts: a short profile stays
    // near uniform, a long one (counts in the hundreds of thousands) is taken at its word.
    double prior_routes = 8000;      // per layer: 1,000 tokens' worth of one visit's routes
};

struct Plan {
    bool ok = false;
    std::string why;                           // when !ok: what is short
    std::vector<std::vector<int32_t>> evict;   // per layer, the experts that go to the host (ascending id), empty: stays whole
    uint64_t freed = 0;                        // bytes the plan takes off the card
    double cost_us = 0;                        // the model's extra time per token
    int layers_opened = 0;                     // layers with at least one expert on the host
};

// The experts of one layer in the order eviction takes them: coldest first, ties to the higher id (so a profile-less layer
// keeps its low ids on the card, as the earlier whole-file order did).
std::vector<int32_t> coldest_first(const Layer& l);

// Frees at least `need` bytes at the lowest modelled cost, or says what is short. need == 0 is an empty plan.
Plan plan(const std::vector<Layer>& layers, uint64_t need, const Params& p);

// The routing profile kept across runs: [n_layer][n_expert] undecayed counts, in a small file next to the model cache.
// load: false when absent, of another shape, or truncated (counts is then untouched). save: written aside, then renamed.
bool load_profile(const std::string& path, int n_layer, int n_expert, std::vector<float>& counts);
bool save_profile(const std::string& path, int n_layer, int n_expert, const std::vector<float>& counts);

}  // namespace limbo::inkplace
