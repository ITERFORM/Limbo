// Copyright (c) 2026 ITERFORM. SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-ITERFORM-Commercial
// src/ink_placement.cpp — see limbo/ink_placement.hpp.
#include "limbo/ink_placement.hpp"

#include <algorithm>
#include <cstdio>
#include <numeric>

namespace limbo::inkplace {

namespace {

constexpr uint32_t kMagic = 0x4e494b4cu;   // "LKIN"

// cost[k]: the modelled microseconds per token of having a layer's k coldest experts on the host (k = 0..n).
struct Curve {
    std::vector<double> cost;
    uint64_t eb = 0;
    int n = 0;
    bool usable = false;
};

Curve make_curve(const Layer& l, const Params& p, const std::vector<int32_t>& order) {
    Curve c;
    c.n = l.n_expert;
    c.eb = l.expert_bytes;
    c.usable = l.eligible && l.n_expert > 0 && l.expert_bytes > 0;
    c.cost.assign(size_t(std::max(l.n_expert, 0)) + 1, 0.0);
    if (!c.usable) return c;
    double total = 0;
    const bool have = l.heat.size() == size_t(l.n_expert);
    if (have) {
        for (float h : l.heat) total += std::max(0.0f, h);
        total += std::max(0.0, p.prior_routes);
    }
    const double pad = have ? std::max(0.0, p.prior_routes) / double(l.n_expert) : 0.0;   // the prior's share of one expert
    const double read_us = double(l.expert_bytes) / p.host_bytes_per_s * 1e6;   // the CPU's time for one expert, once
    double cum = 0;
    for (int k = 1; k <= l.n_expert; ++k) {
        const int e = order[size_t(k - 1)];
        // the chance that one visit of a token routes to this expert
        const double prob = (have && total > 0) ? std::min(1.0, double(p.n_used) * (double(std::max(0.0f, l.heat[size_t(e)])) + pad) / total)
                                                : double(p.n_used) / double(l.n_expert);
        cum += prob;
        c.cost[size_t(k)] = double(l.visits) * (p.handoff_us + read_us * cum);
    }
    return c;
}

// The k minimising cost[k] - lambda * k * eb; the largest among equals, so the price is monotone in what it frees.
int best_k(const Curve& c, double lambda) {
    int best = 0;
    double best_v = 0.0;
    for (int k = 1; k <= c.n; ++k) {
        const double v = c.cost[size_t(k)] - lambda * double(k) * double(c.eb);
        if (v <= best_v) {
            best_v = v;
            best = k;
        }
    }
    return best;
}

}  // namespace

std::vector<int32_t> coldest_first(const Layer& l) {
    std::vector<int32_t> order(size_t(std::max(l.n_expert, 0)));
    std::iota(order.begin(), order.end(), 0);
    if (l.heat.size() == size_t(l.n_expert))
        std::stable_sort(order.begin(), order.end(), [&](int32_t a, int32_t b) {
            if (l.heat[size_t(a)] != l.heat[size_t(b)]) return l.heat[size_t(a)] < l.heat[size_t(b)];
            return a > b;
        });
    else
        std::reverse(order.begin(), order.end());   // no profile: the high ids go first
    return order;
}

Plan plan(const std::vector<Layer>& layers, uint64_t need, const Params& p) {
    Plan out;
    out.evict.assign(layers.size(), {});
    std::vector<std::vector<int32_t>> order(layers.size());
    std::vector<Curve> curves(layers.size());
    // A layer the card cannot run at all goes to the host whole, first and whatever the budget: its bytes leave the card, so they
    // count toward `need`, and it takes no part in the price search below.
    uint64_t forced = 0;
    for (size_t i = 0; i < layers.size(); ++i) {
        order[i] = coldest_first(layers[i]);
        curves[i] = make_curve(layers[i], p, order[i]);
        if (!layers[i].must_host) continue;
        if (!curves[i].usable) {
            out.why = "layer " + std::to_string(i) + "'s experts are of a type neither the card nor the host can run";
            return out;
        }
        out.evict[i] = order[i];
        std::sort(out.evict[i].begin(), out.evict[i].end());
        forced += uint64_t(curves[i].n) * curves[i].eb;
        out.cost_us += curves[i].cost[size_t(curves[i].n)];
        ++out.layers_opened;
        curves[i].usable = false;   // fixed: not a candidate for the search
    }
    out.freed = forced;
    need = need > forced ? need - forced : 0;
    if (need == 0) {
        out.ok = true;
        return out;
    }
    uint64_t most = 0;
    for (size_t i = 0; i < layers.size(); ++i)
        if (curves[i].usable) most += uint64_t(curves[i].n) * curves[i].eb;
    if (most < need) {
        out.why = "every eligible expert on the host frees " + std::to_string(most >> 20) + " MiB, still " + std::to_string((need - most) >> 20) +
                  " MiB short";
        out.freed = forced + most;
        return out;
    }
    const auto pick_all = [&](double lambda, std::vector<int>& ks) {
        ks.assign(layers.size(), 0);
        uint64_t freed = 0;
        for (size_t i = 0; i < layers.size(); ++i) {
            if (!curves[i].usable) continue;
            ks[i] = best_k(curves[i], lambda);
            freed += uint64_t(ks[i]) * curves[i].eb;
        }
        return freed;
    };
    // the price: grow until the layers free enough, then bisect to the cheapest that does
    std::vector<int> ks;
    double hi = 1e-9;
    while (pick_all(hi, ks) < need && hi < 1e18) hi *= 4.0;
    double lo = 0.0;
    for (int it = 0; it < 200; ++it) {
        const double mid = 0.5 * (lo + hi);
        if (pick_all(mid, ks) >= need) hi = mid;
        else lo = mid;
    }
    uint64_t freed = pick_all(hi, ks);
    // the last step is an integer one: drop experts while the need stays met, the costliest saving first
    for (;;) {
        int best = -1;
        double best_gain = 0.0;
        for (size_t i = 0; i < layers.size(); ++i) {
            if (ks[i] <= 0 || freed - curves[i].eb < need) continue;
            const double gain = curves[i].cost[size_t(ks[i])] - curves[i].cost[size_t(ks[i]) - 1];
            if (gain > best_gain) {
                best_gain = gain;
                best = int(i);
            }
        }
        if (best < 0) break;
        --ks[size_t(best)];
        freed -= curves[size_t(best)].eb;
    }
    out.ok = freed >= need;
    out.freed = forced + freed;
    for (size_t i = 0; i < layers.size(); ++i) {
        if (ks[i] <= 0) continue;
        out.evict[i].assign(order[i].begin(), order[i].begin() + ks[i]);
        std::sort(out.evict[i].begin(), out.evict[i].end());
        out.cost_us += curves[i].cost[size_t(ks[i])];
        ++out.layers_opened;
    }
    return out;
}

bool load_profile(const std::string& path, int n_layer, int n_expert, std::vector<float>& counts) {
    if (path.empty() || n_layer <= 0 || n_expert <= 0) return false;
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return false;
    uint32_t hdr[3] = {};
    std::vector<float> tmp(size_t(n_layer) * size_t(n_expert));
    const bool ok = std::fread(hdr, sizeof hdr, 1, f) == 1 && hdr[0] == kMagic && int(hdr[1]) == n_layer && int(hdr[2]) == n_expert &&
                    std::fread(tmp.data(), sizeof(float), tmp.size(), f) == tmp.size();
    std::fclose(f);
    if (ok) counts.swap(tmp);
    return ok;
}

bool save_profile(const std::string& path, int n_layer, int n_expert, const std::vector<float>& counts) {
    if (path.empty() || counts.size() != size_t(n_layer) * size_t(n_expert)) return false;
    const std::string tmp = path + ".tmp";
    std::FILE* f = std::fopen(tmp.c_str(), "wb");
    if (!f) return false;
    const uint32_t hdr[3] = {kMagic, uint32_t(n_layer), uint32_t(n_expert)};
    const bool ok = std::fwrite(hdr, sizeof hdr, 1, f) == 1 && std::fwrite(counts.data(), sizeof(float), counts.size(), f) == counts.size();
    const bool closed = std::fclose(f) == 0;
    if (!ok || !closed) {
        std::remove(tmp.c_str());
        return false;
    }
    return std::rename(tmp.c_str(), path.c_str()) == 0;
}

}  // namespace limbo::inkplace
