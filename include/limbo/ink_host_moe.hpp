// Copyright (c) 2026 ITERFORM. SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-ITERFORM-Commercial
#pragma once
// limbo/ink_host_moe.hpp — Inkling-2's routed experts, computed on the CPU for the layers whose experts live in host memory.
//
// InkGpu keeps every weight resident, so a file bigger than the card could not load: Inkling-2-Mini's Q8_K_XL is 21.3 GiB
// (18.3 of them routed experts) and the card has 16. A layer whose experts stay in the file's own mapping runs its MoE here:
// the GPU's router has already chosen the experts and their weights, the activation comes down, this computes
//
//     out[t] = sum over the selected experts i, in selection order, of
//              ((down[e_i] . h_i) * dn_scale[e_i]) * w[t][i],   h_i = situ(g, u),
//              g, u = (gate_up[e_i] . x[t]) * gu_scale[e_i]     (the fused rows: gate first, then up)
//
// and the result goes back up. src/cuda/ink_moe.cu is the arithmetic this reproduces (situ_kernel, accum_kernel); the
// per-expert scales and the order of the sum are the device's own. A routed expert's rows are read once however many tokens
// of the piece chose it, so a prompt piece costs one pass over the experts it touched, not one per token.
//
// BF16 rows (the Q8_K_XL coda layers) take an AVX2 kernel; every other type is decoded a row at a time by quants::dequant_row
// and dotted the same way, so any layer can be host-resident, a few times slower than BF16.

#include <cstdint>
#include <memory>
#include <string>

namespace limbo::inkhost {

// One host-resident layer's routed experts, as they sit in the file's mapping.
struct LayerExperts {
    const uint8_t* gate_up = nullptr;   // [n_expert][2 * n_ff rows][n_embd]: gate rows first, then up rows
    const uint8_t* down = nullptr;      // [n_expert][n_embd rows][n_ff]
    uint32_t gu_type = 0, dn_type = 0;  // limbo::Type ids
    const float* gu_scale = nullptr;    // [n_expert] dequantisation scale on gate and up, or null (1)
    const float* dn_scale = nullptr;    // [n_expert] on the down product, or null (1)
};

struct Shape {
    int n_embd = 0, n_ff = 0, n_expert = 0, n_used = 0;
    float beta = 0, lin_beta = 0;       // activation.situ_beta / situ_linear_beta
};

// One row of `n` elements decoded to floats the way the host kernels do it: an AVX2 form for NVFP4 (bit-identical to
// quants::dequant_row, which the unit test asserts), quants::dequant_row for every other type. False for a type it cannot decode.
bool decode_row(uint32_t type, const uint8_t* row, float* dst, uint64_t n);

class HostMoe {
public:
    // threads: total workers including the caller; 0 = half the logical CPUs, at most 16 (LIMBO_INK_HOST_THREADS overrides).
    explicit HostMoe(int threads = 0);
    ~HostMoe();
    HostMoe(const HostMoe&) = delete;
    HostMoe& operator=(const HostMoe&) = delete;

    // out[t][0, n_embd) for T tokens. x: T rows of n_embd floats, x_stride apart; ids and w: [T][n_used], the router's own
    // layout. False with `err` for a bad shape, an expert id outside [0, n_expert), or a type nothing can decode.
    //
    // on_card (optional, [n_expert]): a layer whose experts are split between the card and the host. A pair whose expert has
    // on_card[e] != 0 is the device's to compute: it is skipped here and adds nothing, so out is the sum over the host's pairs
    // alone, in selection order, and the caller adds it to what the card computed for the others.
    bool run(const Shape& s, const LayerExperts& L, const float* x, int x_stride, const int32_t* ids, const float* w, int T,
             float* out, std::string* err = nullptr, const uint8_t* on_card = nullptr);

    // How many of the T * n_used pairs the host computes under on_card (all of them when it is null). A caller that sees none
    // skips the call, and the upload that would follow it.
    static int host_pairs(const int32_t* ids, int n_pairs, const uint8_t* on_card, int n_expert);

    int threads() const;
    // Bytes of host memory one expert of this layer occupies (gate_up + down), for the planner's accounting.
    static uint64_t expert_bytes(const Shape& s, uint32_t gu_type, uint32_t dn_type);

private:
    struct Impl;
    std::unique_ptr<Impl> p_;
};

}  // namespace limbo::inkhost
