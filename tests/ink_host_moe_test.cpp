// Copyright (c) 2026 ITERFORM. SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-ITERFORM-Commercial
// tests/ink_host_moe_test.cpp — Inkling-2's routed experts on the CPU (src/ink_host_moe.cpp), against a double-precision
// reference built from independently decoded weights.
//
// The reference decodes every weight through quants::dequant_row (not the kernel's own bf16 shift) and takes the dots in
// double, so a wrong stride, a wrong scale, a wrong summation order or a wrong SiTU shows up as a difference; the kernel's
// result must also be BIT-identical whatever the thread count, because the work is split by rows and the per-token sum is
// taken in the router's selection order.
#include "limbo/check.hpp"
#include "limbo/ink_host_moe.hpp"
#include "limbo/quants.hpp"
#include "limbo/types.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using limbo::Type;
using limbo::inkhost::HostMoe;
using limbo::inkhost::LayerExperts;
using limbo::inkhost::Shape;

namespace {

uint16_t to_bf16(float f) {
    uint32_t b;
    std::memcpy(&b, &f, 4);
    b += 0x7FFFu + ((b >> 16) & 1u);   // round to nearest even
    return uint16_t(b >> 16);
}

// Random weights in the given type, as the bytes a GGUF would hold, [rows][cols] per expert.
std::vector<uint8_t> make_weights(uint32_t type, size_t n_elems, std::mt19937& rng) {
    std::uniform_real_distribution<float> d(-0.2f, 0.2f);
    std::vector<uint8_t> out;
    if (type == static_cast<uint32_t>(Type::BF16)) {
        out.resize(n_elems * 2);
        for (size_t i = 0; i < n_elems; ++i) {
            const uint16_t h = to_bf16(d(rng));
            std::memcpy(&out[i * 2], &h, 2);
        }
    } else if (type == static_cast<uint32_t>(Type::F16)) {
        out.resize(n_elems * 2);
        for (size_t i = 0; i < n_elems; ++i) {
            const uint16_t h = limbo::quants::f32_to_f16(d(rng));
            std::memcpy(&out[i * 2], &h, 2);
        }
    } else if (type == static_cast<uint32_t>(Type::NVFP4)) {
        // 64 elements in 36 bytes: any byte pattern is a valid block (the nibbles index a 16-entry table, a scale byte is a
        // UE4M3), including the 0x00 and 0x7F scales ggml decodes to zero, so the bytes are simply random, with the quirk
        // scales over-represented to be sure they are exercised.
        out.resize(n_elems / 64 * 36);
        std::uniform_int_distribution<int> byte(0, 255), quirk(0, 15);
        for (size_t i = 0; i < out.size(); ++i) out[i] = uint8_t(byte(rng));
        for (size_t b = 0; b < out.size(); b += 36)
            for (int s = 0; s < 4; ++s) {
                const int q = quirk(rng);
                if (q == 0) out[b + size_t(s)] = 0x00;
                else if (q == 1) out[b + size_t(s)] = 0x7f;
                else out[b + size_t(s)] = uint8_t(0x30 + (out[b + size_t(s)] & 0x1f));   // scales around 2^-1..2^1: sane magnitudes
            }
    } else {   // F32
        out.resize(n_elems * 4);
        for (size_t i = 0; i < n_elems; ++i) {
            const float f = d(rng);
            std::memcpy(&out[i * 4], &f, 4);
        }
    }
    return out;
}

double sigmoid(double x) { return 1.0 / (1.0 + std::exp(-x)); }

// The device's arithmetic (src/cuda/ink_moe.cu) in double, from independently decoded weights.
std::vector<float> reference(const Shape& s, const LayerExperts& L, const std::vector<float>& x, int x_stride,
                             const std::vector<int32_t>& ids, const std::vector<float>& w, int T) {
    const int ne = s.n_embd, nf = s.n_ff;
    const size_t gu_elems = size_t(2 * nf) * size_t(ne), dn_elems = size_t(ne) * size_t(nf);
    const size_t gu_bytes = limbo::type_bytes(L.gu_type, gu_elems), dn_bytes = limbo::type_bytes(L.dn_type, dn_elems);
    std::vector<float> out(size_t(T) * size_t(ne));
    std::vector<float> gu(gu_elems), dn(dn_elems);
    for (int t = 0; t < T; ++t) {
        std::vector<double> acc(size_t(ne), 0.0);
        const float* xt = x.data() + size_t(t) * size_t(x_stride);
        for (int i = 0; i < s.n_used; ++i) {
            const int p = t * s.n_used + i, e = ids[size_t(p)];
            limbo::quants::dequant_row(L.gu_type, L.gate_up + size_t(e) * gu_bytes, gu.data(), gu_elems);
            limbo::quants::dequant_row(L.dn_type, L.down + size_t(e) * dn_bytes, dn.data(), dn_elems);
            const double gs = L.gu_scale ? L.gu_scale[e] : 1.0, ds = L.dn_scale ? L.dn_scale[e] : 1.0;
            std::vector<double> h(static_cast<size_t>(nf));
            for (int j = 0; j < nf; ++j) {
                double g = 0, u = 0;
                for (int k = 0; k < ne; ++k) {
                    g += double(gu[size_t(j) * size_t(ne) + size_t(k)]) * double(xt[k]);
                    u += double(gu[size_t(nf + j) * size_t(ne) + size_t(k)]) * double(xt[k]);
                }
                g *= gs;
                u *= gs;
                h[size_t(j)] = (double(s.beta) * std::tanh(g / s.beta) * sigmoid(g)) * (double(s.lin_beta) * std::tanh(u / s.lin_beta));
            }
            for (int r = 0; r < ne; ++r) {
                double d = 0;
                for (int j = 0; j < nf; ++j) d += double(dn[size_t(r) * size_t(nf) + size_t(j)]) * h[size_t(j)];
                acc[size_t(r)] += (d * ds) * double(w[size_t(p)]);
            }
        }
        for (int r = 0; r < ne; ++r) out[size_t(t) * size_t(ne) + size_t(r)] = float(acc[size_t(r)]);
    }
    return out;
}

double max_rel(const std::vector<float>& a, const std::vector<float>& b) {
    double worst = 0, rms = 0;
    for (float v : b) rms += double(v) * double(v);
    rms = std::sqrt(rms / double(b.size())) + 1e-30;
    for (size_t i = 0; i < a.size(); ++i) worst = std::max(worst, std::fabs(double(a[i]) - double(b[i])) / rms);
    return worst;
}

struct Case {
    const char* name;
    Shape s;
    uint32_t gu_type, dn_type;
    int T, x_stride;
    bool scales;
    double tol;
};

void run_case(const Case& c) {
    std::mt19937 rng(1234);
    const Shape& s = c.s;
    const size_t gu_per = size_t(2 * s.n_ff) * size_t(s.n_embd), dn_per = size_t(s.n_embd) * size_t(s.n_ff);
    const std::vector<uint8_t> gu = make_weights(c.gu_type, gu_per * size_t(s.n_expert), rng);
    const std::vector<uint8_t> dn = make_weights(c.dn_type, dn_per * size_t(s.n_expert), rng);
    std::uniform_real_distribution<float> sc(0.5f, 1.5f), xd(-1.0f, 1.0f), wd(0.05f, 0.4f);
    std::vector<float> gus(size_t(s.n_expert)), dns(size_t(s.n_expert));
    for (auto& v : gus) v = sc(rng);
    for (auto& v : dns) v = sc(rng);
    LayerExperts L;
    L.gate_up = gu.data();
    L.down = dn.data();
    L.gu_type = c.gu_type;
    L.dn_type = c.dn_type;
    if (c.scales) {
        L.gu_scale = gus.data();
        L.dn_scale = dns.data();
    }
    std::vector<float> x(size_t(c.T) * size_t(c.x_stride));
    for (auto& v : x) v = xd(rng);
    // Selections like a router's: n_used distinct experts per token, some experts chosen by several tokens.
    std::vector<int32_t> ids(size_t(c.T) * size_t(s.n_used));
    std::vector<float> w(ids.size());
    for (int t = 0; t < c.T; ++t) {
        std::vector<int> pool(size_t(s.n_expert));
        for (int e = 0; e < s.n_expert; ++e) pool[size_t(e)] = e;
        std::shuffle(pool.begin(), pool.end(), rng);
        for (int i = 0; i < s.n_used; ++i) {
            ids[size_t(t * s.n_used + i)] = pool[size_t(i)];
            w[size_t(t * s.n_used + i)] = wd(rng);
        }
    }
    const std::vector<float> want = reference(s, L, x, c.x_stride, ids, w, c.T);

    std::vector<float> got1(want.size(), -1.0f), got4(want.size(), -2.0f);
    std::string err;
    HostMoe one(1), four(4);
    const bool ok1 = one.run(s, L, x.data(), c.x_stride, ids.data(), w.data(), c.T, got1.data(), &err);
    const bool ok4 = four.run(s, L, x.data(), c.x_stride, ids.data(), w.data(), c.T, got4.data(), &err);
    const std::string n = c.name;
    CHECK(ok1 && ok4, (n + ": runs").c_str());
    const double e1 = max_rel(got1, want);
    std::printf("     %s: max |diff| / rms = %.2e (1 thread), tolerance %.0e\n", c.name, e1, c.tol);
    CHECK(e1 < c.tol, (n + ": matches the double-precision reference").c_str());
    CHECK(std::memcmp(got1.data(), got4.data(), got1.size() * sizeof(float)) == 0, (n + ": bit-identical at 1 and 4 threads").c_str());
}

}  // namespace

int main() {
    const uint32_t BF = static_cast<uint32_t>(Type::BF16), F16 = static_cast<uint32_t>(Type::F16), F32 = static_cast<uint32_t>(Type::F32);
    Shape small{256, 96, 16, 4, 6.0f, 2.5f};
    run_case({"bf16 decode (T=1)", small, BF, BF, 1, 256, true, 2e-5});
    run_case({"bf16 piece (T=37, experts shared by tokens)", small, BF, BF, 37, 256, true, 2e-5});
    run_case({"bf16 without scales", small, BF, BF, 5, 256, false, 2e-5});
    run_case({"bf16 activations with a row stride", small, BF, BF, 7, 288, true, 2e-5});
    run_case({"generic path: f32 gate_up, f16 down", small, F32, F16, 9, 256, true, 2e-5});
    run_case({"mixed: bf16 gate_up, f32 down", small, BF, F32, 4, 256, true, 2e-5});
    // The shape of the real layers: n_embd 2304, n_ff 1152 (multiples of 16, so the AVX loop has no tail), 8 experts used.
    Shape real{2304, 1152, 8, 4, 6.0f, 2.5f};
    run_case({"bf16 at the Inkling-2-Mini shape", real, BF, BF, 3, 2304, true, 3e-5});

    // NVFP4, the type of 20 of the Q8_K_XL file's 24 layers. n_ff is a multiple of 64 here: a row is whole blocks.
    const uint32_t NV = static_cast<uint32_t>(Type::NVFP4);
    {
        // The AVX2 row decoder is the scalar one, bit for bit: a decode is a lookup and one multiply, so there is no rounding
        // to differ by. Random blocks, the 0x00 and 0x7F scale quirks included, over a row of the real width.
        std::mt19937 rng(99);
        const size_t n = 2304 * 6;
        const std::vector<uint8_t> blocks = make_weights(NV, n, rng);
        std::vector<float> fast(n, -1.0f), ref(n, -2.0f);
        CHECK(limbo::inkhost::decode_row(NV, blocks.data(), fast.data(), n) && limbo::quants::dequant_row(NV, blocks.data(), ref.data(), n),
              "nvfp4: both decoders run");
        CHECK(std::memcmp(fast.data(), ref.data(), n * sizeof(float)) == 0, "nvfp4: the AVX2 decoder is bit-identical to quants::dequant_row");
        std::vector<float> one(64), one_ref(64);
        CHECK(limbo::inkhost::decode_row(NV, blocks.data(), one.data(), 64) && limbo::quants::dequant_row(NV, blocks.data(), one_ref.data(), 64) &&
                  std::memcmp(one.data(), one_ref.data(), 64 * sizeof(float)) == 0,
              "nvfp4: a single block decodes the same");
    }
    Shape small64{256, 128, 16, 4, 6.0f, 2.5f};
    run_case({"nvfp4 decode (T=1)", small64, NV, NV, 1, 256, true, 2e-5});
    run_case({"nvfp4 piece (T=29, experts shared by tokens)", small64, NV, NV, 29, 256, true, 2e-5});
    run_case({"mixed: nvfp4 gate_up, bf16 down", small64, NV, BF, 6, 256, true, 2e-5});
    run_case({"nvfp4 at the Inkling-2-Mini shape", real, NV, NV, 3, 2304, true, 3e-5});

    {   // refusals
        std::vector<uint8_t> buf(2 * size_t(2 * 96) * 256 * 2 * 16, 0), dbuf(size_t(256) * 96 * 2 * 16, 0);
        LayerExperts L;
        L.gate_up = buf.data();
        L.down = dbuf.data();
        L.gu_type = L.dn_type = BF;
        std::vector<float> x(256, 0.5f), out(256);
        std::vector<int32_t> ids(4, 0);
        std::vector<float> w(4, 0.25f);
        HostMoe m(2);
        std::string err;
        ids[2] = 99;
        CHECK(!m.run(small, L, x.data(), 256, ids.data(), w.data(), 1, out.data(), &err) && err.find("outside") != std::string::npos,
              "an expert id outside [0, n_expert) is refused, and named");
        ids[2] = -1;
        CHECK(!m.run(small, L, x.data(), 256, ids.data(), w.data(), 1, out.data(), &err), "a negative expert id is refused");
        ids[2] = 1;
        CHECK(!m.run(small, L, x.data(), 128, ids.data(), w.data(), 1, out.data(), &err), "a row stride narrower than n_embd is refused");
        Shape bad = small;
        bad.n_used = 99;
        CHECK(!m.run(bad, L, x.data(), 256, ids.data(), w.data(), 1, out.data(), &err), "more experts used than exist is refused");
        LayerExperts none;
        CHECK(!m.run(small, none, x.data(), 256, ids.data(), w.data(), 1, out.data(), &err), "null expert pointers are refused");
        LayerExperts odd = L;
        odd.gu_type = 9999;
        CHECK(!m.run(small, odd, x.data(), 256, ids.data(), w.data(), 1, out.data(), &err) && err.find("no decoder") != std::string::npos,
              "a type nothing can decode is refused, and named");
        CHECK(HostMoe::expert_bytes(real, BF, BF) == uint64_t(2304) * 2304 * 2 + uint64_t(2304) * 1152 * 2,
              "expert_bytes: the BF16 expert of the real layers is 15.19 MiB");
    }
    return limbo::test::finish("ink_host_moe");
}
