// Copyright (c) 2026 ITERFORM. SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-ITERFORM-Commercial
// tests/cuda_moe_wide_test.cu — qwen35moe on the GPU engine at two geometries, each held to the CPU reference (limbo::step::Ref): `wide`, the
// geometry of Qwen3.8-27B-MoE (n_embd 5120, 19 of 32 experts used per token, 24 query heads on 4 KV heads, a delta net of 16 key and 48 value
// heads, an F32 router 5120 columns wide, Q4_K alpha/beta), which Gpu::open used to refuse (the limits were 16 experts used and n_embd 2048);
// and `a3b`, the widths the path was written for (n_embd 2048, 8 used, F32 alpha/beta), so the old path stays measured without its 20 GB file.
// The files are synthetic: written here, random weights in the file's own formats (Q4_K, Q6_K, F32). Checks per geometry: Gpu::open takes the
// file, the decode step's logits against the reference's, and the prefill (token by token, then the batched int8 pass with 3 and 2 planes; in
// `wide` the loader keeps F32 copies of the Q4_K alpha/beta for it) against the same. The prompt is 16 tokens in a chunk of 16, so the
// prefill's scratch buffers are filled to their last row; a buffer sized too small there does not change a logit, it writes past the end, and
// only `compute-sanitizer --tool memcheck` on this binary shows it. SKIP (exit 0) without a CUDA device or with under 2 GB of VRAM free.
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

#include "limbo/check.hpp"
#include "limbo/cuda/gpu.hpp"
#include "limbo/model.hpp"
#include "limbo/step.hpp"
#include "limbo/types.hpp"

namespace {

using Bytes = std::vector<uint8_t>;
using limbo::Type;

struct Wr {
    Bytes b;
    void raw(const void* p, size_t n) { b.insert(b.end(), static_cast<const uint8_t*>(p), static_cast<const uint8_t*>(p) + n); }
    void u32(uint32_t v) { raw(&v, 4); }
    void u64(uint64_t v) { raw(&v, 8); }
    void f32(float v) { raw(&v, 4); }
    void str(const std::string& s) { u64(s.size()); raw(s.data(), s.size()); }
    void kv_u32(const std::string& k, uint32_t v) { str(k); u32(4); u32(v); }
    void kv_f32(const std::string& k, float v) { str(k); u32(6); f32(v); }
    void pad(size_t a) { while (b.size() % a) b.push_back(0); }
};

struct Tn {
    std::string name;
    uint32_t type;
    uint64_t ne0, ne1, ne2;  // ne1 == 0: one dimension; ne2 == 0: at most two
    Bytes data;
};

uint32_t g_seed = 424242u;
uint32_t rnd() { g_seed = g_seed * 1664525u + 1013904223u; return g_seed >> 8; }
float frand() { return float(rnd() & 0xffff) / 65536.0f - 0.5f; }

// the fp16 scales a block of Q4_K / Q6_K carries, set small so that the products stay in the range the reference and the kernels agree on
void patch_scales(uint32_t t, Bytes& d, size_t n_blocks, size_t bb) {
    auto put = [&](size_t at, uint16_t h) { d[at] = uint8_t(h & 0xff); d[at + 1] = uint8_t(h >> 8); };
    const uint16_t small = 0x1018;  // 0.0005
    for (size_t i = 0; i < n_blocks; ++i) {
        const size_t o = i * bb;
        if (t == uint32_t(Type::Q4_K)) { put(o, small); put(o + 2, small); }
        else if (t == uint32_t(Type::Q6_K)) put(o + 208, small);
    }
}

Tn quant(const std::string& name, uint32_t type, uint64_t n_in, uint64_t n_out, uint64_t n_exp = 0) {
    Tn t{name, type, n_in, n_out, n_exp, {}};
    const uint64_t bytes = limbo::type_bytes(type, n_in) * n_out * std::max<uint64_t>(n_exp, 1);
    t.data.resize(bytes);
    for (uint8_t& v : t.data) v = uint8_t(rnd());
    patch_scales(type, t.data, size_t(bytes / limbo::type_bytes(type, 256)), size_t(limbo::type_bytes(type, 256)));
    return t;
}
Tn f32t(const std::string& name, uint64_t ne0, uint64_t ne1, float base, float spread) {
    Tn t{name, uint32_t(Type::F32), ne0, ne1, 0, {}};
    const uint64_t n = ne0 * std::max<uint64_t>(ne1, 1);
    t.data.resize(n * 4);
    for (uint64_t i = 0; i < n; ++i) { const float v = base + spread * frand(); std::memcpy(t.data.data() + i * 4, &v, 4); }
    return t;
}

// One synthetic file per geometry, four layers each (three delta-net layers and one attention layer). `wide` is Qwen3.8-27B-MoE's own numbers:
// used * ff_exp = 9728 is wider than every other activation row of the prefill (the buffers of the routed experts' hidden rows were sized
// below it), its delta-net alpha/beta are Q4_K and its router is an F32 matrix 5120 columns wide. `a3b` is the geometry the qwen35moe path was
// written for, Qwen3.6-35B-A3B's widths (n_embd 2048, 8 experts used, F32 alpha/beta, so the batched prefill is on without a copy), with
// 32 experts in place of 256 to keep the file small: it holds the old path to the same reference.
struct Geo {
    const char* name;
    int layers, embd, head, kv, hd, khead, vhead, gdn, conv, vocab, experts, used, ff_exp, ff_shexp;
    bool f32_ab;  // delta-net alpha/beta stored F32 (else Q4_K)
};
const Geo kGeos[] = {
    {"wide", 4, 5120, 24, 4, 256, 16, 48, 128, 4, 512, 32, 19, 512, 1024, false},
    {"a3b", 4, 2048, 16, 2, 256, 16, 32, 128, 4, 512, 32, 8, 512, 512, true},
};

std::string build(const std::string& dir, const Geo& g) {
    std::vector<Tn> ts;
    const int qkv_w = 2 * g.khead * g.gdn + g.vhead * g.gdn, vn = g.vhead * g.gdn, qw = g.head * g.hd, kvw = g.kv * g.hd;
    const uint32_t q4 = uint32_t(Type::Q4_K), q6 = uint32_t(Type::Q6_K);
    ts.push_back(quant("token_embd.weight", q4, g.embd, g.vocab));
    ts.push_back(f32t("output_norm.weight", g.embd, 0, 1.0f, 0.2f));
    ts.push_back(quant("output.weight", q6, g.embd, g.vocab));
    for (int l = 0; l < g.layers; ++l) {
        const std::string b = "blk." + std::to_string(l) + ".";
        ts.push_back(f32t(b + "attn_norm.weight", g.embd, 0, 1.0f, 0.2f));
        ts.push_back(f32t(b + "post_attention_norm.weight", g.embd, 0, 1.0f, 0.2f));
        if ((l + 1) % 4 == 0) {
            ts.push_back(quant(b + "attn_q.weight", q4, g.embd, 2 * qw));
            ts.push_back(quant(b + "attn_k.weight", q4, g.embd, kvw));
            ts.push_back(quant(b + "attn_v.weight", q6, g.embd, kvw));
            ts.push_back(quant(b + "attn_output.weight", q4, qw, g.embd));
            ts.push_back(f32t(b + "attn_q_norm.weight", g.hd, 0, 1.0f, 0.2f));
            ts.push_back(f32t(b + "attn_k_norm.weight", g.hd, 0, 1.0f, 0.2f));
        } else {
            ts.push_back(quant(b + "attn_qkv.weight", q6, g.embd, qkv_w));
            ts.push_back(quant(b + "attn_gate.weight", q4, g.embd, vn));
            ts.push_back(quant(b + "ssm_out.weight", q4, vn, g.embd));
            if (g.f32_ab) {
                ts.push_back(f32t(b + "ssm_alpha.weight", g.embd, g.vhead, 0.0f, 0.1f));
                ts.push_back(f32t(b + "ssm_beta.weight", g.embd, g.vhead, 0.0f, 0.1f));
            } else {
                ts.push_back(quant(b + "ssm_alpha.weight", q4, g.embd, g.vhead));
                ts.push_back(quant(b + "ssm_beta.weight", q4, g.embd, g.vhead));
            }
            ts.push_back(f32t(b + "ssm_conv1d.weight", g.conv, qkv_w, 0.0f, 0.8f));
            ts.push_back(f32t(b + "ssm_dt.bias", g.vhead, 0, 0.1f, 0.2f));
            ts.push_back(f32t(b + "ssm_a", g.vhead, 0, -0.6f, 0.8f));
            ts.push_back(f32t(b + "ssm_norm.weight", g.gdn, 0, 1.0f, 0.2f));
        }
        // F32 router (5120 columns in `wide`, wider than dec::f32_cols took). Its spread keeps the logits within about one unit of each other, so
        // that all the chosen experts carry weight: a router with logits tens of units apart gives the experts after the first few
        // a weight of zero, and nothing about them (their slots, their gemv rows, the combine) would show in the logits.
        ts.push_back(f32t(b + "ffn_gate_inp.weight", g.embd, g.experts, 0.0f, 0.04f));
        ts.push_back(quant(b + "ffn_gate_exps.weight", q4, g.embd, g.ff_exp, g.experts));
        ts.push_back(quant(b + "ffn_up_exps.weight", q4, g.embd, g.ff_exp, g.experts));
        ts.push_back(quant(b + "ffn_down_exps.weight", q6, g.ff_exp, g.embd, g.experts));
        ts.push_back(quant(b + "ffn_gate_shexp.weight", q4, g.embd, g.ff_shexp));
        ts.push_back(quant(b + "ffn_up_shexp.weight", q4, g.embd, g.ff_shexp));
        ts.push_back(quant(b + "ffn_down_shexp.weight", q6, g.ff_shexp, g.embd));
        ts.push_back(f32t(b + "ffn_gate_inp_shexp.weight", g.embd, 0, 0.0f, 0.2f));
    }
    Wr w;
    w.u32(0x46554747);
    w.u32(3);
    w.u64(ts.size());
    w.u64(21);   // the architecture and 20 more
    w.str("general.architecture"); w.u32(8); w.str("qwen35moe");
    const std::string a = "qwen35moe.";
    w.kv_u32(a + "block_count", g.layers);
    w.kv_u32(a + "context_length", 4096);
    w.kv_u32(a + "embedding_length", g.embd);
    w.kv_u32(a + "attention.head_count", g.head);
    w.kv_u32(a + "attention.head_count_kv", g.kv);
    w.kv_u32(a + "attention.key_length", g.hd);
    w.kv_u32(a + "attention.value_length", g.hd);
    w.kv_f32(a + "rope.freq_base", 1e7f);
    w.kv_f32(a + "attention.layer_norm_rms_epsilon", 1e-6f);
    w.kv_u32(a + "rope.dimension_count", 64);
    w.kv_u32(a + "full_attention_interval", 4);
    w.kv_u32(a + "ssm.conv_kernel", g.conv);
    w.kv_u32(a + "ssm.state_size", g.gdn);
    w.kv_u32(a + "ssm.group_count", g.khead);
    w.kv_u32(a + "ssm.time_step_rank", g.vhead);
    w.kv_u32(a + "ssm.inner_size", vn);
    w.kv_u32(a + "expert_count", g.experts);
    w.kv_u32(a + "expert_used_count", g.used);
    w.kv_u32(a + "expert_feed_forward_length", g.ff_exp);
    w.kv_u32(a + "expert_shared_feed_forward_length", g.ff_shexp);
    uint64_t off = 0;
    std::vector<uint64_t> offs;
    for (const Tn& t : ts) { offs.push_back(off); off += (t.data.size() + 31) / 32 * 32; }
    for (size_t i = 0; i < ts.size(); ++i) {
        w.str(ts[i].name);
        w.u32(ts[i].ne2 ? 3 : ts[i].ne1 ? 2 : 1);
        w.u64(ts[i].ne0);
        if (ts[i].ne1) w.u64(ts[i].ne1);
        if (ts[i].ne2) w.u64(ts[i].ne2);
        w.u32(ts[i].type);
        w.u64(offs[i]);
    }
    w.pad(32);
    for (size_t i = 0; i < ts.size(); ++i) { w.raw(ts[i].data.data(), ts[i].data.size()); w.pad(32); }
    const std::string path = dir + "/moe_" + std::string(g.name) + "_synth.gguf";
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    f.write(reinterpret_cast<const char*>(w.b.data()), std::streamsize(w.b.size()));
    return path;
}

double rel_diff(const float* a, const float* b, int n) {
    double mx = 0, ref = 0;
    for (int i = 0; i < n; ++i) { mx = std::max(mx, std::fabs(double(a[i]) - double(b[i]))); ref = std::max(ref, std::fabs(double(b[i]))); }
    return mx / std::max(ref, 1e-9);
}
int argmax(const float* v, int n) { int k = 0; for (int i = 1; i < n; ++i) if (v[i] > v[k]) k = i; return k; }

// the synthetic file of one geometry, decoded and prefilled on the GPU and held to the CPU reference
void run_geo(const Geo& g) {
    std::printf("  geometry %s: n_embd %d, %d of %d experts used, alpha/beta %s\n", g.name, g.embd, g.used, g.experts, g.f32_ab ? "F32" : "Q4_K");
    const std::string path = build(limbo::test::tmp_dir("cuda_moe_wide").string(), g);
    std::string err;
    auto ref = limbo::step::Ref::open({path}, 64, 1, &err);
    CHECK(ref != nullptr, "the CPU reference opens the synthetic qwen35moe file");
    if (!ref) { std::printf("  %s\n", err.c_str()); return; }
    auto model = limbo::model::Model::open({path}, &err);
    auto gpu = model ? limbo::cuda::Gpu::open(*model, 64, 0, &err) : nullptr;
    CHECK(gpu != nullptr, "Gpu::open takes the file");
    if (!gpu) { std::printf("  %s\n", err.c_str()); return; }
    const int vocab = g.vocab;

    const int n = 16;  // the smallest chunk set_prefill takes: the prompt fills the prefill's scratch buffers to their last row
    std::vector<int32_t> toks(static_cast<size_t>(n));
    for (int32_t& t : toks) t = int32_t(rnd() % vocab);
    std::vector<std::vector<float>> want(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) {
        const float* l = ref->forward(toks[size_t(i)], i, true);
        want[size_t(i)].assign(l, l + vocab);
    }
    std::vector<float> lg(static_cast<size_t>(vocab));
    double worst = 0;
    int agree = 0;
    gpu->reset();
    for (int i = 0; i < n; ++i) {
        CHECK(gpu->step(toks[size_t(i)], i, true), "the decode step runs");
        gpu->read_logits(lg.data());
        worst = std::max(worst, rel_diff(lg.data(), want[size_t(i)].data(), vocab));
        agree += argmax(lg.data(), vocab) == argmax(want[size_t(i)].data(), vocab);
    }
    std::printf("     decode steps vs the reference: worst relative logit difference %.3e, top-1 agrees at %d of %d\n", worst, agree, n);
    CHECK(worst < 2e-3, "decode step logits within 2e-3 of the reference's");
    CHECK(agree >= n - 1, "decode step top-1 agrees with the reference");

    // 0 planes is the token-by-token fp32 pass; 3 and 2 are the batched int8 prefill (in `wide` on the F32 copies of the Q4_K alpha/beta)
    for (int planes : {0, 3, 2}) {
        gpu->reset();
        CHECK(gpu->set_prefill(planes, 16), "the prefill takes a chunk of 16");
        CHECK(gpu->prefill(toks.data(), n, 0, true), "the prompt pass runs");
        gpu->read_logits(lg.data());
        const double d = rel_diff(lg.data(), want[size_t(n - 1)].data(), vocab);
        std::printf("     prefill of %d tokens, %d planes: relative logit difference %.3e\n", n, planes, d);
        CHECK(d < (planes == 2 ? 1e-2 : 2e-3), "the prefill's last logits match the reference's");
    }
}

}  // namespace

int main() {
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev == 0) return limbo::test::cuda_skip("cuda_moe_wide_test", "no CUDA device");
    size_t free_b = 0, total_b = 0;
    cudaMemGetInfo(&free_b, &total_b);
    if (free_b < (2ull << 30)) return limbo::test::cuda_skip("cuda_moe_wide_test", "insufficient VRAM");
    for (const Geo& g : kGeos) run_geo(g);
    return limbo::test::finish("cuda_moe_wide");
}
