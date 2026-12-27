// Copyright (c) 2026 ITERFORM. SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-ITERFORM-Commercial
// src/cuda/gpu_state.cu — the conversation's device state: recurrent-state snapshots, rewind and slots.
// Owner: the tape agent. See the state API in include/limbo/cuda/gpu.hpp and the state section of gpu_impl.hpp.
//
// A snapshot is every delta-net layer's S (32 heads x 128 x 128 fp32) and conv history (3 rows of the qkv
// width), packed layer after layer into one VRAM block per checkpoint slot. The full-attention layers' K/V is positional
// and never copied: a rewind to position p restores the snapshot taken at p and reads on from p, and the rows
// past p are overwritten as the next pass writes them (nothing attends past the position it is at). A snapshot belongs to no
// slot: restore() writes it into whichever slot is live, which is how a slot adopts another's prefix (gpu_pages.cu shares the pages).
//
// A slot is one conversation's state (page table + recurrent state); the live one is the members of Gpu::Impl the
// kernels read, the others are stashed in st.slots, and select_slot() swaps pointers (no copy). A captured
// decode graph bakes the state pointers and the page table in, so the graphs travel with their slot.
#include <algorithm>
#include <cstdint>
#include <utility>

#include "gpu_impl.hpp"
#include "limbo/cuda/kv.hpp"

namespace limbo::cuda {

namespace {

constexpr uint64_t kAlign = 256;
uint64_t up(uint64_t v) { return (v + kAlign - 1) / kAlign * kAlign; }

struct Sizes {
    uint64_t S = 0, hist = 0;  // bytes of one layer's S and conv history
    uint64_t phist = 0;        // bytes of the qwen4exp PLE chain's conv history (one buffer, not per layer)
    uint64_t swa_ring = 0;     // bytes of one sliding layer's ring K+V plane (LSP-09)
    std::vector<uint64_t> swa_ring_layer;  // per ring-layer plane bytes (per-layer KV widths)
    std::vector<uint64_t> swa_stash_layer; // per ring-layer stash K+V plane bytes (per-layer KV widths)
    uint64_t swa_stash = 0;    // bytes of one slot's whole stash (sum of swa_stash_layer)
    uint64_t edge = 0;         // bytes of one full-attention layer's Limbus edge planes (lek+lev), LSP-08b
    uint64_t stage = 0;        // bytes of one full-attention layer's Limbus staging rings (kstage+vstage)
    // qwen4exp's sparse indexer, per full-attention layer: the ring of raw keys (the block being filled: checkpointed and a
    // slot's own) and the pooled block keys (positional like K/V: a slot's own, copied when a prefix is shared)
    uint64_t qring = 0, qpool = 0;
    int n_gdn = 0, n_full = 0, n_swa = 0;
};

// A template only because Gpu::Impl is private: the type is deduced, never named here.
template <class I_>
Sizes sizes_of(const I_& I) {
    const Cfg& c = I.c;
    Sizes z;
    z.S = uint64_t(c.n_v_head) * uint64_t(c.gdn_head) * uint64_t(c.gdn_head) * sizeof(float);
    z.hist = uint64_t(c.conv_k - 1) * uint64_t(c.qkv_w) * sizeof(float);
    // The PLE conv history is recurrent state too: the next token's window reads it, so a restore that leaves it on the
    // diverged branch is not a restore. Counted from the geometry, not from I.q.phist: state_ready() runs before the
    // q4e carve that sets that pointer (gpu.cu), and this size is what that carve allocates.
    if (I.q4e)
        z.phist = uint64_t(I.q.kern > 0 ? I.q.kern - 1 : 0) * uint64_t(I.q.ngram) * uint64_t(I.q.hc) * uint64_t(c.n_embd) *
                  sizeof(float);
    for (const Layer& y : I.L) (y.full ? z.n_full : z.n_gdn)++;
    z.n_swa = 0;
    for (const Layer& y : I.L) if (y.sliding) ++z.n_swa;
    if (z.n_swa > 0 && I.ring_ov && !I.ring_plane_floats.empty()) {
        // Per-layer plane bytes: the ring is allocated with the file's per-layer KV widths, so the
        // per-slot carve must use the same widths (uniform c.n_head_kv would under/over-size).
        z.swa_ring_layer.reserve(size_t(z.n_swa));
        uint64_t max_plane = 0;
        for (int64_t pf : I.ring_plane_floats) {
            const uint64_t b = uint64_t(pf) * sizeof(float) * 2;  // K + V
            z.swa_ring_layer.push_back(b);
            if (b > max_plane) max_plane = b;
        }
        z.swa_ring = max_plane;  // the largest plane: the blob must hold the widest layer
        // The stash planes are per-layer too (the same widths), so the per-slot blob must carry them.
        z.swa_stash_layer.reserve(size_t(z.n_swa));
        for (int64_t pf : I.stash_plane_floats)
            z.swa_stash_layer.push_back(uint64_t(pf) * sizeof(float) * 2);  // K + V
        for (uint64_t b : z.swa_stash_layer) z.swa_stash += up(b);
    }
    if (I.q4e && I.q.idx_kpool > 0) {
        z.qring = 16 * 128 * sizeof(__half);
        z.qpool = (uint64_t(I.n_ctx) / uint64_t(I.q.idx_kpool) + 1) * 128 * sizeof(__half);
    }
    // Limbus edge planes + circular staging rings (LSP-08b): per full-attention layer, the sink + moving
    // ring as exact BF16 (K rows + transposed V) and the 512-row FP32 staging rings (per-slot so concurrent
    // slots never corrupt each other's unsealed blocks).
    if (I.kv.fmt == KvFormat::Limbus) {
        const KvPlanes pl = kv_planes(KvFormat::Limbus, kSealSinkTokens + kSealRingTokens, 256, c.n_head_kv, c.hd);
        z.edge = up(pl.sk) + up(pl.sv);
        const uint64_t st_b = uint64_t(kSealStagePositions) * uint64_t(c.n_head_kv) * uint64_t(c.hd) * sizeof(float);
        z.stage = 2 * up(st_b);
    }
    return z;
}

}  // namespace

// ---- teardown and sizes ----------------------------------------------------------------------------

Gpu::Impl::State::~State() {
    for (void* p : snap)
        if (p) cudaFree(p);
    for (Slot& h : slots) {
        for (cudaGraphExec_t& g : h.gexec)
            if (g) cudaGraphExecDestroy(g);  // only a stashed slot holds graphs here; the live one's are Impl's
        for (cudaGraphExec_t& g : h.rgx)
            if (g) cudaGraphExecDestroy(g);
        if (h.d_pt) cudaFree(h.d_pt);
        if (h.blob) cudaFree(h.blob);
    }
}

bool Gpu::Impl::state_ready() {
    if (!st.slots.empty()) {
        // A pool change (set_pool / set_kv_format) freed the ring and re-allocated it (alloc_kv ->
        // alloc_swa_ring) with a fresh overlay; slot 0's ring planes went with it. Re-carve them into
        // slot 0's blob, which survived (it holds the S/hist/qsa state, not the pool).
        if (n_swa_layers > 0 && ring_ov && st.slots[0].rk.empty() && st.slots[0].blob != nullptr) {
            const Sizes z = sizes_of(*this);
            if (!z.swa_ring_layer.empty()) {
                uint8_t* base = static_cast<uint8_t*>(st.slots[0].blob);
                uint8_t* at = base;
                carve_slot_ring(st.slots[0], base, at, st.slots[0].bytes, z.swa_ring_layer, L.size());
            }
        }
        return true;
    }
    if (S.empty()) return false;
    state_sizes();
    st.slots.resize(1);
    st.cur = 0;
    if (cudaMalloc(reinterpret_cast<void**>(&st.slots[0].d_pt), size_t(n_chunks() + 1) * sizeof(int32_t)) != cudaSuccess) {
        cudaGetLastError();
        st.slots.clear();
        return false;
    }
    cudaMemsetAsync(st.slots[0].d_pt, 0xff, size_t(n_chunks() + 1) * sizeof(int32_t), stream);  // -1 = no page
    // The live slot's SWA ring (LSP-09): slot 0 has no blob (its S/hist are the Impl members), so its
    // ring + stash planes are carved from a dedicated allocation. set_slots(1) would not carve anything
    // (the slot already exists), so this is the only place slot 0 ever gets a ring. Failure is not
    // fatal: the slot runs without a ring, and the attention path falls back to the paged K/V.
    if (n_swa_layers > 0 && ring_ov) {
        const Sizes z = sizes_of(*this);
        uint64_t need = 0;
        for (uint64_t b : z.swa_ring_layer) need += up(b);
        for (uint64_t b : z.swa_stash_layer) need += up(b);
        const uint64_t ring_b = need;
        void* blob = nullptr;
        if (cudaMalloc(&blob, ring_b) == cudaSuccess) {
            st.slots[0].blob = blob;
            st.slots[0].bytes = ring_b;
            uint8_t* base = static_cast<uint8_t*>(blob);
            uint8_t* at = base;
            cudaMemsetAsync(blob, 0, ring_b, stream);
            carve_slot_ring(st.slots[0], base, at, ring_b, z.swa_ring_layer, L.size());
            // The write heads of slot 0 start at 0 (alloc_swa_ring left them there).
        } else {
            cudaGetLastError();
        }
    }
    return true;
}

void Gpu::Impl::state_sizes() {
    const Sizes z = sizes_of(*this);
    // The SWA ring planes are per-slot carve, not per-checkpoint state: a snapshot is the recurrent
    // state (S, conv history, PLE chain, indexer ring), never the ring. Keeping them out of
    // snap_bytes keeps snapshot_bytes() honest for the checkpoint path; the ring is accounted in
    // slot_bytes only, as the per-slot carve it is.
    st.snap_bytes = uint64_t(z.n_gdn) * (up(z.S) + up(z.hist)) + up(z.phist) + uint64_t(z.n_full) * up(z.qring);
    // the recurrent state, the indexer's pooled keys, the SWA ring + stash planes and the page table
    uint64_t swa_blob = 0;
    for (uint64_t b : z.swa_ring_layer) swa_blob += up(b);
    for (uint64_t b : z.swa_stash_layer) swa_blob += up(b);
    // the Limbus edge + staging planes are a per-slot carve too (K/V edges + K/V staging rings per full-attention layer)
    const uint64_t edge_blob = (z.edge + z.stage) ? uint64_t(z.n_full) * (z.edge + z.stage) : 0;
    st.slot_bytes = st.snap_bytes + uint64_t(z.n_full) * up(z.qpool) + swa_blob + edge_blob
                    + uint64_t(n_chunks() + 1) * sizeof(int32_t);
}

// ---- snapshots ----------------------------------------------------------------------------------------

uint64_t Gpu::snapshot_bytes() const {
    p_->state_ready();
    return p_->st.snap_bytes;
}

int Gpu::snapshot_slots() const { return int(p_->st.snap.size()); }

uint64_t Gpu::slot_bytes() const {
    p_->state_ready();
    return p_->st.slot_bytes;
}

uint64_t Gpu::state_vram_bytes() const {
    const Impl& I = *p_;
    uint64_t n = uint64_t(I.st.snap.size()) * I.st.snap_bytes;
    for (size_t h = 1; h < I.st.slots.size(); ++h) n += I.st.slot_bytes;
    return n;
}

namespace {

// True when `bytes` more can be taken and keep_free_bytes are still free afterwards.
bool room_for(uint64_t bytes, uint64_t keep_free_bytes) {
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) {
        cudaGetLastError();
        return false;
    }
    return uint64_t(free_b) >= bytes + keep_free_bytes;
}

}  // namespace

int Gpu::set_snapshot_slots(int want, uint64_t keep_free_bytes) {
    Impl& I = *p_;
    if (!I.state_ready()) return 0;
    want = std::max(0, want);
    while (int(I.st.snap.size()) > want) {
        cudaFree(I.st.snap.back());  // implicitly waits for a copy still queued on the stream
        I.st.snap.pop_back();
        I.st.filled.pop_back();
        I.st.snap_tok.pop_back();
    }
    while (int(I.st.snap.size()) < want) {
        if (!room_for(I.st.snap_bytes, keep_free_bytes)) break;
        void* p = nullptr;
        if (cudaMalloc(&p, I.st.snap_bytes) != cudaSuccess) {
            cudaGetLastError();
            break;
        }
        I.st.snap.push_back(p);
        I.st.filled.push_back(0);
        I.st.snap_tok.emplace_back(I.q4e ? size_t(I.n_ctx) : 0, int32_t(-1));   // -1: no predecessor, as reset() leaves it
    }
    return int(I.st.snap.size());
}

bool Gpu::snapshot(int slot) {
    Impl& I = *p_;
    if (!I.state_ready() || slot < 0 || slot >= int(I.st.snap.size())) return false;
    const Sizes z = sizes_of(I);
    uint8_t* at = static_cast<uint8_t*>(I.st.snap[size_t(slot)]);
    bool ok = true;
    for (size_t l = 0; l < I.S.size(); ++l) {
        if (!I.S[l]) continue;
        ok &= cudaMemcpyAsync(at, I.S[l], z.S, cudaMemcpyDeviceToDevice, I.stream) == cudaSuccess;
        at += up(z.S);
        ok &= cudaMemcpyAsync(at, I.hist[l], z.hist, cudaMemcpyDeviceToDevice, I.stream) == cudaSuccess;
        at += up(z.hist);
    }
    if (z.phist) {   // the PLE conv history, the last section of the block
        ok &= cudaMemcpyAsync(at, I.q.phist, z.phist, cudaMemcpyDeviceToDevice, I.stream) == cudaSuccess;
        at += up(z.phist);
    }
    if (z.qring) {
        if (!I.ensure_qsa()) {
            ok = false;
        } else {
            for (__half* r : I.qsa.ring) {
                if (!r) continue;
                ok &= cudaMemcpyAsync(at, r, z.qring, cudaMemcpyDeviceToDevice, I.stream) == cudaSuccess;
                at += up(z.qring);
            }
        }
    }
    if (size_t(slot) < I.st.snap_tok.size() && !I.q.tok_hist.empty()) I.st.snap_tok[size_t(slot)] = I.q.tok_hist;
    I.st.filled[size_t(slot)] = ok ? 1 : 0;
    return ok;
}

bool Gpu::restore(int slot) {
    Impl& I = *p_;
    if (!I.state_ready() || slot < 0 || slot >= int(I.st.snap.size()) || !I.st.filled[size_t(slot)]) return false;
    const Sizes z = sizes_of(I);
    const uint8_t* at = static_cast<const uint8_t*>(I.st.snap[size_t(slot)]);
    bool ok = true;
    for (size_t l = 0; l < I.S.size(); ++l) {
        if (!I.S[l]) continue;
        ok &= cudaMemcpyAsync(I.S[l], at, z.S, cudaMemcpyDeviceToDevice, I.stream) == cudaSuccess;
        at += up(z.S);
        ok &= cudaMemcpyAsync(I.hist[l], at, z.hist, cudaMemcpyDeviceToDevice, I.stream) == cudaSuccess;
        at += up(z.hist);
    }
    if (z.phist) {
        ok &= cudaMemcpyAsync(I.q.phist, at, z.phist, cudaMemcpyDeviceToDevice, I.stream) == cudaSuccess;
        at += up(z.phist);
    }
    if (z.qring && I.ensure_qsa()) {
        for (__half* r : I.qsa.ring) {
            if (!r) continue;
            ok &= cudaMemcpyAsync(r, at, z.qring, cudaMemcpyDeviceToDevice, I.stream) == cudaSuccess;
            at += up(z.qring);
        }
    }
    if (size_t(slot) < I.st.snap_tok.size() && !I.q.tok_hist.empty()) I.q.tok_hist = I.st.snap_tok[size_t(slot)];
    return ok;
}

// ---- slots --------------------------------------------------------------------------------------------

int Gpu::slots() const {
    p_->state_ready();
    return int(p_->st.slots.size());
}

int Gpu::slot() const { return p_->st.cur; }

int Gpu::set_slots(int want, uint64_t keep_free_bytes) {
    Impl& I = *p_;
    if (!I.state_ready()) return 0;
    I.state_sizes();
    want = std::max(1, std::min(want, Impl::kMaxSlots));
    while (int(I.st.slots.size()) > want && int(I.st.slots.size()) - 1 > I.st.cur) {  // never the live slot
        Impl::Slot& h = I.st.slots.back();
        const int idx = int(I.st.slots.size()) - 1;
        cudaStreamSynchronize(I.stream);
        for (cudaGraphExec_t& g : h.gexec)
            if (g) cudaGraphExecDestroy(g);
        for (cudaGraphExec_t& g : h.rgx)
            if (g) cudaGraphExecDestroy(g);
        if (I.pool) I.pool->cut(idx, 0);
        if (I.df) I.df->free_slot(idx);
        if (h.d_pt) cudaFree(h.d_pt);
        if (h.blob) cudaFree(h.blob);
        I.st.slots.pop_back();
    }
    const Sizes z = sizes_of(I);
    const size_t n_pt = size_t(I.n_chunks() + 1) * sizeof(int32_t);
    const uint64_t blob_b = I.st.slot_bytes - n_pt;  // recurrent state, then the indexer's pooled keys
    if (z.qring && !I.ensure_qsa()) return int(I.st.slots.size());  // slot 0's keys are made while it is the only one
    if (I.kv.fmt == KvFormat::Limbus && !I.ensure_seal_staging()) return int(I.st.slots.size());  // slot 0's edges + staging rings too
    if (want > 1 && !I.q4e && !I.ensure_rows()) cudaGetLastError();  // the batched pass's workspace; without it rows take turns
    while (int(I.st.slots.size()) < want) {
        // The MTP K/V arena is a fixed carve taken up front by mtp_load (mtp_pool_ensure), not per slot; an extra slot costs
        // only its recurrent state and the drafter's context cache. (The old flat 16 MiB/slot term double-counted the K/V.)
        if (!room_for(I.st.slot_bytes + (I.df ? I.df->ring_bytes() : 0), keep_free_bytes)) break;
        Impl::Slot h;
        if (cudaMalloc(&h.blob, blob_b) != cudaSuccess) {
            cudaGetLastError();
            break;
        }
        if (cudaMalloc(reinterpret_cast<void**>(&h.d_pt), n_pt) != cudaSuccess) {
            cudaGetLastError();
            cudaFree(h.blob);
            break;
        }
        h.bytes = blob_b;
        cudaMemsetAsync(h.blob, 0, h.bytes, I.stream);  // a new slot starts as after reset()
        cudaMemsetAsync(h.d_pt, 0xff, n_pt, I.stream);
        uint8_t* at = static_cast<uint8_t*>(h.blob);
        const size_t n = I.L.size();
        h.S.assign(n, nullptr);
        h.hist.assign(n, nullptr);
        for (size_t l = 0; l < n; ++l) {
            if (I.L[l].full) continue;
            h.S[l] = reinterpret_cast<float*>(at);
            at += up(z.S);
            h.hist[l] = reinterpret_cast<float*>(at);
            at += up(z.hist);
        }
        if (z.phist) {
            h.phist = reinterpret_cast<float*>(at);   // zeroed with the rest of the blob: a new slot starts as reset()
            at += up(z.phist);
        }
        if (z.qring) {
            h.qring.assign(I.qsa.ring.size(), nullptr);
            h.qpool.assign(I.qsa.pool.size(), nullptr);
            for (size_t l = 0; l < I.qsa.ring.size(); ++l) {
                if (!I.qsa.ring[l]) continue;
                h.qring[l] = reinterpret_cast<__half*>(at);
                at += up(z.qring);
                h.qpool[l] = reinterpret_cast<__half*>(at);
                at += up(z.qpool);
            }
        }
        // SWA ring + stash planes (LSP-09): carved from the blob after the qpool section by
        // carve_slot_ring (gpu_kv.cu), which guards the blob's room and leaves the slot without a
        // ring when it ran out. The widths are the file's per-layer KV geometry.
        I.carve_slot_ring(h, static_cast<uint8_t*>(h.blob), at, blob_b, z.swa_ring_layer, n);
        // Limbus edge planes (LSP-08b): carved from the blob after the ring+stash, one K + transposed V
        // per full-attention layer. A no-op when the format is not Limbus.
        I.carve_slot_edges(h, static_cast<uint8_t*>(h.blob), at, blob_b, n);
        if (I.q4e) h.tok_hist.assign(size_t(I.n_ctx), int32_t(-1));
        if (I.df && !I.df->ensure_slot(int(I.st.slots.size()))) {  // the slot's context cache beside its state
            cudaGetLastError();
            cudaFree(h.blob);
            cudaFree(h.d_pt);
            break;
        }
        I.st.slots.push_back(std::move(h));
        // Zero-on-attach: the new slot's MTP K/V slab is zeroed once here. The pool is fixed (never freed on detach), so a
        // slot re-created after a detach would otherwise inherit the K/V of its previous life. select() does not zero (it runs
        // on every switch and would drop a paused conversation's K/V when slots alternate).
        I.mtp_pool_zero_slot(int(I.st.slots.size()) - 1);
    }
    return int(I.st.slots.size());
}

bool Gpu::select_slot(int h) { return p_->select(h); }

bool Gpu::Impl::select(int h) {
    Impl& I = *this;
    if (!I.state_ready() || h < 0 || h >= int(I.st.slots.size())) return false;
    if (h == I.st.cur) return true;
    // Point the MTP block's K/V at the arriving slot's slab. No zeroing here (select runs on every switch and would drop a
    // paused conversation's K/V when slots alternate); set_slots zeroes a slot's slab once when it creates it. The pool base is
    // stable, so the MTP graphs stay global (see mtp_pool_select).
    if (I.mtp.pool) I.mtp_pool_select(h);
    Impl::Slot& a = I.st.slots[size_t(I.st.cur)];
    Impl::Slot& b = I.st.slots[size_t(h)];
    a.qring.swap(I.qsa.ring), I.qsa.ring.swap(b.qring);
    a.qpool.swap(I.qsa.pool), I.qsa.pool.swap(b.qpool);
    // The live members go into the leaving slot, the arriving slot's into the live members.
    a.S.swap(I.S), I.S.swap(b.S);
    a.hist.swap(I.hist), I.hist.swap(b.hist);
    // Limbus edge planes and staging rings travel with the slot (LSP-08b), exactly like S/hist.
    a.lek.swap(I.lek), I.lek.swap(b.lek);
    a.lev.swap(I.lev), I.lev.swap(b.lev);
    a.kstage.swap(I.kstage), I.kstage.swap(b.kstage);
    a.vstage.swap(I.vstage), I.vstage.swap(b.vstage);
    // The arriving slot's sealed watermark becomes the live device watermark: the next Limbus pass pushes it
    // again, but loading it here keeps a replayed captured graph on the right ring / sealed-interior split.
    if (I.kv.fmt == KvFormat::Limbus && !I.seal_w.empty()) I.seal_w_push(I.seal_w[h], I.stream);
    // SWA ring planes travel with the slot (LSP-09). The stash planes stay with the Impl for now
    // (they are per-slot, but the swap logic is complex; TODO: implement per-slot stash swap).
    if (I.ring_ov) {
        a.rk.swap(I.rk);
        I.rk.swap(b.rk);
        a.rv.swap(I.rv);
        I.rv.swap(b.rv);
        // Write heads: save the outgoing slot's row, load the incoming slot's.
        const int n_sl = I.ring_ov->config().n_swa_layers;
        const int cur = I.st.cur;
        a.ring_write_pos.resize(n_sl, 0);
        for (int ri = 0; ri < n_sl; ++ri)
            a.ring_write_pos[ri] = I.ring_ov->write_pos(cur, ri);
        b.ring_write_pos.resize(n_sl, 0);
        for (int ri = 0; ri < n_sl; ++ri) {
            I.ring_ov->set_write_pos(h, ri, b.ring_write_pos[ri]);
            I.ring_ov->set_write_pos(cur, ri, a.ring_write_pos[ri]);
        }
    }
    // the PLE chain's state travels with the slot like S and hist do (a model without a PLE has neither)
    std::swap(a.phist, I.q.phist);
    std::swap(I.q.phist, b.phist);
    a.df_from = I.df_from;  // where each conversation's drafter context begins, not the last prompt's
    I.df_from = b.df_from;
    a.rope_shift = I.rope_shift_;  // an image prompt's decode-rope delta travels with its slot like df_from does
    I.rope_shift_ = b.rope_shift;
    a.tok_hist.swap(I.q.tok_hist);
    I.q.tok_hist.swap(b.tok_hist);
    for (int v = 0; v < 2; ++v) {
        a.gexec[v] = I.gexec[v];
        a.warm[v] = I.warm[v];
        I.gexec[v] = b.gexec[v];
        I.warm[v] = b.warm[v];
        b.gexec[v] = nullptr;
        b.warm[v] = 0;
    }
    // Indices 0..23 are the window (0..15) and commit (16..23) graphs: they bake this slot's state pointers, so they travel
    // with the slot. Indices 24..39 are the MTP graphs: the K/V arena base is stable (mtp_pool_select), so they bake no
    // per-slot pointer and stay global — swapping them would recapture per attach for nothing.
    for (int g = 0; g < 24; ++g) {
        a.rgx[g] = I.rw.gx[g];
        a.rwarm[g] = I.rw.warm[g];
        I.rw.gx[g] = b.rgx[g];
        I.rw.warm[g] = b.rwarm[g];
        b.rgx[g] = nullptr;
        b.rwarm[g] = 0;
    }
    I.st.cur = h;
    return true;
}

uint64_t Gpu::state_hash() {
    Impl& I = *p_;
    if (!I.state_ready()) return 0;
    const Sizes z = sizes_of(I);
    const size_t biggest = size_t(std::max({z.S, z.hist, z.phist, uint64_t(1)}));
    std::vector<uint8_t> buf(biggest);
    uint64_t h = 1469598103934665603ull;   // FNV-1a 64
    const auto mix = [&h](const uint8_t* p, size_t n) {
        for (size_t i = 0; i < n; ++i) {
            h ^= p[i];
            h *= 1099511628211ull;
        }
    };
    bool ok = true;
    const auto take = [&](const void* dev, uint64_t n) {
        if (!n) return;
        ok &= cudaMemcpyAsync(buf.data(), dev, size_t(n), cudaMemcpyDeviceToHost, I.stream) == cudaSuccess;
        if (cudaStreamSynchronize(I.stream) != cudaSuccess) ok = false;
        if (ok) mix(buf.data(), size_t(n));
    };
    for (size_t l = 0; l < I.S.size(); ++l) {
        if (!I.S[l]) continue;
        take(I.S[l], z.S);
        take(I.hist[l], z.hist);
    }
    if (z.phist && I.q.phist) take(I.q.phist, z.phist);
    if (!I.q.tok_hist.empty())   // host memory: the PLE rows are looked up with it
        mix(reinterpret_cast<const uint8_t*>(I.q.tok_hist.data()), I.q.tok_hist.size() * sizeof(int32_t));
    if (!ok) cudaGetLastError();
    return ok ? h : 0;
}

bool Gpu::has_qsa() const { return p_->q4e && p_->q.idx_kpool > 0; }

}  // namespace limbo::cuda
