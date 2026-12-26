// Copyright (c) 2026 ITERFORM. SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-ITERFORM-Commercial
// src/cuda/gpu_pages.cu — the paged K/V pool on the device (docs/paged-kv.md): taking pages for the positions a pass writes, copy on
// write, the table upload, cutting and sharing. The bookkeeping itself (tables, refcounts) is limbo::kv::PagePool; this file does
// what it asks of the device. Everything is queued on the engine's stream, so a copy or an upload is ordered after the passes
// that read the old page or table and before the ones that read the new.
#include <algorithm>
#include <vector>

#include "gpu_impl.hpp"
#include "limbo/cuda/kv.hpp"

namespace limbo::cuda {

const int* Gpu::Impl::pt() const { return st.slots.empty() ? nullptr : st.slots[size_t(st.cur)].d_pt; }

// One page, every plane of every full-attention layer, dst <- src.
bool Gpu::Impl::page_copy(int dst, int src) {
    ++n_page_copies;
    const KvPlanes pg = kv_planes(kv.fmt, 256, 256, c.n_head_kv, c.hd);
    const int rp = kv.resident_pages;
    bool ok = true;
    auto cp = [&](void* vbase, void* hbase, uint64_t bytes) {
        if (!vbase || !bytes) return;
        const bool dh = (rp > 0 && hbase && dst >= rp);
        const bool sh = (rp > 0 && hbase && src >= rp);
        uint8_t* dptr = static_cast<uint8_t*>(dh ? hbase : vbase) + uint64_t(dh ? dst - rp : dst) * bytes;
        uint8_t* sptr = static_cast<uint8_t*>(sh ? hbase : vbase) + uint64_t(sh ? src - rp : src) * bytes;
        const cudaMemcpyKind kind = (!dh && !sh) ? cudaMemcpyDeviceToDevice : cudaMemcpyDefault;
        if (cudaMemcpyAsync(dptr, sptr, bytes, kind, stream) != cudaSuccess) ok = false;
    };
    for (size_t l = 0; l < L.size(); ++l) {
        if (!L[l].full) continue;
        if (kv.fmt == KvFormat::F16) {
            cp(kc[l], nullptr, pg.k);
            cp(vc[l], nullptr, pg.v);
        } else {
            cp(kv.kq[l], kv.hkq[l], pg.k);
            cp(kv.vq[l], kv.hvq[l], pg.v);
            cp(kv.ks[l], kv.hks[l], pg.ks);
            cp(kv.vs[l], kv.hvs[l], pg.vs);
            if (kv.fmt == KvFormat::Limbus) {
                cp(kv.km[l], nullptr, pg.km);
                cp(kv.vm[l], nullptr, pg.vm);
            }
        }
    }
    return ok;
}

// The live slot's table to the device through a staging ring (a slot is reused only after the copy that read it has run).
bool Gpu::Impl::sync_pt() {
    if (!pool || !pool->take_dirty(st.cur)) return true;
    const int n = n_chunks() + 1;
    const int r = pt_ring++ % kPtRing;
    if (cudaEventSynchronize(pt_ev[r]) != cudaSuccess) return false;
    int32_t* host = pt_pin + size_t(r) * size_t(n);
    const std::vector<int32_t>& t = pool->table(st.cur);
    std::copy(t.begin(), t.end(), host);
    host[n - 1] = -1;
    if (cudaMemcpyAsync(st.slots[size_t(st.cur)].d_pt, host, size_t(n) * sizeof(int32_t), cudaMemcpyHostToDevice, stream) != cudaSuccess) return false;
    return cudaEventRecord(pt_ev[r], stream) == cudaSuccess;
}

bool Gpu::Impl::pages_for(int lo, int hi) {
    if (!pool || st.slots.empty()) return false;
    std::vector<kv::PageCopy> cp;
    const bool ok = pool->write(st.cur, lo, hi, &cp);
    bool copy_ok = true;
    for (const kv::PageCopy& x : cp) if (!page_copy(x.dst, x.src)) copy_ok = false;
    // Host-paged KV active-tip eviction: keep newly written chunks in VRAM by spilling the
    // oldest unshared cold VRAM page D2H to the host page that write() just handed out.
    if (ok && kv.resident_pages > 0 && kv.resident_pages < pool->pages() && hi > lo) {
        const int c0 = lo / kv::kPagePositions, c1 = (hi - 1) / kv::kPagePositions;
        for (int c = c0; c <= c1; ++c) {
            // Only promote when starting a fresh chunk (avoid clobbering already-written tokens in c).
            if (lo > c * kv::kPagePositions) continue;
            kv::PageCopy ev;
            if (pool->promote_chunk(st.cur, c, kv.resident_pages, c0, &ev)) {
                if (!page_copy(ev.dst, ev.src)) copy_ok = false;
            }
        }
    }
    // Transactional: only publish the page table if all copies succeeded.
    // If a copy failed, the pool bookkeeping is already updated (pool->write committed),
    // but we do NOT sync_pt() — the device page table stays stale, which is safer than
    // exposing potentially incomplete data.
    return copy_ok && sync_pt() && ok;
}

void Gpu::slot_cut(int keep) {
    Impl& I = *p_;
    if (!I.pool || I.st.slots.empty()) return;
    I.pool->cut(I.st.cur, keep);
    I.sync_pt();
    if (I.df) I.df->cut_slot(I.st.cur, keep);
    // Limbus (LSP-08b): cutting back to `keep` invalidates the sealed watermark above it -- the block
    // straddling the cut must be re-sealed at commit time, and the positions [w, keep) below it need
    // valid staging-ring rows before the encoder reads them. Below the edge-ring window the codes
    // survive in the sealed pages (restage is the lossy int8 round-trip); inside the window the ring
    // already holds the exact values, so only the part outside it is restored from the pages.
    if (I.kv.fmt == KvFormat::Limbus && !I.seal_w.empty()) {
        const int bb = keep >= kSealSinkTokens
                           ? kSealSinkTokens + ((keep - kSealSinkTokens) / kSealBlockTokens) * kSealBlockTokens
                           : kSealSinkTokens;
        int& w = I.seal_w[size_t(I.st.cur)];
        if (w > bb) {
            w = bb;
            I.seal_w_push(w, I.stream);
            const int hi = std::min(keep, I.n_ctx - kSealRingTokens);
            for (size_t l = 0; l < I.L.size(); ++l) {
                if (!I.L[l].full || !I.lek[l] || !I.kstage[l]) continue;
                if (hi > bb)
                    dec::seal_restage_edges(reinterpret_cast<const uint8_t*>(I.kv.kq[l]), I.kv.ks[l], I.kv.km[l],
                                             reinterpret_cast<const uint8_t*>(I.kv.vq[l]), I.kv.vs[l], I.kv.vm[l],
                                             I.lek[l], I.lev[l], I.pt(), I.n_ctx, I.c.n_head_kv, I.c.hd, bb, hi,
                                             I.stream);
                if (keep > bb)
                    dec::seal_restage_stage(I.lek[l], I.lev[l], I.kstage[l], I.vstage[l], I.n_ctx, I.c.n_head_kv,
                                            I.c.hd, bb, keep, I.stream);
            }
        }
    }
}

bool Gpu::slot_reserve(int n) {
    Impl& I = *p_;
    if (!I.pool || I.st.slots.empty() || n < 0 || n > I.n_ctx) return false;
    const bool ok = I.pool->fill(I.st.cur, n);
    return I.sync_pt() && ok;
}

bool Gpu::slot_share(int from, int n) {
    Impl& I = *p_;
    if (!I.pool || from < 0 || from >= int(I.st.slots.size()) || from == I.st.cur || n < 1 || n > I.n_ctx) return false;
    std::vector<kv::PageCopy> cp;
    if (!I.pool->share(I.st.cur, from, n, &cp)) return false;
    bool copy_ok = true;
    for (const kv::PageCopy& x : cp) if (!I.page_copy(x.dst, x.src)) copy_ok = false;
    // the indexer's pooled keys of the shared positions (whole blocks; the one being filled travels with the checkpoint)
    if (I.qsa.ready && I.q.idx_kpool > 0 && n / I.q.idx_kpool > 0) {
        const size_t bytes = size_t(n / I.q.idx_kpool) * 128 * sizeof(__half);
        const std::vector<__half*>& src = I.st.slots[size_t(from)].qpool;
        for (size_t l = 0; l < I.qsa.pool.size() && l < src.size(); ++l)
            if (I.qsa.pool[l] && src[l] && cudaMemcpyAsync(I.qsa.pool[l], src[l], bytes, cudaMemcpyDeviceToDevice, I.stream) != cudaSuccess) {
                copy_ok = false;
                break;
            }
    }
    if (I.df && !I.df->share_slot(from, I.st.cur, n)) I.df->reset_slot(I.st.cur);  // the drafter's context follows the pages when it can
    // Transactional: only publish the page table if all copies succeeded.
    if (!copy_ok) return false;
    if (!I.sync_pt()) return false;
    // Limbus (LSP-08b): the borrower continues from `n`. Everything the lender sealed below its
    // watermark is already in the shared pages and must not be re-encoded: the watermark lands on the
    // block boundary below `n` (the lender may have sealed past it with a different continuation).
    // The edge planes move wholesale -- the sink is identical (same prefix) and the lender's ring
    // holds [n_l-256, n_l), whose lag bound (the watermark never trails the committed end by more
    // than 207) covers the borrower's unsealed suffix [w, n). When the lender sealed past `n`, the
    // ring's rows may hold that later window, so [bb, n) is restored from the shared pages instead.
    // Finally the staging rings receive those rows: the borrower never staged them, and its
    // commit-time sealing reads whole blocks from the staging ring.
    if (I.kv.fmt == KvFormat::Limbus && !I.seal_w.empty()) {
        const int bb = n >= kSealSinkTokens
                           ? kSealSinkTokens + ((n - kSealSinkTokens) / kSealBlockTokens) * kSealBlockTokens
                           : kSealSinkTokens;
        const int wm_l = I.seal_w[size_t(from)];
        const int w = std::min(wm_l, bb);
        const KvPlanes pl = kv_planes(KvFormat::Limbus, kSealSinkTokens + kSealRingTokens, 256, I.c.n_head_kv, I.c.hd);
        for (size_t l = 0; l < I.L.size(); ++l) {
            if (!I.L[l].full || !I.lek[l] || !I.kstage[l]) continue;
            // The lender is never the live slot (from != cur is rejected above), so its edges sit in its
            // Slot's carve, not in the live members -- select() moved them there when it left.
            __half* s_k = I.st.slots[size_t(from)].lek[l];
            __half* s_v = I.st.slots[size_t(from)].lev[l];
            if (!s_k || !s_v) return false;
            cudaMemcpyAsync(I.lek[l], s_k, pl.sk, cudaMemcpyDeviceToDevice, I.stream);
            cudaMemcpyAsync(I.lev[l], s_v, pl.sv, cudaMemcpyDeviceToDevice, I.stream);
            if (wm_l > bb) {
                const int hi = std::min(n, wm_l);
                if (hi > bb)
                    dec::seal_restage_edges(reinterpret_cast<const uint8_t*>(I.kv.kq[l]), I.kv.ks[l], I.kv.km[l],
                                             reinterpret_cast<const uint8_t*>(I.kv.vq[l]), I.kv.vs[l], I.kv.vm[l],
                                             I.lek[l], I.lev[l], I.pt(), I.n_ctx, I.c.n_head_kv, I.c.hd, bb, hi,
                                             I.stream);
            }
            if (n > w)
                dec::seal_restage_stage(I.lek[l], I.lev[l], I.kstage[l], I.vstage[l], I.n_ctx, I.c.n_head_kv,
                                        I.c.hd, w, n, I.stream);
        }
        I.seal_w[size_t(I.st.cur)] = w;
        I.seal_w_push(w, I.stream);
    }
    return true;
}

int Gpu::slot_room(int at) const {
    const Impl& I = *p_;
    return I.pool ? I.pool->room(I.st.cur, at) : 0;
}

void Gpu::release_slot(int slot) {
    Impl& I = *p_;
    if (!I.pool || slot < 0 || slot >= int(I.st.slots.size())) return;
    I.pool->cut(slot, 0);
    if (slot == I.st.cur) I.sync_pt();
    if (I.df) I.df->reset_slot(slot);
}

Gpu::PoolStats Gpu::pool_stats() const {
    const Impl& I = *p_;
    PoolStats s;
    if (!I.pool) return s;
    s.pages = I.pool->pages();
    s.used = I.pool->used_pages();
    s.shared = I.pool->shared_pages();
    s.page_bytes = I.page_bytes(I.kv.fmt);
    s.copies = I.n_page_copies;
    return s;
}

int Gpu::slot_pages(int slot) const {
    const Impl& I = *p_;
    return I.pool && slot >= 0 && slot < int(I.st.slots.size()) ? I.pool->held(slot) : 0;
}

int Gpu::page_of(int slot, int chunk) const {
    const Impl& I = *p_;
    if (!I.pool || slot < 0 || slot >= int(I.st.slots.size()) || chunk < 0 || chunk >= I.pool->n_chunks()) return -1;
    return I.pool->table(slot)[size_t(chunk)];
}

int Gpu::page_refs(int page) const { return p_->pool ? p_->pool->refs(page) : 0; }

}  // namespace limbo::cuda
