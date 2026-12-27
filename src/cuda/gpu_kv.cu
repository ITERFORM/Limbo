// Copyright (c) 2026 ITERFORM. SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-ITERFORM-Commercial
// src/cuda/gpu_kv.cu — the K/V pool's planes in each format (F16, Q8, Q4), their allocation and the format switch.
// Layouts: include/limbo/cuda/kv.hpp; the pages and slots on top: gpu_pages.cu, gpu_state.cu.
#include <algorithm>
#include <cstring>

#include "gpu_impl.hpp"
#include "limbo/cuda/kv.hpp"

namespace limbo::cuda {

namespace {

// grid (n_pool_positions, n_head_kv), block 256: one K row and one V row (gathered from the page-transposed f16 layout) become Q8.
// The Q8 pool has the f16 pool's pages: page p stays page p.
__global__ void kv_convert_k(const __half* kc, const __half* vc, int8_t* kq, uint16_t* ks, int8_t* vq, uint16_t* vs, int n_head_kv, int hd) {
    const int pos = blockIdx.x, kh = blockIdx.y, d = threadIdx.x;
    const int64_t row = static_cast<int64_t>(pos) * n_head_kv + kh;
    uint16_t dh;
    int8_t q = kv_quant_lane(__half2float(kc[row * hd + d]), &dh);
    kq[row * hd + d] = q;
    if ((d & 31) == 0) ks[row * (hd / kKvBlock) + (d >> 5)] = dh;
    q = kv_quant_lane(__half2float(vc[static_cast<int64_t>(pos >> 8) * n_head_kv * hd * 256 + (static_cast<int64_t>(kh) * hd + d) * 256 + (pos & 255)]), &dh);
    vq[row * hd + d] = q;
    if ((d & 31) == 0) vs[row * (hd / kKvBlock) + (d >> 5)] = dh;
}

// rb: bytes of codes per row (hd for Q8, hd / 2 for Q4)
__global__ void kv_fill_k(int8_t* q, uint16_t* sc, int64_t n_rows, int hd, int rb, uint32_t seed) {
    const int64_t row = blockIdx.x;
    if (row >= n_rows) return;
    uint32_t h = static_cast<uint32_t>(row) * 2654435761u ^ seed;
    for (int d = threadIdx.x; d < rb; d += blockDim.x) {
        uint32_t x = h + static_cast<uint32_t>(d) * 40503u;
        x ^= x >> 15;
        x *= 2246822519u;
        x ^= x >> 13;
        q[row * rb + d] = static_cast<int8_t>(static_cast<int>(x & 0xff) - 128 + ((x >> 8) & 1));
    }
    if (threadIdx.x < hd / kKvBlock) sc[row * (hd / kKvBlock) + threadIdx.x] = __half_as_ushort(__float2half_rn(0.004f + 0.0001f * float((h >> (3 + threadIdx.x)) & 15)));
}

}  // namespace

bool Gpu::kv_fill_synthetic(int n, uint32_t seed) {
    Impl& I = *p_;
    if (I.kv.fmt == KvFormat::F16 || n < 0 || n > I.n_ctx || !I.pool) return false;
    if (!slot_reserve(n) || !I.sync_pt()) return false;
    const int nkv = I.c.n_head_kv, rb = I.kv.fmt == KvFormat::Q8 ? I.c.hd : I.c.hd / 2;
    const std::vector<int32_t>& tab = I.pool->table(I.st.cur);
    // the pages in runs of consecutive ids (a fresh pool hands them out in order: one run), 256 * n_head_kv rows to a page
    for (int c0 = 0; c0 * 256 < n;) {
        int c1 = c0;
        while ((c1 + 1) * 256 < n && tab[size_t(c1 + 1)] == tab[size_t(c1)] + 1) ++c1;
        const int64_t rows = static_cast<int64_t>(std::min(n, (c1 + 1) * 256) - c0 * 256) * nkv, row0 = static_cast<int64_t>(tab[size_t(c0)]) * 256 * nkv;
        for (size_t l = 0; l < I.L.size(); ++l) {
            if (!I.L[l].full || rows == 0) continue;
            kv_fill_k<<<static_cast<unsigned>(rows), 256, 0, I.stream>>>(I.kv.kq[l] + row0 * rb, I.kv.ks[l] + row0 * (I.c.hd / kKvBlock), rows, I.c.hd, rb,
                                                                       seed + static_cast<uint32_t>(l) * 7919u + static_cast<uint32_t>(c0));
            kv_fill_k<<<static_cast<unsigned>(rows), 256, 0, I.stream>>>(I.kv.vq[l] + row0 * rb, I.kv.vs[l] + row0 * (I.c.hd / kKvBlock), rows, I.c.hd, rb,
                                                                       seed * 31u + static_cast<uint32_t>(l) * 104729u + static_cast<uint32_t>(c0));
        }
        c0 = c1 + 1;
    }
    return cudaStreamSynchronize(I.stream) == cudaSuccess;
}

KvFormat Gpu::kv_format() const { return p_->kv.fmt; }

uint64_t Gpu::kv_cache_bytes() const { return p_->kv_bytes(p_->kv.fmt); }

KvPlanes Gpu::Impl::pool_planes(KvFormat f, int pages) const {
    // F16 / Q8 / Q4 are per-page: every plane scales linearly with the page count, so one page's planes times the
    // page count is the pool's. Limbus's sealed codes / scales / means scale with `pages` pages (`pages * 256`
    // positions) while its sink / ring edge planes are one fixed-size set per slot, so the pool is sized once over
    // `pages * 256` positions (keeping initial 2-page boot probes tiny and preventing under-allocation when
    // multi-slot pools exceed `n_ctx / 256` pages).
    if (f == KvFormat::Limbus) return kv_planes(f, pages * 256, 256, c.n_head_kv, c.hd);
    KvPlanes pg = kv_planes(f, 256, 256, c.n_head_kv, c.hd);  // one page (an f16 V page has 256 positions per row)
    const uint64_t n = static_cast<uint64_t>(pages);
    return {pg.k * n, pg.v * n, pg.ks * n, pg.vs * n, 0, 0, 0, 0, 0, 0};
}

uint64_t Gpu::Impl::page_bytes(KvFormat f) const {
    uint64_t n_full = 0;
    for (const Layer& y : L) n_full += y.full ? 1 : 0;
    const KvPlanes pg = kv_planes(f, 256, 256, c.n_head_kv, c.hd);
    return n_full * (f == KvFormat::Limbus ? pg.pool_total() : pg.total());
}

uint64_t Gpu::Impl::pool_bytes(KvFormat f, int pages) const {
    uint64_t n_full = 0;
    for (const Layer& y : L) n_full += y.full ? 1 : 0;
    // F16 / Q8 / Q4 are linear in the page count; Limbus's sealed blocks and sink / ring edges are sized over the
    // whole context (pages * 256 positions), so the pool is priced once over that many positions.
    if (f == KvFormat::Limbus) return n_full * kv_planes(f, pages * 256, 256, c.n_head_kv, c.hd).total();
    return n_full * kv_planes(f, 256, 256, c.n_head_kv, c.hd).total() * static_cast<uint64_t>(pages);
}

uint64_t Gpu::Impl::kv_bytes(KvFormat f) const {
    if (f == KvFormat::Limbus) return pool_bytes(f, pool_pages);
    const int vpages = (kv.resident_pages > 0 && kv.resident_pages < pool_pages) ? kv.resident_pages : pool_pages;
    return page_bytes(f) * static_cast<uint64_t>(vpages);
}

uint64_t Gpu::kv_cache_bytes(KvFormat f) const { return p_->kv_bytes(f); }

uint64_t Gpu::kv_page_bytes(KvFormat f) const { return p_->page_bytes(f); }

uint64_t Gpu::kv_pool_bytes(KvFormat f, int pages) const { return p_->pool_bytes(f, pages); }

int Gpu::pool_pages() const { return p_->pool_pages; }
int Gpu::resident_pages() const {
    const int r = p_->kv.resident_pages;
    return (r > 0 && r < p_->pool_pages) ? r : p_->pool_pages;
}

bool Gpu::Impl::alloc_kv(KvFormat f, int pages, int resident_pages) {
    const size_t n = L.size();
    kc.assign(n, nullptr);
    vc.assign(n, nullptr);
    kv.kq.assign(n, nullptr);
    kv.vq.assign(n, nullptr);
    kv.ks.assign(n, nullptr);
    kv.vs.assign(n, nullptr);
    kv.hkq.assign(n, nullptr);
    kv.hvq.assign(n, nullptr);
    kv.hks.assign(n, nullptr);
    kv.hvs.assign(n, nullptr);
    kv.host_allocs.clear();
    kv.km.assign(n, nullptr);
    kv.vm.assign(n, nullptr);
    kv.sk.assign(n, nullptr);
    kv.sv.assign(n, nullptr);
    kv.fmt = f;
    pool_pages = pages;
    const bool split = (f == KvFormat::Q8 && resident_pages > 0 && resident_pages < pages);
    const int vpages = split ? resident_pages : pages;
    const int hpages = split ? (pages - resident_pages) : 0;
    kv.resident_pages = split ? resident_pages : 0;
    const KvPlanes pl = pool_planes(f, vpages);
    const KvPlanes hpl = split ? pool_planes(f, hpages) : KvPlanes{};
    auto halloc = [&](uint64_t bytes, auto** dptr_out) -> bool {
        void* hp = nullptr;
        if (cudaHostAlloc(&hp, bytes, cudaHostAllocMapped) != cudaSuccess || !hp) return false;
        std::memset(hp, 0, bytes);
        void* dp = nullptr;
        if (cudaHostGetDevicePointer(&dp, hp, 0) != cudaSuccess || !dp) { cudaFreeHost(hp); return false; }
        kv.host_allocs.push_back(hp);
        *dptr_out = static_cast<std::remove_pointer_t<decltype(dptr_out)>>(dp);
        return true;
    };
    for (size_t l = 0; l < n; ++l) {
        if (!L[l].full) continue;
        bool ok;
        if (f == KvFormat::F16) {
            kc[l] = dalloc<__half>(pl.k / 2);
            vc[l] = dalloc<__half>(pl.v / 2);
            ok = kc[l] && vc[l];
        } else {
            kv.kq[l] = dalloc<int8_t>(pl.k);
            kv.vq[l] = dalloc<int8_t>(pl.v);
            kv.ks[l] = dalloc<uint16_t>(pl.ks / 2);
            kv.vs[l] = dalloc<uint16_t>(pl.vs / 2);
            ok = kv.kq[l] && kv.vq[l] && kv.ks[l] && kv.vs[l];
            if (ok && split) {
                ok = halloc(hpl.k, &kv.hkq[l]) && halloc(hpl.v, &kv.hvq[l]) &&
                     halloc(hpl.ks, &kv.hks[l]) && halloc(hpl.vs, &kv.hvs[l]);
            }
            if (f == KvFormat::Limbus) {
                kv.km[l] = dalloc<uint16_t>(pl.km / 2);
                kv.vm[l] = dalloc<uint16_t>(pl.vm / 2);
                kv.sk[l] = dalloc<__half>(pl.sk / 2);
                kv.sv[l] = dalloc<__half>(pl.sv / 2);
                ok = ok && kv.km[l] && kv.vm[l] && kv.sk[l] && kv.sv[l];
            }
        }
        if (!ok) {
            cudaGetLastError();
            free_kv();
            return false;
        }
    }
    // zero codes and scales (a Q4 zero code reads as -8 x scale 0): a page never holds NaN bits, whatever it held last is finite
    for (size_t l = 0; l < n; ++l) {
        if (!L[l].full) continue;
        if (f == KvFormat::F16) {
            cudaMemsetAsync(kc[l], 0, pl.k, stream);
            cudaMemsetAsync(vc[l], 0, pl.v, stream);
        } else {
            cudaMemsetAsync(kv.kq[l], f == KvFormat::Q4 ? 0x88 : 0, pl.k, stream);
            cudaMemsetAsync(kv.vq[l], f == KvFormat::Q4 ? 0x88 : 0, pl.v, stream);
            cudaMemsetAsync(kv.ks[l], 0, pl.ks, stream);
            cudaMemsetAsync(kv.vs[l], 0, pl.vs, stream);
            if (f == KvFormat::Limbus) {
                cudaMemsetAsync(kv.km[l], 0, pl.km, stream);
                cudaMemsetAsync(kv.vm[l], 0, pl.vm, stream);
                cudaMemsetAsync(kv.sk[l], 0, pl.sk, stream);
                cudaMemsetAsync(kv.sv[l], 0, pl.sv, stream);
            }
        }
    }
    pool = std::make_unique<kv::PagePool>(pages, n_chunks(), kMaxSlots);
    alloc_swa_ring();
    return cudaStreamSynchronize(stream) == cudaSuccess;
}

void Gpu::Impl::alloc_swa_ring() {
    if (!std::getenv("LIMBO_SWA_RING")) return;
    const size_t n = L.size();
    n_swa_layers = 0;
    for (size_t l = 0; l < n; ++l)
        if (L[l].sliding) ++n_swa_layers;
    if (n_swa_layers == 0) return;

    // The window is the canonical contract's, not layer 0's: a file may declare the sliding pattern
    // from a layer other than 0. Fall back to the default window only when the file declares none.
    int window = cuda::kSwaRingDefaultWindow;
    for (size_t l = 0; l < n; ++l)
        if (L[l].sliding && L[l].window > 0) { window = L[l].window; break; }

    // Per-layer ring widths: the overlay's uniform geometry cannot express them, so the ring is
    // allocated layer by layer from the file's own per-layer KV head count and head dimension.
    std::vector<int64_t> plane_floats(n_swa_layers, 0);   // [ring_size][n_head_kv][hd] floats
    int ri = 0;
    swa_layer_idx.assign(n, -1);
    for (size_t l = 0; l < n; ++l) {
        if (!L[l].sliding) continue;
        swa_layer_idx[l] = ri++;
        const int nkv = L[l].n_head_kv > 0 ? L[l].n_head_kv : c.n_head_kv;
        const int hd = L[l].hd > 0 ? L[l].hd : c.hd;
        plane_floats[size_t(ri - 1)] = int64_t(window) * nkv * hd;
    }

    // Ring allocation: one contiguous block, layer-major, slot-major inside each layer:
    //   [layer][slot][window][n_head_kv][hd]  (K) and the same for V.
    // A slot's plane for layer ri starts at ring_k_base + (ri*kMaxSlots + slot) * plane_floats[ri].
    int64_t ring_floats = 0;
    for (int64_t pf : plane_floats) ring_floats += pf * kMaxSlots;
    ring_k_base = dalloc<float>(static_cast<size_t>(ring_floats));
    ring_v_base = dalloc<float>(static_cast<size_t>(ring_floats));
    if (!ring_k_base || !ring_v_base) {
        cudaGetLastError();
        free_swa_ring();
        return;
    }
    cudaMemsetAsync(ring_k_base, 0, ring_floats * sizeof(float), stream);
    cudaMemsetAsync(ring_v_base, 0, ring_floats * sizeof(float), stream);

    // The live slot's (0) plane pointers for each sliding layer.
    rk.assign(n, nullptr);
    rv.assign(n, nullptr);
    ri = 0;
    for (size_t l = 0; l < n; ++l) {
        if (!L[l].sliding) continue;
        const int64_t off = int64_t(ri) * kMaxSlots * plane_floats[size_t(ri)];  // slot 0
        rk[l] = ring_k_base + off;
        rv[l] = ring_v_base + off;
        ++ri;
    }

    // Per-slot stash planes (kSwaRingStashRows rows per layer): slot 0's are allocated here (the live
    // slot, whose state is the S/hist members, not a blob); every extra slot's are carved from its
    // blob in set_slots by carve_slot_ring. The stash layout is per-layer like the ring (the file's
    // own KV widths), so the overlay's uniform stash offsets are never used: stash_k/stash_v address
    // slot 0's stash allocation through ring_ov->stash_k_offset(0, layer).
    stash_plane_floats.assign(size_t(n_swa_layers), 0);
    int64_t stash_floats = 0;
    {
        int rj = 0;
        for (size_t l = 0; l < n; ++l) {
            if (!L[l].sliding) continue;
            const int nkv = L[l].n_head_kv > 0 ? L[l].n_head_kv : c.n_head_kv;
            const int hd = L[l].hd > 0 ? L[l].hd : c.hd;
            stash_plane_floats[size_t(rj)] = int64_t(kSwaRingStashRows) * nkv * hd;
            stash_floats += stash_plane_floats[size_t(rj)];
            ++rj;
        }
    }
    stash_k = dalloc<float>(static_cast<size_t>(stash_floats));
    stash_v = dalloc<float>(static_cast<size_t>(stash_floats));
    if (stash_k) cudaMemsetAsync(stash_k, 0, stash_floats * sizeof(float), stream);
    if (stash_v) cudaMemsetAsync(stash_v, 0, stash_floats * sizeof(float), stream);
    if (stash_k && stash_v) {
        // Slot 0's stash bases: the allocations themselves (float offset 0). Extra slots' bases are
        // carved into their blobs by carve_slot_ring.
        slot_stash_k_base.assign(size_t(kMaxSlots), 0);
        slot_stash_v_base.assign(size_t(kMaxSlots), 0);
    }

    // The overlay: the ring geometry it needs for offset arithmetic (uniform n_head_kv/hd are a
    // lower bound; the per-slot blobs are carved with the real per-layer widths in set_slots).
    cuda::SwaRingOverlay::Config rc;
    rc.ring_size = window;
    rc.n_slots = kMaxSlots;
    rc.n_swa_layers = n_swa_layers;
    rc.n_head_kv = c.n_head_kv;
    rc.hd = c.hd;
    ring_ov = std::make_unique<cuda::SwaRingOverlay>(rc);
    ring_plane_floats = std::move(plane_floats);
}

namespace {
// 256-byte alignment, as gpu_state.cu's up(): the blob sections are aligned to it.
uint64_t up256(uint64_t v) { return (v + 255) / 256 * 256; }
}  // namespace

// Carve one slot's ring planes + stash planes out of its state blob. `at` starts after the sections
// carved before (S/hist/phist/qring/qpool) and is bumped by what is carved; `blob_b` is the blob's
// size. The widths are the file's per-layer KV geometry (ring_plane_floats / stash_plane_floats),
// the same ones alloc_swa_ring used for the slot-0 allocations, so the carve and the ring agree.
// Returns false (and leaves the slot without a ring) when the blob ran out of room: a slot with a
// half-carved ring would corrupt the next section, so stop instead.
bool Gpu::Impl::carve_slot_ring(Slot& h, uint8_t* blob_base, uint8_t*& at, uint64_t blob_b, const std::vector<uint64_t>& swa_ring_layer, size_t n_layers) {
    if (n_layers == 0 || swa_ring_layer.empty() || !ring_ov) return true;
    if (!blob_base || !at || at < blob_base) return false;
    uint64_t need = 0;
    for (uint64_t b : swa_ring_layer) need += up256(b);
    const uint64_t used = static_cast<uint64_t>(at - blob_base);
    if (used > blob_b || need > blob_b - used) return false;
    h.rk.assign(n_layers, nullptr);
    h.rv.assign(n_layers, nullptr);
    int ri = 0;
    for (size_t l = 0; l < n_layers; ++l) {
        if (!L[l].sliding) continue;
        const uint64_t plane_b = swa_ring_layer[size_t(ri)];
        h.rk[l] = reinterpret_cast<float*>(at);
        at += up256(plane_b / 2);  // K plane is half of the layer's plane
        h.rv[l] = reinterpret_cast<float*>(at);
        at += up256(plane_b / 2);  // V plane
        ++ri;
    }
    // The stash planes follow, per-layer like the ring.
    h.stash_k.assign(n_layers, nullptr);
    h.stash_v.assign(n_layers, nullptr);
    uint64_t stash_need = 0;
    {
        int rj = 0;
        for (size_t l = 0; l < n_layers; ++l) {
            if (!L[l].sliding) continue;
            stash_need += up256(uint64_t(stash_plane_floats[size_t(rj)]) * sizeof(float)) * 2;  // K + V
            ++rj;
        }
    }
    const uint64_t used2 = static_cast<uint64_t>(at - blob_base);
    if (used2 > blob_b || stash_need > blob_b - used2) {
        h.rk.clear(); h.rv.clear(); h.stash_k.clear(); h.stash_v.clear();
        return false;
    }
    int rj2 = 0;
    for (size_t l = 0; l < n_layers; ++l) {
        if (!L[l].sliding) continue;
        const uint64_t sf = uint64_t(stash_plane_floats[size_t(rj2)]) * sizeof(float);
        h.stash_k[l] = reinterpret_cast<float*>(at);
        at += up256(sf);
        h.stash_v[l] = reinterpret_cast<float*>(at);
        at += up256(sf);
        ++rj2;
    }
    return true;
}
bool Gpu::Impl::carve_slot_edges(Slot& h, uint8_t* blob_base, uint8_t*& at, uint64_t blob_b, size_t n_layers) {
    if (kv.fmt != KvFormat::Limbus) return true;
    if (!blob_base || !at || at < blob_base) return false;
    // One K + transposed V edge plane and one K + V circular staging ring per full-attention layer.
    // Carved from the slot's blob after the sections set_slots carves before; a no-op when not Limbus.
    const KvPlanes pl = kv_planes(KvFormat::Limbus, kSealSinkTokens + kSealRingTokens, 256, c.n_head_kv, c.hd);
    const uint64_t stage_b = uint64_t(cuda::kSealStagePositions) * uint64_t(c.n_head_kv) * uint64_t(c.hd) * sizeof(float);
    uint64_t need = 0;
    for (size_t l = 0; l < n_layers; ++l) {
        if (!L[l].full) continue;
        need += up256(pl.sk) + up256(pl.sv) + 2 * up256(stage_b);
    }
    const uint64_t used = static_cast<uint64_t>(at - blob_base);
    if (used > blob_b || need > blob_b - used) return false;  // the blob ran out of room: the slot keeps no edges
    h.lek.assign(n_layers, nullptr);
    h.lev.assign(n_layers, nullptr);
    h.kstage.assign(n_layers, nullptr);
    h.vstage.assign(n_layers, nullptr);
    for (size_t l = 0; l < n_layers; ++l) {
        if (!L[l].full) continue;
        h.lek[l] = reinterpret_cast<__half*>(at);
        at += up256(pl.sk);
        h.lev[l] = reinterpret_cast<__half*>(at);
        at += up256(pl.sv);
        h.kstage[l] = reinterpret_cast<float*>(at);
        at += up256(stage_b);
        h.vstage[l] = reinterpret_cast<float*>(at);
        at += up256(stage_b);
    }
    return true;
}

void Gpu::Impl::free_swa_ring() {
    cudaStreamSynchronize(stream);
    auto drop = [&](float* q, int64_t bytes) {
        if (!q) return;
        auto it = std::find(owned.begin(), owned.end(), q);
        if (it != owned.end()) {
            owned.erase(it);
            owned_bytes -= std::min(owned_bytes, static_cast<uint64_t>(bytes));
        }
        cudaFree(q);
    };
    // Free the stash planes (slot 0's; the extra slots' are carved into their blobs and go with them).
    // The allocation is stash_plane_floats (per-layer widths), not the overlay's uniform meta size.
    int64_t stash_bytes = 0;
    for (int64_t pf : stash_plane_floats) stash_bytes += pf * static_cast<int64_t>(sizeof(float));
    drop(stash_k, stash_bytes);
    drop(stash_v, stash_bytes);
    stash_k = nullptr;
    stash_v = nullptr;
    stash_plane_floats.clear();
    slot_stash_k_base.clear();
    slot_stash_v_base.clear();
    // The ring bases are offsets into the full allocations; dalloc registered ring_k_base/ring_v_base
    // in `owned`, so free_kv's owned loop frees them. Null the per-layer pointers first.
    drop(ring_k_base, ring_ov ? ring_ov->meta().total_ring_bytes : 0);
    drop(ring_v_base, ring_ov ? ring_ov->meta().total_ring_bytes : 0);
    ring_k_base = nullptr;
    ring_v_base = nullptr;
    std::fill(rk.begin(), rk.end(), nullptr);
    std::fill(rv.begin(), rv.end(), nullptr);
    ring_ov.reset();
    n_swa_layers = 0;
    swa_layer_idx.clear();
}

void Gpu::Impl::free_kv() {
    cudaStreamSynchronize(stream);
    free_swa_ring();
    auto drop = [&](void* q, uint64_t bytes) {
        if (!q) return;
        auto it = std::find(owned.begin(), owned.end(), q);
        if (it != owned.end()) {
            owned.erase(it);
            owned_bytes -= std::min(owned_bytes, bytes);
        }
        cudaFree(q);
    };
    const int vpages = (kv.resident_pages > 0 && kv.resident_pages < pool_pages) ? kv.resident_pages : pool_pages;
    const KvPlanes pl = pool_planes(kv.fmt, vpages);
    for (size_t l = 0; l < L.size(); ++l) {
        if (l < kc.size()) drop(kc[l], pl.k);
        if (l < vc.size()) drop(vc[l], pl.v);
        if (l < kv.kq.size()) drop(kv.kq[l], pl.k);
        if (l < kv.vq.size()) drop(kv.vq[l], pl.v);
        if (l < kv.ks.size()) drop(kv.ks[l], pl.ks);
        if (l < kv.vs.size()) drop(kv.vs[l], pl.vs);
        if (l < kv.km.size()) drop(kv.km[l], pl.km);
        if (l < kv.vm.size()) drop(kv.vm[l], pl.vm);
        if (l < kv.sk.size()) drop(kv.sk[l], pl.sk);
        if (l < kv.sv.size()) drop(kv.sv[l], pl.sv);
    }
    std::fill(kc.begin(), kc.end(), nullptr);
    std::fill(vc.begin(), vc.end(), nullptr);
    std::fill(kv.kq.begin(), kv.kq.end(), nullptr);
    std::fill(kv.vq.begin(), kv.vq.end(), nullptr);
    std::fill(kv.ks.begin(), kv.ks.end(), nullptr);
    std::fill(kv.vs.begin(), kv.vs.end(), nullptr);
    for (void* hp : kv.host_allocs) if (hp) cudaFreeHost(hp);
    kv.host_allocs.clear();
    std::fill(kv.hkq.begin(), kv.hkq.end(), nullptr);
    std::fill(kv.hvq.begin(), kv.hvq.end(), nullptr);
    std::fill(kv.hks.begin(), kv.hks.end(), nullptr);
    std::fill(kv.hvs.begin(), kv.hvs.end(), nullptr);
    kv.resident_pages = 0;
    std::fill(kv.km.begin(), kv.km.end(), nullptr);
    std::fill(kv.vm.begin(), kv.vm.end(), nullptr);
    std::fill(kv.sk.begin(), kv.sk.end(), nullptr);
    std::fill(kv.sv.begin(), kv.sv.end(), nullptr);
}

void Gpu::Impl::drop_graphs() {
    cudaStreamSynchronize(stream);
    for (int v = 0; v < 2; ++v) {
        if (gexec[v]) cudaGraphExecDestroy(gexec[v]);
        gexec[v] = nullptr;
        warm[v] = 0;
    }
    for (int slot = 0; slot < 40; ++slot) {
        if (rw.gx[slot]) cudaGraphExecDestroy(rw.gx[slot]);
        rw.gx[slot] = nullptr;
        rw.warm[slot] = 0;
    }
    for (size_t i = 0; i < st.slots.size(); ++i) {  // the stashed slots' (the live slot's entry is empty)
        if (int(i) == st.cur) continue;
        Slot& sl = st.slots[i];
        for (int v = 0; v < 2; ++v) {
            if (sl.gexec[v]) cudaGraphExecDestroy(sl.gexec[v]);
            sl.gexec[v] = nullptr;
            sl.warm[v] = 0;
        }
        for (int g = 0; g < 40; ++g) {
            if (sl.rgx[g]) cudaGraphExecDestroy(sl.rgx[g]);
            sl.rgx[g] = nullptr;
            sl.rwarm[g] = 0;
        }
    }
}

bool Gpu::set_pool(KvFormat f, int pages, int resident_pages) {
    Impl& I = *p_;
    if (pages < 1) return false;
    // qwen4exp's attention reads an f16 or a Q8 pool (gpu_backend.cu fixes the format before the slab is sized).
    // alloc_kv() would happily make only the Q4 planes and leave kc/vc null, which q4e_prep/q4e_attend then hand to
    // dec::attention: the launch fails and the refusal arrives as a failed step instead of a refused format. Refuse it
    // here, where the policy already lives, so the caller is told.
    if (I.q4e && f == KvFormat::Q4) return false;
    // Nothing to keep: the old planes go before the new ones are made (never both at once), every slot's pages are gone.
    const KvFormat old = I.kv.fmt;
    const int old_pages = I.pool_pages;
    const int old_res = I.kv.resident_pages;
    I.drop_graphs();
    I.free_kv();
    const bool ok = I.alloc_kv(f, pages, resident_pages) || I.alloc_kv(old, old_pages, old_res);
    I.drop_graphs();
    I.state_sizes();
    reset();
    return ok && I.kv.fmt == f;
}

bool Gpu::set_kv_format(KvFormat f, int n_filled) {
    Impl& I = *p_;
    if (f == I.kv.fmt) return true;
    if (I.st.slots.size() > 1) return false;
    if (n_filled == 0) return set_pool(f, I.pool_pages);
    if (f != KvFormat::Q8 || I.kv.fmt != KvFormat::F16) return false;
    // F16 -> Q8: the same pages in a new pool, every pool position converted (free pages hold finite stale rows: harmless)
    const Cfg& c = I.c;
    cudaStreamSynchronize(I.stream);
    const size_t layers = I.L.size();
    std::vector<int8_t*> kq(layers, nullptr), vq(layers, nullptr);
    std::vector<uint16_t*> ks(layers, nullptr), vs(layers, nullptr);
    const KvPlanes q8 = I.pool_planes(KvFormat::Q8, I.pool_pages);
    for (size_t l = 0; l < layers; ++l) {
        if (!I.L[l].full) continue;
        kq[l] = I.dalloc<int8_t>(q8.k);
        vq[l] = I.dalloc<int8_t>(q8.v);
        ks[l] = I.dalloc<uint16_t>(q8.ks / 2);
        vs[l] = I.dalloc<uint16_t>(q8.vs / 2);
        if (!kq[l] || !vq[l] || !ks[l] || !vs[l]) return false;
    }
    const unsigned n_pos = static_cast<unsigned>(I.pool_pages) * 256u;
    for (size_t l = 0; l < layers; ++l) {
        if (!I.L[l].full) continue;
        kv_convert_k<<<dim3(n_pos, static_cast<unsigned>(c.n_head_kv)), 256, 0, I.stream>>>(I.kc[l], I.vc[l], kq[l], ks[l], vq[l], vs[l], c.n_head_kv, c.hd);
    }
    if (cudaStreamSynchronize(I.stream) != cudaSuccess) return false;
    // the f16 pool goes, and every captured graph with it
    I.drop_graphs();
    I.free_kv();
    I.kv.kq = kq;
    I.kv.vq = vq;
    I.kv.ks = ks;
    I.kv.vs = vs;
    I.kv.fmt = KvFormat::Q8;
    I.state_sizes();
    return true;
}

}  // namespace limbo::cuda
