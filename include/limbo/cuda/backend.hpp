// Copyright (c) 2026 ITERFORM. SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-ITERFORM-Commercial
#pragma once
// limbo/cuda/backend.hpp — limbo::cuda::Gpu as a serve::Backend (rung 1 on the GPU behind `limbo_serve_gpu`).
//
// Prompt tokens go through Gpu::prefill() in the engine's chunks with no output head (the server looks after
// the client between chunks). A step that wants logits copies them into one reused
// pinned host buffer; at temperature 0 the server asks forward_greedy() instead, which takes the device
// argmax, so a greedy token costs one int over PCIe rather than 1 MB of logits.
//
// Gpu is one sequence on one stream and the card holds one rung-1 engine: construct at most one GpuBackend
// per process, and only after taking the machine's GPU lock (flock build/gpu.lock) when other jobs share it.
// Beside the live conversation it keeps Gpu's snapshot slots and extra slots for the server's tape.

#include <algorithm>
#include <cstdint>
#include <memory>
#include <functional>
#include <string>
#include <vector>

#include "limbo/cuda/gpu.hpp"
#include "limbo/model.hpp"
#include "limbo/ngram.hpp"
#include "limbo/serve.hpp"

namespace limbo { namespace suffix { class Corpus; } }

namespace limbo::cuda {

// LSP-02: the AIMD step of the wide suffix horizon (docs/donors/seppia.md §2.4), pure state so the ladder is testable
// without a GPU. One wide cycle proposed `kwide` tokens and the first `kept` were accepted. The horizon is clamped to
// [lo, hi]; a round only moves it when it proposed at least `lo` (the donor's rule). Returns the new horizon and,
// through *up / *down, whether it grew / shrank. Acceptance >= 3/4 doubles, < 1/2 halves, else holds.
inline int wide_aimd(int horizon, int kwide, int kept, int lo, int hi, int* up, int* down) {
    if (kwide < lo) return horizon;
    const double ratio = double(kept) / double(kwide);
    if (ratio >= 0.75) {
        const int h = std::min(hi, horizon * 2);
        if (h != horizon) {
            if (up) ++*up;
            return h;
        }
    } else if (ratio < 0.5) {
        const int h = std::max(lo, horizon / 2);
        if (h != horizon) {
            if (down) ++*down;
            return h;
        }
    }
    return horizon;
}

// LSP-03: the suffix portfolio's three pure rules (docs/donors/seppia.md §2.5), free functions so they are testable
// without a GPU (tests/portfolio_test.cpp). The class statics below delegate to these.
//
// portfolio_bypass (§2.5 rule 2): a match so long that the price model cannot be wrong about it overrides the model
// outright. The donor takes match length >= bypass_min in-tape, or >= 8 from the corpus with at least one surviving candidate.
inline bool portfolio_bypass(int tape_match, int corpus_match, int corpus_candidates, int bypass_min) {
    if (bypass_min > 0 && tape_match >= bypass_min) return true;
    return corpus_match >= 8 && corpus_candidates > 0;
}
// ext_rate_ok (§2.5 rule 4): the suffix may extend a neural draft, but only when the extended window's rate beats the
// base neural rate by at least the gate (the donor's 1.5%). Rates are expected tokens per ms of the same kind.
inline bool ext_rate_ok(double base_rate, double ext_rate, double gate) {
    return ext_rate > base_rate * gate;
}
// ext_match_prob (§2.5 rule 3): the donor's constant probability ladder for a corpus match -- unanimous with at least
// 3 ties -> 0.95, unanimous with at least 2 -> 0.90, match length >= 14 -> 0.88, else 0. A starting hypothesis, not a
// transferable number: the EMAs move once the tail actually runs.
inline double ext_match_prob(int match, int ties, int support) {
    (void) support;  // the donor's ladder is match and ties only
    if (ties >= 3) return 0.95;
    if (ties >= 2) return 0.90;
    if (match >= 14) return 0.88;
    return 0.0;
}
// How the GPU backend is set up at open (limbo_serve_gpu). The K/V pool covers n_ctx positions for all slots together (plus a
// page per slot), in the most exact format (f16, then q8, then q4) that leaves room for `slots` slots, each with `checkpoints`
// snapshot slots beside it, the MTP block and `reserve`; "f16" / "q8" / "q4" take that format. When the pool cannot cover n_ctx
// even in q4 it is what fits, and the start-up line says so with the numbers. prefill_planes: the batched prefill's activation
// planes (Gpu::set_prefill; 0 keeps the engine's default). Past 131072 positions the prefill chunk is 512 (its buffers halve; the
// prompt attention dominates there anyway).
struct GpuOptions {
    std::string want = "f16";
    int slots = 1;
    int checkpoints = 0;
    int total_checkpoints = 0;  // total shared checkpoints serve::Service will request (0: same as slots * checkpoints)
    uint64_t reserve = 0;
    int ctx_floor = 0;
    int kv_resident = 0;    // --kv-resident N: Q8 positions kept in VRAM (0: all in VRAM; rest spilled to mapped pinned host RAM)
    int max_ctx = 262144;   // the context cap the kernels are written for; LIMBO_MAX_CTX or --max-ctx raises it and the pool takes what fits
    // the zoo's smaller quants of draft_model, best first: the planner takes the best that fits
    std::vector<std::string> draft_alts;   // --ctx auto: the pool may shrink to this many positions to keep a drafter (0: the context is fixed)
    int prefill_planes = 0;
    // Speculation: "mtp" loads the model's own next-token block when the file has one and it fits beside the pool and the slots (it
    // ranks above the cache's precision, below the slots); "ngram" drafts from the slot's own tape (src/ngram.cpp) and loads no block;
    // "auto" is both, chosen per cycle by expected tokens per millisecond; "off" is neither. "dflash" drafts from the DFlash2 block
    // drafter alone; "auto" adds it as a third source when draft_model is set (docs/dflash2.md). It ranks beside the MTP block: above
    // the cache's precision, below the slots.
    std::string spec = "auto";
    std::string draft_model;  // the DFlash2 checkpoint: a directory with config.json and model.safetensors, or the .safetensors file; "" = none
    std::string draft_quant = "auto";  // native | q8 | bf16; auto: native for a GGUF drafter, q8 for safetensors
    int draft_vocab = 0;      // candidates from the first N ids of the vocabulary (0: 65,536, as the MTP block; N >= the vocabulary: all)
    int draft_k = 0;          // a fixed number of drafts per cycle, 1..7 (0: chosen per cycle)
    int ngram_n = 0;    // tokens that must repeat before an ngram draft is made (0: kDefaultNgramN)
    int ngram_max = 0;  // the longest ngram draft, 1..7 (0: 7)
    // LSP-02: the wide suffix horizon. 0 keeps the defaults (init 16, min 8, max 127); a value outside [min, max] is refused by open().
    int wide_init = 0;
    int wide_min = 0;
    int wide_max = 0;
    // LSP-03: the portfolio's strong-match bypass and tail extension (docs/donors/seppia.md §2.5). ext_gate is the rate
    // the extended window must beat the base neural one by (1.015 = 1.5%); 0 keeps the default, negative disables extension.
    // ext_max is the longest suffix tail, 0..4. bypass_min is the in-tape match length that overrides the price model
    // outright (7 = the donor's; 0 keeps the default, 8 disables the in-tape bypass).
    double ext_gate = 0;
    int ext_max = 0;
    int bypass_min = 0;
    const class limbo::suffix::Corpus* corpus = nullptr;  // the read-only token corpus for speculation (LSP-01); the caller owns it, "" = none
};

class GpuBackend final : public serve::Backend {
public:
    // Opens the model, uploads the main blocks to VRAM, allocates the scratch and the pinned logits buffer and sizes the K/V cache
    // by `plan`. nullptr and *err when the file does not open, the card has less than min_free_bytes free, or a CUDA call fails.
    static std::unique_ptr<GpuBackend> open(const std::vector<std::string>& shards, int n_ctx, uint64_t min_free_bytes,
                                            std::string* err, const GpuOptions& plan = {});
    ~GpuBackend() override;

    int n_vocab() const override;
    int n_ctx() const override;
    void reset() override;
    static constexpr int kDefaultNgramN = 8;  // rung 1 is indifferent to 4..12 on repeats; 8 drafts less from coincidences in prose
    const float* forward(int32_t token, int pos) override;
    const float* forward(int32_t token, int pos, bool want_logits) override;
    int32_t forward_greedy(int32_t token, int pos) override;
    void prefill(const int32_t* tokens, int n, int pos0) override;
    bool prefill_runs_ok() const override { return gpu_->prefill_runs_ok(); }
    void prefill_runs(const batch::PrefillRun* runs, int n_runs) override;
    int prefill_chunk() const override { return gpu_->prefill_chunk(); }
    void sync() override { gpu_->sync(); }
    std::string describe() const override;

    // Image input (docs/vision.md): the layer-major prompt pass takes the projector's rows and M-RoPE triples
    // when the file declares ple.image_token_id. prefill_rows() throws like prefill() when the pass fails.
    bool supports_image_rows() const override { return gpu_->is_q4e() && gpu_->ple_image_token() >= 0; }
    int image_token_id() const override { return gpu_->ple_image_token(); }
    int n_embd() const override { return gpu_->n_embd(); }
    void prefill_rows(const int32_t* tokens, const RowInfo* rows, int n, int pos0) override;
    void set_rope_shift(int slot, int delta) override { gpu_->set_rope_shift(slot, delta); }

    // The tape (serve.hpp): recurrent-state snapshots in VRAM and slots (one conversation each), both taken only
    // while the reserve (set_vram_reserve, 384 MiB until the server says otherwise) stays free on the card: the desktop and the other jobs share it.
    int set_snapshot_slots(int want) override { return gpu_->set_snapshot_slots(want, reserve_); }
    int snapshot_slots() const override { return gpu_->snapshot_slots(); }
    bool snapshot(int slot) override { return gpu_->snapshot(slot); }
    bool restore(int slot) override {
        spec_.invalidate();
        return gpu_->restore(slot);
    }
    // Gpu::prefill() reads a piece shorter than 8 tokens token by token (the batched path starts at 8), which is
    // slower per token and rounds differently.
    int prefill_batch_min() const override { return 8; }
    // Experts that stream make every pass cost seconds: a cut for a checkpoint must leave a whole chunk.
    int cut_min_tokens() const override { return gpu_->experts_stream() ? std::max(64, gpu_->prefill_chunk()) : 64; }
    int set_slots(int want) override {
        const int n = gpu_->set_slots(want, reserve_);
        if (spec_.ngram) ng_.resize(n);
        return n;
    }
    int slots() const override { return gpu_->slots(); }
    int batch_max() const override { return gpu_->batch_max(); }
    bool forward_batch(Row* rows, int n) override;
    bool batch_pass(Row* rows, int m, float* store);  // one pass of forward_batch
    bool select_slot(int h) override {
        spec_.invalidate();
        const bool ok = gpu_->select_slot(h);
        if (ok) {
            cur_slot_ = h;
            ng_.select(h);
        }
        return ok;
    }
    void set_vram_reserve(uint64_t bytes) override { reserve_ = bytes; }
    uint64_t vram_free() const override;  // cudaMemGetInfo, now
    uint64_t slot_bytes() const override { return gpu_->slot_bytes(); }
    uint64_t snapshot_bytes() const override { return gpu_->snapshot_bytes(); }

    // The paged pool (docs/paged-kv.md): every slot's K/V lives in it, a slot starts as another's prefix by reference.
    Pool pool() const override {
        const Gpu::PoolStats s = gpu_->pool_stats();
        Pool p;
        p.positions = s.pages * s.page_positions;
        p.free_positions = (s.pages - s.used) * s.page_positions;
        p.used_pages = s.used;
        p.shared_pages = s.shared;
        p.total_pages = s.pages;
        p.page = s.page_positions;
        p.copies = s.copies;
        return p;
    }
    int slot_pages(int slot) const override { return gpu_->slot_pages(slot); }
    void cut(int keep) override {
        spec_.invalidate();
        if (spec_.ngram) ng_.cur().truncate(size_t(std::max(0, keep)));
        gpu_->slot_cut(keep);
    }
    bool reserve(int n) override { return gpu_->slot_reserve(n); }
    bool share(int from, int n) override {
        spec_.invalidate();
        const bool ok = gpu_->slot_share(from, n);
        if (ok && spec_.ngram) ng_.share(from, size_t(n));
        return ok;
    }
    int room(int at) const override { return gpu_->slot_room(at); }

    // Speculation with the model's MTP block (Gpu::mtp_rows): a run drafts k tokens through the block, checks [fed, drafts] in
    // one step_rows window and commits the accepted prefix. k is chosen per cycle from the measured window and block costs and
    // an EMA of each draft position's acceptance.
    bool spec_ready() const override { return spec_.on; }
    int decode_spec(int32_t fed, int pos, int max_out, const SpecPick& pick, int32_t* out) override;
    void prompt_end(int end) override { if (spec_.dflash) gpu_->df_prefill_from(end - 2048 - 16); }
    void prompt_ahead(const int32_t* tokens, int n, int from) override { gpu_->prompt_ahead(tokens, n, from); }
    std::string spec_stats() const override;

    // The verbose log (serve.hpp): -vv adds a line per speculation cycle; the start-up block lists what open() decided and measured.
    void set_verbose(int level) override { verbose_ = level; }
    std::vector<std::string> startup_report() const override;
    std::vector<MemUse> memory_report() const override;

    const Gpu& gpu() const { return *gpu_; }
    const std::string& device_name() const { return device_; }

    // Tokens per Gpu::prefill() call: the engine's own batched chunk (Gpu::set_prefill, default 1024 —
    // about half a second of prompt at ~2,000 tok/s, so the server still looks after the client in time).

private:
    GpuBackend() = default;
    void step(int32_t token, int pos, bool head);  // throws std::runtime_error when a launch fails

    std::unique_ptr<model::Model> model_;
    std::unique_ptr<Gpu> gpu_;
    float* logits_ = nullptr;  // pinned, n_vocab floats
    std::string device_;
    std::string kv_note_;  // the K/V format and why (describe())
    std::string kv_why_;   // the same as lines for -v: what each format needed against the budget
    int verbose_ = 0;
    uint64_t free_at_open_ = 0;      // device bytes free before the weights went up
    uint64_t scratch_bytes_ = 0;     // measured: the prefill and decode scratch (reserve_scratch)
    uint64_t mtp_bytes_ = 0;         // measured: the MTP block
    struct Spec {
        bool on = false;            // some speculation is on: windows are calibrated and decode_spec runs
        bool mtp = false;           // the block is loaded
        bool ngram = false;         // drafts from the slot's tape
        bool dflash = false;        // the DFlash2 drafter is loaded
        bool live = false;          // the next call may continue the run: nothing else touched the state since
        bool df_inflight = false;   // async DFlash2 draft pre-launched at end of previous decode_spec
        int32_t df_inflight_tok = -1;
        int df_inflight_pos = -1;
        int df_inflight_slot = -1;
        void invalidate() {
            live = false;
            df_inflight = false;
        }
        int next_pos = -1;          // where that call must be
        int32_t c = -1;             // ... and the token it must feed (what the last call returned last)
        int base = 0;               // the block's position 0 among the model's positions
        int R = 0;                  // rows of the last window the block has not read with their next token
        std::vector<int32_t> prev;  // the last window's tokens
        double acc[16] = {};        // acceptance of draft j given the earlier ones, an EMA
        double t_win[9] = {};       // ms of a window of T rows and its commit, measured at load
        double t_plain = 0;         // ms of a plain row with write-back
        double s_row = 1, s_win = 1;  // measured / calibrated ms of a plain row and of a cycle (the calibration is at position 0): EMAs
        int since_probe = 0;        // plain rows since the last drafting cycle
        double t_chain = 0;         // ms of one chained draft through the block
        bool calibrated = false;
        int kmax = 4;
        double min_p = -1;          // q4e: a draft joins while p >= min_p under the block (LIMBO_SPEC_MIN_P, 0.5; 0 = the cost model)
        // ngram: acceptance of draft j by match class (ngram::Draft::cls), the cost scale of its windows, cycles since a draft was last tried
        double acc_ng[ngram::kClasses][8] = {};
        double s_ngw = 1;
        // qwen4exp: what a window of T rows really costs, learned per T from the passes themselves. The load-time
        // calibration runs one repeated token, so its rows all route alike and the lane's share -- every new row brings
        // experts of its own -- never shows: it reads flat where a real window climbs ~12 ms a row (54/67/80/92 ms for 2-5).
        double qw[9] = {};
        int qn[9] = {};
        double q_chain = 0;   // ms of one draft of the block, learned
        int since_probe_ng = 0;
        int ng_max = 7;
        long ng_cycles = 0, ng_drafted = 0, ng_accepted = 0;
        // LSP-02: the wide suffix horizon (docs/donors/seppia.md §2.4). The horizon is the AIMD window over the tokens a
        // wide proposal may ask for: it starts at wide_init_, grows while wide cycles keep at least 75% and halves when
        // one keeps under 50%, clamped to [wide_min_, wide_max_]. A slot resets it (wide_live = false: the next continuing
        // cycle re-seeds at wide_init_); a tape gap makes the cycle decline. It runs greedy-only, single-request, and only
        // when a corpus is loaded -- the corpus lookup is its source.
        int wide_horizon = 0;       // the current window in tokens (0: no wide cycle has run since the last reset)
        bool wide_live = true;      // false after a slot reset: the next continuing cycle re-seeds
        int wide_init_ = 16, wide_min_ = 8, wide_max_ = 127;
    long wide_cycles = 0, wide_drafted = 0, wide_accepted = 0;
    int wide_up = 0, wide_down = 0;  // since the last spec_stats(): rounds that grew / shrank the horizon
    // LSP-03: the portfolio's strong-match bypass and tail extension (docs/donors/seppia.md §2.5). ext_gate_ is the rate
    // the extended window must beat the base neural one by (1.015 = 1.5%); ext_max_ is the longest suffix tail (0..4,
    // 0 = extension off). bypass_min_ is the in-tape match length that overrides the price model outright. The counters
    // count rounds since the last spec_stats(); the ring holds the last kRoundRing rounds for the calibration dump.
    double ext_gate_ = 1.015;
    int ext_max_ = 4;
    int bypass_min_ = 7;
    long portfolio_rounds = 0;  // priced rounds (a round that reached source selection)
    long bypass_fires = 0;      // strong-match bypass fired
    long ext_evals = 0;         // tail extension evaluated (the gate was checked)
    long ext_fires = 0;         // tail extension committed (the gate passed)
    static constexpr int kRoundRing = 256;
    struct RoundRecord {
        int src = 0;            // 0 Plain, 1 Mtp, 2 Ngram, 3 Dflash, 4 Wide, 5 Extend
        int k = 0;              // drafts proposed
        int kept = 0;           // drafts accepted
        int match = 0;          // suffix match length (0 for a neural-only round)
        int cls = 0;            // ngram match class
        float conf[4] = {};     // the drafter's confidences (DFlash rounds)
        double ev_model = 0;    // what the price model predicted for kept tokens
        double cost_model = 0;  // what the price model predicted for the round's ms
        double ms_actual = 0;   // the round's wall-clock ms
    };
    RoundRecord rounds[kRoundRing];
    int round_n = 0;  // the ring's write index (wraps at kRoundRing)
        // dflash: acceptance of draft j given the earlier ones, the draft pass's ms (measured at load), the cost scale of its cycles, cycles since it was last tried
        double acc_df[8] = {};
        double acc_dc[8][4];       // the same by the drafter's confidence in the draft (bucket edges 0.5 / 0.8 / 0.95)
        // DSpark (--spec dspark): the same acceptance as a CALIBRATED continuous function of the draft's own confidence,
        // p_i = sigmoid(a * conf_i + b), with (a, b) fitted online from the observed keep/drop pairs. The bucket table above
        // is the same idea discretised into four fixed cells whose edges were chosen by hand; this is the continuous form
        // that converges to whatever this drafter's confidences actually mean.
        bool dspark = false;
        double dsp_a = 1.0, dsp_b = 0.0;   // a = 1, b = 0 starts at p = conf, which is already better than a fixed table
        long dsp_n = 0;
        int fixed_k = 0;
        double t_df = 0;
        double s_dfw = 1;
        int since_probe_df = 0;
        double batch_rate = 0;     // tokens a batched pass has been giving, per the cost of a pass of one row: an EMA
        long df_cycles = 0, df_drafted = 0, df_accepted = 0;
        int since_probe_bm = 0;    // batched passes since the block last drafted
        long runs = 0, cycles = 0, drafted = 0, accepted = 0, tokens = 0, plain = 0;  // since the last spec_stats()
    };
    mutable Spec spec_;
    int cur_slot_ = 0;
    // The block's guesses for a slot's next batched row, made right after the pass that read the one before.
    struct BlockSlot {
        int next_pos = -1, base = 0, n = 0;
        int32_t c = -1;       // the token those guesses follow
        int32_t tok[7] = {};
    };
    std::vector<BlockSlot> block_;
    bool block_draft(Row* rows, int m, const int32_t* tok, const int* len, const int* keep, const bool* skip, int share, double beta);
    // LSP-02: the wide suffix cycle (docs/donors/seppia.md §2.4). wide_propose looks the corpus up on the tape's last
    // tokens; wide_verify checks its drafts in chunks of at most 8 rows through the same window/commit the ngram window
    // uses and returns the accepted prefix plus the model's own next token. Under greedy the check is the plain loop's
    // (argmax equivalence); under sampling each row goes through pick.row (Sampler::sample_draft), which is distributed
    // as sample()'s per row, so the cycle is exact for the same reason the linear window is. Both run single-request
    // and decline to Plain when anything is off.
    int wide_propose(int want, int32_t* out);
    // The window calls are the model's own: rung 1's step_rows or qwen4exp's q4e_step_rows (the donor targets the Qwen4-exp
    // class), so the chunked check is exact on both. The caller passes decode_spec's win / cmt / fetch / choose
    // dispatchers: fetch(T) reads the checked rows' tokens (greedy: argmax; sampling: the rows' logits), choose(row,
    // draft, kept) returns the row's token and says whether the draft is kept.
    bool wide_verify(int32_t fed, int pos, const int32_t* drafts, int kwide, int* kept, int32_t* next,
                     const std::function<bool(const int32_t*, int, int, bool)>& win,
                     const std::function<bool(int)>& cmt,
                     const std::function<void(int)>& fetch,
                     const std::function<int32_t(int, int32_t, bool*)>& choose,
                     const std::function<bool(int32_t)>& stop);
    void wide_learn(int kwide, int kept);  // the AIMD step: >= 75% doubles, < 50% halves, clamped to [wide_min_, wide_max_]
    // LSP-03: the suffix portfolio's two pure rules, extracted from decode_spec so they are testable without a GPU.
    // portfolio_bypass: the donor's strong-match bypass (§2.5 rule 2) -- a tape match of at least bypass_min tokens, or a
    // corpus match of at least 8 with a candidate, overrides the price model. ext_rate_ok: the tail-extension gate (§2.5
    // rule 4) -- the extended window's rate must beat the base neural rate by at least ext_gate.
    static bool portfolio_bypass(int tape_match, int corpus_match, int corpus_candidates, int bypass_min);
    static bool ext_rate_ok(double base_rate, double ext_rate, double gate);
    // The donor's constant probability ladder for a corpus match (docs/donors/seppia.md §2.5 rule 3): unanimous with at
    // least 3 ties -> 0.95, unanimous with at least 2 -> 0.90, match length >= 14 -> 0.88, else 0. A starting hypothesis,
    // not a transferable number: the EMAs move once the tail actually runs.
    static double ext_match_prob(int match, int ties, int support);
    // LSP-03: the calibration dump (LIMBO_SPEC_RING=path): one line per priced round, the last kRoundRing of them, for
    // offline calibration of the acceptance ladder and the price model. Returns false when the file cannot be written.
    bool dump_rounds(const std::string& path) const;
    void dump_rounds_at_exit();  // the exit hook the env variable installs
    std::vector<float> rows_logits_;  // a sampling pick's rows (read_logits_rows: T x n_vocab)
    void spec_calibrate();
    double df_acc(int j, float conf) const;                  // what draft j of the drafter is worth at its confidence
    void df_learn(int k, int got, const float* conf);        // k of its drafts were checked, the first `got` kept
    std::string acc_note(int from, int to) const;  // "0.81/0.62/0.40": the acceptance EMAs of draft positions from..to
    bool load_mtp();
    std::string draft_dir_;  // the DFlash2 checkpoint
    uint64_t df_bytes_ = 0;  // measured: the drafter (weights, scratch, stages, the first slot's context)
    std::string df_note_;    // why it is not loaded, when asked for
    static uint64_t mtp_bytes_estimate(const model::Model& m, int n_ctx);
    int n_ctx_ = 0;
    uint64_t reserve_ = 384ull << 20;
    ngram::Slots ng_;  // one index per slot: the slot's whole tape (every token it has read)
    int ng_n_ = kDefaultNgramN;
    const limbo::suffix::Corpus* corpus_ = nullptr;  // the read-only token corpus for speculation (LSP-01); borrowed, the caller owns it
    static uint64_t rows_bytes_estimate(const model::Model& m, int n_ctx, bool batched);
};

// limbo::cuda::InkGpu as a serve::Backend (`limbo_serve_gpu` on an inkling2_loop file).
//
// The whole 36-visit pass runs per token on the device; the adapter adds the host side the server
// needs: one reused pinned logits buffer (forward), or the device argmax at temperature 0
// (forward_greedy: one int over PCIe instead of 800 KB of logits), and prompt tokens run with no
// output head. InkGpu is one conversation on one stream: one InkBackend per process, no extra
// slots, no snapshot slots, no pool — the server's tape falls back to reset-and-re-read on a
// diverging prompt, which is exact.
class InkBackend final : public serve::Backend {
public:
    // Opens the model and uploads it to VRAM. nullptr and *err when the file does not open as an
    // inkling2_loop pass, the card has less than min_free_bytes free, or a CUDA call fails.
    // n_ctx <= 0 fits the context to the card (InkGpu::open), keeping reserve_bytes free.
    // draft_model: Inkling-2's DSpark drafter (dspark-Inkling-2-Mini-*.gguf); speculative decoding then drafts up to
    // draft_model: Inkling-2's DSpark drafter (dspark-Inkling-2-Mini-*.gguf); speculative decoding then drafts up to
    // draft_k tokens a cycle and checks them in one exact pass (src/cuda/ink_draft.cu). Its device memory is kept
    // free before the context is fitted.
    // loopcd_omega: the LoopCD-Hidden hidden-state guidance, in [0..kLoopcdOmegaMax]; 0 (the default) is off.
    // When 0 is not the value, the guided output may be refused: capture (the captured features the draft reads)
    // is refused while LoopCD is on, so a draft model is refused together with it.
    static std::unique_ptr<InkBackend> open(const std::vector<std::string>& shards, int n_ctx,
                                            uint64_t min_free_bytes, std::string* err,
                                            uint64_t reserve_bytes = 0, const std::string& draft_model = {},
                                            int draft_k = 3, bool kv_q8 = false,
                                            float loopcd_omega = 0.0f, int loopcd_ref_iter = 1);
    ~InkBackend() override;

    int n_vocab() const override;
    int n_ctx() const override;
    void reset() override;
    const float* forward(int32_t token, int pos) override;
    const float* forward(int32_t token, int pos, bool want_logits) override;
    int32_t forward_greedy(int32_t token, int pos) override;  // throws std::runtime_error when a launch fails
    // The prompt in InkGpu::prefill_rows pieces (the int8 tensor-core pass, grouped experts).
    void prefill(const int32_t* tokens, int n, int pos0) override;
    int prefill_chunk() const override { return 512; }
    void sync() override;
    std::string describe() const override;
    uint64_t vram_free() const override;
    bool spec_ready() const override;
    int decode_spec(int32_t fed, int pos, int max_out, const SpecPick& pick, int32_t* out) override;
    std::string spec_stats() const override;

private:
    InkBackend();
    struct St;
    std::unique_ptr<St> st_;
};

}  // namespace limbo::cuda
