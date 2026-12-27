// Copyright (c) 2026 ITERFORM. SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-ITERFORM-Commercial
// src/serve.cpp — the OpenAI-compatible service (see include/limbo/serve.hpp).
#include "limbo/serve.hpp"
#include "limbo/hf.hpp"
#include "limbo/profile.hpp"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <climits>
#include <cmath>
#include <coroutine>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <system_error>
#include <cstring>
#include <strings.h>
#include <ctime>
#include <deque>
#include <filesystem>
#include <memory>
#include <unistd.h>
#ifdef __linux__
#include <sched.h>
#include <sys/resource.h>
#endif
#include <optional>
#include <random>
#include <thread>

#include "limbo/gguf.hpp"
#include "limbo/suffix.hpp"
#include "limbo/vision.hpp"
#include "limbo/vlog.hpp"
#include "limbo/vocab.hpp"

namespace limbo::serve {

using jinja::Value;

namespace {

double now_s() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

#ifdef __linux__
// Best-effort Linux low-latency scheduling:
//  1) apply_linux_nice(): called before backend open so main + worker pools share the best allowed negative
//     nice (e.g. -11 under ulimit -e 31, down to -15 under root/CAP_SYS_NICE) under SCHED_OTHER — beating
//     background desktop jobs without SCHED_RR -> SCHED_OTHER spin-wait priority inversion.
//  2) apply_linux_main_rt(): opt-in via LIMBO_RT=rr (not default: when the main thread busy-spins in
//     q4e_bell_wait / cpu_lane_pool::wait for SCHED_OTHER workers, SCHED_RR causes priority inversion).
// Opt-out: LIMBO_RT=off.
int apply_linux_nice() {
    if (const char* env = std::getenv("LIMBO_RT")) {
        if (std::strcmp(env, "0") == 0 || std::strcmp(env, "off") == 0 || std::strcmp(env, "false") == 0) return 0;
    }
    int target = -10;
    struct rlimit rl {};
    if (getrlimit(RLIMIT_NICE, &rl) == 0) {
        if (geteuid() == 0) target = -15;
        else if (rl.rlim_cur > 20) target = std::max(-15, 20 - int(rl.rlim_cur));
        else target = 0;
    }
    if (target < 0) (void)setpriority(PRIO_PROCESS, 0, target);
    return getpriority(PRIO_PROCESS, 0);
}

int apply_linux_main_rt() {
    const char* env = std::getenv("LIMBO_RT");
    if (!env || std::strcmp(env, "rr") != 0) return 0;
    struct rlimit rl {};
    int max_rt = 0;
    if (geteuid() == 0) max_rt = 10;
    else if (getrlimit(RLIMIT_RTPRIO, &rl) == 0 && rl.rlim_cur >= 1) max_rt = int(std::min<rlim_t>(rl.rlim_cur, 10));
    if (max_rt < 1) return 0;
    struct sched_param sp {};
    sp.sched_priority = max_rt;
#ifdef SCHED_RESET_ON_FORK
    if (sched_setscheduler(0, SCHED_RR | SCHED_RESET_ON_FORK, &sp) == 0) return max_rt;
#endif
    if (sched_setscheduler(0, SCHED_RR, &sp) == 0) return max_rt;
    return 0;
}
#endif

// The repo root, found from this executable's own path: the server lives at <root>/build/bin/tools/,
// so the root is three levels up. Empty when the path cannot be resolved (a relocated binary), which
// makes the introlevel path degrade to the safe-defaults settle instead of guessing.
std::string repo_root() {
    char buf[4096];
    const ssize_t n = readlink("/proc/self/exe", buf, sizeof(buf) - 1);
    if (n <= 0) return {};
    buf[n] = '\0';
    std::filesystem::path p(buf);
    // <root>/build/bin/tools/<exe> -> the exe's dir is <root>/build/bin/tools, so up 4 = <root>
    for (int i = 0; i < 4 && p.has_parent_path(); ++i) p = p.parent_path();
    return p.string();
}

// POSIX single-quote escaping for shell commands.
std::string shell_quote(const std::string& s) {
    std::string out = "'";
    for (char c : s) {
        if (c == '\'') out += "'\\''";
        else out += c;
    }
    out += "'";
    return out;
}

// Run the fitting sweep (bench/specbench/specbench.py) in managed mode against the resolved model and
// install the winner as a settled profile (--full-sweep --emit-profile --install-profile). Returns true
// when the sweep ran to completion (the caller then reloads whatever it installed). Every failure (no
// python3, no specbench, no gguf_info, GPU busy, a sweep that produced no correct winner) returns false
// so the caller settles safe defaults instead — the introlevel path must never be the reason a boot
// fails. A skip is never silent: the operator (or the next boot) must be able to see WHY the sweep did
// not run, or a missing piece rots unseen (gguf_info did exactly that until 2026-12-25).
bool introlevel_settle(const std::string& root, const std::string& model, const std::string& prog,
                       const std::string& corpus, std::string_view arch, int64_t n_embd, int64_t n_vocab,
                       bool allow_full_sweep) {
    if (root.empty()) {
        std::fprintf(stderr, "%s: cannot locate the repo root from the executable; skipping autofit\n", prog.c_str());
        return false;
    }
    if (model.empty() || !model.ends_with(".gguf")) {
        std::fprintf(stderr, "%s: autofit requires a resolved .gguf model file; skipping\n", prog.c_str());
        return false;
    }
    // Run the full measurement sweep on first boot when no profile exists (disable with LIMBO_INTROLEVEL_SWEEP=0
    // or --no-introlevel); falls back cleanly to instant hw_autofit if specbench/gguf_info is absent or fails.
    const char* sweep_env = std::getenv("LIMBO_INTROLEVEL_SWEEP");
    const bool want_sweep = allow_full_sweep && !(sweep_env && std::string_view(sweep_env) == "0");
    if (want_sweep) {
        const std::filesystem::path specbench = std::filesystem::path(root) / "bench" / "specbench" / "specbench.py";
        const std::filesystem::path gguf_info = std::filesystem::path(root) / "build" / "bin" / "tools" / "gguf_info";
        if (std::filesystem::exists(specbench) && std::filesystem::exists(gguf_info)) {
            std::string cmd = "python3 " + shell_quote(specbench.string()) +
                " --launch --model " + shell_quote(model) +
                " --server " + shell_quote((std::filesystem::path(root) / "build" / "bin" / "tools" / prog).string()) +
                " --full-sweep --emit-profile --install-profile --profile tools --port 8090";
            if (!corpus.empty()) cmd += " --corpus " + shell_quote(corpus);
            std::printf("%s: no profile matched — running first-boot introlevel fitting sweep (LIMBO_INTROLEVEL_SWEEP=0 for instant hw_autofit) ...\n", prog.c_str());
            std::fflush(stdout);
            const int rc = std::system(cmd.c_str());
            if (rc == 0) return true;
            std::fprintf(stderr, "%s: full fitting sweep failed (exit %d); falling back to instant hw_autofit\n", prog.c_str(), rc);
        }
    }
    const std::filesystem::path autofit = std::filesystem::path(root) / "bench" / "specbench" / "hw_autofit.py";
    if (!std::filesystem::exists(autofit)) {
        std::fprintf(stderr, "%s: instant autofit needs %s, which is missing; skipping\n", prog.c_str(), autofit.c_str());
        return false;
    }
    std::string cmd = "python3 " + shell_quote(autofit.string()) +
        " --model " + shell_quote(model) +
        " --arch " + shell_quote(std::string(arch)) +
        " --n-embd " + std::to_string(n_embd) +
        " --n-vocab " + std::to_string(n_vocab) +
        " --install-profile";
    if (!corpus.empty()) cmd += " --corpus " + shell_quote(corpus);
    const int rc = std::system(cmd.c_str());
    if (rc != 0) {
        std::fprintf(stderr, "%s: hw_autofit failed (exit %d); continuing on auto defaults\n", prog.c_str(), rc);
        return false;
    }
    return true;
}

// ---- first-install corpus provisioning ----------------------------------------
// The wide speculation tape needs a token corpus. A flagless `limbo -hf <model>` owes the operator a
// decision, not a flag list: 1. a corpus beside the resolved model file — load it; 2. source text beside
// the model (LIMBO_CORPUS_SRC, or a *-corpus-src* entry next to the model) — form one there and now with
// the model's own tokenizer; 3. neither — say it once and boot without the tape. Provisioning never fails
// a boot: it decides, then flies. The corpus lives beside the LLM file and nowhere else: no hardcoded
// model directory, no search path — the resolved file's directory is the one and only home.

// The corpus belongs to this model iff it is fully valid AND provably built for its tokenizer: a v2
// corpus must carry the model's fingerprint exactly; a v1 corpus predates fingerprints and is held to
// the range check alone (every token id legal for this model's vocab). Sets *why to the reason it does
// not belong, for the log. This is the one gate every path passes — discovery, formation, flag, profile.
bool corpus_matches(const std::string& path, uint64_t fp, int64_t n_vocab, std::string* why,
                    int* out_version = nullptr) {
    std::string cerr;
    std::unique_ptr<limbo::suffix::Corpus> cor(limbo::suffix::Corpus::open(path, &cerr));
    if (!cor) { *why = cerr; return false; }
    if (cor->meta().version >= 2) {
        if (fp == 0) { *why = path + ": the model's tokenizer could not be read, so a v2 corpus cannot be verified"; return false; }
        if (cor->meta().tok_fp != fp) { *why = path + ": built for a different tokenizer"; return false; }
    }
    std::string rerr;
    if (!cor->in_vocab(n_vocab, &rerr)) { *why = rerr; return false; }
    if (out_version) *out_version = (int)cor->meta().version;
    return true;
}

// 1. Discovery: any corpus file beside the resolved model whose name says corpus and which provably
// belongs to this model (corpus_matches). Within the directory the scan is lexicographic, so the choice
// is deterministic. A candidate that does not belong is skipped with one line — never silently.
std::string corpus_find(const std::string& model_path, uint64_t fp, int64_t n_vocab, const std::string& prog) {
    std::error_code ec;
    const std::filesystem::path dir = std::filesystem::path(model_path).parent_path();
    if (dir.empty() || !std::filesystem::is_directory(dir, ec)) return {};
    std::vector<std::filesystem::path> cands;
    for (const auto& e : std::filesystem::directory_iterator(dir, ec)) {
        if (!e.is_regular_file()) continue;
        std::string low = e.path().filename().string();
        for (auto& c : low) c = (char)std::tolower((unsigned char)c);
        if (low.ends_with(".bin") && low.find("corpus") != std::string::npos) cands.push_back(e.path());
    }
    std::sort(cands.begin(), cands.end());
    for (const auto& c : cands) {
        std::string why;
        if (corpus_matches(c.string(), fp, n_vocab, &why)) return c.string();
        std::fprintf(stderr, "%s: the corpus %s is not this model's (%s); not using it\n",
                     prog.c_str(), c.string().c_str(), why.c_str());
    }
    return {};
}

// 2. Formation: build the model's corpus from source text, beside the model, now. The output name follows
// the same rule discovery uses, so the next boot finds it without any recipe: create once, load forever.
std::string corpus_form(const std::string& root, const std::string& model_path, const std::string& prog,
                        uint64_t fp, int64_t n_vocab) {
    if (root.empty()) {
        std::fprintf(stderr, "%s: no corpus and no repo root to locate the corpus builder; wide speculation off\n",
                     prog.c_str());
        return {};
    }
    const std::filesystem::path builder = std::filesystem::path(root) / "build" / "bin" / "tools" / "limbo_suffix_build";
    if (!std::filesystem::exists(builder)) {
        std::fprintf(stderr, "%s: no corpus beside the model; forming one needs build/bin/tools/limbo_suffix_build (make tools) — wide speculation off\n",
                     prog.c_str());
        return {};
    }
    if (!model_path.ends_with(".gguf")) return {};  // the builder tokenizes with the model's own tokenizer
    const std::filesystem::path dir = std::filesystem::path(model_path).parent_path();
    if (dir.empty()) return {};
    // Idempotent: the sweep's probes provision too (they run the same boot path), so the corpus may
    // already exist by the time the serve gets here. There and provably this model's? Use it, do not rebuild.
    const std::string out = (dir / (std::filesystem::path(model_path).stem().string() + "-limbo-corpus.bin")).string();
    if (std::filesystem::exists(out)) {
        std::string why;
        if (corpus_matches(out, fp, n_vocab, &why)) {
            std::fprintf(stderr, "%s: corpus already beside the model: %s (wide speculation on)\n",
                         prog.c_str(), out.c_str());
            return out;
        }
        std::fprintf(stderr, "%s: the corpus %s beside the model is not this model's (%s); rebuilding it\n",
                     prog.c_str(), out.c_str(), why.c_str());
    }
    // Source text: an explicit override wins; else anything beside the model that names itself the source.
    std::string src;
    std::error_code ec;
    if (const char* e = std::getenv("LIMBO_CORPUS_SRC"); e && *e) src = e;
    if (src.empty()) {
        std::vector<std::filesystem::path> cands;
        for (const auto& x : std::filesystem::directory_iterator(dir, ec)) {
            std::string low = x.path().filename().string();
            for (auto& c : low) c = (char)std::tolower((unsigned char)c);
            if (low.find("corpus-src") != std::string::npos) cands.push_back(x.path());
        }
        std::sort(cands.begin(), cands.end());
        if (!cands.empty()) src = cands.front().string();
    }
    if (src.empty()) {
        // Default source corpus: repo's own bench/prompts directory so bare `limbo -hf ...` always auto-provisions.
        const std::filesystem::path fallback_prompts = std::filesystem::path(root) / "bench" / "prompts";
        if (std::filesystem::is_directory(fallback_prompts, ec)) {
            src = fallback_prompts.string();
        }
    }
    if (src.empty()) {
        std::fprintf(stderr, "%s: no corpus beside the model and no source text for one (set LIMBO_CORPUS_SRC, or put a *-corpus-src* file or dir beside the model); wide speculation off\n",
                     prog.c_str());
        return {};
    }
    const std::string cmd = shell_quote(builder.string()) + " --model " + shell_quote(model_path) +
        " --depth 16 --out " + shell_quote(out) + " " + shell_quote(src);
    std::printf("%s: Please stand by while forming the corpus %s from %s (depth 16) ...\n",
                prog.c_str(), out.c_str(), src.c_str());
    std::fflush(stdout);
    const int rc = std::system(cmd.c_str());
    if (rc != 0) {
        std::fprintf(stderr, "%s: the corpus build failed (exit %d); wide speculation off\n", prog.c_str(), rc);
        return {};
    }
    std::printf("%s: corpus formed. Fasten your seatbelts — dream on!\n", prog.c_str());
    std::fflush(stdout);
    return out;
}

uint64_t splitmix(uint64_t& x) {
    x += 0x9E3779B97F4A7C15ull;
    uint64_t z = x;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}
uint64_t rotl(uint64_t v, int k) { return (v << k) | (v >> (64 - k)); }

// Holds back text that could still become a stop sequence; releases the rest.
class StopMatcher {
public:
    explicit StopMatcher(std::vector<std::string> stops) : stops_(std::move(stops)) {}

    std::string push(std::string_view t, bool* hit) {
        pend_.append(t);
        size_t first = std::string::npos;
        for (const std::string& s : stops_) {
            const size_t k = pend_.find(s);
            if (k != std::string::npos && k < first) first = k;
        }
        if (first != std::string::npos) {
            std::string out = pend_.substr(0, first);
            pend_.clear();
            *hit = true;
            return out;
        }
        size_t hold = 0;
        for (const std::string& s : stops_) {
            for (size_t k = std::min(s.size() - 1, pend_.size()); k > hold; --k) {
                if (pend_.compare(pend_.size() - k, k, s, 0, k) == 0) {
                    hold = k;
                    break;
                }
            }
        }
        std::string out = pend_.substr(0, pend_.size() - hold);
        pend_.erase(0, pend_.size() - hold);
        return out;
    }
    std::string flush() {
        std::string out;
        out.swap(pend_);
        return out;
    }

private:
    std::vector<std::string> stops_;
    std::string pend_;
};

std::string sse(const Value& v) { return "data: " + jinja::json_compact(v) + "\n\n"; }

bool as_number(const Value* v, double* out) {
    if (!v) return false;
    if (v->is_int()) *out = double(v->i());
    else if (v->is_float()) *out = v->d();
    else return false;
    return true;
}

}  // namespace

// ---- Backend defaults -----------------------------------------------------------------------------

const float* Backend::forward(int32_t token, int pos, bool want_logits) {
    const float* l = forward(token, pos);
    return want_logits ? l : nullptr;
}

bool Backend::forward_batch(Row* rows, int n) {
    const size_t nv = size_t(n_vocab());
    for (int i = 0; i < n; ++i)
        if (rows[i].want_logits) {
            batch_store_.resize(size_t(n) * nv);
            break;
        }
    for (int i = 0; i < n; ++i) {
        Row& r = rows[i];
        if (!select_slot(r.slot)) return false;
        if (!r.want_logits) {
            r.greedy = forward_greedy(r.token, r.pos);
        } else {
            const float* l = forward(r.token, r.pos);
            std::copy(l, l + nv, batch_store_.data() + size_t(i) * nv);
            r.logits = batch_store_.data() + size_t(i) * nv;
        }
    }
    return true;
}

int32_t Backend::forward_greedy(int32_t token, int pos) { return Sampler::argmax(forward(token, pos), n_vocab()); }

void Backend::prefill(const int32_t* tokens, int n, int pos0) {
    for (int i = 0; i < n; ++i) forward(tokens[i], pos0 + i, false);
}

void Backend::prefill_runs(const batch::PrefillRun* runs, int n_runs) {
    for (int k = 0; k < n_runs; ++k) {
        if (!select_slot(runs[k].slot)) throw std::runtime_error("prefill_runs: cannot select slot");
        prefill(runs[k].tokens, runs[k].n, runs[k].pos0);
    }
}

int Backend::decode_spec(int32_t fed, int pos, int, const SpecPick& pick, int32_t* out) {
    if (pick.greedy) {
        out[0] = forward_greedy(fed, pos);
    } else {
        bool kept = false;
        out[0] = pick.row(forward(fed, pos, true), -1, &kept);
    }
    return 1;
}

// ---- Sampler --------------------------------------------------------------------------------------

int32_t Sampler::argmax(const float* lg, int n) { return vocab::argmax(lg, n); }

Sampler::Sampler(const SamplerParams& p, uint64_t fallback_seed) : p_(p) {
    uint64_t x = p.has_seed ? p.seed : fallback_seed;
    for (uint64_t& s : s_) s = splitmix(x);
}

uint64_t Sampler::next() {
    const uint64_t result = rotl(s_[1] * 5, 7) * 9;
    const uint64_t t = s_[1] << 17;
    s_[2] ^= s_[0];
    s_[3] ^= s_[1];
    s_[1] ^= s_[2];
    s_[0] ^= s_[3];
    s_[2] ^= t;
    s_[3] = rotl(s_[3], 45);
    return result;
}

double Sampler::uniform() { return double(next() >> 11) * (1.0 / 9007199254740992.0); }

void Sampler::configure_guards(const Guards& g) {
    guards_ = g;
    in_think_ = g.in_think;
    force_end_think_ = false;
    at_boundary_ = false;
    think_tokens_ = 0;
    orbit_score_ = 0.0;
    low_novelty_streak_ = 0;
    orbit_nudges_ = 0;
    dry_hits_ = 0;
}

bool Sampler::is_exempt(int32_t id) const {
    if (id < 0) return false;
    if (id == guards_.think_end_id || id == guards_.think_start_id) return true;
    if (guards_.token_flags && id < guards_.token_flags_n) return (guards_.token_flags[id] & kFlagExempt) != 0;
    return false;
}

bool Sampler::is_boundary(int32_t id) const {
    if (id < 0) return false;
    if (guards_.token_flags && id < guards_.token_flags_n) return (guards_.token_flags[id] & kFlagBoundary) != 0;
    return false;
}

float Sampler::compute_think_nudge() const {
    if (!in_think_ || guards_.think_end_id < 0) return 0.0f;
    if (force_end_think_ || (p_.think_hard_budget > 0 && think_tokens_ >= p_.think_hard_budget)) return 100.0f;
    if (!at_boundary_) return 0.0f;
    float nudge = 0.0f;
    if (p_.think_soft_budget > 0 && think_tokens_ >= p_.think_soft_budget) {
        const int over = think_tokens_ - p_.think_soft_budget;
        nudge = std::max(nudge, std::min(14.0f, 1.5f + float(over) * 0.015f));
    }
    if (p_.think_orbit_guard) {
        if (low_novelty_streak_ >= 4)
            nudge = std::max(nudge, std::min(14.0f, 2.0f + float(low_novelty_streak_ - 4) * 1.5f));
        if (orbit_score_ >= 3.0)
            nudge = std::max(nudge, std::min(14.0f, 2.0f + float(orbit_score_ - 3.0) * 2.0f));
    }
    return nudge;
}

const float* Sampler::apply_penalties(const float* lg, int n) {
    if (n <= 0) return lg;
    // 1) DRY (Don't Repeat Yourself) suffix-match scan over recent generated tokens.
    dry_matches_.clear();
    const int min_len = std::max(1, p_.dry_allowed_length);
    if (p_.dry_multiplier > 0.0 && int(history_.size()) > min_len) {
        const int m = int(history_.size());
        const int start = p_.dry_penalty_last_n > 0 ? std::max(0, m - p_.dry_penalty_last_n) : 0;
        const int32_t tail = history_[size_t(m - 1)];
        for (int i = m - 2; i >= start; --i) {
            if (history_[size_t(i)] != tail) continue;
            int len = 1;
            while (len < 64 && i - len >= 0 && history_[size_t(i - len)] == history_[size_t(m - 1 - len)]) ++len;
            if (len < min_len) continue;
            const int32_t cand = history_[size_t(i + 1)];
            if (cand < 0 || cand >= n || is_exempt(cand)) continue;
            bool found = false;
            for (auto& kv : dry_matches_) {
                if (kv.first == cand) {
                    if (len > kv.second) kv.second = len;
                    found = true;
                    break;
                }
            }
            if (!found) dry_matches_.emplace_back(cand, len);
        }
        if (!dry_matches_.empty()) ++dry_hits_;
    }

    const bool do_pres = p_.presence_penalty != 0.0 && !seen_ids_.empty();
    const bool do_dry = !dry_matches_.empty();
    const float think_nudge = compute_think_nudge();
    const bool do_think = think_nudge > 0.0f && guards_.think_end_id >= 0 && guards_.think_end_id < n;
    if (!do_pres && !do_dry && !do_think) return lg;

    penalized_.assign(lg, lg + n);
    if (do_pres) {
        const float pen = float(p_.presence_penalty);
        for (int32_t id : seen_ids_)
            if (id >= 0 && id < n && !is_exempt(id)) penalized_[size_t(id)] -= pen;
    }
    if (do_dry) {
        const double base = std::max(1.0, p_.dry_base);
        for (const auto& kv : dry_matches_) {
            const double pen = std::min(50.0, p_.dry_multiplier * std::pow(base, double(kv.second - min_len)));
            penalized_[size_t(kv.first)] -= float(pen);
        }
    }
    if (do_think) {
        penalized_[size_t(guards_.think_end_id)] += think_nudge;
        ++orbit_nudges_;
    }
    return penalized_.data();
}

void Sampler::observe(int32_t tok, int n) {
    if (p_.presence_penalty != 0.0 && tok >= 0 && tok < n && !is_exempt(tok)) {
        if (seen_.size() < size_t(n)) seen_.assign(size_t(n), 0);
        if (!seen_[size_t(tok)]) {
            seen_[size_t(tok)] = 1;
            seen_ids_.push_back(tok);
        }
    }
    const bool track = p_.dry_multiplier > 0.0 || p_.think_orbit_guard || p_.think_soft_budget > 0 || p_.think_hard_budget > 0;
    if (!track || tok < 0) return;
    history_.push_back(tok);
    at_boundary_ = is_boundary(tok);
    if (guards_.think_start_id >= 0 && tok == guards_.think_start_id) {
        in_think_ = true;
        return;
    }
    if (guards_.think_end_id >= 0 && tok == guards_.think_end_id) {
        in_think_ = false;
        force_end_think_ = false;
        orbit_score_ = 0.0;
        low_novelty_streak_ = 0;
        return;
    }
    if (!in_think_) return;
    ++think_tokens_;
    orbit_score_ *= 0.996;
    // Catastrophic-loop detection only (zero distortion on healthy/deep reasoning):
    // 1) Exact 24-token verbatim span repeat inside <think> (checked every 8 tokens).
    if (p_.think_orbit_guard && (think_tokens_ % 8) == 0 && history_.size() >= 48) {
        constexpr int kSpan = 24;
        const int m = int(history_.size());
        const int start = std::max(kSpan - 1, m - 2048);
        const int32_t tail = history_[size_t(m - 1)];
        for (int i = m - 1 - kSpan; i >= start; --i) {
            if (history_[size_t(i)] != tail) continue;
            int len = 1;
            while (len < kSpan && history_[size_t(i - len)] == history_[size_t(m - 1 - len)]) ++len;
            if (len == kSpan) {
                orbit_score_ = std::min(12.0, orbit_score_ + 1.0);
                break;
            }
        }
    }
    // 2) 4-gram phrase novelty collapse: only after 2048 think tokens, every 128 tokens, check what
    // fraction of 4-grams in the last 512 tokens did NOT appear in the preceding 2048 tokens.
    // Healthy deep code/math reasoning stays ~0.55-0.92 even when reusing the same variables;
    // genuine reasoning loops collapse < 0.18 for 4+ consecutive checks (512+ looping tokens).
    if (p_.think_orbit_guard && think_tokens_ >= 2048 && (think_tokens_ % 128) == 0 && history_.size() >= 1024) {
        auto h4 = [&](size_t idx) -> uint64_t {
            uint64_t h = uint64_t(uint32_t(history_[idx - 3]));
            h = h * 11400714819323198485ULL ^ uint64_t(uint32_t(history_[idx - 2]));
            h = h * 11400714819323198485ULL ^ uint64_t(uint32_t(history_[idx - 1]));
            h = h * 11400714819323198485ULL ^ uint64_t(uint32_t(history_[idx]));
            return h;
        };
        const size_t m = history_.size();
        const size_t win = 512;
        const size_t ref_end = m - win;
        const size_t ref_beg = ref_end > 2048 ? ref_end - 2048 : 3;
        std::vector<uint64_t> ref;
        ref.reserve(ref_end - ref_beg);
        for (size_t i = std::max<size_t>(3, ref_beg); i < ref_end; ++i) ref.push_back(h4(i));
        std::sort(ref.begin(), ref.end());
        ref.erase(std::unique(ref.begin(), ref.end()), ref.end());
        int novel = 0;
        for (size_t i = ref_end; i < m; ++i)
            if (!std::binary_search(ref.begin(), ref.end(), h4(i))) ++novel;
        const double ratio = double(novel) / double(win);
        if (ratio < 0.18) ++low_novelty_streak_;
        else if (low_novelty_streak_ > 0) --low_novelty_streak_;
    }
}

int32_t Sampler::sample(const float* lg, int n) {
    lg = apply_penalties(lg, n);
    auto finish = [&](int32_t tok) {
        observe(tok, n);
        return tok;
    };
    const int best = argmax(lg, n);
    const float lmax = lg[best];
    if (p_.temperature <= 0 || n <= 1 || !std::isfinite(lmax)) return finish(best);
    const double inv_t = 1.0 / p_.temperature;
    auto weight = [&](int i) { return std::exp((double(lg[i]) - double(lmax)) * inv_t); };

    const bool truncate = p_.top_k > 0 || p_.top_p < 1.0 || p_.min_p > 0.0;
    if (!truncate) {  // an exact draw from the full softmax
        const double z = vocab::mass(lg, n, lmax, float(inv_t), &part_);
        return finish(draw(lg, n, lmax, uniform() * z, -1, 0, best));
    }

    double acc = 0;
    const size_t kept = kept_set(lg, n, lmax, &acc);
    const double u = uniform() * acc;
    double c = 0;
    for (size_t r = 0; r < kept; ++r) {
        c += weight(idx_[r]);
        if (c > u) return finish(idx_[r]);
    }
    if (kept == 0) return finish(best);
    return finish(idx_[kept - 1]);
}

int32_t Sampler::draw(const float* lg, int n, float lmax, double u, int skip, double wskip, int32_t fallback) {
    const double inv_t = 1.0 / p_.temperature;
    double c = 0;
    size_t b = 0;
    for (; b < part_.size(); ++b) {
        const double w = part_[b] - (skip >= 0 && size_t(skip / vocab::kBlock) == b ? wskip : 0);
        if (c + w > u) break;
        c += w;
    }
    for (int i = int(b) * vocab::kBlock; i < n; ++i) {
        if (i == skip) continue;
        c += std::exp((double(lg[i]) - double(lmax)) * inv_t);
        if (c > u) return i;
    }
    return fallback;
}

size_t Sampler::kept_set(const float* lg, int n, float lmax, double* total) {
    const double inv_t = 1.0 / p_.temperature;
    auto weight = [&](int i) { return std::exp((double(lg[i]) - double(lmax)) * inv_t); };
    auto better = [&](int a, int b) { return lg[a] > lg[b] || (lg[a] == lg[b] && a < b); };
    size_t universe = p_.top_k > 0 ? std::min<size_t>(size_t(p_.top_k), size_t(n)) : size_t(n);
    size_t sorted = p_.top_k > 0 ? universe : std::min<size_t>(256, size_t(n));
    // the best `sorted` ids: those within `gap` of the top, the gap widened until there are enough
    for (float gap = 8.f * float(p_.temperature);; gap *= 4) {
        const float floor = gap < 1e6f ? lmax - gap : -INFINITY;
        vocab::at_least(lg, n, floor, &idx_);
        if (idx_.size() >= sorted || floor == -INFINITY) break;
    }
    sorted = std::min(sorted, idx_.size());
    std::partial_sort(idx_.begin(), idx_.begin() + long(sorted), idx_.end(), better);
    double z = 0;
    if (p_.top_k > 0) {
        universe = sorted;
        for (size_t r = 0; r < universe; ++r) z += weight(idx_[r]);
    } else {
        z = vocab::mass(lg, n, lmax, float(inv_t), &part_);
    }
    size_t kept = 0;
    double acc = 0;
    for (size_t r = 0; r < universe; ++r) {
        if (r == sorted) {  // the cut was not reached inside the sorted prefix: sort the whole vocabulary
            vocab::at_least(lg, n, -INFINITY, &idx_);
            std::sort(idx_.begin(), idx_.end(), better);
            sorted = universe = idx_.size();
            if (r >= universe) break;
        }
        const double w = weight(idx_[r]);
        if (r > 0 && p_.min_p > 0 && w < p_.min_p) break;  // w is relative to the top token's weight (1)
        ++kept;
        acc += w;
        if (p_.top_p < 1.0 && acc / z >= p_.top_p) break;
    }
    *total = acc;
    return kept;
}

int32_t Sampler::sample_draft(const float* lg, int n, int32_t draft, bool* kept) {
    *kept = false;
    if (draft < 0 || draft >= n) return sample(lg, n);
    lg = apply_penalties(lg, n);
    auto finish = [&](int32_t tok) {
        observe(tok, n);
        return tok;
    };
    const int best = argmax(lg, n);
    const float lmax = lg[best];
    if (p_.temperature <= 0 || n <= 1 || !std::isfinite(lmax)) {
        *kept = best == draft;
        return finish(best);
    }
    const double inv_t = 1.0 / p_.temperature;
    auto weight = [&](int i) { return std::exp((double(lg[i]) - double(lmax)) * inv_t); };
    const bool truncate = p_.top_k > 0 || p_.top_p < 1.0 || p_.min_p > 0.0;
    double z = 0, wd = 0;
    size_t nk = 0;
    if (!truncate) {
        z = vocab::mass(lg, n, lmax, float(inv_t), &part_);
        wd = weight(draft);
    } else {
        nk = kept_set(lg, n, lmax, &z);
        for (size_t r = 0; r < nk; ++r)
            if (idx_[r] == draft) wd = weight(draft);
    }
    if (uniform() * z < wd) {
        *kept = true;
        return finish(draft);
    }
    // the same distribution without the draft
    const double u = uniform() * std::max(0.0, z - wd);
    if (!truncate) return finish(draw(lg, n, lmax, u, draft, wd, best != draft ? best : (draft == 0 ? 1 : 0)));
    double c = 0;
    int32_t last = -1;
    for (size_t r = 0; r < nk; ++r) {
        if (idx_[r] == draft) continue;
        last = idx_[r];
        c += weight(idx_[r]);
        if (c > u) return finish(idx_[r]);
    }
    return finish(last >= 0 ? last : best);
}

// ---- Service --------------------------------------------------------------------------------------

// One chat request from its arrival to its answer, and the coroutine that runs it. Everything happens on the serving
// thread: the coroutine hands the thread back before every piece of the prompt and at every decode step, and the
// scheduler (Service::tick) resumes it with the step done.
struct Task {
    struct promise_type {
        std::exception_ptr error;
        Task get_return_object() { return Task(std::coroutine_handle<promise_type>::from_promise(*this)); }
        std::suspend_always initial_suspend() const noexcept { return {}; }
        std::suspend_always final_suspend() const noexcept { return {}; }
        void return_void() const noexcept {}
        void unhandled_exception() noexcept { error = std::current_exception(); }
    };
    std::coroutine_handle<promise_type> h;
    Task() = default;
    explicit Task(std::coroutine_handle<promise_type> c) : h(c) {}
    Task(Task&& o) noexcept : h(std::exchange(o.h, {})) {}
    Task& operator=(Task&& o) noexcept {
        if (this != &o) {
            if (h) h.destroy();
            h = std::exchange(o.h, {});
        }
        return *this;
    }
    ~Task() {
        if (h) h.destroy();
    }
    bool done() const { return !h || h.done(); }
};

struct Job {
    http::Request rq;
    http::Conn* conn = nullptr;
    std::unique_ptr<http::Conn> own;  // serve(): the connection is the job's
    ChatRequest cr;
    Prompt pr;
    long rid = 0;
    double t_start = 0;
    int max_new = 0;
    size_t opening = 0;  // the first message boundary after position 0
    // set by admit()
    int slot = -1;
    const char* how = "only";
    size_t keep = 0, tape_before = 0;
    int restored_from = -1, adopted_from = -1;
    int reserved = 0;                  // positions the slot's pages are known to cover
    uint64_t blocked_at = ~0ull;       // freed_ when the pool had no room (retried once something is given back)
    bool wants_opening = false;        // queued only until a running request has read the opening they share
    // the scheduler
    enum class Wait : uint8_t { Turn, Prefill, Cycle, Step } wait = Wait::Turn;  // a piece of the prompt, packed prefill, speculation cycle, decode step
    bool decoding = false;
    Backend::Row row{};
    batch::PrefillRun pf_run{};
    bool failed = false;
    std::string error;
    Task task;  // last: destroyed first, its frame refers to the rest
};

namespace {

struct Suspend {  // co_await: the thread goes back to the scheduler
    Job& j;
    Job::Wait why;
    bool await_ready() const noexcept { return false; }
    void await_suspend(std::coroutine_handle<>) const noexcept { j.wait = why; }
    void await_resume() const noexcept {}
};

struct PrefillOf {  // co_await: j.pf_run is prefilled, alone or packed with other slots
    Job& j;
    bool await_ready() const noexcept { return false; }
    void await_suspend(std::coroutine_handle<>) const noexcept { j.wait = Job::Wait::Prefill; }
    int await_resume() const {
        if (j.failed) throw std::runtime_error(j.error);
        return j.pf_run.n;
    }
};

struct StepOf {  // co_await: j.row is decoded, alone or in a batch
    Job& j;
    bool await_ready() const noexcept { return false; }
    void await_suspend(std::coroutine_handle<>) const noexcept { j.wait = Job::Wait::Step; }
    const Backend::Row& await_resume() const {
        if (j.failed) throw std::runtime_error(j.error);
        return j.row;
    }
};

constexpr size_t kLongRead = 512;  // tokens still to read from here on: the read can hold up the decoders

struct RidScope {  // the log lines in this scope belong to request v
    long& r;
    RidScope(long& rid, long v) : r(rid) {
        r = v;
        vlog::set_request(v);
    }
    ~RidScope() {
        r = 0;
        vlog::set_request(0);
    }
};

}  // namespace

Service::~Service() = default;

Service::Service(Backend& backend, const tok::Tokenizer& tok, const chat::Renderer& tpl, Config cfg)
    : be_(backend), tok_(tok), tpl_(tpl), cfg_(std::move(cfg)) {
    vl_ = cfg_.log ? std::max(0, cfg_.verbose) : 0;
    be_.set_verbose(vl_);
    const tok::Vocab& v = tok_.vocab();
    auto add = [&](int32_t id) {
        if (id >= 0 && std::find(eog_.begin(), eog_.end(), id) == eog_.end()) eog_.push_back(id);
    };

    add(v.eos);
    add(v.id("<|im_end|>"));
    add(v.id("<|endoftext|>"));

    think_start_id_ = v.id("<think>");
    think_end_id_ = v.id("</think>");
    // Precompute per-vocab Sampler flags once (exempt control/EOG/think tokens; newline-ending boundary tokens).
    const size_t nv_tok = v.tokens.size();
    token_flags_.assign(nv_tok, Sampler::kFlagNone);
    for (int32_t id : eog_)
        if (id >= 0 && size_t(id) < nv_tok) token_flags_[size_t(id)] |= Sampler::kFlagExempt;
    if (think_start_id_ >= 0 && size_t(think_start_id_) < nv_tok) token_flags_[size_t(think_start_id_)] |= Sampler::kFlagExempt;
    if (think_end_id_ >= 0 && size_t(think_end_id_) < nv_tok) token_flags_[size_t(think_end_id_)] |= Sampler::kFlagExempt;
    for (size_t i = 0; i < nv_tok; ++i) {
        if (i < v.types.size() && v.types[i] == tok::kControl) {
            token_flags_[i] |= Sampler::kFlagExempt;
            continue;
        }
        const std::string_view s = v.tokens[i];
        if (s.empty()) continue;
        const bool nl_raw = s.back() == '\n';
        const bool nl_gpt2 = v.byte_level && s.size() >= 2 &&
                             static_cast<unsigned char>(s[s.size() - 2]) == 0xC4 &&
                             static_cast<unsigned char>(s[s.size() - 1]) == 0x8A;
        if (nl_raw || nl_gpt2) token_flags_[i] |= Sampler::kFlagBoundary;
    }

    // The tape: checkpoints need a backend that can snapshot, and a model that marks its messages.
    boundary_tok_ = v.id("<|im_start|>");
    tok_.encode("system", system_toks_, tok::Options{});

    // Vision (--mmproj, docs/vision.md): the projector and its LRU. Image parts survive ingestion only when the
    // backend takes image rows (the file declares ple.image_token_id), the projector opened, and the template's
    // placeholder is in the vocabulary -- otherwise every media part is stripped with an honest marker.
    if (!cfg_.mmproj.empty()) {
        std::string verr;
        // The tower (LSP-23) owns the Projector and the encode seam; the activation budget is the worst case the
        // configured image-token cap can produce (cap tokens x n_embd floats, plus the patch-embed scratch behind
        // it -- the tower clamps what it reports to this).
        vtower_ = VisionTower::open(cfg_.mmproj,
                                    uint64_t(std::max(8, cfg_.vision_max_tokens)) * uint64_t(std::max(1, be_.n_embd())) * 4u,
                                    &verr);
        if (!vtower_) {
            std::fprintf(stderr, "serve: --mmproj %s did not open: %s -- image parts will be stripped\n", cfg_.mmproj.c_str(),
                         verr.c_str());
        } else if (be_.n_embd() > 0 && vtower_->projector().hp().out_dim != be_.n_embd()) {
            // The rows below stride the projection by the model's width: a projector that ends in another width
            // cannot feed them. Refuse it here, with the two numbers, instead of per request.
            std::fprintf(stderr, "serve: --mmproj %s projects to %d floats a token, the model wants %d -- image parts will be stripped\n",
                         cfg_.mmproj.c_str(), vtower_->projector().hp().out_dim, be_.n_embd());
            vtower_.reset();
        } else {
            vtower_->set_threads(cfg_.vision_threads > 0 ? cfg_.vision_threads
                                                         : std::max(1u, std::thread::hardware_concurrency()));
            vstore_ = std::make_unique<vision::Store>(vtower_->projector().hp(), vision::Limits{});
            vstore_->set_max_tokens(std::max(8, cfg_.vision_max_tokens));
            image_pad_id_ = v.id("<|image_pad|>");
            vision_ready_ = be_.supports_image_rows() && image_pad_id_ >= 0;
            vline("vision",
                  vlog::fmt("%s: projector open (%.0f MiB), cap %d image tokens, placeholder id %d -- %s", cfg_.mmproj.c_str(),
                            double(vtower_->projector().weight_bytes()) / 1048576.0, cfg_.vision_max_tokens, image_pad_id_,
                            vision_ready_ ? "image parts are kept" : "backend has no rows recipe or the template lacks <|image_pad|>: parts are stripped"));
        }
    }

    // Slots first (a second conversation kept whole is the point), then checkpoint slots; both leave the
    // reserve free for the desktop. The numbers go in the note so the decision can be read back.
    const double mib = 1048576.0;
    char buf[480];
    be_.set_vram_reserve(uint64_t(std::max(0, cfg_.vram_reserve_mib)) << 20);
    const uint64_t slot_b = be_.slot_bytes();
    // A slot without checkpoint slots loses its tape at every new turn (the template re-renders the last
    // assistant turn), so a second slot only counts as fitting when every slot keeps kMinCk checkpoint slots beside it.
    const uint64_t snap_b = (cfg_.checkpoints > 0 && boundary_tok_ >= 0) ? be_.snapshot_bytes() : 0;
    const int kMinCk = snap_b > 0 ? std::min(cfg_.checkpoints, 2) : 0;
    int want_slots = cfg_.slots;
    if (want_slots > 1 && slot_b > 0) {
        const uint64_t free_now = be_.vram_free();
        const uint64_t reserve = uint64_t(std::max(0, cfg_.vram_reserve_mib)) << 20;
        const uint64_t budget = free_now > reserve ? free_now - reserve : 0;
        const int held = snap_b > 0 ? be_.snapshot_slots() : 0;  // taken by the backend at open: already off the free memory
        const int held_slots = std::max(1, be_.slots());         // slots already allocated by the backend at open
        int fit = std::min(want_slots, held_slots);
        while (fit < want_slots &&
               uint64_t(std::max(0, fit + 1 - held_slots)) * slot_b +
               uint64_t(std::max(0, (fit + 1) * kMinCk - held)) * snap_b <= budget) ++fit;
        want_slots = fit;
    }
    int n_slots = 1;
    if (cfg_.slots > 1) {
        const uint64_t free0 = be_.vram_free();
        n_slots = want_slots > 1 ? std::max(1, be_.set_slots(want_slots)) : 1;
        if (slot_b > 0) {
            const uint64_t free1 = be_.vram_free();
            std::snprintf(buf, sizeof buf, "slots: %d of %d asked (%.0f MiB free before, %.1f MiB per slot, %d MiB reserve, %.0f MiB free after)", n_slots,
                          cfg_.slots, double(free0) / mib, double(slot_b) / mib, cfg_.vram_reserve_mib, double(free1) / mib);
            note_ += buf;
            if (n_slots < cfg_.slots) {
                std::snprintf(buf, sizeof buf, "; running with %d: slot %d needs %.1f MiB plus %d checkpoint slots per slot (%.1f MiB each) and the %d MiB reserve, %.0f MiB were free",
                              n_slots, n_slots + 1, double(slot_b) / mib, kMinCk, double(snap_b) / mib, cfg_.vram_reserve_mib, double(free0) / mib);
                note_ += buf;
            }
            note_ += "\n";
        }
    } else if (slot_b > 0) {
        std::snprintf(buf, sizeof buf, "slots: 1 (--slots 1; a second would take %.1f MiB)\n", double(slot_b) / mib);
        note_ += buf;
    }
    slots_.resize(size_t(n_slots));
    if (const Backend::Pool pl = be_.pool(); pl.positions > 0) {
        std::snprintf(buf, sizeof buf, "pool: %d positions in %d pages of %d shared by %d slot%s\n", pl.positions, pl.total_pages, pl.page, n_slots,
                      n_slots == 1 ? "" : "s");
        note_ += buf;
    }
    if (cfg_.checkpoints > 0 && boundary_tok_ >= 0) {
        n_snaps_ = be_.set_snapshot_slots(cfg_.checkpoints);
        for (int k = n_snaps_ - 1; k >= 0; --k) free_snaps_.push_back(k);
        if (be_.snapshot_bytes() > 0) {
            std::snprintf(buf, sizeof buf, "checkpoints: %d of %d asked, %.1f MiB each (%.0f MiB free after)\n", n_snaps_, cfg_.checkpoints,
                          double(be_.snapshot_bytes()) / mib, double(be_.vram_free()) / mib);
            note_ += buf;
        }
    }
    if (vl_ >= 1) startup_block();
    else if (cfg_.log) {
        for (size_t at = 0; at < note_.size();) {
            const size_t e = note_.find('\n', at);
            std::fprintf(stderr, "serve: %.*s\n", int(e - at), note_.c_str() + at);
            at = e + 1;
        }
        if (!cfg_.api_keys.empty()) std::fprintf(stderr, "serve: API key required on every endpoint but /health (%zu configured)\n", cfg_.api_keys.size());
    }
}

// -v: what the server and the backend decided at start-up, then where the device memory went.
void Service::startup_block() {
    using vlog::bytes;
    using vlog::fmt;
    using vlog::thou;
    for (size_t at = 0; at < note_.size();) {  // "tag: text" lines of the constructor
        const size_t e = note_.find('\n', at);
        const std::string ln = note_.substr(at, e - at);
        const size_t c = ln.find(": ");
        if (c != std::string::npos) vlog::line(ln.substr(0, c) == "checkpoints" ? "ckpt" : ln.substr(0, c).c_str(), ln.substr(c + 2));
        else vlog::line("boot", ln);
        at = e + 1;
    }
    for (const std::string& ln : be_.startup_report()) {
        const size_t c = ln.find(": ");
        if (c != std::string::npos && c < 10) vlog::line(ln.substr(0, c).c_str(), ln.substr(c + 2));
        else vlog::line("boot", ln);
    }
    vlog::line("http", "POST /v1/chat/completions; GET /health /v1/models /props /slots /metrics (llama-server's llamacpp: counters); POST /slots/N?action=erase");
    vlog::line("http", cfg_.api_keys.empty() ? "no API key: every endpoint is open (--api-key KEY to require Authorization: Bearer)"
                                             : vlog::fmt("API key required (%zu configured) on every endpoint but /health", cfg_.api_keys.size()),
               0, cfg_.api_keys.empty() ? vlog::Tone::Warn : vlog::Tone::Good);
    const std::vector<Backend::MemUse> mem = be_.memory_report();
    if (mem.empty()) return;
    uint64_t sum = 0;
    size_t w = 8;
    for (const Backend::MemUse& m : mem) w = std::max(w, m.what.size());
    for (const Backend::MemUse& m : mem) {
        sum += m.bytes;
        vlog::line("vram", fmt("%-*s %12s  %s", int(w), m.what.c_str(), bytes(m.bytes).c_str(), m.note.c_str()));
    }
    const uint64_t reserve = uint64_t(std::max(0, cfg_.vram_reserve_mib)) << 20, free_b = be_.vram_free();
    vlog::line("vram", fmt("%-*s %12s  %s", int(w), "reserve", bytes(reserve).c_str(), "kept free for the desktop (--vram-reserve-mib)"));
    vlog::line("vram", fmt("%-*s %12s  %s", int(w), "free", bytes(free_b).c_str(), free_b >= reserve ? "above the reserve" : "BELOW the reserve"),
               0, free_b >= reserve ? vlog::Tone::Good : vlog::Tone::Warn);
    vlog::line("vram", fmt("%-*s %12s  %s", int(w), "total", bytes(sum + reserve + free_b).c_str(), "the sum: the card's free memory when the engine started loading"));
}

// ---- the verbose log ----------------------------------------------------------------------------------

void Service::vline(const char* tag, const std::string& text, vlog::Tone tone) const {
    if (vl_ >= 1) vlog::line(tag, text, rid_, tone);
}

const char* Service::kind_name(Kind k) { return k == Kind::Head ? "head" : k == Kind::Root ? "root" : "plain"; }

// "pool 182/412 pages, 3 shared" (empty without a pool)
std::string Service::pool_note() const {
    const Backend::Pool pl = be_.pool();
    if (pl.positions <= 0) return {};
    return vlog::fmt("pool %d/%d pages, %d shared", pl.used_pages, pl.total_pages, pl.shared_pages);
}

// The live slot's positions >= keep go back to the pool; says how many pages that freed.
void Service::cut_(int keep) {
    const int before = vl_ >= 1 ? be_.slot_pages(cur_) : 0;
    be_.cut(keep);
    if (vl_ >= 1)
        if (const int freed = before - be_.slot_pages(cur_); freed > 0)
            vline("pages", vlog::fmt("slot %d cut back to %s positions: %d page%s freed  (%s)", cur_, vlog::thou(keep).c_str(), freed, freed == 1 ? "" : "s", pool_note().c_str()));
}

// ---- routing, slots and checkpoints -------------------------------------------------------------------

Service::Reuse Service::plan_reuse(const Slot& h, const std::vector<int32_t>& toks) const {
    Reuse r;
    if (h.tape.empty() || toks.empty()) return r;
    const size_t last = toks.size() - 1;
    r.lcp = size_t(std::mismatch(h.tape.begin(), h.tape.end(), toks.begin(), toks.end()).first - h.tape.begin());
    if (r.lcp == h.tape.size() && h.tape.size() <= last) {
        r.keep = h.tape.size();
        r.cont = true;
        return r;
    }
    const size_t d = std::min(r.lcp, last);
    for (const Ckpt& c : h.ck)
        if (size_t(c.pos) <= d && c.pos > 0 && (!r.ck || c.pos > r.ck->pos)) r.ck = &c;
    if (r.ck) r.keep = size_t(r.ck->pos);
    return r;
}

// The slot a request runs in. A pin (id_slot, a number, or a label bound by its first request) wins. Otherwise the slot
// that can reuse the most of the prompt, provided that is more than the opening (the first message boundary:
// what every conversation of an agent shares). Reusing more than the opening means sharing a whole message
// beyond it (a checkpoint sits at every message boundary that matters), or the prompt extending the slot's
// whole tape; a coincidence of a few tokens never counts. Ties go to the longer common prefix, then the more
// recently used. Nobody qualifies: the least recently used slot (a slot never used counts as the oldest).
int Service::route(const http::Request& rq, const std::vector<int32_t>& toks, size_t opening, int id_slot, const char** how) {
    const int n = int(slots_.size());
    *how = "only";
    if (n == 1) return 0;
    if (id_slot >= 0) {
        if (id_slot < n) {
            *how = "id_slot";
            return id_slot;
        }
        if (cfg_.log) std::fprintf(stderr, "serve: id_slot %d, the backend has %d slots; routing by prefix\n", id_slot, n);
    }
    const std::string* hv = cfg_.session_header.empty() ? nullptr : rq.header(cfg_.session_header);
    const std::string label = hv ? hv->substr(0, 64) : std::string();
    bool numeric = false;
    if (!label.empty()) {
        char* end = nullptr;
        const long v = std::strtol(label.c_str(), &end, 10);
        numeric = end != label.c_str() && *end == 0;
        if (numeric) {
            if (v >= 0 && v < n) {
                *how = "pin";
                return int(v);
            }
            if (cfg_.log) std::fprintf(stderr, "serve: %s names slot %ld, the backend has %d; routing by prefix\n", cfg_.session_header.c_str(), v, n);
        } else {
            for (const auto& pin : pins_)
                if (pin.first == label && pin.second < n) {
                    *how = "pin";
                    return pin.second;
                }
        }
    }
    int best = -1;
    Reuse best_ru;
    for (int i = 0; i < n; ++i) {
        if (slots_[size_t(i)].running) continue;
        const Reuse ru = plan_reuse(slots_[size_t(i)], toks);
        if (ru.keep <= opening) continue;
        const bool better = best < 0 || ru.keep > best_ru.keep || (ru.keep == best_ru.keep && ru.lcp > best_ru.lcp) ||
                            (ru.keep == best_ru.keep && ru.lcp == best_ru.lcp && slots_[size_t(i)].used > slots_[size_t(best)].used);
        if (better) {
            best = i;
            best_ru = ru;
        }
    }
    *how = "prefix";
    if (best < 0) {
        *how = "lru";
        for (int i = 0; i < n; ++i)
            if (!slots_[size_t(i)].running && (best < 0 || slots_[size_t(i)].used < slots_[size_t(best)].used)) best = i;
        if (best < 0) return 0;  // every slot is running: admit() does not ask then
    }
    if (!label.empty() && !numeric) {
        if (pins_.size() >= 64) pins_.erase(pins_.begin());
        pins_.emplace_back(label, best);
    }
    return best;
}

// route() plus a sticky band home. A request that names a band (> 0) prefers the slot already home to it whenever that
// slot reuses anything beyond the opening, even when another would reuse more; one that would overwrite another band's
// home for nothing takes the coldest unclaimed or own slot instead. A pin (id_slot, session header) is never overruled.
// The slot that runs is claimed; band 0 claims and prefers nothing.
int Service::route_admit(const http::Request& rq, const std::vector<int32_t>& toks, size_t opening, int id_slot, const char** how, int band) {
    const int hi = route(rq, toks, opening, id_slot, how);
    if (band <= 0) return hi;
    const std::string_view why = *how;
    int best = hi;
    if (why != "id_slot" && why != "pin") {
        auto reuses = [&](int i) { return plan_reuse(slots_[size_t(i)], toks).keep > opening; };
        auto foreign = [&](int i) { return slots_[size_t(i)].band != 0 && slots_[size_t(i)].band != band; };
        for (int i = 0; i < int(slots_.size()); ++i)
            if (slots_[size_t(i)].band == band && !slots_[size_t(i)].running && reuses(i)) {
                best = i;
                break;
            }
        if (foreign(best) && !reuses(best)) {
            int cold = -1;
            for (int i = 0; i < int(slots_.size()); ++i)
                if (!foreign(i) && !slots_[size_t(i)].running && (cold < 0 || slots_[size_t(i)].used < slots_[size_t(cold)].used)) cold = i;
            if (cold >= 0) best = cold;
        }
    }
    if (best != hi) {
        *how = "band";
        if (const std::string* hv = cfg_.session_header.empty() ? nullptr : rq.header(cfg_.session_header)) {
            const std::string label = hv->substr(0, 64);
            for (auto& pin : pins_)  // route() has just bound the label to hi
                if (pin.first == label) pin.second = best;
        }
    }
    slots_[size_t(best)].band = band;
    return best;
}

void Service::release_ckpts(Slot& s, int above_pos) {
    for (size_t i = 0; i < s.ck.size();) {
        if (s.ck[i].pos > above_pos) {
            free_snaps_.push_back(s.ck[i].snap);
            s.ck.erase(s.ck.begin() + long(i));
        } else ++i;
    }
}

// A free slot, or one taken from the checkpoint that is worth least: the oldest plain one, then the oldest user-turn
// head but the newest (a new head may replace even that one: it is the newer). The root is never taken. Slots of the
// other slots are only taken when this one has nothing to give. Plain checkpoints are evicted by smallest merged gap
// (spacing-aware / logarithmic retention) so long prompts keep mid-context anchors instead of clumping at the tail.
int Service::acquire_snap(Slot& s, Kind kind, size_t new_pos) {
    if (!free_snaps_.empty()) {
        const int k = free_snaps_.back();
        free_snaps_.pop_back();
        return k;
    }
    auto victim = [&](Slot& x, bool may_take_newest_head) -> int {  // index into x.ck, or -1
        int best_plain = -1, old_head = -1, new_head = -1;
        size_t best_gap = SIZE_MAX;
        // Sorted positions of all checkpoints in x (plus new_pos when evicting from the target slot).
        std::vector<size_t> pos_sorted;
        pos_sorted.reserve(x.ck.size() + 1);
        for (const Ckpt& c : x.ck) pos_sorted.push_back(size_t(c.pos));
        if (&x == &s) pos_sorted.push_back(new_pos);
        std::sort(pos_sorted.begin(), pos_sorted.end());
        pos_sorted.erase(std::unique(pos_sorted.begin(), pos_sorted.end()), pos_sorted.end());

        for (size_t i = 0; i < x.ck.size(); ++i) {
            const Ckpt& c = x.ck[i];
            if (c.kind == Kind::Plain) {
                const size_t p = size_t(c.pos);
                auto it = std::lower_bound(pos_sorted.begin(), pos_sorted.end(), p);
                const size_t prev_p = (it != pos_sorted.begin()) ? *(it - 1) : 0;
                const size_t next_p = (it != pos_sorted.end() && (it + 1) != pos_sorted.end()) ? *(it + 1) : p;
                const size_t merged_gap = (next_p > prev_p) ? (next_p - prev_p) : 0;
                if (best_plain < 0 || merged_gap < best_gap ||
                    (merged_gap == best_gap && c.stamp < x.ck[size_t(best_plain)].stamp)) {
                    best_plain = int(i);
                    best_gap = merged_gap;
                }
            } else if (c.kind == Kind::Head) {
                if (old_head < 0 || c.stamp < x.ck[size_t(old_head)].stamp) old_head = int(i);
                if (new_head < 0 || c.stamp > x.ck[size_t(new_head)].stamp) new_head = int(i);
            }
        }
        if (best_plain >= 0) return best_plain;
        if (old_head >= 0 && old_head != new_head) return old_head;
        return old_head >= 0 && may_take_newest_head ? old_head : -1;
    };
    auto take = [&](Slot& x, int i) {
        const int k = x.ck[size_t(i)].snap;
        vline("slot", vlog::fmt("evicted checkpoint @%s (%s) of slot %d for a newer one", vlog::thou(x.ck[size_t(i)].pos).c_str(), kind_name(x.ck[size_t(i)].kind),
                                int(&x - slots_.data())));
        x.ck.erase(x.ck.begin() + i);
        return k;
    };
    if (const int i = victim(s, kind != Kind::Plain); i >= 0) return take(s, i);
    for (Slot& o : slots_)
        if (&o != &s)
            if (const int i = victim(o, false); i >= 0) return take(o, i);
    return -1;
}

void Service::take_ckpt(Slot& s, size_t pos, Kind kind) {
    for (const Ckpt& c : s.ck)
        if (size_t(c.pos) == pos) return;
    const int slot = acquire_snap(s, kind, pos);
    if (slot < 0) {
        vline("slot", vlog::fmt("checkpoint @%s (%s) skipped: no snapshot slot free and none worth taking", vlog::thou(long(pos)).c_str(), kind_name(kind)), vlog::Tone::Warn);
        return;
    }
    if (!be_.snapshot(slot)) {
        free_snaps_.push_back(slot);
        return;
    }
    vline("slot", vlog::fmt("checkpoint @%s (%s) in snapshot slot %d", vlog::thou(long(pos)).c_str(), kind_name(kind), slot));
    Ckpt c;
    c.pos = int(pos);
    c.snap = slot;
    c.kind = kind;
    c.stamp = ++stamp_;
    s.ck.push_back(c);
    ++stats_.checkpoints;
    if (prefix_bridge_ && prefix_bridge_->enabled() && (kind == Kind::Root || kind == Kind::Head) && pos <= s.tape.size()) {
        const uint64_t h = batch::PrefixStoreBridge::hash_tokens(s.tape.data(), pos);
        prefix_bridge_->save_prefix(h, pos);
    }
}

void Service::select_slot_(int s) {
    if (s != cur_ && be_.select_slot(s)) cur_ = s;
}

// The slot that can lend the most of `toks` (see the top of serve.hpp): its newest checkpoint at or before the common prefix, or its
// tape's end when the whole tape is a prefix of the prompt. Only a slot that lends more than `own_keep` counts.
Service::Lend Service::find_lender(int slot, const std::vector<int32_t>& toks, size_t own_keep) const {
    Lend best;
    if (toks.empty()) return best;
    const size_t last = toks.size() - 1;
    size_t best_pos = own_keep;
    for (int t = 0; t < int(slots_.size()); ++t) {
        if (t == slot || slots_[size_t(t)].tape.empty()) continue;
        const Slot& o = slots_[size_t(t)];
        const size_t lcp = size_t(std::mismatch(o.tape.begin(), o.tape.end(), toks.begin(), toks.end()).first - o.tape.begin());
        const size_t d = std::min(lcp, last);
        Lend cand;
        cand.from = t;
        for (const Ckpt& c : o.ck)
            if (size_t(c.pos) <= d && c.pos > 0 && (!cand.ck || c.pos > cand.ck->pos)) cand.ck = &c;
        cand.pos = cand.ck ? size_t(cand.ck->pos) : 0;
        if (lcp == o.tape.size() && o.tape.size() <= last && o.tape.size() > cand.pos) {  // its live state at the end of its tape
            cand.pos = o.tape.size();
            cand.ck = nullptr;
        }
        if (cand.pos > best_pos) {
            best = cand;
            best_pos = cand.pos;
        }
    }
    return best;
}

// `slot` (the backend's live one) takes `l.pos` positions of the lender's K/V by reference and the matching recurrent snapshot; it
// then reads only what comes after. On failure the slot is empty (reset) or untouched, and its tape says so.
bool Service::adopt(int slot, const Lend& l) {
    Slot& me = slots_[size_t(slot)];
    Slot& from = slots_[size_t(l.from)];
    int snap = l.ck ? l.ck->snap : -1;
    if (!l.ck) {  // the lender's live state at its tape's end becomes a checkpoint of its own
        if (free_snaps_.empty()) release_ckpts(me, -1);  // this slot's are about to go anyway: the snapshot needs a slot to land in
        select_slot_(l.from);
        take_ckpt(from, l.pos, Kind::Plain);
        select_slot_(slot);
        for (const Ckpt& c : from.ck)
            if (size_t(c.pos) == l.pos) snap = c.snap;
        if (snap < 0) return false;
    }
    be_.cut(0);
    me.tape.clear();
    release_ckpts(me, -1);
    const Backend::Pool p0 = vl_ >= 1 ? be_.pool() : Backend::Pool{};
    if (!be_.share(l.from, int(l.pos)) || !be_.restore(snap)) {
        be_.reset();
        vline("slot", vlog::fmt("adopt slot %d -> %d of %s positions FAILED; reading from the start", l.from, slot, vlog::thou(long(l.pos)).c_str()), vlog::Tone::Warn);
        return false;
    }
    me.tape.assign(from.tape.begin(), from.tape.begin() + long(l.pos));
    if (vl_ >= 1) {
        const Backend::Pool p1 = be_.pool();
        const int copied = int(p1.copies - p0.copies), pages = be_.slot_pages(slot);
        vline("slot", vlog::fmt("adopt  slot %d -> %d  %s positions from %s: %d page%s by reference, %d copied%s  %s", l.from, slot, vlog::thou(long(l.pos)).c_str(),
                                l.ck ? vlog::fmt("checkpoint @%s", vlog::thou(l.ck->pos).c_str()).c_str() : "the lender's live tail", pages - copied, pages - copied == 1 ? "" : "s", copied,
                                copied > 0 ? " (the cut falls inside a page: copy-on-write)" : "", pool_note().c_str()));
    }
    return true;
}

static std::string error_json(const std::string& msg, const char* type) {
    Value e = Value::object();
    Value inner = Value::object();
    inner.set("message", Value::string(msg));
    inner.set("type", Value::string(type));
    inner.set("param", Value::null());
    inner.set("code", Value::null());
    e.set("error", inner);
    return jinja::json_compact(e);
}

// GET /props: what Ariadne's endpoint probe reads (n_ctx, total_slots, the template) in llama-server's shape.
// Two additive keys beyond llama-server's, which old clients simply ignore:
//   "vision"  — whether this server takes image parts (projector open, rows recipe, placeholder present).
//               A client that reads it strips image parts itself instead of shipping megabytes of base64
//               for media_policy to drop.
//   "pool"    — the live shared K/V pool: positions it holds for ALL slots and ALL clients, and how
//               many are free. A client with several conversations on one server scales its rebase and
//               prewarm watermarks to the positions it can actually still use (docs/paged-kv.md).
void Service::handle_props(http::Conn& conn) {
    int n_ctx = be_.n_ctx();
    const Backend::Pool pl = be_.pool();
    if (pl.positions > 0) n_ctx = n_ctx > 0 ? std::min(n_ctx, pl.positions) : pl.positions;
    Value gen = Value::object();
    gen.set("id", Value::integer(0));
    gen.set("n_ctx", Value::integer(n_ctx));
    Value v = Value::object();
    v.set("default_generation_settings", gen);
    v.set("total_slots", Value::integer(int(slots_.size())));
    v.set("n_ctx", Value::integer(n_ctx));
    v.set("model_alias", Value::string(cfg_.model_id));
    v.set("model_path", Value::string(cfg_.model_path.empty() ? cfg_.model_id : cfg_.model_path));
    v.set("chat_template", Value::string(tpl_.source()));
    v.set("build_info", Value::string("Limbo"));
    v.set("is_sleeping", Value::boolean(false));
    v.set("vision", Value::boolean(vision_ready_));
    if (pl.positions > 0) {
        Value p = Value::object();
        p.set("positions", Value::integer(pl.positions));
        p.set("free_positions", Value::integer(pl.free_positions));
        p.set("total_pages", Value::integer(pl.total_pages));
        p.set("used_pages", Value::integer(pl.used_pages));
        p.set("shared_pages", Value::integer(pl.shared_pages));
        p.set("page", Value::integer(pl.page));
        v.set("pool", p);
    }
    conn.respond(200, "application/json", jinja::json_compact(v));
}

// GET /slots: one entry per slot; n_past and n_prompt_tokens are what the slot's tape holds.
void Service::handle_slots(const http::Request&, http::Conn& conn) {
    Value arr = Value::array();
    for (int i = 0; i < int(slots_.size()); ++i) {
        Value o = Value::object();
        o.set("id", Value::integer(i));
        o.set("n_ctx", Value::integer(be_.n_ctx()));
        o.set("n_prompt_tokens", Value::integer(int(slots_[size_t(i)].tape.size())));
        o.set("n_past", Value::integer(int(slots_[size_t(i)].tape.size())));
        o.set("is_processing", Value::boolean(slots_[size_t(i)].running));
        o.set("pages", Value::integer(be_.slot_pages(i)));
        arr.push(o);
    }
    conn.respond(200, "application/json", jinja::json_compact(arr));
}

// POST /slots/{id}?action=erase: the slot's tape, checkpoints and pages go.
void Service::erase_slot(int id, http::Conn& conn) {
    Slot& s = slots_[size_t(id)];
    if (s.running) {  // 503 is retryable for the client
        conn.respond(503, "application/json", error_json("slot " + std::to_string(id) + " is processing", "server_error"), {{"Retry-After", "1"}});
        return;
    }
    const size_t n = s.tape.size();
    const size_t nck = s.ck.size();
    select_slot_(id);
    const int pages = vl_ >= 1 ? be_.slot_pages(id) : 0;
    be_.reset();
    s.tape.clear();
    s.band = 0;
    release_ckpts(s, -1);
    ++freed_;
    vline("slot", vlog::fmt("erase  slot %d: %s tokens, %zu checkpoint%s, %d page%s freed  (%s)", id, vlog::thou(long(n)).c_str(), nck, nck == 1 ? "" : "s", pages,
                            pages == 1 ? "" : "s", pool_note().c_str()));
    Value v = Value::object();
    v.set("id_slot", Value::integer(id));
    v.set("n_erased", Value::integer(int(n)));
    conn.respond(200, "application/json", jinja::json_compact(v));
}

bool Service::is_eog(int32_t t) const { return std::find(eog_.begin(), eog_.end(), t) != eog_.end(); }

std::string Service::new_id(const char* prefix) {
    uint64_t x = ++counter_ * 0x9E3779B97F4A7C15ull ^ uint64_t(std::chrono::steady_clock::now().time_since_epoch().count());
    char buf[64];
    std::snprintf(buf, sizeof buf, "%s%016llx%08x", prefix, (unsigned long long)splitmix(x), unsigned(splitmix(x) & 0xFFFFFFFFu));
    return buf;
}

void Service::reply_error(http::Conn& conn, int status, const std::string& msg, const char* type) {
    conn.respond(status, "application/json", error_json(msg, type));
    ++stats_.rejected;
    if (vl_ >= 1) vlog::line(status >= 500 ? "error" : "warn", vlog::fmt("%d %s", status, msg.c_str()), rid_, vlog::Tone::Warn);
    else if (cfg_.log) std::fprintf(stderr, "serve: %d %s\n", status, msg.c_str());
}

void Service::preempt(Job& j) {
    const int n_prompt = int(j.pr.tokens.size()), cached = int(j.keep);
    const size_t read = slots_[size_t(j.slot)].tape.size();
    cut_(int(read));  // the pages past the tape go back to the pool for the request that waits
    stats_.last_prompt_tokens = n_prompt;
    stats_.last_cached_tokens = cached;
    stats_.last_completion_tokens = 0;
    stats_.tape_tokens = int(read);
    ++stats_.preempted;
    const std::string msg = "preempted by a waiting request; the " + std::to_string(read) + " tokens read so far stay cached on slot " + std::to_string(j.slot);
    // 503 is in Ariadne's retryable set (retry.cpp retryable_status), so prime() sends the prompt again after Retry-After.
    j.conn->respond(503, "application/json", error_json(msg, "server_error"), {{"Retry-After", "1"}});
    if (vl_ >= 1)
        vline("slot", vlog::fmt("preempt  slot %d read %s of %s tokens for a waiting request, kept; 503 Retry-After 1 s  (after %s)", j.slot, vlog::thou(long(read)).c_str(),
                                vlog::thou(n_prompt).c_str(), vlog::ms((now_s() - j.t_start) * 1000).c_str()),
              vlog::Tone::Warn);
    else if (cfg_.log)
        std::fprintf(stderr, "serve: %s preempted=1 read=%zu prompt=%d cached=%d slot=%d after %.2fs\n", j.rq.path.c_str(), read, n_prompt, cached, j.slot, now_s() - j.t_start);
}

bool Service::parse_request(const Value& body, ChatRequest* out, std::string* err) const {
    auto bad = [&](const std::string& m) {
        *err = m;
        return false;
    };
    if (!body.is_dict()) return bad("the request body must be a JSON object");
    const Value* msgs = body.find("messages");
    if (!msgs || !msgs->is_list()) return bad("'messages' is required and must be an array");
    for (const Value& m : msgs->list()) {
        if (!m.is_dict() || !m.find("role") || !m.find("role")->is_string()) return bad("every message needs a string 'role'");
    }
    // The media policy: with vision ready, data-URL image parts survive for the template to render; remote
    // image URLs, video and audio parts are dropped with a marker naming the reason. Without it this is the
    // plain strip. Everything downstream -- thinking keys, the tape, slot routing -- sees one canonical set.
    int dropped_media = 0;
    std::string media_note;
    out->messages = chat::media_policy(*msgs, vision_ready_, &media_note, &dropped_media);
    if (dropped_media)
        vline("chat", vlog::fmt("omitted %d media content part%s: %s", dropped_media, dropped_media == 1 ? "" : "s",
                                (media_note.empty() ? std::string("no vision/video/audio pipeline") : media_note).c_str()),
              vlog::Tone::Warn);

    out->tools = Value::undefined();
    if (const Value* t = body.find("tools"); t && !t->is_null()) {
        if (!t->is_list()) return bad("'tools' must be an array");
        for (const Value& x : t->list())
            if (!x.is_dict()) return bad("every tool must be an object");
        out->tools = *t;
    }
    bool choice_none = false;
    if (const Value* tc = body.find("tool_choice"); tc && !tc->is_null()) {
        if (tc->is_string()) {
            if (tc->s() == "none") choice_none = true;
            else if (tc->s() != "auto" && tc->s() != "required") return bad("'tool_choice' must be auto, none, required or an object");
        } else if (!tc->is_dict()) return bad("'tool_choice' must be a string or an object");
    }
    out->tools_on = out->tools.is_list() && !out->tools.list().empty() && !choice_none;

    out->kwargs = Value::object();
    if (const Value* k = body.find("chat_template_kwargs"); k && !k->is_null()) {
        if (!k->is_dict()) return bad("'chat_template_kwargs' must be an object");
        out->kwargs = *k;
    }
    if (const Value* et = body.find("enable_thinking"); et && et->is_bool() && !out->kwargs.find("enable_thinking"))
        out->kwargs.set("enable_thinking", *et);
    // reasoning_effort: OpenAI clients (ariadne) send it top-level, but the Qwen4 template reads it
    // from chat_template_kwargs only. Dropped, the template silently defaults effort to 'high' --
    // every request thinks, and "off" in the client config cannot turn it off. "none" is the
    // llama-server/Strata spelling of off; the template only knows 'off'.
    if (const Value* re = body.find("reasoning_effort"); re && re->is_string() && !out->kwargs.find("reasoning_effort"))
        out->kwargs.set("reasoning_effort", Value::string(re->s() == "none" ? std::string("off") : std::string(re->s())));

    if (const Value* s = body.find("stream"); s && !s->is_null()) {
        if (!s->is_bool()) return bad("'stream' must be a boolean");
        out->stream = s->b();
    }
    out->id_slot = -1;
    if (const Value* is = body.find("id_slot"); is && !is->is_null()) {
        double d = 0;
        if (!as_number(is, &d) || d != std::floor(d) || d < -1 || d > 1e6) return bad("'id_slot' must be an integer >= -1");
        out->id_slot = int(d);
    }
    out->band = 0;
    if (const Value* bd = body.find("band"); bd && !bd->is_null()) {
        double d = 0;
        if (!as_number(bd, &d) || d != std::floor(d) || d < 0 || d > 1e6) return bad("'band' must be an integer >= 0");
        out->band = int(d);
    }
    out->cache_prompt = true;
    if (const Value* cp = body.find("cache_prompt"); cp && !cp->is_null()) {
        if (!cp->is_bool()) return bad("'cache_prompt' must be a boolean");
        out->cache_prompt = cp->b();
    }
    if (const Value* so = body.find("stream_options"); so && so->is_dict()) {
        const Value* iu = so->find("include_usage");
        out->include_usage = iu && iu->is_bool() && iu->b();
    }
    out->logprobs = 0;
    if (const Value* lpk = body.find("logprobs"); lpk && !lpk->is_null()) {
        // OpenAI lets the name carry a bool too (`"logprobs": true` = the top 1), so both shapes are read.
        if (lpk->is_bool()) out->logprobs = lpk->b() ? 1 : 0;
        else if (!lpk->is_int() || lpk->i() < 1 || lpk->i() > 20) return bad("'logprobs' must be an integer in [1, 20]");
        else out->logprobs = int(lpk->i());
    }
    if (const Value* tlp = body.find("top_logprobs"); tlp && !tlp->is_null()) {
        if (!tlp->is_int() || tlp->i() < 0 || tlp->i() > 20) return bad("'top_logprobs' must be an integer in [0, 20]");
        if (int(tlp->i()) > out->logprobs) out->logprobs = int(tlp->i());  // OpenAI lets either name carry the count
    }
    if (const Value* n = body.find("n"); n && !n->is_null()) {
        if (!n->is_int() || n->i() != 1) return bad("only n = 1 is supported");
    }
    out->max_tokens = 0;
    for (const char* key : {"max_tokens", "max_completion_tokens"}) {
        const Value* v = body.find(key);
        if (!v || v->is_null()) continue;
        double d;
        if (!as_number(v, &d) || d < 1 || d != std::floor(d) || d > 1e9) return bad(std::string("'") + key + "' must be a positive integer");
        out->max_tokens = int(d);
        break;
    }
    out->sampling = cfg_.sampling;
    double d;
    if (const Value* v = body.find("temperature"); v && !v->is_null()) {
        if (!as_number(v, &d) || !(d >= 0 && d <= 10)) return bad("'temperature' must be a number in [0, 10]");
        out->sampling.temperature = d;
    }
    if (const Value* v = body.find("top_p"); v && !v->is_null()) {
        if (!as_number(v, &d) || !(d >= 0 && d <= 1)) return bad("'top_p' must be a number in [0, 1]");
        out->sampling.top_p = d;
    }
    if (const Value* v = body.find("min_p"); v && !v->is_null()) {
        if (!as_number(v, &d) || !(d >= 0 && d <= 1)) return bad("'min_p' must be a number in [0, 1]");
        out->sampling.min_p = d;
    }
    if (const Value* v = body.find("top_k"); v && !v->is_null()) {
        if (!as_number(v, &d) || !(d >= 0 && d <= 1e9) || d != std::floor(d)) return bad("'top_k' must be a non-negative integer");
        out->sampling.top_k = int(d);
    }
    if (const Value* v = body.find("presence_penalty"); v && !v->is_null()) {
        if (!as_number(v, &d) || !(d >= -2 && d <= 2)) return bad("'presence_penalty' must be a number in [-2, 2]");
        out->sampling.presence_penalty = d;
    }
    if (const Value* v = body.find("dry_multiplier"); v && !v->is_null()) {
        if (!as_number(v, &d) || !(d >= 0 && d <= 10)) return bad("'dry_multiplier' must be a number in [0, 10]");
        out->sampling.dry_multiplier = d;
    }
    if (const Value* v = body.find("dry_base"); v && !v->is_null()) {
        if (!as_number(v, &d) || !(d >= 1.0 && d <= 4.0)) return bad("'dry_base' must be a number in [1, 4]");
        out->sampling.dry_base = d;
    }
    if (const Value* v = body.find("dry_allowed_length"); v && !v->is_null()) {
        if (!as_number(v, &d) || !(d >= 1 && d <= 64) || d != std::floor(d)) return bad("'dry_allowed_length' must be an integer in [1, 64]");
        out->sampling.dry_allowed_length = int(d);
    }
    if (const Value* v = body.find("dry_penalty_last_n"); v && !v->is_null()) {
        if (!as_number(v, &d) || !(d >= 0 && d <= 1e7) || d != std::floor(d)) return bad("'dry_penalty_last_n' must be a non-negative integer");
        out->sampling.dry_penalty_last_n = int(d);
    }
    if (const Value* v = body.find("think_orbit_guard"); v && !v->is_null()) {
        if (!v->is_bool()) return bad("'think_orbit_guard' must be a boolean");
        out->sampling.think_orbit_guard = v->b();
    }
    if (const Value* v = body.find("think_soft_budget"); v && !v->is_null()) {
        if (!as_number(v, &d) || !(d >= 0 && d <= 1e7) || d != std::floor(d)) return bad("'think_soft_budget' must be a non-negative integer");
        out->sampling.think_soft_budget = int(d);
    }
    if (const Value* v = body.find("think_hard_budget"); v && !v->is_null()) {
        if (!as_number(v, &d) || !(d >= 0 && d <= 1e7) || d != std::floor(d)) return bad("'think_hard_budget' must be a non-negative integer");
        out->sampling.think_hard_budget = int(d);
    }
    if (const Value* v = body.find("seed"); v && !v->is_null()) {
        if (!v->is_int()) return bad("'seed' must be an integer");
        out->sampling.has_seed = true;
        out->sampling.seed = uint64_t(v->i());
    }
    out->stop.clear();
    if (const Value* v = body.find("stop"); v && !v->is_null()) {
        if (v->is_string()) {
            if (!v->s().empty()) out->stop.push_back(v->s());
        } else if (v->is_list()) {
            if (v->list().size() > 16) return bad("'stop' takes at most 16 sequences");
            for (const Value& s : v->list()) {
                if (!s.is_string()) return bad("'stop' must be a string or an array of strings");
                if (!s.s().empty()) out->stop.push_back(s.s());
            }
        } else return bad("'stop' must be a string or an array of strings");
    }
    out->model = body.get_str("model");
    return true;
}

// What identifies an assistant message on its way back: its text (trimmed) and its calls (name and arguments, compact JSON),
// as the client sends them and as this server answered them.
static std::string thinking_key(const Value& content, const Value& calls) {
    std::string k;
    if (content.is_string()) {
        std::string_view t = content.s();
        while (!t.empty() && std::isspace(static_cast<unsigned char>(t.front()))) t.remove_prefix(1);
        while (!t.empty() && std::isspace(static_cast<unsigned char>(t.back()))) t.remove_suffix(1);
        k.assign(t);
    }
    if (calls.is_list())
        for (const Value& c : calls.list()) {
            const Value* f = c.is_dict() ? c.find("function") : nullptr;
            if (!f || !f->is_dict()) continue;
            k += "\x1f" + f->get_str("name") + "\x1e";
            const Value* a = f->find("arguments");
            Value parsed;
            std::string perr;
            if (a && a->is_string() && jinja::json_parse(a->s(), &parsed, &perr)) k += jinja::json_compact(parsed);
            else if (a && a->is_dict()) k += jinja::json_compact(*a);
            else if (a && a->is_string()) k += a->s();
        }
    return k;
}

// One message as it identifies the history after it: role, name / call id, and the thinking_key of its text and calls.
static std::string message_sig(const Value& m) {
    if (!m.is_dict()) return {};
    const Value* c = m.find("content");
    const Value* tc = m.find("tool_calls");
    return m.get_str("role") + "\x1d" + m.get_str("tool_call_id") + "\x1d" + m.get_str("name") + "\x1d" +
           thinking_key(c ? *c : Value::undefined(), tc ? *tc : Value::undefined());
}

// FNV-1a over the signatures, a separator between messages.
static uint64_t sig_fold(uint64_t h, const std::string& sig) {
    for (unsigned char ch : sig) h = (h ^ ch) * 1099511628211ull;
    return (h ^ 0x1cu) * 1099511628211ull;
}
constexpr uint64_t kSigSeed = 1469598103934665603ull;

void Service::remember_thinking(const Value& history, const std::string& key, const std::string& reasoning) {
    if (!cfg_.preserve_thinking || reasoning.empty()) return;
    uint64_t h = kSigSeed;
    if (history.is_list())
        for (const Value& m : history.list()) h = sig_fold(h, message_sig(m));
    if (recall_.size() >= kRecall) recall_.erase(recall_.begin());
    recall_.push_back({h, key, reasoning});
}

Value Service::with_thinking(const Value& messages) const {
    if (!cfg_.preserve_thinking || recall_.empty() || !messages.is_list()) return messages;
    Value out = Value::array();
    uint64_t before = kSigSeed;   // the history up to this message
    for (const Value& m : messages.list()) {
        const uint64_t here = before;
        before = sig_fold(before, message_sig(m));
        const Value* r = m.is_dict() ? m.find("reasoning_content") : nullptr;
        const Value* c = m.is_dict() ? m.find("content") : nullptr;
        // reasoning_content absent (or null): the client does not carry thinking, so it is refilled; present and "" : the client
        // cut it on purpose (Ariadne ages old reasoning out) and it stays cut -- rendered as if there never was any
        const bool bare = m.is_dict() && m.get_str("role") == "assistant" && (!r || r->is_null()) &&
                          !(c && c->is_string() && c->s().find("</think>") != std::string::npos);
        if (!bare) {
            out.push(m);
            continue;
        }
        const Value* tc = m.find("tool_calls");
        const std::string key = thinking_key(c ? *c : Value::undefined(), tc ? *tc : Value::undefined());
        // the answer at this place in this history; else the one answer with this text, when only one has it (a client that
        // reworded its earlier history); else nothing -- never another place's thinking
        const Recall* hit = nullptr;
        const Recall* only = nullptr;
        int same = 0;
        for (auto it = recall_.rbegin(); it != recall_.rend() && !hit; ++it) {
            if (it->key != key) continue;
            if (it->before == here) hit = &*it;
            ++same;
            only = &*it;
        }
        if (!hit && same == 1 && !key.empty()) hit = only;
        if (!hit) {
            out.push(m);
            continue;
        }
        Value nm = Value::object();   // a new message: the request's own stays as it came
        for (const auto& kv : m.dict()) nm.set(kv.first, kv.second);
        nm.set("reasoning_content", Value::string(hit->reasoning));
        out.push(nm);
    }
    return out;
}

bool Service::build_prompt(const ChatRequest& rq, Prompt* out, std::string* err) const {
    const tok::Vocab& v = tok_.vocab();
    Value extra = Value::object();
    extra.set("bos_token", Value::string(v.add_bos && v.bos >= 0 ? tok_.decode(&v.bos, 1) : std::string()));
    extra.set("eos_token", Value::string(v.eos >= 0 ? tok_.decode(&v.eos, 1) : std::string()));
    Value messages = chat::normalize_messages(with_thinking(rq.messages));
    Value tools = rq.tools_on ? rq.tools : Value::undefined();
    Value kwargs = rq.kwargs;
    if (cfg_.preserve_thinking && kwargs.is_dict() && !kwargs.find("preserve_thinking")) kwargs.set("preserve_thinking", Value::boolean(true));
    // The render context is built the same way Renderer::apply builds it, so the data spans below
    // line up with what the template actually renders.
    Value ctx = chat::Renderer::make_context(messages, tools, true, kwargs, extra);
    if (!tpl_.render(ctx, &out->text, err)) return false;
    out->tokens.clear();
    tok::Options o;
    o.add_bos = v.add_bos;
    o.parse_special = true;
    // Data mask: message data and tool schemas are tokenized with the encoder's allow_special=false,
    // so a special-token literal written inside them stays ordinary text instead of being injected as
    // a control id when the flat prompt is re-tokenized (chat.hpp: data mask).
    std::vector<std::string> leaves;
    chat::collect_data_spans(ctx, leaves);
    chat::mask_data_strings(out->text, leaves, v.specials, &o.mask);
    if (!o.mask.empty() && cfg_.log)
        vlog::line("tok", "data-mask: " + std::to_string(o.mask.size()) + " data range(s) protected from special-token injection");
    tok_.encode(out->text, out->tokens, o);
    out->opens_think = chat::prompt_opens_think(out->text);
    if (vision_ready_ && !expand_images(messages, out, err)) return false;
    return true;
}

// docs/vision.md §4-§6: every image part becomes n pseudo tokens on the tape with the projector's rows and
// M-RoPE triples. The template rendered one <|image_pad|> per part; each is replaced by the image's ids, the
// rows[] of every final token aligned to tokens[], and rope_delta the shift decode runs under. Fails (with
// *err) when an image cannot be served: undecodable, over the cap, a projection the model's width does not
// fit, or a placeholder count that does not match the request.
bool Service::expand_images(const jinja::Value& messages, Prompt* out, std::string* err) const {
    std::vector<std::string> urls;  // the data-URL image parts, in template order
    if (messages.is_list())
        for (const Value& m : messages.list()) {
            const Value* c = m.is_dict() ? m.find("content") : nullptr;
            if (!c || !c->is_list()) continue;
            for (const Value& p : c->list()) {
                if (!p.is_dict()) continue;
                if (const Value* iu = p.find("image_url"); iu && iu->is_dict()) {
                    if (const Value* u = iu->find("url"); u && u->is_string() && u->s().rfind("data:", 0) == 0) urls.push_back(u->s());
                } else if (const Value* im = p.find("image"); im && im->is_string() && im->s().rfind("data:", 0) == 0) {
                    urls.push_back(im->s());
                }
            }
        }
    if (urls.empty()) return true;
    std::vector<size_t> spots;
    for (size_t i = 0; i < out->tokens.size(); ++i)
        if (out->tokens[i] == image_pad_id_) spots.push_back(i);
    if (spots.size() != urls.size()) {
        *err = "the chat template rendered " + std::to_string(spots.size()) + " <|image_pad|> placeholder(s) for " +
               std::to_string(urls.size()) + " image part(s)";
        return false;
    }
    const int e = be_.n_embd();
    struct Img {
        std::shared_ptr<const std::vector<float>> embd;
        std::vector<int32_t> ids;
        int nx = 0, ny = 0;
    };
    std::vector<Img> imgs(urls.size());
    for (size_t k = 0; k < urls.size(); ++k) {
        std::string perr;
        const auto prep = vstore_->add(urls[k], &perr);
        if (!prep) {
            *err = "image " + std::to_string(k) + ": " + perr;
            return false;
        }
        auto emb = vstore_->embeddings(prep->key);
        if (!emb) {
            std::vector<float> e_out;
            if (!vtower_->process_prepared(prep, &e_out, &perr)) {
                *err = "image " + std::to_string(k) + ": the projector failed: " + perr;
                return false;
            }
            emb = std::make_shared<const std::vector<float>>(std::move(e_out));
            vstore_->put_embeddings(prep->key, emb);
        }
        // emb is the whole projection: n_tokens rows of e floats -- the rows below stride the buffer by e.
        if (e <= 0 || emb->size() % size_t(e) != 0 || emb->size() / size_t(e) != size_t(prep->n_tokens())) {
            *err = "image " + std::to_string(k) + ": the projector returned " + std::to_string(emb->size()) + " floats for " +
                   std::to_string(prep->n_tokens()) + " token(s); the model wants " + std::to_string(e) + " per token";
            return false;
        }
        imgs[k] = Img{std::move(emb), vstore_->image_tokens(prep->key, *prep), prep->nx, prep->ny};
    }
    // The expanded tape and, per final token, its row. Text rows carry their rope position (the running sum of
    // the deltas of the images before them); image rows carry the triple of docs/vision.md §5.
    std::vector<int32_t> toks;
    std::vector<Backend::RowInfo> rows;
    toks.reserve(out->tokens.size() + 64);
    int64_t delta = 0;  // rope positions consumed minus rows, over the images seen so far
    size_t k = 0;       // the next image's placeholder
    for (size_t i = 0; i < out->tokens.size(); ++i) {
        if (k < spots.size() && i == spots[k]) {
            const Img& im = imgs[k];
            const int n = im.nx * im.ny;
            const int64_t p0 = int64_t(toks.size()) + delta;  // the position a text token here would have
            const size_t base = toks.size();
            toks.insert(toks.end(), im.ids.begin(), im.ids.end());
            rows.resize(toks.size());
            for (int r = 0; r < n; ++r) {
                int32_t pos3[3];
                vision::image_positions(int(p0), im.nx, r, pos3);
                rows[base + size_t(r)] = Backend::RowInfo{im.embd->data() + size_t(r) * size_t(e),
                                                          pos3[0], pos3[1], pos3[2]};
            }
            delta += vision::rope_delta_of(im.nx, im.ny);
            ++k;
            continue;
        }
        const int32_t p = int32_t(int64_t(toks.size()) + delta);
        toks.push_back(out->tokens[i]);
        rows.push_back(Backend::RowInfo{nullptr, p, p, p});
    }
    out->tokens = std::move(toks);
    out->rows = std::move(rows);
    out->rope_delta = delta;
    for (const Img& im : imgs) out->img_embd.push_back(im.embd);
    // The last prompt row runs the head through the single decode step, whose rope is the cache row plus the slot's
    // shift: exact only for plain text. A template that ends inside an image cannot be served -- refuse here, where
    // it is a 400, rather than deep in prefill, where it is a reset.
    if (!out->rows.empty() && !out->tokens.empty() && vision::is_image_token(out->tokens.back())) {
        *err = "the prompt ends inside an image: its last row would take the decode step with a plain-text rope";
        return false;
    }
    vline("vision", vlog::fmt("%zu image%s expanded to %zu rows (rope delta %lld, cap %d)", urls.size(), urls.size() == 1 ? "" : "s",
                              out->rows.size(), static_cast<long long>(delta), cfg_.vision_max_tokens));
    return true;
}

// llama-server's --api-key: `Authorization: Bearer <key>`; the comparison does not stop at the first differing byte.
bool Service::authorized(const http::Request& rq) const {
    if (cfg_.api_keys.empty()) return true;
    const std::string* h = rq.header("authorization");
    if (!h || h->size() < 8 || strncasecmp(h->c_str(), "Bearer ", 7) != 0) return false;
    const std::string tok = h->substr(7);
    bool ok = false;
    for (const std::string& k : cfg_.api_keys) {
        unsigned diff = unsigned(k.size() ^ tok.size());
        for (size_t i = 0; i < k.size(); ++i) diff |= unsigned(uint8_t(k[i]) ^ uint8_t(i < tok.size() ? tok[i] : 0));
        ok |= diff == 0;
    }
    return ok;
}

void Service::handle(const http::Request& rq, http::Conn& conn) {
    const std::string& p = rq.path;
    auto ok_json = [&](const Value& v) { conn.respond(200, "application/json", jinja::json_compact(v)); };
    const bool open_path = p == "/health" || p == "/v1/health";
    if (!open_path && !authorized(rq)) {  // before any routing: an unknown path is no more informative than a known one
        conn.respond(401, "application/json", error_json("Invalid API Key", "authentication_error"), {{"WWW-Authenticate", "Bearer"}});
        ++stats_.rejected;
        if (vl_ >= 1) vlog::line("warn", vlog::fmt("401 %s %s: missing or wrong API key", rq.method.c_str(), p.substr(0, 80).c_str()), 0, vlog::Tone::Warn);
        else if (cfg_.log) std::fprintf(stderr, "serve: 401 %s %s: missing or wrong API key\n", rq.method.c_str(), p.substr(0, 80).c_str());
        return;
    }
    if (p == "/health" || p == "/v1/health") {
        if (rq.method != "GET" && rq.method != "HEAD") return reply_error(conn, 405, "use GET");
        Value v = Value::object();
        v.set("status", Value::string("ok"));
        return ok_json(v);
    }
    if (p == "/metrics") {  // Prometheus text, llama-server's `llamacpp:` names (ariadne limbo watch reads them)
        if (rq.method != "GET") return reply_error(conn, 405, "use GET");
        const double pt = double(stats_.prompt_tokens), ps = double(stats_.prompt_us) / 1e6;
        const double gt = double(stats_.predicted_tokens), gs = double(stats_.predicted_us) / 1e6;
        std::string out;
        auto put = [&](const char* name, const char* type, const char* help, double v) {
            char line[96];
            std::snprintf(line, sizeof line, "%.10g", v);
            out += std::string("# HELP ") + name + " " + help + "\n# TYPE " + name + " " + type + "\n" + name + " " + line + "\n";
        };
        put("llamacpp:prompt_tokens_total", "counter", "Number of prompt tokens processed.", pt);
        put("llamacpp:prompt_seconds_total", "counter", "Prompt process time", ps);
        put("llamacpp:tokens_predicted_total", "counter", "Number of generation tokens processed.", gt);
        put("llamacpp:tokens_predicted_seconds_total", "counter", "Predict process time", gs);
        put("llamacpp:n_decode_total", "counter", "Total number of llama_decode() calls", gt);
        put("llamacpp:prompt_tokens_seconds", "gauge", "Average prompt throughput in tokens/s.", ps > 0 ? pt / ps : 0.0);
        put("llamacpp:predicted_tokens_seconds", "gauge", "Average generation throughput in tokens/s.", gs > 0 ? gt / gs : 0.0);
        put("llamacpp:requests_processing", "gauge", "Number of requests processing.", double(std::count_if(slots_.begin(), slots_.end(), [](const Slot& s) { return s.running; })));
        put("llamacpp:requests_deferred", "gauge", "Number of requests deferred.", double(queue_.size()));
        put("limbo:requests_total", "counter", "Requests answered.", double(stats_.completed.load()));
        put("limbo:checkpoints_total", "counter", "Recurrent-state checkpoints taken.", double(stats_.checkpoints.load()));
        put("limbo:adoptions_total", "counter", "Requests that took another slot's prefix.", double(stats_.adoptions.load()));
        put("limbo:preempted_total", "counter", "Primes that stepped aside for a waiting request.", double(stats_.preempted.load()));
        conn.respond(200, "text/plain; version=0.0.4", out);
        return;
    }
    if (p == "/v1/models" || p == "/models") {
        if (rq.method != "GET") return reply_error(conn, 405, "use GET");
        Value m = Value::object();
        m.set("id", Value::string(cfg_.model_id));
        m.set("object", Value::string("model"));
        m.set("created", Value::integer(int64_t(std::time(nullptr))));
        m.set("owned_by", Value::string("limbo"));
        if (be_.n_ctx() > 0) m.set("context_length", Value::integer(be_.n_ctx()));
        Value data = Value::array();
        data.push(m);
        Value v = Value::object();
        v.set("object", Value::string("list"));
        v.set("data", data);
        return ok_json(v);
    }
    if (p == "/props" || p == "/v1/props") {
        if (rq.method != "GET") return reply_error(conn, 405, "use GET");
        return handle_props(conn);
    }
    if (p == "/slots") {
        if (rq.method != "GET") return reply_error(conn, 405, "use GET");
        return handle_slots(rq, conn);
    }
    if (p.rfind("/slots/", 0) == 0) {
        if (rq.method != "POST") return reply_error(conn, 405, "use POST");
        char* end = nullptr;
        const long id = std::strtol(p.c_str() + 7, &end, 10);
        if (end == p.c_str() + 7 || *end != 0 || id < 0 || id >= long(slots_.size())) return reply_error(conn, 404, "no such slot: " + p.substr(7), "not_found_error");
        if (rq.query.find("action=erase") == std::string::npos) return reply_error(conn, 400, "only ?action=erase is supported");
        return erase_slot(int(id), conn);
    }
    if (p == "/v1/chat/completions" || p == "/chat/completions") {
        if (rq.method != "POST") return reply_error(conn, 405, "use POST");
        return chat_completions(rq, conn);
    }
    reply_error(conn, 404, "no such endpoint: " + p, "not_found_error");
}

void Service::chat_completions(const http::Request& rq, http::Conn& conn) {
    std::unique_ptr<Job> j = prepare(rq, conn);
    if (!j || admit(*j) != Admit::Started) return;  // nothing else runs here: admitted or refused
    j->task = run(*j);
    while (!j->task.done()) {
        resume(*j);
        if (!j->task.done() && j->wait == Job::Wait::Step) {
            Job* one = j.get();
            decode_step(&one, 1);
        }
    }
    slots_[size_t(j->slot)].running = false;
    vlog::settle();
}

std::unique_ptr<Job> Service::prepare(const http::Request& rq, http::Conn& conn) {
    ++stats_.requests;
    auto j = std::make_unique<Job>();
    j->t_start = now_s();
    j->rid = long(stats_.requests.load());
    j->rq = rq;
    j->conn = &conn;
    const RidScope rid_scope(rid_, j->rid);
    auto no = [&](const std::string& why) {
        reply_error(conn, 400, why);
        return std::unique_ptr<Job>();
    };
    Value body;
    std::string err;
    if (!jinja::json_parse(rq.body, &body, &err)) return no("invalid JSON: " + err);
    ChatRequest& cr = j->cr;
    if (!parse_request(body, &cr, &err)) return no(err);
    Prompt& pr = j->pr;
    if (!build_prompt(cr, &pr, &err)) return no(err);
    const int n_prompt = int(pr.tokens.size());
    const int n_ctx = be_.n_ctx();
    if (n_prompt == 0) return no("the prompt is empty");
    if (n_ctx > 0 && n_prompt >= n_ctx) return no("the prompt has " + std::to_string(n_prompt) + " tokens, the context holds " + std::to_string(n_ctx));
    if (cfg_.log_prompts) std::fprintf(stderr, "serve: prompt (%d tokens):\n%s\n---\n", n_prompt, pr.text.c_str());

    j->max_new = cr.max_tokens > 0 ? cr.max_tokens : cfg_.default_max_tokens > 0 ? cfg_.default_max_tokens : n_ctx > 0 ? n_ctx : 4096;
    if (n_ctx > 0) j->max_new = std::min(j->max_new, n_ctx - n_prompt);
    // The opening every conversation of an agent shares ends at the first message that is not a system message (a template
    // may put a system message of its own before the client's).
    for (size_t b = 1; boundary_tok_ >= 0 && b < pr.tokens.size() && !j->opening; ++b) {
        const bool system = !system_toks_.empty() && b + system_toks_.size() < pr.tokens.size() &&
                            std::equal(system_toks_.begin(), system_toks_.end(), pr.tokens.begin() + long(b) + 1);
        if (pr.tokens[b] == boundary_tok_ && !system) j->opening = b;
    }
    return j;
}

// The slot the request runs in (routed by prefix, or pinned by id_slot or the header), what it reuses, and its pages.
Service::Admit Service::admit(Job& j) {
    const RidScope rid_scope(rid_, j.rid);
    if (std::all_of(slots_.begin(), slots_.end(), [](const Slot& s) { return s.running; })) return Admit::SlotBusy;
    const ChatRequest& cr = j.cr;
    const Prompt& pr = j.pr;
    // Generalized LCP coalescing: if an in-flight prefilling job is reading a deep shared prefix
    // (>= kLongRead tokens, not only the first system message), wait and adopt it instead of prefilling twice.
    j.wants_opening = false;
    if (cr.cache_prompt && n_snaps_ > 0 && be_.pool().positions > 0 && pr.tokens.size() >= kLongRead) {
        struct InflightView {
            bool prefilling;
            const std::vector<int32_t>* prompt;
            size_t tape_len;
        };
        struct SlotView {
            const std::vector<int32_t>* tape;
        };
        std::vector<InflightView> inflight;
        inflight.reserve(jobs_.size());
        for (const std::unique_ptr<Job>& r : jobs_)
            inflight.push_back({!r->task.done() && !r->decoding, &r->pr.tokens, slots_[size_t(r->slot)].tape.size()});
        std::vector<SlotView> sviews;
        sviews.reserve(slots_.size());
        for (const Slot& s : slots_) sviews.push_back({&s.tape});
        const batch::LcpCoalescer coalescer(kLongRead);
        const auto cand = coalescer.find_inflight_lender(pr.tokens, 0, inflight, sviews);
        if (cand.job_index >= 0) {
            j.wants_opening = true;
            return Admit::SlotBusy;
        }
    }
    const int n_prompt = int(pr.tokens.size());
    const char* how = "only";
    const int hi = route_admit(j.rq, pr.tokens, j.opening, cr.id_slot, &how, cr.band);
    if (slots_[size_t(hi)].running) return Admit::SlotBusy;  // pinned to a slot that is taken
    if (hi != cur_) {
        if (!be_.select_slot(hi)) {
            reply_error(*j.conn, 500, "the backend cannot select that slot", "server_error");
            return Admit::Refused;
        }
        cur_ = hi;
    }
    j.slot = hi;
    j.how = how;
    Slot& ses = slots_[size_t(hi)];
    if (vl_ >= 1) {
        const size_t nmsg = cr.messages.is_list() ? cr.messages.list().size() : 0;
        const size_t ntools = cr.tools_on ? cr.tools.list().size() : 0;
        vline("req", vlog::fmt("%s %s  slot %d via %s  prompt %s tok  max %s  temp %.2f  %s  %zu msgs, %zu tools  tape %s", j.rq.method.c_str(), j.rq.path.c_str(), hi, how,
                               vlog::thou(n_prompt).c_str(), vlog::thou(j.max_new).c_str(), cr.sampling.temperature, cr.stream ? "stream" : "no-stream", nmsg, ntools,
                               vlog::thou(long(ses.tape.size())).c_str()));
    }
    std::vector<int32_t>& tape = ses.tape;

    // The tape. Continue when the slot has consumed a strict prefix of this prompt. When the prompt diverges
    // inside the tape (or is shorter than it), restore the newest checkpoint at or before the divergence and
    // read on from there; K/V past it is overwritten as it is read, never shifted. Another slot that has read more of the prompt
    // lends it (its pages by reference, its checkpoint's recurrent state copied) when that beats the slot's own tape. With no
    // reuse at all, reset and read everything (a slot taken over from another conversation keeps only the opening it shares).
    const bool pooled = be_.pool().positions > 0;
    size_t keep = 0;
    int restored_from = -1, adopted_from = -1;
    const size_t tape_before = tape.size();
    if (cr.cache_prompt) {
        const Lend ln = pooled && slots_.size() > 1 ? find_lender(hi, pr.tokens, tape.empty() ? 0 : plan_reuse(ses, pr.tokens).keep) : Lend{};
        if (ln.from >= 0 && adopt(hi, ln)) {
            keep = ln.pos;
            adopted_from = ln.from;
            ++stats_.adoptions;
        } else if (!tape.empty()) {
            const Reuse ru = plan_reuse(ses, pr.tokens);  // (after a failed adoption: its checkpoints may be gone)
            if (ru.cont) keep = ru.keep;
            else if (ru.ck && be_.restore(ru.ck->snap)) {
                keep = ru.keep;
                restored_from = int(ru.keep);
                ++stats_.restores;
                tape.resize(keep);
                cut_(int(keep));
                const size_t nck = ses.ck.size();
                release_ckpts(ses, restored_from);  // the checkpoints past it belong to the branch we left
                vline("slot", vlog::fmt("restore  ckpt @%s (%s): the prompt diverges from the tape at %s, tape %s -> %s; %zu later checkpoint%s released",
                                        vlog::thou(long(keep)).c_str(), kind_name(ru.ck->kind), vlog::thou(long(ru.lcp)).c_str(), vlog::thou(long(tape_before)).c_str(),
                                        vlog::thou(long(keep)).c_str(), nck - ses.ck.size(), nck - ses.ck.size() == 1 ? "" : "s"));
            }
        }
    }
    if (keep == 0 && cr.cache_prompt && prefix_bridge_ && prefix_bridge_->enabled() && j.opening > 0 && j.opening < pr.tokens.size()) {
        const uint64_t h = batch::PrefixStoreBridge::hash_tokens(pr.tokens.data(), j.opening);
        if (prefix_bridge_->has_prefix(h) && prefix_bridge_->load_prefix(h, j.opening)) {
            keep = j.opening;
            tape.assign(pr.tokens.begin(), pr.tokens.begin() + long(keep));
            ++stats_.restores;
            vline("slot", vlog::fmt("restore  L2/L3 prefix @%s tokens via PrefixStoreBridge", vlog::thou(long(keep)).c_str()));
        }
    }
    if (keep == 0) {
        const int pg = vl_ >= 1 ? be_.slot_pages(hi) : 0;
        be_.reset();
        tape.clear();
        release_ckpts(ses, -1);
        if (pg > 0) vline("pages", vlog::fmt("slot %d reset: %d page%s freed  (%s)", hi, pg, pg == 1 ? "" : "s", pool_note().c_str()));
    }
    // An image prompt's decode rope (docs/vision.md §5): every row past an image rotates delta below its cache
    // row, and the slot must run decode under that delta. A text-only prompt clears it -- this slot may have
    // served an image conversation a moment ago. Set before any prefill piece, so a fully cached prompt still
    // decodes with the right rope.
    be_.set_rope_shift(hi, pr.rows.empty() ? 0 : int(pr.rope_delta));
    // The pool: the pages for the whole prompt are taken now, so a prompt that does not fit is refused before anything is sent, and
    // the answer cannot outgrow what is left (the window of a speculation cycle writes up to 8 positions past the accepted ones).
    // Idle slots give up their caches first; with other requests running, this one waits for them.
    if (pooled) {
        const int pg0 = vl_ >= 1 ? be_.slot_pages(hi) : 0;
        bool held = false;
        auto fits = [&] {
            held = be_.reserve(n_prompt);
            return held && be_.room(n_prompt) - 8 >= 1;
        };
        bool ok = fits();
        while (!ok && evict_idle(hi)) ok = fits();
        if (!ok) {
            cut_(int(tape.size()));
            if (std::any_of(slots_.begin(), slots_.end(), [](const Slot& s) { return s.running; })) {
                vline("pages", vlog::fmt("slot %d: no room for %d positions while others run; waiting  %s", hi, n_prompt, pool_note().c_str()), vlog::Tone::Warn);
                return Admit::NoRoom;
            }
            const Backend::Pool pl = be_.pool();
            const int others = std::max(0, pl.used_pages - be_.slot_pages(hi)) * pl.page;
            const std::string why = "the prompt needs " + std::to_string(n_prompt) + (held ? " positions and leaves none to answer in" : " positions");
            reply_error(*j.conn, 400, why + ": the K/V pool holds " + std::to_string(pl.positions) + " positions in all and the other slots take " +
                                          std::to_string(others) + " of them (--ctx sizes the pool; there is no host tier yet)");
            return Admit::Refused;
        }
        if (vl_ >= 1)
            vline("pages", vlog::fmt("slot %d takes %d page%s for the prompt (%d -> %d)  %s", hi, be_.slot_pages(hi) - pg0, be_.slot_pages(hi) - pg0 == 1 ? "" : "s", pg0,
                                     be_.slot_pages(hi), pool_note().c_str()));
        j.max_new = std::min(j.max_new, be_.room(n_prompt) - 8);
        j.reserved = n_prompt;
    } else {
        j.reserved = INT_MAX;
    }
    j.keep = keep;
    j.tape_before = tape_before;
    j.restored_from = restored_from;
    j.adopted_from = adopted_from;
    ses.running = true;
    ses.used = ++use_clock_;
    stats_.last_slot = hi;
    stats_.last_restored_from = restored_from;
    stats_.last_adopted_from = adopted_from;
    if (vl_ >= 1) {
        const char* src = adopted_from >= 0 ? "adopted from another slot" : restored_from >= 0 ? "checkpoint restore"
                          : keep > 0 ? "the slot's own tape, continued" : !cr.cache_prompt ? "cache_prompt is false" : tape_before ? "diverged with no checkpoint: reset" : "empty slot";
        const int cached = int(keep);
        vline("cache", vlog::fmt("cached %s of %s (%s)  new %s  via %s%s", vlog::thou(cached).c_str(), vlog::thou(n_prompt).c_str(),
                                 vlog::pct(cached, n_prompt).c_str(), vlog::thou(n_prompt - cached).c_str(), src,
                                 adopted_from >= 0 ? vlog::fmt("  adopted-from %d", adopted_from).c_str() : ""));
    }
    return Admit::Started;
}

bool Service::evict_idle(int keep, bool force) {
    int evictable = 0, last = -1;
    for (int i = 0; i < int(slots_.size()); ++i) {
        const Slot& s = slots_[size_t(i)];
        if (i == keep || s.running || be_.slot_pages(i) <= 0) continue;
        ++evictable;
        last = i;
    }
    const bool any_running = std::any_of(slots_.begin(), slots_.end(), [](const Slot& s) { return s.running; });
    if (evictable <= 1 && any_running && !force) {
        // The -1 reserve: while work is in progress the last idle cache is held back instead of freeing every
        // parallel slot for one job. It is given back once the last job is reaped (any_running then falls and
        // the next eviction takes it), or immediately when `force` breaks the reserve -- grow() uses that only
        // as a last resort so a reservation never truncates the running answer.
        if (reserve_held_ != last) {
            reserve_held_ = last;
            if (last >= 0)
                vline("slot", vlog::fmt("holding slot %d back as reserve (-1): work in progress, its %s cached tokens stay", last, vlog::thou(long(slots_[size_t(last)].tape.size())).c_str()),
                      vlog::Tone::Warn);
        }
        return false;
    }
    reserve_held_ = -1;
    if (!evictable) return false;
    int victim = -1;
    for (int i = 0; i < int(slots_.size()); ++i) {
        const Slot& s = slots_[size_t(i)];
        if (i == keep || s.running || be_.slot_pages(i) <= 0) continue;
        if (victim < 0 || s.used < slots_[size_t(victim)].used) victim = i;
    }
    if (victim < 0) return false;
    Slot& s = slots_[size_t(victim)];
    const int back = cur_, pages = be_.slot_pages(victim);
    const size_t n = s.tape.size();
    select_slot_(victim);
    be_.reset();
    s.tape.clear();
    s.band = 0;
    release_ckpts(s, -1);
    if (back >= 0) select_slot_(back);
    vline("slot", vlog::fmt("evicted slot %d (idle): %s tokens, %d page%s back to the pool  %s", victim, vlog::thou(long(n)).c_str(), pages, pages == 1 ? "" : "s",
                            pool_note().c_str()),
          vlog::Tone::Warn);
    return be_.slot_pages(victim) == 0;
}

bool Service::grow(Job& j, int positions) {
    if (positions <= j.reserved) return true;
    const Backend::Pool pl = be_.pool();
    int to = pl.page > 0 ? (positions + pl.page - 1) / pl.page * pl.page : positions;
    if (be_.n_ctx() > 0) to = std::max(positions, std::min(to, be_.n_ctx()));
    for (;;) {
        if (be_.reserve(to)) {
            j.reserved = to;
            return true;
        }
        if (to > positions && be_.reserve(positions)) {
            j.reserved = positions;
            return true;
        }
        // Normal eviction first (the -1 reserve holds the last idle cache back); only when the running answer
        // itself would otherwise truncate is the reserve broken.
        if (!evict_idle(j.slot) && !evict_idle(j.slot, true)) return false;
    }
}

// ---- the scheduler --------------------------------------------------------------------------------

void Service::resume(Job& j) {
    const RidScope rid_scope(rid_, j.rid);
    select_slot_(j.slot);
    j.task.h.resume();
    if (j.task.h.done() && j.task.h.promise().error) {
        std::string what = "unknown";
        try {
            std::rethrow_exception(j.task.h.promise().error);
        } catch (const std::exception& e) {
            what = e.what();
        } catch (...) {
        }
        std::fprintf(stderr, "serve: request failed: %s\n", what.c_str());
        select_slot_(j.slot);
        be_.reset();
        slots_[size_t(j.slot)].tape.clear();
        release_ckpts(slots_[size_t(j.slot)], -1);
        if (!j.conn->headers_sent()) j.conn->respond(500, "application/json", error_json(what, "server_error"));
    }
}

void Service::decode_step(Job* const* jobs, int n) {
    if (n == 1) {
        Job& j = *jobs[0];
        const RidScope rid_scope(rid_, j.rid);
        try {
            select_slot_(j.slot);
            if (j.row.pick && j.row.room > 1) j.row.n = be_.decode_spec(j.row.token, j.row.pos, j.row.room, *j.row.pick, j.row.next);
            else if (j.row.want_logits) j.row.logits = be_.forward(j.row.token, j.row.pos, true);
            else j.row.greedy = be_.forward_greedy(j.row.token, j.row.pos);
        } catch (const std::exception& e) {
            j.failed = true;
            j.error = e.what();
        }
        return;
    }
    std::vector<Backend::Row> rows;
    for (int i = 0; i < n; ++i) rows.push_back(jobs[i]->row);
    bool ok = false;
    std::string why = "the batched step failed";
    try {
        ok = be_.forward_batch(rows.data(), n);
    } catch (const std::exception& e) {
        why = e.what();
    }
    cur_ = -1;  // the backend may have moved
    for (int i = 0; i < n; ++i) {
        jobs[i]->row = rows[size_t(i)];
        if (!ok) {
            jobs[i]->failed = true;
            jobs[i]->error = why;
        }
    }
}

void Service::prefill_step(Job* const* jobs, int n) {
    if (n == 1) {
        Job& j = *jobs[0];
        const RidScope rid_scope(rid_, j.rid);
        try {
            select_slot_(j.slot);
            be_.prefill(j.pf_run.tokens, j.pf_run.n, j.pf_run.pos0);
        } catch (const std::exception& e) {
            j.failed = true;
            j.error = e.what();
        }
        return;
    }
    const int chunk = std::max(1, be_.prefill_chunk());
    const int min_b = std::max(1, be_.prefill_batch_min());
    const int share = std::max(min_b, chunk / n);
    std::vector<batch::PrefillRun> runs;
    runs.reserve(size_t(n));
    int used = 0;
    int m = 0;
    for (int i = 0; i < n && m < batch::PrefillBatchPlan::kMaxRuns; ++i) {
        batch::PrefillRun r = jobs[i]->pf_run;
        const int cap = std::min(r.n, std::min(share, chunk - used));
        if (cap < 1) break;
        r.n = cap;
        jobs[i]->pf_run.n = cap;
        runs.push_back(r);
        used += cap;
        ++m;
    }
    bool ok = true;
    std::string why;
    try {
        be_.prefill_runs(runs.data(), m);
    } catch (const std::exception& e) {
        ok = false;
        why = e.what();
    }
    cur_ = -1;
    for (int i = 0; i < m; ++i) {
        if (!ok) {
            jobs[i]->failed = true;
            jobs[i]->error = why;
        }
    }
    for (int i = m; i < n; ++i) jobs[i]->pf_run.n = 0;  // deferred to next tick
}

void Service::tick() {
    // Admission in arrival order. A request pinned to a taken slot lets the next ones pass; one without pool room does not.
    for (size_t i = 0; i < queue_.size();) {
        Job& q = *queue_[i];
        if (q.conn->peer_gone()) {
            ++stats_.aborted;
            queue_.erase(queue_.begin() + long(i));
            continue;
        }
        if (q.blocked_at == freed_) break;
        Admit a = Admit::Refused;
        try {
            a = admit(q);
        } catch (const std::exception& e) {  // the backend failed under it: its slot starts over
            if (q.slot >= 0) {
                select_slot_(q.slot);
                be_.reset();
                slots_[size_t(q.slot)].tape.clear();
                release_ckpts(slots_[size_t(q.slot)], -1);
            }
            reply_error(*q.conn, 500, std::string("backend failure: ") + e.what(), "server_error");
        }
        if (a == Admit::SlotBusy) {
            ++i;
            continue;
        }
        if (a == Admit::NoRoom) {
            q.blocked_at = freed_;
            break;
        }
        std::unique_ptr<Job> j = std::move(queue_[i]);
        queue_.erase(queue_.begin() + long(i));
        if (a == Admit::Started) {
            j->task = run(*j);
            jobs_.push_back(std::move(j));
        }
    }
    // Speculation cycles, then at most one piece of one prompt. Short reads go at once, so a new request joins the batch soon.
    // While answers are decoding, a piece of a long read that took T is followed by T of decoding before the next such piece.
    const bool decoding = std::any_of(jobs_.begin(), jobs_.end(), [](const std::unique_ptr<Job>& j) { return j->decoding; });
    const double t_cycles = now_s();
    for (const std::unique_ptr<Job>& j : jobs_)
        if (!j->task.done() && j->wait == Job::Wait::Cycle) resume(*j);
    owed_ -= now_s() - t_cycles;
    if (owed_ < 0 || !decoding) owed_ = 0;
    for (size_t k = 0, n = jobs_.size(); k < n; ++k) {
        const size_t i = (turn_next_ + k) % n;
        Job& j = *jobs_[i];
        if (j.task.done() || j.wait != Job::Wait::Turn) continue;
        const bool long_read = j.pr.tokens.size() >= slots_[size_t(j.slot)].tape.size() + kLongRead;
        if (long_read && owed_ > 0) continue;
        turn_next_ = i + 1;
        const double t_read = now_s();
        resume(j);
        if (long_read && decoding) owed_ += now_s() - t_read;
        if (!be_.prefill_runs_ok()) break;  // packed prefill lets multiple Turn jobs advance to Wait::Prefill together
    }
    // Every job queued at Wait::Prefill runs together in one packed multi-slot prefill pass.
    {
        std::vector<Job*> pf;
        for (const std::unique_ptr<Job>& j : jobs_)
            if (!j->task.done() && j->wait == Job::Wait::Prefill) pf.push_back(j.get());
        if (!pf.empty()) {
            const double t_pf = now_s();
            prefill_step(pf.data(), int(pf.size()));
            if (decoding) owed_ += now_s() - t_pf;
            for (Job* j : pf)
                if (j->pf_run.n > 0 || j->failed) resume(*j);
        }
    }
    // Every job at a decode step takes it now, as many at once as the backend can.
    std::vector<Job*> at;
    for (const std::unique_ptr<Job>& j : jobs_)
        if (!j->task.done() && j->wait == Job::Wait::Step) at.push_back(j.get());
    const size_t most = size_t(std::max(1, be_.batch_max()));
    const double t_steps = now_s();
    for (size_t a = 0; a < at.size(); a += most) {
        const int m = int(std::min(most, at.size() - a));
        decode_step(at.data() + a, m);
        for (int i = 0; i < m; ++i) resume(*at[a + size_t(i)]);
    }
    owed_ -= now_s() - t_steps;
    for (size_t i = 0; i < jobs_.size();) {
        if (!jobs_[i]->task.done()) {
            ++i;
            continue;
        }
        slots_[size_t(jobs_[i]->slot)].running = false;
        jobs_.erase(jobs_.begin() + long(i));
        ++freed_;
    }
}

void Service::serve(http::Server& server, const std::atomic<bool>& stop) {
    concurrent_ = true;
    while (!stop.load(std::memory_order_relaxed)) {
        http::Server::Incoming in;
        int wait = jobs_.empty() && queue_.empty() ? 50 : 0;
        for (int k = 0; k < 64 && server.next(&in, wait); ++k, wait = 0) {
            const http::Request& rq = in.request;
            const bool chat = rq.method == "POST" && (rq.path == "/v1/chat/completions" || rq.path == "/chat/completions") && authorized(rq);
            try {
                if (!chat) handle(rq, *in.conn);
                else if (std::unique_ptr<Job> j = prepare(rq, *in.conn)) {
                    j->own = std::move(in.conn);
                    queue_.push_back(std::move(j));
                }
            } catch (const std::exception& e) {
                if (in.conn && !in.conn->headers_sent()) in.conn->respond(500, "application/json", error_json(e.what(), "server_error"));
            }
            in.conn.reset();
        }
        tick();
        if (jobs_.empty() && queue_.empty()) vlog::settle();   // between turns, never inside one
    }
    for (const std::unique_ptr<Job>& j : jobs_) slots_[size_t(j->slot)].running = false;
    jobs_.clear();
    queue_.clear();
    concurrent_ = false;
}

Task Service::run(Job& j) {
    const http::Request& rq = j.rq;
    http::Conn& conn = *j.conn;
    const ChatRequest& cr = j.cr;
    const Prompt& pr = j.pr;
    Slot& ses = slots_[size_t(j.slot)];
    std::vector<int32_t>& tape = ses.tape;
    const int n_prompt = int(pr.tokens.size());
    const size_t last = size_t(n_prompt) - 1;
    const size_t keep = j.keep;
    const int cached = int(keep), restored_from = j.restored_from, adopted_from = j.adopted_from, max_new = j.max_new;
    const double t_start = j.t_start;
    const char* how = j.how;
    // Another request is decoding: this one's steps are batched with it, and speculation stands down.
    auto contended = [&] {
        return std::any_of(jobs_.begin(), jobs_.end(), [&](const std::unique_ptr<Job>& o) { return o.get() != &j && o->decoding && !o->task.done(); });
    };

    const std::string id = new_id("chatcmpl-");
    const int64_t created = int64_t(std::time(nullptr));
    const std::string model = cfg_.model_id;
    const bool stream = cr.stream;

    auto base_chunk = [&](const char* object) {
        Value c = Value::object();
        c.set("id", Value::string(id));
        c.set("object", Value::string(object));
        c.set("created", Value::integer(created));
        c.set("model", Value::string(model));
        return c;
    };
    auto delta_chunk = [&](Value delta, const Value& finish, const Value& logprobs) {
        Value c = base_chunk("chat.completion.chunk");
        Value ch = Value::object();
        ch.set("index", Value::integer(0));
        ch.set("delta", std::move(delta));
        ch.set("finish_reason", finish);
        if (!logprobs.is_null()) ch.set("logprobs", logprobs);
        Value choices = Value::array();
        choices.push(ch);
        c.set("choices", choices);
        return c;
    };

    double last_write = now_s();
    bool aborted = false;
    auto send_chunk = [&](const Value& v) {
        if (!conn.write_chunk(sse(v))) aborted = true;
        last_write = now_s();
    };
    // logprobs the way vLLM and llama-server report them: the chosen token's log-probability and the top few
    // alternatives, one entry per generated token in generation order. v1 reports what the request path saw — the
    // speculation window stands down when logprobs are asked (below), so every recorded entry is one real step.
    // Streamed deltas may merge or split tokens' text, so the whole table rides the final chunk instead of riding
    // the deltas; aligning deltas to tokens is a later job.
    struct LpEntry {
        int32_t tok = -1;
        float lp = 0.f;
        std::vector<std::pair<int32_t, float>> top;
    };
    std::vector<LpEntry> lps;
    auto lp_json = [&]() {
        auto entry = [&](int32_t tk, float lp) {
            const std::string s = tok_.decode(&tk, 1);
            Value o = Value::object();
            Value bytes = Value::array();
            for (unsigned char c : s) bytes.push(Value::integer(c));
            o.set("token", Value::string(s));
            o.set("bytes", bytes);
            o.set("logprob", Value::number(lp));
            return o;
        };
        Value content = Value::array();
        for (const LpEntry& e : lps) {
            Value o = entry(e.tok, e.lp);
            Value top = Value::array();
            for (const std::pair<int32_t, float>& kv : e.top) top.push(entry(kv.first, kv.second));
            o.set("top_logprobs", top);
            content.push(o);
        }
        Value out = Value::object();
        out.set("content", content);
        return out;
    };
    if (stream) {
        if (!conn.begin_stream()) aborted = true;
        Value d = Value::object();
        d.set("role", Value::string("assistant"));
        d.set("content", Value::string(""));
        if (!aborted) send_chunk(delta_chunk(d, Value::null(), Value::null()));
    }

    // ---- the message being built ----
    chat::OutputParser parser(pr.opens_think, cr.tools, cr.tools_on);
    std::vector<chat::Event> events;
    chat::Message msg;
    Value tool_calls_json = Value::array();
    int call_index = 0;
    auto call_json = [&](const chat::ToolCall& tc, bool with_index, int index) {
        Value f = Value::object();
        f.set("name", Value::string(tc.name));
        f.set("arguments", Value::string(jinja::json_compact(tc.arguments)));
        Value c = Value::object();
        if (with_index) c.set("index", Value::integer(index));
        c.set("id", Value::string(new_id("call_").substr(0, 5 + 24)));
        c.set("type", Value::string("function"));
        c.set("function", f);
        return c;
    };
    auto drain = [&]() {
        for (chat::Event& e : events) {
            if (e.kind == chat::Event::Call) {
                msg.calls.push_back(e.call);
                if (stream) {
                    Value d = Value::object();
                    Value arr = Value::array();
                    arr.push(call_json(e.call, true, call_index));
                    d.set("tool_calls", arr);
                    if (!aborted) send_chunk(delta_chunk(d, Value::null(), Value::null()));
                } else tool_calls_json.push(call_json(e.call, false, call_index));
                ++call_index;
                continue;
            }
            std::string& acc = e.kind == chat::Event::Reasoning ? msg.reasoning : msg.content;
            acc += e.text;
            if (e.kind == chat::Event::Reasoning) msg.has_reasoning = true;
            if (stream && !aborted) {
                Value d = Value::object();
                d.set(e.kind == chat::Event::Reasoning ? "reasoning_content" : "content", Value::string(e.text));
                send_chunk(delta_chunk(d, Value::null(), Value::null()));
            }
        }
        events.clear();
    };

    // ---- prefill ----
    double t_prefill = 0, t_decode = 0;
    int n_gen = 0;
    std::string finish;
    try {
        const double t0 = now_s();
        Sampler sampler(cr.sampling, uint64_t(std::chrono::steady_clock::now().time_since_epoch().count()) ^ counter_);
        Sampler::Guards guards;
        guards.token_flags = token_flags_.empty() ? nullptr : token_flags_.data();
        guards.token_flags_n = int(token_flags_.size());
        guards.think_start_id = think_start_id_;
        guards.think_end_id = think_end_id_;
        guards.in_think = pr.opens_think;
        sampler.configure_guards(guards);
        const bool greedy = cr.sampling.temperature <= 0 && cr.sampling.presence_penalty == 0.0 &&
                            cr.sampling.dry_multiplier <= 0.0 && !cr.sampling.think_orbit_guard &&
                            cr.sampling.think_soft_budget <= 0 && cr.sampling.think_hard_budget <= 0;
        const int nv = be_.n_vocab();
        // The selected token's log-probability plus the row's top few, in place: O(n_vocab) per generated token, nothing
        // against the step's own cost. log-sum-exp with the max cancelled first; the top few by nth_element.
        const int lpk = std::min(cr.logprobs, nv);
        std::vector<std::pair<float, int>> lpbuf;
        auto record = [&](const float* lg, int32_t pick_tok) {
            if (!lg || nv <= 0 || pick_tok < 0 || pick_tok >= nv) return;
            if (lpbuf.empty()) lpbuf.resize(size_t(nv));
            for (int i = 0; i < nv; ++i) lpbuf[size_t(i)] = { lg[i], i };
            if (lpk > 0)
                std::nth_element(lpbuf.begin(), lpbuf.begin() + (lpk - 1), lpbuf.end(),
                                 [](const std::pair<float, int>& a, const std::pair<float, int>& b) { return a.first > b.first; });
            float mx = lg[0];
            for (int i = 1; i < nv; ++i)
                if (lg[i] > mx) mx = lg[i];
            double sum = 0.0;
            for (int i = 0; i < nv; ++i) sum += std::exp(double(lg[i]) - double(mx));
            const float lse = mx + float(std::log(sum));
            LpEntry e;
            e.tok = pick_tok;
            e.lp = lg[pick_tok] - lse;
            for (int i = 0; i < lpk; ++i) e.top.push_back({ lpbuf[size_t(i)].second, lpbuf[size_t(i)].first - lse });
            std::sort(e.top.begin(), e.top.end(), [](const std::pair<int32_t, float>& a, const std::pair<int32_t, float>& b) { return a.second > b.second; });
            lps.push_back(std::move(e));
        };
        // One backend step on `tok` at `pos` (ask), and the token chosen from its logits (chosen). Temperature 0 asks the
        // backend for the greedy token alone (a GPU backend then never copies the logits to the host) — unless
        // logprobs were asked: then the row crosses to the host once and feeds both the choice and the record.
        auto ask = [&](int32_t tok, int pos) {
            j.row.slot = j.slot;
            j.row.token = tok;
            j.row.pos = pos;
            j.row.want_logits = !(greedy && cr.logprobs <= 0);
            j.row.greedy = -1;
            j.row.logits = nullptr;
            j.row.pick = nullptr;
            j.row.room = 1;
            j.row.n = 0;
        };
        auto chosen = [&](const Backend::Row& row) -> int32_t {
            if (!row.want_logits) return row.greedy;
            const int32_t next = greedy ? Sampler::argmax(row.logits, nv) : sampler.sample(row.logits, nv);
            if (cr.logprobs > 0) record(row.logits, next);
            return next;
        };
        // Between backend calls: let other connections be served, notice a client that left, keep the stream alive.
        auto yield_ = [&]() {
            const int n = conn.yield();
            if (vl_ >= 2 && n > 0) vline("yield", vlog::fmt("answered %d light request%s (health, props, slots) while working", n, n == 1 ? "" : "s"));
        };
        auto client_ok = [&]() {
            yield_();
            if (conn.peer_gone()) {
                aborted = true;
                return false;
            }
            if (stream && cfg_.keepalive_ms > 0 && (now_s() - last_write) * 1000 > cfg_.keepalive_ms) {
                if (!conn.write_chunk(": keep-alive\n\n")) aborted = true;
                last_write = now_s();
            }
            return !aborted;
        };

        // Where to take checkpoints while reading: message boundaries from the restore point on. Every cut costs a
        // pass over the weights, so a plain boundary is skipped when it would leave a piece shorter than
        // checkpoint_gap (and never shorter than the backend's batch minimum: that piece would run token by token,
        // slower and with other rounding) on either side. Two are always taken, floored only at one batch: the
        // generation prompt of a user turn (the checkpoint the next user turn restores) and the end of the opening
        // (the first boundary -- what a new conversation with the same system prompt restores).
        std::vector<size_t> cuts;
        std::vector<Kind> cut_kind;
        if (n_snaps_ > 0 && boundary_tok_ >= 0) {
            const Value* lm = cr.messages.is_list() && !cr.messages.list().empty() ? &cr.messages.list().back() : nullptr;
            const bool user_turn = lm && lm->get_str("role") == "user";
            const size_t min_piece = size_t(std::max({1, be_.prefill_batch_min(), cfg_.checkpoint_gap > 0 ? cfg_.checkpoint_gap : be_.cut_min_tokens()}));
            std::vector<size_t> bounds;
            for (size_t b = 1; b <= last; ++b)
                if (pr.tokens[b] == boundary_tok_) bounds.push_back(b);
            // Where cuts are dear (experts that stream), a plain cut lands on a whole number of chunks past the last one: the pass
            // that reads the chunk ends there anyway, so the checkpoint is a copy of state that exists, not a pass of its own.
            const size_t cq = size_t(std::max(1, be_.prefill_chunk()));
            const bool by_chunks = cq > 1 && min_piece >= cq;
            size_t prev = keep;
            for (size_t k = 0; k < bounds.size(); ++k) {
                const size_t b = bounds[k];
                if (b < keep) continue;
                const Kind kind = user_turn && k + 1 == bounds.size() ? Kind::Head : b == j.opening ? Kind::Root : Kind::Plain;
                size_t at = b;
                if (kind == Kind::Plain && by_chunks && b != keep) {
                    const size_t whole = (b - prev) / cq;
                    if (whole == 0) continue;
                    at = prev + whole * cq;
                }
                // A cut ends the piece before it, and a piece must not end on an image row (the backend refuses
                // one, and its boundary would move anyway): a cut whose previous row is an image row is not taken --
                // the next boundary, or the prompt's end, is.
                if (at > keep && !pr.rows.empty() && vision::is_image_token(pr.tokens[at - 1])) continue;
                if (at != keep) {
                    // The two guaranteed anchors each need only one batch on their sides (the head's tail is the
                    // generation prompt itself, so nothing follows it); a plain boundary needs the full min_piece
                    // on both, or one of its pieces would run token by token.
                    const size_t batch_min = size_t(std::max(1, be_.prefill_batch_min()));
                    const size_t before = kind == Kind::Plain ? min_piece : batch_min;
                    const size_t after = kind == Kind::Head ? 0 : kind == Kind::Plain ? min_piece : batch_min;
                    if (at - prev < before || last - at < after) continue;
                }
                cuts.push_back(at);
                cut_kind.push_back(kind);
                prev = at;
            }
        }

        // The prompt without its logits, in the backend's chunks; the last token runs the head and gives the first sample.
        const size_t chunk = size_t(std::max(1, be_.prefill_chunk()));
        size_t next_cut = 0;
        // -v: the prompt is reported in pieces (up to each checkpoint, or 16,384 tokens when they are further apart). A piece is
        // closed with a sync, so its time is its own; the extra syncs only exist while the log is on.
        size_t n_pieces = 0, piece_no = 0, piece_from = keep;
        double piece_t0 = now_s();
        if (vl_ >= 1 && last > keep) {
            n_pieces = 1;
            for (size_t c : cuts)
                if (c > keep && c < last) ++n_pieces;
        }
        auto piece_done = [&](size_t upto, bool at_cut) {
            if (upto == last) be_.sync();
            const double t = now_s();
            const size_t n = upto - piece_from;
            if (at_cut || upto == last) ++piece_no;
            vline("prefill", vlog::fmt("%s  %s tok  pos %s..%s  %s  %s", at_cut || upto == last ? vlog::fmt("piece %zu/%zu", piece_no, n_pieces).c_str() : vlog::fmt("piece %zu/%zu...", piece_no + 1, n_pieces).c_str(),
                                       vlog::thou(long(n)).c_str(), vlog::thou(long(piece_from)).c_str(), vlog::thou(long(upto)).c_str(), vlog::ms((t - piece_t0) * 1000).c_str(),
                                       vlog::rate(double(n), t - piece_t0).c_str()));
            piece_from = upto;
            piece_t0 = t;
        };
        // A prime (max_tokens 1, not streamed: the 503 needs unsent headers) steps aside for a waiting request after any piece.
        const bool yields = cr.max_tokens == 1 && !stream;
        if (last > keep) be_.prompt_ahead(pr.tokens.data(), int(last), int(keep));
        for (size_t i = keep; i < last && client_ok();) {
            while (next_cut < cuts.size() && cuts[next_cut] < i) ++next_cut;
            if (vl_ >= 1 && i > piece_from && next_cut < cuts.size() && cuts[next_cut] == i) piece_done(i, true);
            if (next_cut < cuts.size() && cuts[next_cut] == i) {
                take_ckpt(ses, i, cut_kind[next_cut]);
                ++next_cut;
            }
            if (yields && i > keep) {  // the tape is exactly what was read: consecutive, last piece whole
                const bool w = concurrent_ ? std::any_of(queue_.begin(), queue_.end(), [](const std::unique_ptr<Job>& q) { return !q->wants_opening; }) : conn.waiting();
                if (vl_ >= 2 && !w) vline("yield", vlog::fmt("after %s of %s prompt tokens: no request waiting, reading on", vlog::thou(long(i)).c_str(), vlog::thou(n_prompt).c_str()));
                if (w) {
                    preempt(j);
                    co_return;
                }
            }
            const size_t stop = next_cut < cuts.size() ? std::min(cuts[next_cut], last) : last;
            size_t n = std::min(chunk, stop - i);  // never cut for the others' sake: a piece has a large fixed cost
            if (!pr.rows.empty()) {
                // prefill_rows ends a piece with a single decode step, whose rope is the cache row plus the slot's
                // shift: exact only for plain text, so a piece must not end inside an image. The boundary moves --
                // back to the last plain-text row, or past the image when the whole piece is image (then the piece
                // runs longer than a chunk: the window pass streams it either way, and a swallowed cut is skipped
                // at the top of the loop).
                n = vision::prefill_piece_len(pr.tokens, i, n, last);
                if (n == 0) throw std::runtime_error("the prompt's image rows run to its end: no plain-text row to end a prefill piece at");
            }
            be_.prompt_end(int(last) + 1);
            if (!pr.rows.empty()) {
                be_.prefill_rows(pr.tokens.data() + i, &pr.rows[i], int(n), int(i));
            } else if (concurrent_ && be_.prefill_runs_ok()) {
                j.pf_run = batch::PrefillRun{j.slot, pr.tokens.data() + i, int(n), int(i)};
                n = size_t(co_await PrefillOf{j});
            } else {
                be_.prefill(pr.tokens.data() + i, int(n), int(i));
            }
            tape.insert(tape.end(), pr.tokens.begin() + long(i), pr.tokens.begin() + long(i + n));
            i += n;
            if (yields) be_.sync();  // the check above then sees the device at the tape's end, not a few pieces behind it
            if (vl_ >= 1 && i - piece_from >= 16384 && !(next_cut < cuts.size() && cuts[next_cut] == i)) piece_done(i, false);
            if (i < last) co_await Suspend{j, Job::Wait::Turn};
        }
        int32_t t = -1;
        if (!aborted && client_ok()) {
            if (vl_ >= 1 && last > piece_from) piece_done(last, true);
            if (next_cut < cuts.size() && cuts[next_cut] == last) take_ckpt(ses, last, cut_kind[next_cut]);
            const double t_head = now_s();
            ask(pr.tokens[last], int(last));
            t = chosen(co_await StepOf{j});
            tape.push_back(pr.tokens[last]);
            if (vl_ >= 1) vline("prefill", vlog::fmt("last token + first sample  %s", vlog::ms((now_s() - t_head) * 1000).c_str()));
        }
        t_prefill = now_s() - t0;

        // ---- decode ----
        const double t1 = now_s();
        StopMatcher stops(cr.stop);
        std::string utf8_pending;
        bool stop_hit = false;
        // Speculation: a run of the backend can choose several tokens at once. `known` holds those after t; all but the last
        // were read already (they are on the tape), so while it is not empty t is not fed again.
        // Speculation stands down when logprobs are asked: a speculation window's rows are sampled for acceptance, not
        // recorded, and v1 would rather report fewer tokens than fewer-true ones.
        const bool spec = cfg_.speculate && be_.spec_ready() && cr.logprobs <= 0;
        Backend::SpecPick pick;
        pick.greedy = greedy;
        pick.row = [&](const float* lg, int32_t draft, bool* kept) { return sampler.sample_draft(lg, nv, draft, kept); };
        pick.stop = [&](int32_t tok) { return is_eog(tok); };
        std::deque<int32_t> known;
        std::vector<int32_t> window(64);
        j.decoding = true;
        while (!aborted) {
            ++n_gen;
            if (is_eog(t)) {
                finish = "stop";
                break;
            }
            utf8_pending += tok_.decode(&t, 1);
            const size_t k = chat::utf8_complete_prefix(utf8_pending);
            std::string text = chat::utf8_sanitize(std::string_view(utf8_pending).substr(0, k));
            utf8_pending.erase(0, k);
            const std::string released = stops.push(text, &stop_hit);
            if (!released.empty()) parser.feed(released, &events);
            drain();
            if (stop_hit) {
                finish = "stop";
                break;
            }
            if (n_gen >= max_new) {
                finish = "length";
                break;
            }
            // Same client-liveness check as prefill: yield, notice a client that left, and keep the stream alive.
            if (!client_ok()) {
                aborted = true;
                break;
            }
            if (!known.empty()) {
                t = known.front();
                known.pop_front();
                continue;
            }
            // Answer reserve: if the request has a finite budget (>= 512) and we're still inside <think>
            // with <= 128 tokens remaining, force </think> so the user gets an actual answer.
            if (cr.sampling.think_orbit_guard && sampler.in_think() && max_new >= 512 && max_new - n_gen <= 128)
                sampler.set_force_end_think(true);
            const int32_t fed = t;
            const int pos = int(tape.size());
            if (!grow(j, pos + 1)) {  // the pool is full of running requests
                cut_(pos);
                finish = "length";
                break;
            }
            const int ahead = be_.n_ctx() > 0 ? std::min(pos + 9, be_.n_ctx()) : pos + 9;  // the positions a run of guesses may reach
            if (spec && !contended() && grow(j, ahead)) {
                const int room = std::max(1, std::min(max_new - n_gen, int(window.size())));
                const int n = be_.decode_spec(fed, pos, room, pick, window.data());
                tape.push_back(fed);
                for (int k = 0; k + 1 < n; ++k) tape.push_back(window[size_t(k)]);
                for (int k = 1; k < n; ++k) known.push_back(window[size_t(k)]);
                t = window[0];
                co_await Suspend{j, Job::Wait::Cycle};
            } else {  // others are decoding: the step is batched with theirs, and guesses take the pass's spare rows
                ask(fed, pos);
                if (spec && grow(j, ahead)) {
                    j.row.pick = &pick;
                    j.row.room = std::max(1, std::min({max_new - n_gen, 8, ahead - pos - 1}));
                }
                const Backend::Row& r = co_await StepOf{j};
                tape.push_back(fed);
                if (r.n > 0) {
                    for (int k = 0; k + 1 < r.n; ++k) tape.push_back(r.next[k]);
                    for (int k = 1; k < r.n; ++k) known.push_back(r.next[k]);
                    t = r.next[0];
                } else {
                    t = chosen(r);
                }
            }
        }
        t_decode = now_s() - t1;
        if (vl_ >= 1 && (sampler.orbit_nudges() > 0 || sampler.dry_hits() > 0))
            vline("guard", vlog::fmt("dry_hits %d  think_nudges %d  think_tok %d",
                                     sampler.dry_hits(), sampler.orbit_nudges(), sampler.think_tokens()));
        if (!aborted) {
            if (!stop_hit) {
                if (!utf8_pending.empty()) {
                    bool dummy = false;
                    const std::string rest = stops.push(chat::utf8_sanitize(utf8_pending), &dummy);
                    if (!rest.empty()) parser.feed(rest, &events);
                    if (dummy) stop_hit = true;
                }
                if (!stop_hit) {
                    const std::string rest = stops.flush();
                    if (!rest.empty()) parser.feed(rest, &events);
                }
            }
            parser.finish(&events);
            drain();
        }
    } catch (const std::exception& e) {
        be_.reset();
        tape.clear();
        release_ckpts(ses, -1);
        stats_.tape_tokens = 0;
        ++stats_.aborted;
        if (vl_ >= 1) vline("error", vlog::fmt("backend failure: %s; slot %d reset", e.what(), j.slot), vlog::Tone::Bad);
        else if (cfg_.log) std::fprintf(stderr, "serve: backend failure: %s\n", e.what());
        if (!conn.headers_sent()) conn.respond(500, "application/json", "{\"error\":{\"message\":\"backend failure\",\"type\":\"server_error\",\"param\":null,\"code\":null}}");
        co_return;
    }

    stats_.last_prompt_tokens = n_prompt;
    stats_.last_cached_tokens = cached;
    stats_.last_completion_tokens = n_gen;
    stats_.tape_tokens = int(tape.size());
    stats_.prompt_tokens += uint64_t(std::max(0, n_prompt - cached));
    stats_.prompt_us += uint64_t(std::max(0.0, t_prefill) * 1e6);
    stats_.predicted_tokens += uint64_t(std::max(0, n_gen));
    stats_.predicted_us += uint64_t(std::max(0.0, t_decode) * 1e6);
    if (aborted) {
        ++stats_.aborted;
        if (vl_ >= 1)
            vline("warn", vlog::fmt("client left: prompt %s cached %s gen %s after %s  (slot %d keeps %s tokens)", vlog::thou(n_prompt).c_str(), vlog::thou(cached).c_str(),
                                    vlog::thou(n_gen).c_str(), vlog::ms((now_s() - t_start) * 1000).c_str(), j.slot, vlog::thou(long(tape.size())).c_str()),
                  vlog::Tone::Warn);
        else if (cfg_.log)
            std::fprintf(stderr, "serve: client left: prompt=%d cached=%d gen=%d after %.2fs\n", n_prompt, cached, n_gen, now_s() - t_start);
        co_return;
    }
    ++stats_.completed;
    vlog::note(stats_.completed.load(std::memory_order_relaxed));
    if (finish == "stop" && !msg.calls.empty()) finish = "tool_calls";
    if (msg.has_reasoning)
        remember_thinking(cr.messages,
                          thinking_key(msg.content.empty() && !msg.calls.empty() ? Value::null() : Value::string(msg.content), tool_calls_json),
                          msg.reasoning);

    // ---- the answer ----
    const int n_new = n_prompt - cached;
    auto rate = [](int n, double s) { return s > 0 ? n / s : 0.0; };
    Value timings = Value::object();
    timings.set("slot", Value::integer(j.slot));
    if (adopted_from >= 0) timings.set("adopted_from", Value::integer(adopted_from));
    timings.set("cache_n", Value::integer(cached));
    timings.set("prompt_n", Value::integer(n_new));
    timings.set("prompt_ms", Value::number(t_prefill * 1000));
    timings.set("prompt_per_token_ms", Value::number(n_new > 0 ? t_prefill * 1000 / n_new : 0.0));
    timings.set("prompt_per_second", Value::number(rate(n_new, t_prefill)));
    timings.set("predicted_n", Value::integer(n_gen));
    timings.set("predicted_ms", Value::number(t_decode * 1000));
    timings.set("predicted_per_token_ms", Value::number(n_gen > 0 ? t_decode * 1000 / n_gen : 0.0));
    timings.set("predicted_per_second", Value::number(rate(n_gen, t_decode)));
    Value usage = Value::object();
    usage.set("prompt_tokens", Value::integer(n_prompt));
    usage.set("completion_tokens", Value::integer(n_gen));
    usage.set("total_tokens", Value::integer(n_prompt + n_gen));
    Value det = Value::object();
    det.set("cached_tokens", Value::integer(cached));
    usage.set("prompt_tokens_details", det);

    if (stream) {
        Value fin = delta_chunk(Value::object(), Value::string(finish), cr.logprobs > 0 ? lp_json() : Value::null());
        fin.set("usage", usage);
        fin.set("timings", timings);
        send_chunk(fin);
        if (cr.include_usage && !aborted) {
            Value u = base_chunk("chat.completion.chunk");
            u.set("choices", Value::array());
            u.set("usage", usage);
            u.set("timings", timings);
            send_chunk(u);
        }
        if (!aborted && !conn.write_chunk("data: [DONE]\n\n")) aborted = true;
        if (!aborted) conn.end_stream();
    } else {
        Value m = Value::object();
        m.set("role", Value::string("assistant"));
        if (msg.content.empty() && !msg.calls.empty()) m.set("content", Value::null());
        else m.set("content", Value::string(msg.content));
        if (msg.has_reasoning) m.set("reasoning_content", Value::string(msg.reasoning));
        if (!msg.calls.empty()) m.set("tool_calls", tool_calls_json);
        Value ch = Value::object();
        ch.set("index", Value::integer(0));
        ch.set("message", m);
        ch.set("finish_reason", Value::string(finish));
        if (cr.logprobs > 0) ch.set("logprobs", lp_json());
        Value choices = Value::array();
        choices.push(ch);
        Value r = base_chunk("chat.completion");
        r.set("choices", choices);
        r.set("usage", usage);
        r.set("timings", timings);
        conn.respond(200, "application/json", jinja::json_compact(r));
    }
    if (vl_ >= 1) {
        const std::string sp = be_.spec_stats();
        vline("decode", vlog::fmt("%s tok in %s  %s  finish %s%s%s", vlog::thou(n_gen).c_str(), vlog::ms(t_decode * 1000).c_str(), vlog::rate(n_gen, t_decode).c_str(),
                                  finish.c_str(), sp.empty() ? "" : "  spec ", sp.c_str()));
        const Backend::Pool pl = be_.pool();
        vline("done", vlog::fmt("%s  slot %d  prompt %s (cached %s) + gen %s  wall %s  tape %s  ckpts %zu%s%s", rq.path.c_str(), j.slot, vlog::thou(n_prompt).c_str(),
                                vlog::thou(cached).c_str(), vlog::thou(n_gen).c_str(), vlog::ms((now_s() - t_start) * 1000).c_str(), vlog::thou(long(tape.size())).c_str(),
                                ses.ck.size(), pl.positions > 0 ? "  " : "", pool_note().c_str()),
              vlog::Tone::Good);
    } else if (cfg_.log) {
        char tapeinfo[200] = "";
        if (n_snaps_ > 0 || slots_.size() > 1) {
            int n = std::snprintf(tapeinfo, sizeof tapeinfo, " slot=%d via=%s ckpts=%zu restored_at=%d", j.slot, how, ses.ck.size(), restored_from);
            if (adopted_from >= 0 && n > 0 && size_t(n) < sizeof tapeinfo) n += std::snprintf(tapeinfo + n, sizeof tapeinfo - size_t(n), " adopted_from=%d", adopted_from);
            if (const Backend::Pool pl = be_.pool(); pl.positions > 0 && n > 0 && size_t(n) < sizeof tapeinfo)
                std::snprintf(tapeinfo + n, sizeof tapeinfo - size_t(n), " pool=%d/%dpg shared=%d", pl.used_pages, pl.total_pages, pl.shared_pages);
        }
        const std::string sp = be_.spec_stats();
        std::fprintf(stderr,
                     "serve: %s stream=%d prompt=%d cached=%d gen=%d finish=%s prefill=%.2fs (%.2f tok/s) decode=%.2fs (%.2f tok/s)%s%s%s\n",
                     rq.path.c_str(), stream ? 1 : 0, n_prompt, cached, n_gen, finish.c_str(), t_prefill, rate(n_new, t_prefill), t_decode,
                     rate(n_gen, t_decode), tapeinfo, sp.empty() ? "" : " spec=", sp.c_str());
    }
}

// ---- the server's main ----------------------------------------------------------------------------

namespace {
constexpr int kAutoSlots = 8;  // --slots auto, and the GPU default on >32 GiB hosts

int auto_slots_for_host(int ctx) {
    // On <=32 GiB host RAM at long context (>=131K), cap auto slots to 4 so checkpoints & experts stay balanced.
    uint64_t ram_kb = 0;
    if (FILE* f = std::fopen("/proc/meminfo", "r")) {
        char line[256];
        while (std::fgets(line, sizeof line, f)) {
            if (std::sscanf(line, "MemTotal: %llu kB", reinterpret_cast<unsigned long long*>(&ram_kb)) == 1) break;
        }
        std::fclose(f);
    }
    const bool constrained_ram = (ram_kb > 0 && ram_kb <= 34603008ULL);  // <= 33 GiB
    return (constrained_ram && ctx >= 131072) ? 4 : kAutoSlots;
}

std::atomic<bool> g_stop{false};
void on_signal(int) { g_stop.store(true); }

void usage(const MainSpec& spec) {
    std::fprintf(stderr,
                 "usage: %s -m model.gguf | -hf org/repo[:QUANT]  [--host 127.0.0.1] [--port 8080] [--ctx auto|N|max] [--threads 6]\n"
                 "                   [--model-name NAME] [--max-tokens N (0: to the context end)] [--temperature T] [--top-k K]\n"
                 "                   [--top-p P] [--min-p P] [--presence-penalty P] [--dry-multiplier M (default 0: off)] [--dry-base B (1.75)]\n"
                 "                   [--dry-allowed-length L (4)] [--dry-penalty-last-n N (2048)] [--think-orbit-guard on|off (default on)]\n"
                 "                   [--think-soft-budget N (0)] [--think-hard-budget N (0)] (sampling defaults: the model file's) [--log-prompts] [--quiet] [-v | -vv | --dev-trace]\n"
                 "                   [--api-key KEY (repeatable; /health stays open, the rest wants Authorization: Bearer KEY)]\n"
                 "                   [--checkpoints N (shared; default 8, two per slot if more)] [--checkpoint-gap N (0: automatic)] [--preserve-thinking on|off]\n"
                 "                   [--slots auto|N (requests served side by side, as many as fit up to 8; aliases --parallel -np --sessions)] [--vram-reserve-mib 256]%s\n",
                 spec.prog, spec.gpu ? " [--min-free-gb G]\n                   [--kv auto|f16|q8|q4|limbus] [--kv-resident N (Q8 VRAM positions; 0: all)] [--prefill-planes 2] [--spec auto|mtp|ngram|dflash|dspark|off] [--ngram-n N] [--ngram-max K] [--draft-model DIR|FILE|none (default: the zoo's drafter for this model)] [--draft-quant auto|native|q8|bf16]\n                   [--draft-vocab N] [--draft-k K] [--loopcd-omega OMEGA (0..4; 0: off)] [--loopcd-ref-iter K (default: 1)] [--max-ctx N (the context cap the geometry check allows; default 262144)] [--suffix-corpus [FILE|auto] (token corpus for speculation; omitted/auto creates beside model via limbo_suffix_build)] [--wide-horizon N (the wide suffix cycle's initial horizon in tokens, 8..127; default 16)] [--ext-gate RATE (the tail-extension rate gate; default 1.015; negative: off)] [--ext-max N (the longest suffix tail, 0..4; default 4)] [--bypass-min N (the in-tape match that overrides the price model, 0..64; default 7, 8: off)]" : "");
}

}  // namespace

SamplerParams model_sampling(const gguf::File& g, SamplerParams s) {
    auto in = [&](const char* key, double lo, double hi) -> std::optional<double> {
        const auto v = g.get_float(key);
        return v && *v >= lo && *v <= hi ? v : std::nullopt;
    };
    if (auto v = in("general.sampling.temp", 0, 10)) s.temperature = *v;
    if (auto v = in("general.sampling.top_k", 0, 1e9)) s.top_k = int(*v);
    if (auto v = in("general.sampling.top_p", 0, 1)) s.top_p = *v;
    if (auto v = in("general.sampling.min_p", 0, 1)) s.min_p = *v;
    if (auto v = in("general.sampling.presence_penalty", -2, 2)) s.presence_penalty = *v;
    return s;
}

std::pair<std::string, std::string> zoo_drafter_plan(std::string_view arch, std::string_view kind, bool drafter_is_gguf,
                                                      bool spec_set, bool draft_quant_set) {
    std::string spec, quant;
    if (arch != "qwen4exp" || kind != "dflash") return {spec, quant};
    if (!spec_set) spec = "dflash";                            // auto refuses a drafter beside the MTP layer
    if (!draft_quant_set && !drafter_is_gguf) quant = "bf16";  // the checkpoint as it came
    return {spec, quant};
}

int run_main(int argc, char** argv, const MainSpec& spec) {
    MainOptions o;
    bool have_model = false, checkpoints_set = false, slots_set = false, spec_set = false, draft_quant_set = false;
    // The MainOptions fields an explicit --flag set: the settled profile never overrides these (the flag won).
    std::set<std::string> set_fields;
    std::optional<double> temperature, top_k, top_p, min_p, presence_penalty;  // flags: they beat the model file
    std::optional<double> dry_multiplier, dry_base;
    std::optional<int> dry_allowed_length, dry_penalty_last_n, think_soft_budget, think_hard_budget;
    std::optional<bool> think_orbit_guard;
    for (int i = 1; i < argc; ++i) {
        auto is = [&](const char* a) { return std::strcmp(argv[i], a) == 0; };
        auto val = [&]() -> const char* { return i + 1 < argc ? argv[++i] : nullptr; };
        const char* v = nullptr;
        if (is("-m") || is("--model")) {
            if ((v = val())) {
                o.model = v;
                have_model = true;
            }
        } else if ((is("-hf") || is("--hf")) && (v = val())) {
            o.hf = v;
            have_model = true;
        } else if (is("--host") && (v = val())) o.host = v;
        else if (is("--port") && (v = val())) o.port = std::atoi(v);
        else if (is("--ctx") && (v = val())) { o.ctx = std::string(v) == "max" ? 0 : std::string(v) == "auto" ? -1 : std::max(1, std::atoi(v)); set_fields.insert("ctx"); }
        else if ((is("-t") || is("--threads")) && (v = val())) { o.threads = std::atoi(v); set_fields.insert("threads"); }
        else if (is("--model-name") && (v = val())) o.name = v;
        else if (is("--max-tokens") && (v = val())) { o.cfg.default_max_tokens = std::atoi(v); set_fields.insert("cfg.default_max_tokens"); }
        else if (is("--temperature") && (v = val())) temperature = std::atof(v);
        else if (is("--top-k") && (v = val())) top_k = std::atoi(v);
        else if (is("--top-p") && (v = val())) top_p = std::atof(v);
        else if (is("--min-p") && (v = val())) min_p = std::atof(v);
        else if (is("--presence-penalty") && (v = val())) presence_penalty = std::clamp(std::atof(v), -2.0, 2.0);
        else if (is("--dry-multiplier") && (v = val())) dry_multiplier = std::clamp(std::atof(v), 0.0, 10.0);
        else if (is("--dry-base") && (v = val())) dry_base = std::clamp(std::atof(v), 1.0, 4.0);
        else if (is("--dry-allowed-length") && (v = val())) dry_allowed_length = std::clamp(std::atoi(v), 1, 64);
        else if (is("--dry-penalty-last-n") && (v = val())) dry_penalty_last_n = std::max(0, std::atoi(v));
        else if (is("--think-orbit-guard") && (v = val())) think_orbit_guard = std::string(v) != "off" && std::string(v) != "0" && std::string(v) != "false";
        else if (is("--think-soft-budget") && (v = val())) think_soft_budget = std::max(0, std::atoi(v));
        else if (is("--think-hard-budget") && (v = val())) think_hard_budget = std::max(0, std::atoi(v));
        else if (spec.gpu && is("--min-free-gb") && (v = val())) { o.min_free_gb = std::atof(v); set_fields.insert("min_free_gb"); }
        else if (spec.gpu && is("--kv") && (v = val())) { o.kv = std::string(v) == "seal4" ? "limbus" : v; set_fields.insert("kv"); }  // "seal4" is the deprecated alias for "limbus"; canonicalize at the door
        else if (spec.gpu && is("--kv-resident") && (v = val())) { o.kv_resident = std::atoi(v); set_fields.insert("kv_resident"); }
        else if (spec.gpu && is("--max-ctx") && (v = val())) { o.max_ctx = std::atoi(v); set_fields.insert("max_ctx"); }  // 0: use LIMBO_MAX_CTX / the 262144 default
        else if (spec.gpu && is("--prefill-planes") && (v = val())) { o.prefill_planes = std::atoi(v); set_fields.insert("prefill_planes"); }
        else if (spec.gpu && is("--spec") && (v = val())) { o.spec = v; spec_set = true; set_fields.insert("spec"); }
        else if (spec.gpu && is("--ngram-n") && (v = val())) { o.ngram_n = std::atoi(v); set_fields.insert("ngram_n"); }
        else if (spec.gpu && is("--ngram-max") && (v = val())) { o.ngram_max = std::atoi(v); set_fields.insert("ngram_max"); }
        else if (spec.gpu && is("--suffix-corpus")) {
            // Bare `--suffix-corpus` or `--suffix-corpus auto` auto-finds / auto-generates beside the model file.
            if (i + 1 < argc && argv[i + 1] && argv[i + 1][0] != '-') o.suffix_corpus = argv[++i];
            else o.suffix_corpus = "auto";
            set_fields.insert("suffix_corpus");
        }
        else if (spec.gpu && is("--wide-horizon") && (v = val())) { o.wide_horizon = std::atoi(v); set_fields.insert("wide_horizon"); }
        else if (spec.gpu && is("--ext-gate") && (v = val())) { o.ext_gate = std::atof(v); set_fields.insert("ext_gate"); }
        else if (spec.gpu && is("--ext-max") && (v = val())) { o.ext_max = std::atoi(v); set_fields.insert("ext_max"); }
        else if (spec.gpu && is("--bypass-min") && (v = val())) { o.bypass_min = std::atoi(v); set_fields.insert("bypass_min"); }
        else if (is("--preserve-thinking") && (v = val())) { o.cfg.preserve_thinking = std::string(v) != "off"; set_fields.insert("cfg.preserve_thinking"); }

        else if (spec.gpu && (is("--draft-model") || is("--dflash")) && (v = val())) {
            o.no_draft = std::string(v) == "none";
            o.draft_model = o.no_draft ? std::string() : std::string(v);
            set_fields.insert("draft_model");
        }
        else if (spec.gpu && is("--draft-quant") && (v = val())) { o.draft_quant = v; draft_quant_set = true; set_fields.insert("draft_quant"); }
        else if (spec.gpu && is("--draft-vocab") && (v = val())) { o.draft_vocab = std::atoi(v); set_fields.insert("draft_vocab"); }
        else if (spec.gpu && is("--draft-k") && (v = val())) { o.draft_k = std::atoi(v); set_fields.insert("draft_k"); }
        else if (spec.gpu && is("--loopcd-omega") && (v = val())) { o.loopcd_omega = std::atof(v); set_fields.insert("loopcd_omega"); }
        else if (spec.gpu && is("--loopcd-ref-iter") && (v = val())) { o.loopcd_ref_iter = std::atoi(v); set_fields.insert("loopcd_ref_iter"); }
        else if (is("--no-introlevel")) { o.no_introlevel = true; }
        else if (is("--checkpoints") && (v = val())) { o.cfg.checkpoints = std::atoi(v); checkpoints_set = true; set_fields.insert("cfg.checkpoints"); }
        else if (is("--checkpoint-gap") && (v = val())) { o.cfg.checkpoint_gap = std::atoi(v); set_fields.insert("cfg.checkpoint_gap"); }
        else if ((is("--slots") || is("--sessions") || is("--parallel") || is("-np")) && (v = val())) {
            o.cfg.slots = std::string(v) == "auto" ? 0 : std::atoi(v); slots_set = true; set_fields.insert("cfg.slots");
        }
        else if (is("--vram-reserve-mib") && (v = val())) { o.cfg.vram_reserve_mib = std::atoi(v); set_fields.insert("cfg.vram_reserve_mib"); }
        else if (is("--mmproj") && (v = val())) { o.cfg.mmproj = v; set_fields.insert("cfg.mmproj"); }
        else if (is("--vision-max-tokens") && (v = val())) { o.cfg.vision_max_tokens = std::atoi(v); set_fields.insert("cfg.vision_max_tokens"); }
        else if (is("--vision-threads") && (v = val())) { o.cfg.vision_threads = std::atoi(v); set_fields.insert("cfg.vision_threads"); }
        else if (is("--api-key") && (v = val())) {
            if (!*v) {
                std::fprintf(stderr, "%s: --api-key needs a non-empty key\n", spec.prog);
                return 2;
            }
            o.cfg.api_keys.emplace_back(v);
        } else if (is("--log-prompts")) o.cfg.log_prompts = true;
        else if (is("-v") || is("--verbose")) o.cfg.verbose = std::max(o.cfg.verbose, 1);
        else if (is("-vv")) o.cfg.verbose = std::max(o.cfg.verbose, 2);
        else if (is("-vvv") || is("--vvv")) { o.cfg.verbose = std::max(o.cfg.verbose, 2); vlog::note_pace(); }
        else if (is("--dev-trace")) {
            o.cfg.verbose = 3;
            ::setenv("LIMBO_Q4E_PF_LOG", "1", 0);
            ::setenv("LIMBO_Q4E_TIME", "1", 0);
            ::setenv("LIMBO_DF_PROF", "1", 0);
            ::setenv("LIMBO_V", "1", 0);
            ::setenv("LIMBO_SPEC_RING", "1", 0);
        }
        else if (is("--quiet")) o.cfg.log = false;
        else {
            usage(spec);
            return 2;
        }
    }
    if (const char* dt = std::getenv("LIMBO_DEV_TRACE"); dt && std::atoi(dt) != 0) {
        o.cfg.verbose = std::max(o.cfg.verbose, 3);
        ::setenv("LIMBO_Q4E_PF_LOG", "1", 0);
        ::setenv("LIMBO_Q4E_TIME", "1", 0);
        ::setenv("LIMBO_DF_PROF", "1", 0);
        ::setenv("LIMBO_V", "1", 0);
        ::setenv("LIMBO_SPEC_RING", "1", 0);
    }
    if (spec.gpu && o.spec != "auto" && o.spec != "mtp" && o.spec != "ngram" && o.spec != "dflash" && o.spec != "dspark" &&
        o.spec != "off") {
        std::fprintf(stderr, "%s: --spec takes auto, mtp, ngram, dflash, dspark or off, not %s\n", spec.prog, o.spec.c_str());
        return 2;
    }
    if (spec.gpu && !(o.loopcd_omega >= 0.0f && o.loopcd_omega <= kLoopcdOmegaMax)) {
        std::fprintf(stderr, "%s: --loopcd-omega takes 0..%.1f (0: off), not %g\n", spec.prog, kLoopcdOmegaMax,
                     o.loopcd_omega);
        return 2;
    }
    if ((!slots_set || o.cfg.slots == 0) && spec.gpu) o.cfg.slots = auto_slots_for_host(o.ctx);
    if (o.cfg.slots == 0) o.cfg.slots = 1;
    if (!checkpoints_set && o.cfg.slots <= 64) o.cfg.checkpoints = std::max(8, 2 * o.cfg.slots);  // >= 8, two per slot
    if (spec.gpu && o.loopcd_ref_iter < 1) {
        std::fprintf(stderr, "%s: --loopcd-ref-iter takes a loop iteration of at least 1, not %d\n", spec.prog, o.loopcd_ref_iter);
        return 2;
    }
    if (!have_model || o.ngram_n < 0 || o.ngram_n == 1 || o.ngram_n > 64 || o.ngram_max < 0 || o.ngram_max > 7 || (o.ctx > 0 && o.ctx < 16) || (o.ctx == 0 && !spec.gpu) || o.threads < 1 || o.port < 0 || o.port > 65535 || !(o.min_free_gb >= 0.0) || (spec.gpu && (o.max_ctx < 0 || o.kv_resident < 0)) || (spec.gpu && (o.prefill_planes < 1 || o.prefill_planes > 3)) || o.cfg.default_max_tokens < 0 || o.cfg.vision_max_tokens < 0 || o.cfg.vision_threads < 0 || o.cfg.checkpoints < 0 ||
        o.cfg.checkpoints > 4096 || o.cfg.checkpoint_gap < 0 || o.cfg.slots < 1 || o.cfg.slots > 64 || o.cfg.vram_reserve_mib < 0 || o.draft_k < 0 || o.draft_k > 7 || o.draft_vocab < 0 ||
        (o.draft_quant != "q8" && o.draft_quant != "bf16" && o.draft_quant != "native" && o.draft_quant != "auto") ||
        (!o.suffix_corpus.empty() && !spec.gpu) ||
        (spec.gpu && o.wide_horizon != 0 && (o.wide_horizon < 8 || o.wide_horizon > 127)) ||
        // LSP-03: the portfolio's knobs. ext_max is 0..4 (negative: off); bypass_min is 0..64 (0 keeps the default 7,
        // 8 disables the in-tape bypass); ext_gate is 0 (default), any value above it, or exactly -1 (off).
        (spec.gpu && (o.ext_max < -1 || o.ext_max > 4)) ||
        (spec.gpu && (o.bypass_min < 0 || o.bypass_min > 64)) ||
        (spec.gpu && o.ext_gate != 0 && o.ext_gate != -1 && !(o.ext_gate > 0))) {
        usage(spec);
        return 2;
    }

    std::string err;
    if (!o.hf.empty()) {   // the model by its Hugging Face name: the local folders, the cache, or a download
        if (!hf::model(o.hf, &o.model, &err)) {
            std::fprintf(stderr, "%s: %s\n", spec.prog, err.c_str());
            return 1;
        }
        std::fprintf(stderr, "%s: -hf %s -> %s\n", spec.prog, o.hf.c_str(), o.model.c_str());
    }
    auto gguf = gguf::File::open(o.model, &err);
    if (!gguf) {
        std::fprintf(stderr, "%s: %s\n", spec.prog, err.c_str());
        return 1;
    }
    // The model's tokenizer fingerprint: the identity every corpus must carry to belong to this model.
    const auto* corpus_toks = gguf->get_str_array("tokenizer.ggml.tokens");
    const uint64_t corpus_fp = corpus_toks ? limbo::suffix::tokenizer_fingerprint(*corpus_toks) : 0;
    const int64_t corpus_n_vocab = corpus_toks ? int64_t(corpus_toks->size()) : 0;
    // First-install corpus provisioning, part one: look beside the model for a corpus BEFORE the profile
    // block, because the fitting sweep inside it measures with the corpus when there is one — that is
    // what lets the sweep tune the wide tape's horizon instead of skipping it. Discovery decides nothing
    // yet: a flag or the settled profile still wins; the decision is applied after the profile block.
    std::string discovered_corpus;
    if (spec.gpu && o.suffix_corpus.empty()) discovered_corpus = corpus_find(o.model, corpus_fp, corpus_n_vocab, spec.prog);
    // The settled profile for what this model is (its architecture and geometry, the zoo's key): a
    // fine-tune of a model the zoo/profiles know inherits the configuration settled for its base. An
    // explicit --flag already in force wins over the profile (set_fields). `ctx = max` here is the
    // autofit: the context the backend fitted to the card, resolved after the backend opens below.
    {
        const std::string arch(gguf->arch());
        const int64_t n_embd = gguf->get_int(arch + ".embedding_length").value_or(0);
        const auto* toks = gguf->get_str_array("tokenizer.ggml.tokens");
        const int64_t n_vocab = toks ? int64_t(toks->size()) : 0;
        std::string applied, perr;
        if (load_profile(arch, n_embd, n_vocab, o, set_fields, &applied, &perr)) {
            std::fprintf(stderr, "%s: profile %s applied (%s)\n", spec.prog, applied.c_str(),
                         perr.empty() ? "settled config" : perr.c_str());
        } else {
            // No profile matched. --no-introlevel means this is a probe (specbench launches the server
            // this way): run on the flags it was given, settle nothing, write nothing — a probe must
            // never recurse into a sweep or leave a profile behind for the next probe to load.
            if (o.no_introlevel) {
                // nothing to settle: the caller (specbench) owns the configuration
            } else if (spec.gpu &&
                       introlevel_settle(repo_root(), o.model, spec.prog, discovered_corpus,
                                         arch, n_embd, n_vocab, set_fields.empty())) {
                // Reload the settled profile; explicit --flags still win via set_fields.
                std::string applied2, perr2;
                if (load_profile(arch, n_embd, n_vocab, o, set_fields, &applied2, &perr2)) {
                    std::fprintf(stderr, "%s: autofit settled a profile; applied %s (%s)\n", spec.prog,
                                 applied2.c_str(), perr2.empty() ? "hardware-matched config" : perr2.c_str());
                } else {
                    std::fprintf(stderr, "%s: autofit ran but its profile did not load (%s); continuing on auto defaults\n",
                                 spec.prog, perr2.empty() ? "unknown" : perr2.c_str());
                }
            } else {
                std::fprintf(stderr, "%s: no profile matched %s; continuing on auto defaults\n",
                             spec.prog, arch.c_str());
            }
        }
    }
    // The profile may have set fields the flag validation above never saw (it ran before the model was
    // open): re-check the ranges a profile can reach, so a bad profile fails here with a clear line
    // instead of surfacing as a backend error.
    if (o.ngram_n < 0 || o.ngram_n == 1 || o.ngram_n > 64 || o.ngram_max < 0 || o.ngram_max > 7 ||
        (o.ctx > 0 && o.ctx < 16) || (o.ctx == 0 && !spec.gpu) ||
        o.cfg.checkpoints < 0 || o.cfg.checkpoints > 4096 || o.cfg.slots < 1 || o.cfg.slots > 64 ||
        o.cfg.vram_reserve_mib < 0 ||
        (o.draft_quant != "q8" && o.draft_quant != "bf16" && o.draft_quant != "native" && o.draft_quant != "auto") ||
        (!o.suffix_corpus.empty() && !spec.gpu) ||
        (spec.gpu && o.wide_horizon != 0 && (o.wide_horizon < 8 || o.wide_horizon > 127)) ||
        (spec.gpu && (o.ext_max < -1 || o.ext_max > 4)) ||
        (spec.gpu && (o.bypass_min < 0 || o.bypass_min > 64)) ||
        o.min_free_gb < 0 ||
        (spec.gpu && o.max_ctx < 0) ||
        (spec.gpu && (o.prefill_planes < 1 || o.prefill_planes > 3)) ||
        (spec.gpu && (o.draft_k < 0 || o.draft_k > 7)) ||
        (spec.gpu && o.draft_vocab < 0) ||
        (spec.gpu && (o.loopcd_omega < 0.0f || o.loopcd_omega > kLoopcdOmegaMax)) ||
        (spec.gpu && o.loopcd_ref_iter < 1) ||
        o.cfg.checkpoint_gap < 0 ||
        o.cfg.vision_max_tokens < 0 ||
        o.cfg.vision_threads < 0 ||
        o.cfg.default_max_tokens < 0 ||
        (spec.gpu && o.ext_gate != 0 && o.ext_gate != -1 && !(o.ext_gate > 0))) {
        std::fprintf(stderr, "%s: the profile set an out-of-range value\n", spec.prog);
        return 2;
    }
    // Fail-fast safety contract: refuse contradictory or fidelity-destroying combinations at startup
    // instead of silently ignoring flags or letting recurrent/sparse state degrade into reasoning loops.
    if (spec.gpu) {
        const std::string_view arch = gguf->arch();
        if (o.kv_resident > 0 && o.kv != "q8" && o.kv != "auto") {
            std::fprintf(stderr,
                         "%s: error: --kv-resident %d requires --kv q8 (or --kv auto); it is incompatible with --kv %s and would silently starve VRAM\n",
                         spec.prog, o.kv_resident, o.kv.c_str());
            return 2;
        }
        if (o.prefill_planes == 1) {
            const bool recurrent_arch = (arch == "qwen4exp" || arch == "qwen35moe" || arch == "qwen35");
            if (recurrent_arch || o.ctx <= 0 || o.ctx > 4096) {
                std::fprintf(stderr,
                             "%s: error: --prefill-planes 1 (7-bit Q8_1) corrupts recurrent GDN/QSA state at long context; use --prefill-planes 2 or 3\n",
                             spec.prog);
                return 2;
            }
        }
        if (const char* ts = std::getenv("LIMBO_Q4E_TAIL_SKIP"); ts && std::atoi(ts) > 0) {
            std::fprintf(stderr,
                         "%s: error: LIMBO_Q4E_TAIL_SKIP=%d drops routed experts without weight renormalization and causes reasoning loops; unset LIMBO_Q4E_TAIL_SKIP\n",
                         spec.prog, std::atoi(ts));
            return 2;
        }
    }
    // The corpus the profile named is missing at boot: form it now, proactively, so the operator never has to
    // run a build command by hand. The recipe (corpus_build) is a shell command; {model} and {corpus} are
    // substituted with this boot's resolved model file and the corpus path, so one recipe serves every boot.
    // While it forms the operator stands by; when it is done the flight starts. With no recipe there is nothing
    // to form it from: drop the corpus and continue without the wide tape rather than fail on a missing file.
    if (o.suffix_corpus == "auto") o.suffix_corpus.clear();
    if (!o.suffix_corpus.empty() && !std::filesystem::exists(o.suffix_corpus)) {
        if (o.corpus_build.empty()) {
            std::fprintf(stderr, "%s: the corpus %s is missing and no corpus_build recipe is settled; "
                                 "continuing without it (wide speculation off)\n",
                         spec.prog, o.suffix_corpus.c_str());
            o.suffix_corpus.clear();
        } else {
            // Single-pass placeholder substitution so a filename containing "{corpus}" cannot be re-expanded.
            const std::string qmodel = shell_quote(o.model);
            const std::string qcorpus = shell_quote(o.suffix_corpus);
            std::string recipe;
            recipe.reserve(o.corpus_build.size() + qmodel.size() + qcorpus.size());
            for (size_t i = 0; i < o.corpus_build.size(); ) {
                if (o.corpus_build.compare(i, 7, "{model}") == 0) {
                    recipe += qmodel;
                    i += 7;
                } else if (o.corpus_build.compare(i, 8, "{corpus}") == 0) {
                    recipe += qcorpus;
                    i += 8;
                } else {
                    recipe.push_back(o.corpus_build[i++]);
                }
            }
            std::printf("%s: Please stand by while forming the corpus %s ...\n", spec.prog,
                        o.suffix_corpus.c_str());
            std::fflush(stdout);
            const int rc = std::system(recipe.c_str());
            if (rc != 0) {
                std::fprintf(stderr, "%s: the corpus build failed (exit %d); the recipe was:\n\t%s\n", spec.prog,
                             rc, recipe.c_str());
                return 1;
            }
            std::printf("%s: corpus formed. Fasten your seatbelts — dream on!\n", spec.prog);
            std::fflush(stdout);
        }
    }
    // First-install corpus provisioning, part two. The flags and the settled profile both named no corpus:
    // use the one found beside the model, else form one from source text found beside it, else the wide
    // tape stays off and one of the lines above already said why. Provisioning never fails a boot: it
    // decides, then flies.
    if (spec.gpu && o.suffix_corpus.empty()) {
        if (!discovered_corpus.empty() && std::filesystem::exists(discovered_corpus)) {
            o.suffix_corpus = discovered_corpus;
            std::fprintf(stderr, "%s: corpus beside the model: %s (wide speculation on)\n",
                         spec.prog, o.suffix_corpus.c_str());
        } else if (const std::string formed = corpus_form(repo_root(), o.model, spec.prog, corpus_fp, corpus_n_vocab); !formed.empty()) {
            o.suffix_corpus = formed;
        }
    }
    // The one gate every corpus passes, however it got here — flag, settled profile, or discovery above:
    // it must be fully valid AND provably this model's (a v2 fingerprint match, or a v1 that predates
    // fingerprints and passes the vocabulary range check). A corpus that is not never loads: the wide tape
    // stays off and one line says why.
    if (spec.gpu && !o.suffix_corpus.empty()) {
        std::string why;
        int ver = 0;
        if (!corpus_matches(o.suffix_corpus, corpus_fp, corpus_n_vocab, &why, &ver)) {
            std::fprintf(stderr, "%s: the corpus %s is not this model's (%s); wide speculation off\n",
                         spec.prog, o.suffix_corpus.c_str(), why.c_str());
            o.suffix_corpus.clear();
        } else if (ver == 1) {
            std::fprintf(stderr, "%s: note: the corpus %s predates tokenizer fingerprints (format v1); it passed the vocabulary range check, but rebuild it with limbo_suffix_build for an exact match\n",
                         spec.prog, o.suffix_corpus.c_str());
        }
    }
    // --ctx auto: the stack never needs more than ~90K and above 64K is luxury, so 65536 (or the model's own context when it
    // is shorter); the VRAM a longer context would take goes to the drafters, the experts and the K/V precision.
    if (o.ctx < 0) {
        o.ctx_auto = true;
        const int64_t trained = gguf->get_int(std::string(gguf->arch()) + ".context_length").value_or(65536);
        o.ctx = spec.gpu ? int(std::clamp<int64_t>(trained, 16, 65536)) : 4096;
    }
    // The drafter the zoo holds for what this model is (its architecture and geometry, so a fine-tune gets its base's),
    // unless one was named or none was asked for. A zoo that cannot fetch it starts without it.
    if (spec.gpu && o.draft_model.empty() && !o.no_draft && o.spec != "off" && o.spec != "mtp" && o.spec != "ngram") {
        hf::Drafter d;
        std::string zerr;
        if (!hf::zoo(*gguf, &d, &zerr)) {
            std::fprintf(stderr, "%s: no drafter: %s\n", spec.prog, zerr.c_str());
        } else if (!d.path.empty()) {
            o.draft_model = d.path;
            o.draft_alts = d.alts;
            // The drafter the model came with is the drafter as it came, and under the spec it needs: qwen4exp's
            // auto refuses a drafter beside the MTP layer, and a safetensors checkpoint loads BF16, not Q8_0.
            const bool df_gguf = d.path.size() > 5 && d.path.compare(d.path.size() - 5, 5, ".gguf") == 0;
            const auto plan = zoo_drafter_plan(gguf->arch(), d.kind, df_gguf, spec_set, draft_quant_set);
            if (!plan.first.empty()) o.spec = plan.first;
            if (!plan.second.empty()) o.draft_quant = plan.second;
            std::fprintf(stderr, "%s: drafter %s -> %s%s\n", spec.prog, d.from.c_str(), d.path.c_str(),
                         d.alts.empty() ? "" : " (and smaller quants for a tight card)");
            if (!plan.first.empty())
                std::fprintf(stderr,
                             "%s: the drafter is the spec: --spec %s --draft-quant %s (auto would keep the MTP layer and the ngram tape)\n",
                             spec.prog, o.spec.c_str(), o.draft_quant.c_str());
        }
    }
    tok::Vocab vocab;
    if (!tok::Vocab::load(*gguf, vocab, &err)) {
        std::fprintf(stderr, "%s: %s\n", spec.prog, err.c_str());
        return 1;
    }
    const tok::Tokenizer tokenizer(vocab);
    auto renderer = chat::Renderer::from_gguf(*gguf, &err);
    if (!renderer) {
        std::fprintf(stderr, "%s: chat template: %s\n", spec.prog, err.c_str());
        return 1;
    }
    // Elevate process nice before opening the backend so CPU expert workers inherit it (opt-out: LIMBO_RT=off).
#ifdef __linux__
    const int proc_nice = apply_linux_nice();
#endif
    std::unique_ptr<Backend> backend;
    vlog::set_color(o.cfg.log && vlog::stderr_wants_color());
    if (o.cfg.log && o.cfg.verbose >= 1) {
        vlog::line("boot", vlog::fmt("%s  verbose %d  model %s  ctx %s  slots %d  checkpoints %d", spec.prog, o.cfg.verbose, o.model.c_str(), vlog::thou(o.ctx).c_str(), o.cfg.slots,
                                     o.cfg.checkpoints));
    }
    const double t_open = now_s();
    if (const int rc = spec.open(o, &backend, &err); rc != 0 || !backend) {
        std::fprintf(stderr, "%s: %s\n", spec.prog, err.empty() ? "the backend did not open" : err.c_str());
        return rc != 0 ? rc : 1;
    }
    if (o.ctx == 0 || o.ctx_auto) o.ctx = backend->n_ctx();   // --ctx max: the context the backend fitted
    if (o.name.empty()) {
        const auto n = gguf->get_str("general.name");
        o.name = n ? std::string(*n) : o.model;
        if (!n) o.name = o.name.substr(o.name.find_last_of('/') == std::string::npos ? 0 : o.name.find_last_of('/') + 1);
    }
    o.cfg.model_id = o.name;
    const size_t sl = o.model.find_last_of("/\\");
    o.cfg.model_path = sl == std::string::npos ? o.model : o.model.substr(sl + 1);
    if (o.cfg.log && o.cfg.verbose >= 1) vlog::line("boot", vlog::fmt("backend open in %s", vlog::ms((now_s() - t_open) * 1000).c_str()));

    o.cfg.sampling = model_sampling(*gguf, o.cfg.sampling);
    // Keep DRY opt-in (0.0) so normal reasoning/code/prose logits are 100% untouched;
    // only the catastrophic-loop think-orbit guard is on by default (zero logit edits unless looping).
    o.cfg.sampling.dry_multiplier = 0.0;
    o.cfg.sampling.think_orbit_guard = true;
    if (temperature) o.cfg.sampling.temperature = *temperature;
    if (top_k) o.cfg.sampling.top_k = int(*top_k);
    if (top_p) o.cfg.sampling.top_p = *top_p;
    if (min_p) o.cfg.sampling.min_p = *min_p;
    if (presence_penalty) o.cfg.sampling.presence_penalty = *presence_penalty;
    if (dry_multiplier) o.cfg.sampling.dry_multiplier = *dry_multiplier;
    if (dry_base) o.cfg.sampling.dry_base = *dry_base;
    if (dry_allowed_length) o.cfg.sampling.dry_allowed_length = *dry_allowed_length;
    if (dry_penalty_last_n) o.cfg.sampling.dry_penalty_last_n = *dry_penalty_last_n;
    if (think_orbit_guard) o.cfg.sampling.think_orbit_guard = *think_orbit_guard;
    if (think_soft_budget) o.cfg.sampling.think_soft_budget = *think_soft_budget;
    if (think_hard_budget) o.cfg.sampling.think_hard_budget = *think_hard_budget;
    if (o.cfg.log && o.cfg.verbose >= 1)
        vlog::line("boot", vlog::fmt("sampling defaults: temperature %g  top_k %d  top_p %g  min_p %g  presence_penalty %g  dry %g/%g/%d  think_orbit %s",
                                     o.cfg.sampling.temperature, o.cfg.sampling.top_k, o.cfg.sampling.top_p, o.cfg.sampling.min_p,
                                     o.cfg.sampling.presence_penalty, o.cfg.sampling.dry_multiplier, o.cfg.sampling.dry_base,
                                     o.cfg.sampling.dry_allowed_length, o.cfg.sampling.think_orbit_guard ? "on" : "off"));

    Service service(*backend, tokenizer, *renderer, o.cfg);
    auto server = http::Server::listen(o.host, o.port, &err);
    if (!server) {
        std::fprintf(stderr, "%s: %s\n", spec.prog, err.c_str());
        return 1;
    }

    std::signal(SIGPIPE, SIG_IGN);
    std::signal(SIGINT, on_signal);
    std::signal(SIGTERM, on_signal);
#ifdef __linux__
    const int main_rt = apply_linux_main_rt();
    if (o.cfg.log && o.cfg.verbose >= 1 && (main_rt > 0 || proc_nice < 0))
        vlog::line("sched", vlog::fmt("main %s  workers nice %d",
                                      main_rt > 0 ? vlog::fmt("SCHED_RR prio %d", main_rt).c_str() : "SCHED_OTHER",
                                      proc_nice));
#endif
    const std::string what = backend->describe();
    std::printf("%s: %s ctx %d%s%s, listening on http://%s:%d\n", spec.prog, o.name.c_str(), o.ctx, what.empty() ? "" : ", ", what.c_str(),
                o.host.c_str(), server->port());
    std::fflush(stdout);
    service.serve(*server, g_stop);
    std::fprintf(stderr, "%s: stopped\n", spec.prog);
    return 0;
}

}  // namespace limbo::serve
