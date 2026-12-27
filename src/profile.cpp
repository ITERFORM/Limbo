// Copyright (c) 2026 ITERFORM. SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-ITERFORM-Commercial
// src/profile.cpp — the settled-configuration profile (see include/limbo/profile.hpp).
#include "limbo/profile.hpp"

#include "limbo/serve.hpp"

#include <algorithm>
#include <cctype>
#include <charconv>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <unistd.h>
#include <vector>

namespace limbo::serve {
namespace {

std::string trim(std::string s) {
    s.erase(0, s.find_first_not_of(" \t\r\n"));
    s.erase(s.find_last_not_of(" \t\r\n") + 1);
    return s;
}

// One `key = value` line, `#` comment to end of line. Returns false on a blank/comment line.
bool parse_line(const std::string& line, std::string* key, std::string* val) {
    auto h = line.find('#');
    std::string body = h == std::string::npos ? line : line.substr(0, h);
    auto eq = body.find('=');
    if (eq == std::string::npos) return false;
    *key = trim(body.substr(0, eq));
    *val = trim(body.substr(eq + 1));
    return !key->empty();
}

bool parse_i64(const std::string& s, int64_t* out) {
    if (s.empty()) return false;
    const char* b = s.data();
    const char* e = b + s.size();
    auto [ptr, ec] = std::from_chars(b, e, *out);
    return ec == std::errc{} && ptr == e;
}

std::string sanitize_arch(std::string_view arch) {
    std::string out;
    out.reserve(arch.size());
    for (unsigned char c : arch) {
        if (std::isalnum(c) || c == '_' || c == '-' || c == '.') out.push_back(static_cast<char>(c));
    }
    while (!out.empty() && out.front() == '.') out.erase(out.begin());
    if (out.find("..") != std::string::npos) return {};
    return out;
}

}  // namespace

std::string profile_dir() {
    if (const char* d = std::getenv("LIMBO_PROFILE_DIR")) {
        if (*d) return d;
    }
    if (const char* h = std::getenv("HOME")) {
        if (*h) return (std::filesystem::path(h) / ".config" / "limbo" / "profiles").string();
    }
    return {};
}

bool load_profile(std::string_view arch, int64_t n_embd, int64_t n_vocab, MainOptions& o,
                  const std::set<std::string>& set_fields, std::string* applied, std::string* err) {
    (void)err;  // a profile that cannot be read is skipped, not an error: the next file (or none) is tried
    const std::string dir = profile_dir();
    if (dir.empty()) return false;
    std::error_code ec;
    if (!std::filesystem::is_directory(dir, ec)) return false;

    // Gather the candidate files, sorted by name so the first match is deterministic.
    std::vector<std::filesystem::path> files;
    for (const auto& e : std::filesystem::directory_iterator(dir, ec)) {
        std::error_code fec;
        if (e.is_regular_file(fec) && !fec) files.push_back(e.path());
    }
    if (files.empty()) return false;
    std::sort(files.begin(), files.end());

    for (const auto& path : files) {
        std::ifstream f(path);
        if (!f) continue;
        std::string p_arch, p_embd_s, p_vocab_s;
        std::vector<std::pair<std::string, std::string>> kv;
        std::string line;
        while (std::getline(f, line)) {
            std::string k, v;
            if (!parse_line(line, &k, &v)) continue;
            if (k == "arch") p_arch = v;
            else if (k == "n_embd") p_embd_s = v;
            else if (k == "n_vocab") p_vocab_s = v;
            else kv.emplace_back(k, v);
        }
        // The zoo's matcher: arch equal; n_embd/n_vocab match when the profile names them.
        if (p_arch != arch) continue;
        if (!p_embd_s.empty()) {
            int64_t v = 0;
            if (!parse_i64(p_embd_s, &v) || v != n_embd) continue;
        }
        if (!p_vocab_s.empty()) {
            int64_t v = 0;
            if (!parse_i64(p_vocab_s, &v) || v != n_vocab) continue;
        }

        // A match. Apply it, skipping fields an explicit --flag already set.
        std::vector<std::string> did;
        auto set_if = [&](const char* field, auto&& apply) {
            if (set_fields.count(field)) return;
            apply();
            did.emplace_back(field);
        };
        for (const auto& [k, v] : kv) {
            if (k == "corpus") set_if("suffix_corpus", [&] { o.suffix_corpus = v; });
            else if (k == "corpus_build") set_if("corpus_build", [&] { o.corpus_build = v; });  // the build recipe for the corpus above; printed when the corpus is missing at boot
            else if (k == "wide_horizon") set_if("wide_horizon", [&] { o.wide_horizon = std::atoi(v.c_str()); });
            else if (k == "ctx") set_if("ctx", [&] {
                o.ctx = v == "max" ? 0 : v == "auto" ? -1 : std::max(1, std::atoi(v.c_str()));
            });
            else if (k == "kv") set_if("kv", [&] { o.kv = (v == "seal4") ? "limbus" : v; });  // "seal4" is the deprecated alias for "limbus" (gpu_backend.cu); canonicalize so a profile and a flag can never disagree
            else if (k == "spec") set_if("spec", [&] { o.spec = v; });
            else if (k == "ext_gate") set_if("ext_gate", [&] { o.ext_gate = std::atof(v.c_str()); });
            else if (k == "ext_max") set_if("ext_max", [&] { o.ext_max = std::atoi(v.c_str()); });
            else if (k == "bypass_min") set_if("bypass_min", [&] { o.bypass_min = std::atoi(v.c_str()); });
            else if (k == "ngram_n") set_if("ngram_n", [&] { o.ngram_n = std::atoi(v.c_str()); });
            else if (k == "ngram_max") set_if("ngram_max", [&] { o.ngram_max = std::atoi(v.c_str()); });
            else if (k == "draft_quant") set_if("draft_quant", [&] { o.draft_quant = v; });
            else if (k == "slots") set_if("cfg.slots", [&] {
                o.cfg.slots = v == "auto" ? 8 : std::atoi(v.c_str());
            });
            else if (k == "checkpoints") set_if("cfg.checkpoints", [&] { o.cfg.checkpoints = std::atoi(v.c_str()); });
            else if (k == "vram_reserve_mib") set_if("cfg.vram_reserve_mib", [&] { o.cfg.vram_reserve_mib = std::atoi(v.c_str()); });
            // the full tuning surface (profile-full): card-fitting, drafter, LoopCD, vision, checkpointing.
            // each key is the flag name with hyphens as underscores; set_if names the MainOptions/Config field
            // an explicit --flag records in set_fields, so a flag always beats the profile.
            else if (k == "min_free_gb") set_if("min_free_gb", [&] { o.min_free_gb = std::atof(v.c_str()); });
            else if (k == "max_ctx") set_if("max_ctx", [&] { o.max_ctx = std::atoi(v.c_str()); });
            else if (k == "prefill_planes") set_if("prefill_planes", [&] { o.prefill_planes = std::atoi(v.c_str()); });
            else if (k == "draft_model") set_if("draft_model", [&] { o.no_draft = (v == "none"); o.draft_model = o.no_draft ? std::string() : v; });
            else if (k == "draft_vocab") set_if("draft_vocab", [&] { o.draft_vocab = std::atoi(v.c_str()); });
            else if (k == "draft_k") set_if("draft_k", [&] { o.draft_k = std::atoi(v.c_str()); });
            else if (k == "loopcd_omega") set_if("loopcd_omega", [&] { o.loopcd_omega = std::atof(v.c_str()); });
            else if (k == "loopcd_ref_iter") set_if("loopcd_ref_iter", [&] { o.loopcd_ref_iter = std::atoi(v.c_str()); });
            else if (k == "preserve_thinking") set_if("cfg.preserve_thinking", [&] {
                o.cfg.preserve_thinking = (v != "off" && v != "false" && v != "0" && v != "no");
            });
            else if (k == "checkpoint_gap") set_if("cfg.checkpoint_gap", [&] { o.cfg.checkpoint_gap = std::atoi(v.c_str()); });
            else if (k == "mmproj") set_if("cfg.mmproj", [&] { o.cfg.mmproj = v; });
            else if (k == "vision_max_tokens") set_if("cfg.vision_max_tokens", [&] { o.cfg.vision_max_tokens = std::atoi(v.c_str()); });
            else if (k == "vision_threads") set_if("cfg.vision_threads", [&] { o.cfg.vision_threads = std::atoi(v.c_str()); });
            else if (k == "max_tokens") set_if("cfg.default_max_tokens", [&] { o.cfg.default_max_tokens = std::atoi(v.c_str()); });
            else if (k == "threads") set_if("threads", [&] { o.threads = std::max(1, std::atoi(v.c_str())); });
            else if (k == "kv_resident") set_if("kv_resident", [&] { o.kv_resident = std::max(0, std::atoi(v.c_str())); });
            else if (k.starts_with("env.") && k.size() > 4) {
                const std::string ev = k.substr(4);
                // Only set if not already explicitly provided in the operator's shell environment.
                if (std::getenv(ev.c_str()) == nullptr) {
                    ::setenv(ev.c_str(), v.c_str(), 0);
                    did.emplace_back(k);
                }
            }
            // unknown keys are ignored: a profile may carry forward-compatible notes
        }
        if (applied) {
            *applied = path.filename().string();
            for (size_t i = 0; i < did.size(); ++i) {
                if (i) *applied += ", ";
                *applied += did[i];
            }
        }
        return true;
    }
    return false;
}

std::string settle_profile(std::string_view arch, int64_t n_embd, int64_t n_vocab, MainOptions& o,
                           const std::set<std::string>& set_fields, std::string* err) {
    const std::string dir = profile_dir();
    if (dir.empty()) {
        if (err) *err = "no profile directory (set HOME or LIMBO_PROFILE_DIR)";
        return {};
    }
    std::error_code ec;
    std::filesystem::create_directories(dir, ec);
    if (ec) {
        if (err) *err = "cannot create the profile directory " + dir + ": " + ec.message();
        return {};
    }
    // A name derived from the architecture and geometry, sanitized so untrusted GGUF metadata cannot traverse dirs.
    const std::string safe_arch = sanitize_arch(arch);
    if (safe_arch.empty()) {
        if (err) *err = "invalid architecture name for profile file";
        return {};
    }
    std::string name = safe_arch + "-" + std::to_string(n_embd) + "-" + std::to_string(n_vocab) + ".conf";
    const std::filesystem::path path = std::filesystem::path(dir) / name;
    const std::filesystem::path tmp = std::filesystem::path(dir) / (name + ".tmp." + std::to_string(::getpid()));
    // The safe, measured-free defaults. NO corpus and NO corpus_build: the corpus input text is the
    // operator's to choose, so the wide tape stays off until a recipe is settled beside it. The context
    // the stack fits, the K/V the backend auto-picks, and the speculation the zoo's drafter implies.
    std::ofstream f(tmp);
    if (!f) {
        if (err) *err = "cannot write " + path.string();
        return {};
    }
    f << "# settled profile — auto-settled by limbo for " << safe_arch << " (n_embd=" << n_embd
      << ", n_vocab=" << n_vocab << ")\n";
    f << "# written because no profile matched this model at boot. These are the safe defaults: the\n";
    f << "# context the stack fits, the K/V the backend auto-picks, the speculation the zoo implies.\n";
    f << "# No corpus / corpus_build: the wide tape stays off until you settle a build recipe beside it.\n";
    f << "# An explicit --flag always wins over this file. Re-measure and overwrite to tune it.\n";
    f << "arch         = " << safe_arch << "\n";
    f << "n_embd       = " << n_embd << "\n";
    f << "n_vocab      = " << n_vocab << "\n";
    f << "ctx          = auto\n";
    f << "kv           = auto\n";
    f << "spec         = auto\n";
    f.close();
    if (!f || std::rename(tmp.c_str(), path.c_str()) != 0) {
        std::remove(tmp.c_str());
        if (err) *err = "write failed for " + path.string();
        return {};
    }
    // Apply the same defaults to the live options, honouring set_fields (a flag always wins).
    auto set_if = [&](const char* field, auto&& apply) {
        if (set_fields.count(field)) return;
        apply();
    };
    set_if("ctx", [&] { o.ctx = -1; });   // auto: the stack's budget / the model's own context
    set_if("kv", [&] { o.kv = "auto"; });
    set_if("spec", [&] { o.spec = "auto"; });
    return path.string();
}

}  // namespace limbo::serve