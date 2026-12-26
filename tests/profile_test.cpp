// Copyright (c) 2026 ITERFORM. SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-ITERFORM-Commercial
// tests/profile_test.cpp — the settled-configuration profile loader (include/limbo/profile.hpp).
#include <limbo/profile.hpp>
#include <limbo/serve.hpp>

#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <set>
#include <string>

using namespace limbo::serve;
namespace fs = std::filesystem;

static fs::path g_dir;

static void write_profile(const std::string& name, const std::string& body) {
    fs::create_directories(g_dir);
    std::ofstream f(g_dir / name);
    f << body;
}

static void test_match_applies() {
    g_dir = fs::temp_directory_path() / "limbo_profile_test_match";
    fs::remove_all(g_dir);
    setenv("LIMBO_PROFILE_DIR", g_dir.string().c_str(), 1);
    write_profile("a.conf",
                  "arch = qwen4exp\n"
                  "n_embd = 2048\n"
                  "n_vocab = 248320\n"
                  "ctx = max\n"
                  "kv = q8\n"
                  "spec = dflash\n"
                  "wide_horizon = 127\n");
    MainOptions o;
    std::set<std::string> set_fields;
    std::string applied, err;
    bool ok = load_profile("qwen4exp", 2048, 248320, o, set_fields, &applied, &err);
    assert(ok && "matching profile must apply");
    assert(o.ctx == 0 && "ctx=max must become 0 (the autofit sentinel)");
    assert(o.kv == "q8");
    assert(o.spec == "dflash");
    assert(o.wide_horizon == 127);
    assert(!applied.empty());
    std::cout << "ok   match applies (ctx/kv/spec/wide_horizon), applied=" << applied << "\n";
    fs::remove_all(g_dir);
}

static void test_geometry_mismatch_skips() {
    g_dir = fs::temp_directory_path() / "limbo_profile_test_mismatch";
    fs::remove_all(g_dir);
    setenv("LIMBO_PROFILE_DIR", g_dir.string().c_str(), 1);
    write_profile("a.conf",
                  "arch = qwen4exp\n"
                  "n_embd = 4096\n"          // wrong: the model is 2048
                  "n_vocab = 248320\n"
                  "kv = q8\n");
    MainOptions o;
    std::set<std::string> set_fields;
    std::string applied, err;
    bool ok = load_profile("qwen4exp", 2048, 248320, o, set_fields, &applied, &err);
    assert(!ok && "a profile whose n_embd differs must not apply");
    assert(o.kv == "auto" && "the model's kv must be untouched by a non-matching profile");
    std::cout << "ok   geometry mismatch skips\n";
    fs::remove_all(g_dir);
}

static void test_arch_mismatch_skips() {
    g_dir = fs::temp_directory_path() / "limbo_profile_test_arch";
    fs::remove_all(g_dir);
    setenv("LIMBO_PROFILE_DIR", g_dir.string().c_str(), 1);
    write_profile("a.conf", "arch = llama\nkv = q8\n");
    MainOptions o;
    std::set<std::string> set_fields;
    std::string applied, err;
    bool ok = load_profile("qwen4exp", 2048, 248320, o, set_fields, &applied, &err);
    assert(!ok && "a profile whose arch differs must not apply");
    std::cout << "ok   arch mismatch skips\n";
    fs::remove_all(g_dir);
}

static void test_set_fields_win() {
    g_dir = fs::temp_directory_path() / "limbo_profile_test_setfields";
    fs::remove_all(g_dir);
    setenv("LIMBO_PROFILE_DIR", g_dir.string().c_str(), 1);
    write_profile("a.conf",
                  "arch = qwen4exp\n"
                  "kv = q8\n"
                  "spec = dflash\n");
    MainOptions o;
    o.kv = "f16";  // an explicit --kv f16 already in force
    std::set<std::string> set_fields{"kv"};
    std::string applied, err;
    bool ok = load_profile("qwen4exp", 2048, 248320, o, set_fields, &applied, &err);
    assert(ok && "the profile still applies (it matches)");
    assert(o.kv == "f16" && "the explicit --kv must win over the profile");
    assert(o.spec == "dflash" && "a field no flag set takes the profile's value");
    std::cout << "ok   explicit flag wins over the profile\n";
    fs::remove_all(g_dir);
}

static void test_kv_alias_canonicalized() {
    g_dir = fs::temp_directory_path() / "limbo_profile_test_alias";
    fs::remove_all(g_dir);
    setenv("LIMBO_PROFILE_DIR", g_dir.string().c_str(), 1);
    write_profile("a.conf", "arch = qwen4exp\nkv = seal4\n");  // the deprecated alias
    MainOptions o;
    std::set<std::string> set_fields;
    std::string applied, err;
    bool ok = load_profile("qwen4exp", 2048, 248320, o, set_fields, &applied, &err);
    assert(ok && "the profile must apply");
    assert(o.kv == "limbus" && "kv=seal4 must be canonicalized to limbus (SEAL4 == LIMBUS)");
    std::cout << "ok   kv=seal4 canonicalizes to limbus\n";
    fs::remove_all(g_dir);
}

static void test_no_dir_is_noop() {
    setenv("LIMBO_PROFILE_DIR", "/nonexistent/limbo/profile/dir", 1);
    MainOptions o;
    std::set<std::string> set_fields;
    std::string applied, err;
    bool ok = load_profile("qwen4exp", 2048, 248320, o, set_fields, &applied, &err);
    assert(!ok && "a missing profile directory is a no-op, not an error");
    std::cout << "ok   missing directory is a no-op\n";
}

static void test_tuning_keys_apply() {
    g_dir = fs::temp_directory_path() / "limbo_profile_test_tuning";
    fs::remove_all(g_dir);
    setenv("LIMBO_PROFILE_DIR", g_dir.string().c_str(), 1);
    write_profile("a.conf",
                  "arch = qwen4exp\n"
                  "min_free_gb = 1.5\n"
                  "max_ctx = 131072\n"
                  "prefill_planes = 3\n"
                  "draft_model = /path/to/drafter\n"
                  "draft_vocab = 256\n"
                  "draft_k = 5\n"
                  "loopcd_omega = 2.0\n"
                  "loopcd_ref_iter = 2\n"
                  "preserve_thinking = off\n"
                  "checkpoint_gap = 64\n"
                  "mmproj = /path/to/mmproj.gguf\n"
                  "vision_max_tokens = 256\n"
                  "vision_threads = 4\n"
                  "max_tokens = 4096\n");
    MainOptions o;
    std::set<std::string> set_fields;
    std::string applied, err;
    bool ok = load_profile("qwen4exp", 2048, 248320, o, set_fields, &applied, &err);
    assert(ok && "the profile must apply");
    assert(o.min_free_gb == 1.5);
    assert(o.max_ctx == 131072);
    assert(o.prefill_planes == 3);
    assert(o.draft_model == "/path/to/drafter" && !o.no_draft);
    assert(o.draft_vocab == 256);
    assert(o.draft_k == 5);
    assert(o.loopcd_omega == 2.0f);
    assert(o.loopcd_ref_iter == 2);
    assert(!o.cfg.preserve_thinking);
    assert(o.cfg.checkpoint_gap == 64);
    assert(o.cfg.mmproj == "/path/to/mmproj.gguf");
    assert(o.cfg.vision_max_tokens == 256);
    assert(o.cfg.vision_threads == 4);
    assert(o.cfg.default_max_tokens == 4096);
    std::cout << "ok   tuning keys apply (card-fitting/drafter/LoopCD/vision/checkpointing)\n";
    fs::remove_all(g_dir);
}

static void test_tuning_flag_wins() {
    g_dir = fs::temp_directory_path() / "limbo_profile_test_tuning_win";
    fs::remove_all(g_dir);
    setenv("LIMBO_PROFILE_DIR", g_dir.string().c_str(), 1);
    write_profile("a.conf", "arch = qwen4exp\nprefill_planes = 3\ndraft_k = 5\n");
    MainOptions o;
    o.prefill_planes = 1;  // an explicit --prefill-planes 1 already in force
    o.draft_k = 2;         // an explicit --draft-k 2 already in force
    std::set<std::string> set_fields{"prefill_planes", "draft_k"};
    std::string applied, err;
    bool ok = load_profile("qwen4exp", 2048, 248320, o, set_fields, &applied, &err);
    assert(ok && "the profile still applies (it matches)");
    assert(o.prefill_planes == 1 && "the explicit --prefill-planes must win over the profile");
    assert(o.draft_k == 2 && "the explicit --draft-k must win over the profile");
    std::cout << "ok   explicit tuning flag wins over the profile\n";
    fs::remove_all(g_dir);
}

static void test_corpus_build_applies() {
    g_dir = fs::temp_directory_path() / "limbo_profile_test_corpus_build";
    fs::remove_all(g_dir);
    setenv("LIMBO_PROFILE_DIR", g_dir.string().c_str(), 1);
    write_profile("a.conf",
                  "arch = qwen4exp\n"
                  "corpus = /nonexistent/corpus.bin\n"
                  "corpus_build = python3 tools/build_corpus.py --model cyber-frost --out /nonexistent/corpus.bin\n");
    MainOptions o;
    std::set<std::string> set_fields;
    std::string applied, err;
    bool ok = load_profile("qwen4exp", 2048, 248320, o, set_fields, &applied, &err);
    assert(ok && "the profile must apply");
    assert(o.suffix_corpus == "/nonexistent/corpus.bin");
    assert(o.corpus_build == "python3 tools/build_corpus.py --model cyber-frost --out /nonexistent/corpus.bin");
    std::cout << "ok   corpus_build applies (the build recipe for a missing corpus)\n";
    fs::remove_all(g_dir);
}

static void test_settle_profile_writes_default() {
    g_dir = fs::temp_directory_path() / "limbo_profile_test_settle";
    fs::remove_all(g_dir);
    setenv("LIMBO_PROFILE_DIR", g_dir.string().c_str(), 1);
    MainOptions o;
    std::set<std::string> set_fields;
    std::string err;
    const std::string settled = settle_profile("qwen4exp", 2048, 248320, o, set_fields, &err);
    assert(!settled.empty() && "settle_profile must write a profile");
    assert(err.empty());
    // The written file must exist and be loadable, and must carry the safe defaults (no corpus).
    assert(fs::exists(settled) && "the settled profile file must exist");
    MainOptions o2;
    std::set<std::string> none;
    std::string applied, perr;
    assert(load_profile("qwen4exp", 2048, 248320, o2, none, &applied, &perr) && "the settled profile must load back");
    assert(o2.suffix_corpus.empty() && "a settled profile must NOT carry a corpus (the operator's to choose)");
    assert(o2.corpus_build.empty() && "a settled profile must NOT carry a corpus_build recipe");
    // The live options must carry the same safe defaults.
    assert(o.ctx == -1 && "settle must set ctx=auto (-1)");
    assert(o.kv == "auto");
    assert(o.spec == "auto");
    std::cout << "ok   settle_profile writes a loadable default (no corpus), applied=" << applied << "\n";
    fs::remove_all(g_dir);
}

static void test_settle_profile_flag_wins() {
    g_dir = fs::temp_directory_path() / "limbo_profile_test_settle_flag";
    fs::remove_all(g_dir);
    setenv("LIMBO_PROFILE_DIR", g_dir.string().c_str(), 1);
    MainOptions o;
    o.kv = "q8";   // an explicit --kv q8 already in force
    std::set<std::string> set_fields{"kv"};
    std::string err;
    const std::string settled = settle_profile("qwen4exp", 2048, 248320, o, set_fields, &err);
    assert(!settled.empty());
    assert(o.kv == "q8" && "an explicit --kv must win over the settled default");
    std::cout << "ok   settle_profile honours set_fields (a flag wins)\n";
    fs::remove_all(g_dir);
}

int main() {
    test_match_applies();
    test_geometry_mismatch_skips();
    test_arch_mismatch_skips();
    test_set_fields_win();
    test_kv_alias_canonicalized();
    test_no_dir_is_noop();
    test_tuning_keys_apply();
    test_tuning_flag_wins();
    test_corpus_build_applies();
    test_settle_profile_writes_default();
    test_settle_profile_flag_wins();
    std::cout << "profile_test: all green\n";
    return 0;
}