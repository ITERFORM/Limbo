// Copyright (c) 2026 ITERFORM. SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-ITERFORM-Commercial
// tests/hf_test.cpp — `-hf org/repo:QUANT` against a made-up Hugging Face cache (offline, nothing is downloaded).
//
// The case it pins: a Qwen4 repo ships the n-gram table as its own file, ngram/<name>.gguf, and a build's second shard has
// to carry the name -00002-of-00002.gguf beside the first. The resolver links the table under that name, takes the one
// that is already here (BF16 before Q8_0), and leaves a repo without a table failing as before.
#include "limbo/check.hpp"
#include "limbo/hf.hpp"

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>

namespace fs = std::filesystem;

namespace {

void touch(const fs::path& p, const std::string& body) {
    fs::create_directories(p.parent_path());
    std::ofstream(p, std::ios::binary) << body;
}

// A repo with one snapshot in the cache: the given files, a few bytes each.
void make_repo(const fs::path& hub, const std::string& dir, std::initializer_list<const char*> files) {
    const fs::path r = hub / dir;
    fs::create_directories(r / "refs");
    std::ofstream(r / "refs" / "main") << "abc123";
    for (const char* f : files) touch(r / "snapshots" / "abc123" / f, f);
}

// A stub huggingface_hub: the first download hands back the existing (outdated) snapshot path, as an
// old huggingface_hub does when it does not re-check a blob that is already there; the second call
// performs the real fetch (a new blob carrying the repo's hash, linked into the snapshot). With
// LIMBO_STUB_MODE=fail-second / fail-first inject a failed fetch at the matching call, pinning the
// hard-failure path after a drop and the keep-the-outdated path before one.
void write_stub(const fs::path& dir) {
    touch(dir / "huggingface_hub" / "__init__.py", R"PY(
import json, os
from types import SimpleNamespace
constants = SimpleNamespace(HF_HUB_CACHE=os.environ["HF_HUB_CACHE"])
class HfApi:
    def model_info(self, repo, files_metadata=False):
        raise RuntimeError("stub: offline")
def hf_hub_download(repo, filename, **kw):
    cache = os.path.join(constants.HF_HUB_CACHE, "models--" + repo.replace("/", "--"))
    counter = os.path.join(cache, ".calls")
    n = int(open(counter).read()) if os.path.exists(counter) else 0
    open(counter, "w").write(str(n + 1))
    snap = os.path.join(cache, "snapshots", "abc123", filename)
    mode = os.environ.get("LIMBO_STUB_MODE", "")
    if n == 0:
        if mode == "fail-first":
            raise RuntimeError("stub: unreachable")
        return snap   # the outdated blob is already there: handed back as it is
    if mode == "fail-second":
        raise RuntimeError("stub: fetch failed")
    oid = json.load(open(os.environ["LIMBO_HF_IDENTS"]))[filename]
    blob = os.path.join(cache, "blobs", oid)
    os.makedirs(os.path.dirname(blob), exist_ok=True)
    open(blob, "wb").write(b"fresh weights")
    os.makedirs(os.path.dirname(snap), exist_ok=True)   # limbo's drop removed the snapshot dir
    if os.path.lexists(snap):
        os.remove(snap)
    os.symlink(os.path.relpath(blob, os.path.dirname(snap)), snap)
    return snap
)PY");
}

}  // namespace

int main() {
    const fs::path root = limbo::test::tmp_dir("hf");
    const fs::path hub = root / "hub";
    fs::remove_all(hub);
    fs::create_directories(root / "no-models");
    setenv("HF_HUB_CACHE", hub.c_str(), 1);
    setenv("HF_HUB_OFFLINE", "1", 1);
    setenv("HF_HOME", (root / "hfhome").c_str(), 1);   // no global huggingface_hub state: hermetic runs
    write_stub(root / "stub");
    setenv("LIMBO_MODEL_DIRS", (root / "no-models").c_str(), 1);
    unsetenv("LIMBO_HF_PARTIAL");
    unsetenv("LIMBO_HF_NGRAM");

    const std::string first = "Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf";
    const std::string second = "Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00002-of-00002.gguf";
    const char* repo = "ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF";
    const std::string dir = "models--ISTA-DASLab--Qwen4-35B-A3B-GSQ-RCO-GGUF";
    const fs::path snap = hub / dir / "snapshots" / "abc123";

    std::string path, err;
    {
        make_repo(hub, dir, {first.c_str(), "ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf"});
        const bool ok = limbo::hf::model(std::string(repo) + ":IQ2_S", &path, &err);
        if (!ok && err.find("huggingface_hub") != std::string::npos) {
            std::printf("--   huggingface_hub is not installed: skipped\n");
            return limbo::test::finish("hf");
        }
        CHECK(ok, "a Qwen4 build whose second shard is the n-gram table resolves");
        CHECK(ok && fs::path(path).filename() == first, "the answer is the first shard");
        CHECK(fs::is_symlink(snap / second), "the table is linked as the second shard, beside the first");
        CHECK(fs::exists(snap / second) && fs::read_symlink(snap / second).filename() == "Qwen4-35B-A3B-ngram-Q8_0.gguf",
              "the link points at the Q8_0 table when that is the one here");
    }
    {
        const bool ok = limbo::hf::model(std::string(repo) + ":IQ2_S", &path, &err);
        CHECK(ok && fs::is_symlink(snap / second), "a second start finds the link and resolves again");
    }
    {
        fs::remove(snap / second);
        touch(snap / "ngram" / "Qwen4-35B-A3B-ngram-BF16.gguf", "bf16");
        const bool ok = limbo::hf::model(std::string(repo) + ":IQ2_S", &path, &err);
        CHECK(ok && fs::exists(snap / second) && fs::read_symlink(snap / second).filename() == "Qwen4-35B-A3B-ngram-BF16.gguf",
              "with both tables here the BF16 one is taken");
    }
    {
        const bool ok = limbo::hf::model(std::string(repo), &path, &err);
        CHECK(ok && fs::path(path).filename() == first, "a table is not offered as a model when no :QUANT is given");
    }
    {
        make_repo(hub, "models--someone--plain-GGUF", {"plain-Q4_K_M-00001-of-00002.gguf"});
        const bool ok = limbo::hf::model("someone/plain-GGUF:Q4_K_M", &path, &err);
        CHECK(!ok && err.find("the lookup failed") != std::string::npos,
              "a split set with a gap and no table still fails (the helper's message goes to stderr, above)");
    }
    {   // the cache names a blob by the repo's hash for the file: the same name is current, another is outdated
        const std::string dir2 = "models--fresh--chk-GGUF";
        const std::string h1(64, 'a'), h2(64, 'b');
        const fs::path r = hub / dir2;
        fs::create_directories(r / "refs");
        fs::create_directories(r / "snapshots" / "abc123");
        std::ofstream(r / "refs" / "main") << "abc123";
        touch(r / "blobs" / h1, "weights");
        fs::create_symlink(fs::path("../../blobs") / h1, r / "snapshots" / "abc123" / "chk-Q4_K_M.gguf");
        const fs::path idents = root / "idents.json";
        setenv("LIMBO_HF_IDENTS", idents.c_str(), 1);

        touch(idents, "{\"chk-Q4_K_M.gguf\": \"" + h1 + "\"}");
        bool ok = limbo::hf::model("fresh/chk-GGUF:Q4_K_M", &path, &err);
        CHECK(ok && fs::path(path).filename() == "chk-Q4_K_M.gguf", "a cached file with the repo's hash is used as it is");

        touch(idents, "{\"chk-Q4_K_M.gguf\": \"" + h2 + "\"}");
        const fs::path link = r / "snapshots" / "abc123" / "chk-Q4_K_M.gguf";
        unsetenv("LIMBO_HF_UPDATE");   // no terminal here: no question, the outdated copy stays
        ok = limbo::hf::model("fresh/chk-GGUF:Q4_K_M", &path, &err);
        CHECK(ok && fs::exists(path) && fs::exists(r / "blobs" / h1), "a changed file with nobody to ask is kept, not replaced");
        setenv("LIMBO_HF_UPDATE", "no", 1);
        // the first fetch is unreachable: the outdated one is used, and nothing is removed
        setenv("PYTHONPATH", (root / "stub").c_str(), 1);
        setenv("LIMBO_STUB_MODE", "fail-first", 1);
        setenv("LIMBO_HF_UPDATE", "yes", 1);
        ok = limbo::hf::model("fresh/chk-GGUF:Q4_K_M", &path, &err);
        unsetenv("PYTHONPATH");
        unsetenv("LIMBO_STUB_MODE");
        unsetenv("LIMBO_HF_UPDATE");
        unsetenv("LIMBO_HF_IDENTS");
        CHECK(ok && fs::exists(path) && fs::exists(r / "blobs" / h1) && fs::exists(link),
              "LIMBO_HF_UPDATE=yes with the new copy out of reach falls back on the outdated one and does not remove it");
    }
    {   // the cache hands back an outdated copy (an old huggingface_hub returns a blob that is already
        // there without checking it): limbo drops it, fetches once more, and serves only the repo's file
        const std::string dir3 = "models--refetch--chk-GGUF";
        const std::string h1(64, 'a'), h3(64, 'c');
        const fs::path r = hub / dir3;
        fs::create_directories(r / "refs");
        fs::create_directories(r / "blobs");
        fs::create_directories(r / "snapshots" / "abc123");
        std::ofstream(r / "refs" / "main") << "abc123";
        touch(r / "blobs" / h1, "weights");
        const fs::path link = r / "snapshots" / "abc123" / "chk-Q4_K_M.gguf";
        fs::create_symlink(fs::path("../../blobs") / h1, link);
        const fs::path idents = root / "idents3.json";
        touch(idents, "{\"chk-Q4_K_M.gguf\": \"" + h3 + "\"}");
        setenv("PYTHONPATH", (root / "stub").c_str(), 1);
        setenv("LIMBO_HF_IDENTS", idents.c_str(), 1);
        setenv("LIMBO_HF_UPDATE", "yes", 1);
        const bool ok = limbo::hf::model("refetch/chk-GGUF:Q4_K_M", &path, &err);
        unsetenv("PYTHONPATH");
        unsetenv("LIMBO_HF_IDENTS");
        unsetenv("LIMBO_HF_UPDATE");
        CHECK(ok, "an outdated copy handed back by the cache is dropped and the file re-fetched");
        CHECK(ok && !fs::exists(r / "blobs" / h1) && fs::exists(r / "blobs" / h3),
              "the outdated blob is gone and the repo's blob is in place");
        CHECK(ok && fs::is_symlink(link) && fs::read_symlink(link).filename() == h3,
              "the snapshot links the repo's current blob");
    }
    {   // the re-fetch fails after the drop: a hard failure, never a silent return to the outdated copy
        const std::string dir4 = "models--refetch-fail--chk-GGUF";
        const std::string h1(64, 'a');
        const fs::path r = hub / dir4;
        fs::create_directories(r / "refs");
        fs::create_directories(r / "blobs");
        fs::create_directories(r / "snapshots" / "abc123");
        std::ofstream(r / "refs" / "main") << "abc123";
        touch(r / "blobs" / h1, "weights");
        const fs::path link = r / "snapshots" / "abc123" / "chk-Q4_K_M.gguf";
        fs::create_symlink(fs::path("../../blobs") / h1, link);
        const fs::path idents = root / "idents4.json";
        touch(idents, "{\"chk-Q4_K_M.gguf\": \"" + std::string(64, 'd') + "\"}");
        setenv("LIMBO_STUB_MODE", "fail-second", 1);
        setenv("LIMBO_HF_IDENTS", idents.c_str(), 1);
        setenv("LIMBO_HF_UPDATE", "yes", 1);
        const bool ok = limbo::hf::model("refetch-fail/chk-GGUF:Q4_K_M", &path, &err);
        unsetenv("LIMBO_STUB_MODE");
        unsetenv("LIMBO_HF_IDENTS");
        unsetenv("LIMBO_HF_UPDATE");
        CHECK(!ok && err.find("the lookup failed") != std::string::npos,
              "a re-fetch that fails is a hard failure, not the outdated copy");
        CHECK(!fs::exists(link), "the outdated copy is not resurrected after a failed re-fetch");
    }
    return limbo::test::finish("hf");
}
