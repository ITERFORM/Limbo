// Copyright (c) 2026 ITERFORM. SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-ITERFORM-Commercial
#pragma once
// limbo/check.hpp — the test harness: standalone binaries, a CHECK macro, a scratch directory.
//
// A test binary returns non-zero when any CHECK failed. Scratch files go under
// $LIMBO_TEST_TMP (default build/tmp), never /tmp: /tmp is RAM shared with the desktop.

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <string>

namespace limbo::test {

inline int& failures() { static int n = 0; return n; }

inline std::filesystem::path tmp_dir(const std::string& sub) {
    const char* env = std::getenv("LIMBO_TEST_TMP");
    std::filesystem::path p = std::filesystem::absolute(env && *env ? env : "build/tmp") / sub;
    std::filesystem::create_directories(p);
    return p;
}

inline int finish(const char* suite) {
    if (failures()) std::printf("%s: %d check(s) FAILED\n", suite, failures());
    else std::printf("%s: all passed\n", suite);
    return failures() ? 1 : 0;
}

// ---- CUDA test policy ---------------------------------------------------------------------------
// When LIMBO_TEST_REQUIRE_CUDA is set (to any value other than "0"), a missing GPU, insufficient
// memory, or missing model file is a FAILURE, not a skip. This lets CI and pre-merge gates catch
// "tests silently passed because no GPU was available" regressions.
inline bool cuda_required() {
    const char* env = std::getenv("LIMBO_TEST_REQUIRE_CUDA");
    return env && *env && env[0] != '0';
}

// Call at each SKIP site. Prints FAIL (and counts a failure) when LIMBO_TEST_REQUIRE_CUDA is set,
// otherwise prints SKIP. Returns the process exit code: 1 for fail, 0 for skip.
inline int cuda_skip(const char* suite, const char* reason) {
    if (cuda_required()) {
        std::printf("FAIL %s: %s (LIMBO_TEST_REQUIRE_CUDA is set)\n", suite, reason);
        ++failures();
        return 1;
    }
    std::printf("SKIP %s: %s\n", suite, reason);
    return 0;
}

}  // namespace limbo::test

#define CHECK(cond, what)                                                                  \
    do {                                                                                   \
        if (cond) std::printf("ok   %s\n", what);                                          \
        else { std::printf("FAIL %s  (%s:%d: %s)\n", what, __FILE__, __LINE__, #cond);     \
               ++limbo::test::failures(); }                                               \
    } while (0)
