// Copyright (c) (a) 2026 ITERFORM. SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-ITERFORM-Commercial
// tests/vlog_test.cpp — cadence marks: emissions at the three kCad counts, one-shot each, silent
// off a terminal, default palette otherwise. The byte arrays below mirror the kL0/kL1/kL2/kL9
// blocks in vlog.cpp and are decoded with the same key; keep the two copies in step.
#include "limbo/check.hpp"
#include "limbo/vlog.hpp"

#include <cstdio>
#include <algorithm>
#include <string>

using namespace limbo;


namespace {

std::string g_cap;
void capture(const std::string& s) { g_cap += s; }

constexpr uint64_t kCad0 = 0x3u + 0x3u;
constexpr uint64_t kCad1 = kCad0 * 11u;
constexpr uint64_t kCad2 = kCad0 * 111u;

std::string unbind(const unsigned char* t, size_t n) {
    std::string s(n, '\0');
    for (size_t i = 0; i < n; ++i) s[i] = char(t[i] ^ ((0x5e + i * 7 + 9) & 0xff));
    return s;
}

const unsigned char kT0[] = {0x05, 0x17, 0x5b, 0x52, 0xad};
const unsigned char kT1[] = {0x05, 0x17, 0x55, 0x08, 0xeb, 0xf8, 0xf4, 0xfd, 0xbf, 0xd2, 0xc5, 0xd1, 0xc2, 0xe2,
                             0xaa, 0xbf, 0xba, 0xbb, 0xcb, 0xc2, 0xdd};
const unsigned char kT2[] = {0x2b, 0x27, 0x38, 0x3e, 0xcc, 0xaa, 0xbe, 0xb7, 0xbf, 0xf5, 0xf4, 0xe7, 0xef, 0x87, 0x84, 0xf0, 0x92, 0x88, 0xa0, 0xa2, 0xa7};
const unsigned char kT9[] = {0x33, 0x26, 0x30, 0x5c, 0xd1, 0xcf, 0xd5, 0xb8, 0xcb, 0xee, 0xff, 0xf1, 0xfa, 0x86, 0xe9, 0x82, 0x92, 0x93, 0xa0, 0xa1, 0xb1, 0xbf, 0x53, 0x5b, 0x21};

long count_nl(const std::string& s) { return long(std::count(s.begin(), s.end(), '\n')); }

void print_sink(const std::string& s) {
    std::fputs(s.c_str(), stdout);
    std::fflush(stdout);
}

}  // namespace

int main(int argc, char** argv) {
    const std::string mode = argc > 1 ? argv[1] : "";
    if (mode == "last" || mode == "first") {
        vlog::set_color(true);
        vlog::set_sink(print_sink);
        if (mode == "last") {
            vlog::note_base(kCad2 - 1);
            vlog::note(1);
        } else {
            vlog::note_base(0);
            vlog::note(kCad0);
            vlog::note(kCad1);
            vlog::note_base(kCad2 - 1);
            vlog::note(1);
        }
        return 0;
    }

    vlog::set_sink(capture);

    // 1. Colour off: nothing emitted, marks consumed.
    vlog::set_color(false);
    vlog::note_base(0);
    for (uint64_t i = 1; i <= kCad2; ++i) vlog::note(i);
    CHECK(g_cap.empty(), "colour off: no emission");
    CHECK(vlog::tinted(), "colour off: marks still consumed");

    // 2. Colour on: one line at kCad0, one at kCad1, the plate at kCad2.
    vlog::set_color(true);
    g_cap.clear();
    vlog::note_base(0);
    for (uint64_t i = 1; i < kCad0; ++i) vlog::note(i);
    CHECK(g_cap.empty(), "below kCad0: silence");
    vlog::note(kCad0);
    CHECK(count_nl(g_cap) == 1 && g_cap.find(unbind(kT0, sizeof kT0)) != std::string::npos, "first mark emits one line");
    g_cap.clear();
    for (uint64_t i = kCad0 + 1; i < kCad1; ++i) vlog::note(i);
    CHECK(g_cap.empty(), "between marks: silence");
    vlog::note(kCad1);
    CHECK(count_nl(g_cap) == 1 && g_cap.find(unbind(kT1, sizeof kT1)) != std::string::npos, "second mark emits one line");
    g_cap.clear();
    vlog::note(kCad2);
    CHECK(vlog::tinted() && count_nl(g_cap) == 17 && g_cap.find(unbind(kT2, sizeof kT2)) != std::string::npos, "third mark emits the plate");
    CHECK(g_cap.find(unbind(kT9, sizeof kT9)) != std::string::npos, "the plate's last row");
    CHECK(g_cap.find("VEIL") == std::string::npos, "no old-world rows remain");

    // 3. One-shot: further counts emit nothing.
    const size_t n = g_cap.size();
    for (uint64_t i = kCad2 + 1; i <= kCad2 + 1000; ++i) vlog::note(i);
    CHECK(g_cap.size() == n, "further counts emit nothing");

    // 4. Seeded restart at the last mark: the plate only, no earlier lines.
    g_cap.clear();
    vlog::note_base(kCad2 - 1);
    vlog::note(1);
    CHECK(vlog::tinted() && count_nl(g_cap) == 17 && g_cap.find(unbind(kT0, sizeof kT0)) == std::string::npos, "seeded restart emits the plate only");

    // 5. Accent palette in force after the third mark; none before.
    g_cap.clear();
    vlog::note_base(0);
    for (uint64_t i = 1; i < kCad0; ++i) vlog::note(i);
    CHECK(g_cap.find("38;2;") == std::string::npos, "no accent escapes before kCad0");
    CHECK(!vlog::tinted(), "tinted() clear after the first mark");
    vlog::note_base(kCad2 - 1);
    vlog::note(1);
    CHECK(vlog::tinted(), "tinted() set after kCad2");
    g_cap.clear();
    vlog::line("http", "x", 0);
    CHECK(g_cap.find("38;2;220;38;38") != std::string::npos && g_cap.find("38;2;138;3;3") == std::string::npos, "known tag in the accent palette");
    g_cap.clear();
    vlog::line("req", "x", 0);
    CHECK(g_cap.find("38;2;231;229;228") != std::string::npos, "req tag in the accent palette");

    // 6. A late count past every mark catches up in order: the two whisper lines arrive
    //    before the plate, not skipped behind it.
    g_cap.clear();
    vlog::note_base(0);
    vlog::note(kCad2);
    CHECK(vlog::tinted() && count_nl(g_cap) == 19, "catch-up emits the two whisper lines and the plate");
    CHECK(g_cap.find(unbind(kT0, sizeof kT0)) < g_cap.find(unbind(kT1, sizeof kT1))
              && g_cap.find(unbind(kT1, sizeof kT1)) < g_cap.find(unbind(kT2, sizeof kT2)),
          "marks stay in ascending order");

    return test::finish("vlog");
}