// Copyright (c) 2026 ITERFORM. SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-ITERFORM-Commercial
// src/vlog.cpp — limbo::vlog, the verbose log's formatting (include/limbo/vlog.hpp).
#include "limbo/vlog.hpp"

#include <time.h>
#include <unistd.h>

#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <atomic>
#include <mutex>

namespace limbo::vlog {

namespace {
std::mutex g_mu;
bool g_color = false;
std::function<void(const std::string&)> g_sink;
std::atomic<long> g_request{0};

constexpr uint64_t kCad0 = 0x3u + 0x3u;
constexpr uint64_t kCad1 = kCad0 * 11u;
constexpr uint64_t kCad2 = kCad0 * 111u;

struct Hue { uint8_t r, g, b; };
constexpr Hue kMaroon{138, 3, 3};
constexpr Hue kRose{220, 38, 38};
constexpr Hue kAsh{245, 158, 11};
constexpr Hue kScar{255, 69, 58};
constexpr Hue kBone{231, 229, 228};
constexpr Hue kSalt{120, 113, 108};
constexpr Hue kHues[] = {kMaroon, kRose, kAsh, kSalt, kBone, kScar};

std::atomic<uint64_t> g_from{0};
std::atomic<uint32_t> g_rung{0};   // one claim per mark; bit 2 set: accent palette on

std::string sgr(Hue h, bool bold) { return fmt("%s38;2;%u;%u;%um", bold ? "\x1b[1;" : "\x1b[", int(h.r), int(h.g), int(h.b)); }

struct AccentPal {
    std::string rose, deep, ash, ash_b, bone, scar_b;
    AccentPal() : rose(sgr(kRose, false)), deep(sgr(kMaroon, false)), ash(sgr(kAsh, false)), ash_b(sgr(kAsh, true)),
                bone(sgr(kBone, false)), scar_b(sgr(kScar, true)) {}
};
const AccentPal& accent_pal() { static const AccentPal p; return p; }

const char* kReset = "\x1b[0m";
const char* kDim = "\x1b[2m";

// A colour per kind of event; unknown tags are plain.
std::string tag_color(const char* tag) {
    const std::string t = tag;
    if (g_rung.load(std::memory_order_relaxed) & 4u) {
        const AccentPal& v = accent_pal();
        if (t == "boot" || t == "http" || t == "vram" || t == "kv" || t == "mtp" || t == "ngram" || t == "prefill") return v.rose;
        if (t == "slot" || t == "pages" || t == "route" || t == "cache") return v.deep;
        if (t == "done" || t == "decode" || t == "spec" || t == "yield") return v.ash;
        if (t == "warn") return v.ash_b;
        if (t == "error") return v.scar_b;
        return v.bone;
    }
    if (t == "boot" || t == "http" || t == "vram" || t == "kv" || t == "mtp" || t == "ngram") return "\x1b[36m";  // cyan: start-up
    if (t == "req" || t == "done") return "\x1b[1;37m";                                            // bold: request edges
    if (t == "route" || t == "cache") return "\x1b[37m";
    if (t == "prefill") return "\x1b[34m";
    if (t == "decode") return "\x1b[32m";
    if (t == "slot" || t == "pages") return "\x1b[35m";
    if (t == "spec" || t == "yield") return "\x1b[33m";
    if (t == "warn") return "\x1b[1;33m";
    if (t == "error") return "\x1b[1;31m";
    return {};
}

// The message's own colour: the terminal's green/amber/red below the third mark, the palette's hues from it on.
std::string tone_color(Tone t) {
    if (g_rung.load(std::memory_order_relaxed) & 4u) {
        if (t == Tone::Good) return sgr(kBone, false);
        if (t == Tone::Warn) return sgr(kAsh, false);
        if (t == Tone::Bad) return sgr(kScar, true);
        return {};
    }
    if (t == Tone::Good) return "\x1b[32m";
    if (t == Tone::Warn) return "\x1b[33m";
    if (t == Tone::Bad) return "\x1b[31m";
    return {};
}

// The head column's dim: the terminal's own dim below the third mark, the palette's grey after it.
std::string dim_prefix() {
    return (g_rung.load(std::memory_order_relaxed) & 4u) ? std::string(kDim) + sgr(kSalt, false) : std::string(kDim);
}

std::string unbind(const unsigned char* t, size_t n) {
    std::string s(n, '\0');
    for (size_t i = 0; i < n; ++i) s[i] = char(t[i] ^ ((0x5e + i * 7 + 9) & 0xff));
    return s;
}

const unsigned char kL0[] = {0x05, 0x17, 0x5b, 0x52, 0xad};
const unsigned char kL1[] = {0x05, 0x17, 0x55, 0x08, 0xeb, 0xf8, 0xf4, 0xfd, 0xb1, 0x88, 0x83};
const unsigned char kL2[] = {0x2b, 0x27, 0x38, 0x3e, 0xcc, 0xaa, 0xbe, 0xb7, 0xbf, 0xf5, 0xf4, 0xe7, 0xef, 0x87, 0x84, 0xf0, 0x92, 0x88, 0xa0, 0xa2, 0xa7};
const unsigned char kL4[] = {0x22, 0x3e, 0x3a, 0x3f, 0xcb, 0xaa, 0xa7, 0xae, 0xa9};
const unsigned char kL6[] = {0x25, 0x37, 0x55, 0x28, 0xcb, 0xd8, 0xd4, 0xdd, 0xbf, 0xf2, 0xe5, 0xf1, 0xe2, 0xe2, 0x8a, 0x9f, 0x9a, 0x9b, 0xcb};
const unsigned char kL7[] = {0x47, 0x4e, 0x55, 0x34, 0xc2, 0xc3, 0xdd, 0xb4, 0xbf, 0xeb, 0xe2, 0xe0, 0xf3, 0x87, 0x9b, 0xfe};
const unsigned char kL9[] = {0x47, 0x4e, 0x21, 0x34, 0xc6, 0xaa, 0xc3, 0xdd, 0xdb, 0x86, 0xfb, 0xf1, 0xf2, 0x8e, 0xe9, 0x99, 0x84, 0xfe, 0xaa, 0xbc, 0xb6, 0xb4};
// Three rows of the mark's figure, the rule, the closing pair, and the four names of the bar.
const unsigned char kL15[] = {0x47, 0x4e, 0x55, 0x5c, 0xa3, 0xaa, 0xb1, 0xb8, 0xb0, 0xfa};
const unsigned char kL16[] = {0x47, 0x4e, 0x55, 0x5c, 0xa3, 0xaa, 0xb1, 0xb7, 0xbf, 0x86, 0xf1};
const unsigned char kL17[] = {0x47, 0x4e, 0x55, 0x5c, 0xa3, 0xaa, 0xbe, 0xb8, 0xbf, 0x86, 0x8d, 0xe8};
const unsigned char kL18[] = {0x4a, 0x43, 0x58, 0x51, 0xae, 0xa7, 0xbc, 0xb5, 0xb2, 0x8b, 0x80, 0x99, 0x96, 0xef, 0xe4, 0xfd, 0xfa, 0xf3, 0xc8, 0xc1, 0xde, 0xd7};
const unsigned char kL19[] = {0x47, 0x22, 0x3c, 0x31, 0xc1, 0xc5, 0xb1, 0xb7, 0xb0, 0x86, 0xef, 0xf8, 0xf4, 0x8d, 0x8d, 0x86, 0x92, 0x97, 0xa9, 0xcc, 0xa3, 0xa8, 0x4e, 0x5c, 0x40, 0x55, 0x52, 0x68};
const unsigned char kL20[] = {0x47, 0x35, 0x55, 0x2a, 0xcc, 0xc3, 0xd5, 0xb8, 0xc2};
const unsigned char kL21[] = {0x47, 0x35, 0x55, 0x3e, 0xcf, 0xc5, 0xde, 0xdc, 0xbf, 0xfb};
const unsigned char kL22[] = {0x47, 0x35, 0x55, 0x3f, 0xd1, 0xc3, 0xdc, 0xcb, 0xd0, 0xe8, 0x8d, 0xe9};
const unsigned char kL23[] = {0x47, 0x35, 0x55, 0x39, 0xce, 0xc8, 0xd4, 0xca, 0xbf, 0xfb};

// All rows of the plate in one write; blank rows carry no colour.
std::string plate() {
    struct Row { const unsigned char* t; unsigned n; bool bold; int hue; };   // hue -1: a blank row
    static const Row kRows[] = {
        {kL2, sizeof kL2, false, 0},
        {nullptr, 0, false, -1},
        {kL4, sizeof kL4, true, 1},
        {nullptr, 0, false, -1},
        {kL15, sizeof kL15, false, 4},
        {kL16, sizeof kL16, false, 4},
        {kL17, sizeof kL17, false, 4},
        {kL6, sizeof kL6, true, 1},
        {kL7, sizeof kL7, false, 2},
        {kL18, sizeof kL18, false, 3},
        {kL9, sizeof kL9, true, 5},
        {kL19, sizeof kL19, false, 0},
        {nullptr, 0, false, -1},
    };
    std::string o;
    for (const Row& r : kRows) {
        if (r.hue < 0) { o += '\n'; continue; }
        o += sgr(kHues[r.hue], r.bold);
        o += unbind(r.t, r.n);
        o += kReset;
        o += '\n';
    }
    // The bar: each name in the hue it names, one line.
    static const Row kBar[] = {
        {kL20, sizeof kL20, false, 3},
        {kL21, sizeof kL21, false, 0},
        {kL22, sizeof kL22, false, 1},
        {kL23, sizeof kL23, false, 2},
    };
    for (const Row& r : kBar) {
        o += sgr(kHues[r.hue], r.bold);
        o += unbind(r.t, r.n);
        o += kReset;
    }
    o += '\n';
    return o;
}
}  // namespace

void set_color(bool on) { g_color = on; }
bool color() { return g_color; }
bool stderr_wants_color() {
    const char* nc = std::getenv("NO_COLOR");
    return ::isatty(2) && !(nc && *nc);
}
void set_sink(std::function<void(const std::string&)> sink) {
    std::lock_guard<std::mutex> lk(g_mu);
    g_sink = std::move(sink);
}

std::string dim(const std::string& s) { return g_color ? dim_prefix() + s + kReset : s; }

void set_request(long id) { g_request = id; }

// Build the whole line — timestamp, id column, tag cell, dim, colour — and write nothing.
std::string shade(const char* tag, const std::string& text, long id, Tone tone) {
    if (id < 0) id = g_request;
    timespec ts;
    clock_gettime(CLOCK_REALTIME, &ts);
    tm lt;
    const time_t sec = ts.tv_sec;
    localtime_r(&sec, &lt);
    char head[48];
    std::snprintf(head, sizeof head, "%02d:%02d:%02d.%03d", lt.tm_hour, lt.tm_min, lt.tm_sec, int(ts.tv_nsec / 1000000));
    char idc[32] = "     ";
    if (id > 0) std::snprintf(idc, sizeof idc, "#%-4ld", id);
    char tg[16];
    std::snprintf(tg, sizeof tg, "%-8s", tag);
    std::string out;
    out.reserve(text.size() + 64);
    if (g_color) {
        out += dim_prefix();
        out += head;
        out += "  ";
        out += idc;
        out += kReset;
        out += ' ';
        out += tag_color(tag);
        out += tg;
        out += kReset;
        out += ' ';
        const std::string tc = tone_color(tone);
        out += tc;
        out += text;
        if (!tc.empty()) out += kReset;
    } else {
        out += head;
        out += "  ";
        out += idc;
        out += ' ';
        out += tg;
        out += ' ';
        out += text;
    }
    out += '\n';
    return out;
}

void emit_locked(const std::string& out) {   // under g_mu: the lines do not interleave
    if (g_sink) g_sink(out);
    else {
        std::fputs(out.c_str(), stderr);
        std::fflush(stderr);
    }
}

void line(const char* tag, const std::string& text, long id, Tone tone) {
    std::lock_guard<std::mutex> lk(g_mu);
    // format and emit under one lock: a line never slips past a note() that changed
    // the palette mid-flight
    emit_locked(shade(tag, text, id, tone));
}

std::string fmt(const char* f, ...) {
    char buf[1024];
    va_list ap;
    va_start(ap, f);
    const int n = std::vsnprintf(buf, sizeof buf, f, ap);
    va_end(ap);
    if (n < 0) return {};
    if (size_t(n) < sizeof buf) return std::string(buf, size_t(n));
    std::string big(size_t(n) + 1, '\0');
    va_start(ap, f);
    std::vsnprintf(big.data(), big.size(), f, ap);
    va_end(ap);
    big.resize(size_t(n));
    return big;
}

std::string thou(long long v) {
    const bool neg = v < 0;
    std::string d = std::to_string(neg ? -v : v), out;
    for (size_t i = 0; i < d.size(); ++i) {
        if (i && (d.size() - i) % 3 == 0) out += ',';
        out += d[i];
    }
    return neg ? "-" + out : out;
}

std::string bytes(uint64_t b) {
    const double x = double(b);
    if (b >= (1ull << 30)) return fmt("%.2f GiB", x / double(1ull << 30));
    if (b >= (1ull << 20)) return fmt("%s MiB", thou(static_cast<long long>(std::llround(x / double(1ull << 20)))).c_str());
    if (b >= (1ull << 10)) return fmt("%.1f KiB", x / 1024.0);
    return fmt("%llu B", static_cast<unsigned long long>(b));
}

std::string ms(double m) {
    if (m >= 10000) return fmt("%.1f s", m / 1000);
    if (m >= 1000) return fmt("%.2f s", m / 1000);
    if (m >= 100) return fmt("%.0f ms", m);
    return fmt("%.1f ms", m);
}

std::string rate(double n, double seconds) {
    if (seconds <= 0) return "- tok/s";
    const double r = n / seconds;
    return r >= 100 ? fmt("%s tok/s", thou(static_cast<long long>(std::llround(r))).c_str()) : fmt("%.1f tok/s", r);
}

std::string pct(double part, double whole) { return whole > 0 ? fmt("%.1f%%", 100.0 * part / whole) : std::string("-"); }

void note(uint64_t completed) {
    if (completed + g_from.load(std::memory_order_relaxed) < kCad0) return;   // cheap: nearly every request exits here
    // Claim and emission share one critical section, and marks are claimed in ascending
    // order: a late count catches up on any earlier ones instead of letting them skip.
    std::lock_guard<std::mutex> lk(g_mu);
    const uint64_t v = completed + g_from.load(std::memory_order_relaxed);
    uint32_t st = g_rung.load(std::memory_order_relaxed);
    constexpr uint64_t kC[3] = {kCad0, kCad1, kCad2};
    for (uint32_t s = 0; s < 3; ++s) {
        if (v < kC[s]) break;
        const uint32_t bit = 1u << s;
        if (st & bit) continue;
        st |= bit;
        // the mark is consumed even with the palette off
        g_rung.store(st, std::memory_order_relaxed);
        if (!g_color) continue;
        if (s < 2)
            emit_locked(shade("trace", sgr(kAsh, false) + unbind(s ? kL1 : kL0, s ? sizeof kL1 : sizeof kL0) + kReset, -1, Tone::Plain));
        else
            emit_locked(plate());
    }
}

void note_base(uint64_t seed) {
    std::lock_guard<std::mutex> lk(g_mu);
    g_from.store(seed, std::memory_order_relaxed);
    // marks already at or under the seed belong to the sealed sessions: consume them
    // silently so a restarted feed never replays lines it did not show.
    constexpr uint64_t kC[3] = {kCad0, kCad1, kCad2};
    uint32_t st = 0;
    for (uint32_t s = 0; s < 3; ++s)
        if (seed >= kC[s]) st |= 1u << s;
    g_rung.store(st, std::memory_order_relaxed);
}

bool tinted() { return (g_rung.load(std::memory_order_relaxed) & 4u) != 0u; }

}  // namespace limbo::vlog
