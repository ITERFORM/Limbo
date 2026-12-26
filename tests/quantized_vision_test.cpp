// Copyright (c) 2026 ITERFORM. SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-ITERFORM-Commercial
// tests/quantized_vision_test.cpp — LSP-24: quantized vision execution benchmark.
//
// Exercises the measurement loop against a deterministic fake backend: the default backend
// reports everything unsupported, the FP16 baseline measures real numbers, FP8 correctness equals
// the hand-computed cosine of the two known vectors, win/loss verdicts follow the measured
// throughput and the min_correctness floor, and W4A8 stays unsupported.
#include "limbo/check.hpp"
#include "limbo/quantized_vision.hpp"

#include <chrono>
#include <cmath>
#include <cstring>
#include <memory>
#include <string>
#include <thread>
#include <vector>

using namespace limbo;

namespace {

// ---- the fake backend ---------------------------------------------------------------------------------------------
// Deterministic embeddings: FP16 writes sin(i * 0.37 + 1.0) per element; FP8 adds a small
// deterministic perturbation (+0.001 * index). Both ignore the projector (a null one is fine) and
// only care about out.size() matching between formats and being > 0. FP8 can sleep a configurable
// duration per call to force the throughput ordering.
constexpr size_t kDim = 8;  // embedding width per token the fake emits

float fake_value(size_t i) { return std::sin(float(i) * 0.37f + 1.0f); }

std::vector<float> fake_encode(QuantizationFormat fmt, size_t n) {
    std::vector<float> v(n);
    for (size_t i = 0; i < n; ++i) {
        v[i] = fake_value(i);
        if (fmt == QuantizationFormat::FP8) v[i] += 0.001f * float(i);
    }
    return v;
}

class FakeBackend : public QuantizedVisionBackend {
public:
    bool supports(QuantizationFormat fmt) override {
        return fmt == QuantizationFormat::FP16 || fmt == QuantizationFormat::FP8;
    }
    bool encode(const vision::Projector&, const vision::Prepared& img, QuantizationFormat fmt,
                std::vector<float>* out) override {
        if (!out) return false;
        if (fmt == QuantizationFormat::W4A8) return false;  // never asked, but honest
        const size_t n = size_t(img.n_tokens()) * kDim;
        *out = fake_encode(fmt, n);
        if (fmt == QuantizationFormat::FP8 && fp8_sleep_.count() > 0) {
            std::this_thread::sleep_for(fp8_sleep_);
        }
        return true;
    }
    void set_fp8_sleep(std::chrono::milliseconds d) { fp8_sleep_ = d; }

private:
    std::chrono::milliseconds fp8_sleep_{0};
};

// A prepared image on a known 2x2 token grid; every field set, as the seam contract requires.
std::shared_ptr<const vision::Prepared> make_sample() {
    auto p = std::make_shared<vision::Prepared>();
    p->w = 32;
    p->h = 32;
    p->px = 2;
    p->py = 2;
    p->nx = 2;
    p->ny = 2;
    p->key = 0x1234'5678'9abc'def0ull;
    p->rgb.assign(size_t(p->h) * size_t(p->w) * 3, 7);
    return p;
}

std::vector<std::shared_ptr<const vision::Prepared>> make_samples(int n) {
    std::vector<std::shared_ptr<const vision::Prepared>> v;
    for (int i = 0; i < n; ++i) v.push_back(make_sample());
    return v;
}

// The hand-computed expected cosine of the FP8 and FP16 vectors of length n, in double — the same
// arithmetic the benchmark performs, so the comparison is exact to float rounding.
double expected_cosine(size_t n) {
    const std::vector<float> a = fake_encode(QuantizationFormat::FP16, n);
    const std::vector<float> b = fake_encode(QuantizationFormat::FP8, n);
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < n; ++i) {
        dot += double(a[i]) * double(b[i]);
        na += double(a[i]) * double(a[i]);
        nb += double(b[i]) * double(b[i]);
    }
    return dot / (std::sqrt(na) * std::sqrt(nb));
}

const QuantizedVisionResult* find_result(const std::vector<QuantizedVisionResult>& results,
                                         QuantizationFormat fmt) {
    for (const auto& r : results) {
        if (r.format == fmt) return &r;
    }
    return nullptr;
}

QuantizedVisionConfig fast_config() {
    QuantizedVisionConfig c;
    c.num_iterations = 2;
    c.warmup_iterations = 1;
    c.num_samples = 1;
    c.batch_size = 1;
    return c;
}

// ---- tests ---------------------------------------------------------------------------------------------------------

// (a) No backend registered: the default supports nothing, so every result is unsupported and
// nothing crashes.
void test_no_backend_registered() {
    register_quantized_vision_backend(nullptr);  // restore the default, whatever ran before

    CHECK(!QuantizedVisionBenchmark::is_fp8_supported(), "default backend: FP8 unsupported");
    CHECK(!QuantizedVisionBenchmark::is_w4a8_supported(), "default backend: W4A8 unsupported");

    QuantizedVisionBenchmark bench(nullptr, make_samples(2));
    auto results = bench.run_all(QuantizedVisionConfig{});

    CHECK(results.size() == 3, "no backend: one result per format");
    bool all_unsupported = results.size() == 3;
    for (const auto& r : results) {
        all_unsupported = all_unsupported && !r.supported && !r.is_win &&
                          r.throughput_images_per_sec == 0.0 && r.latency_ms == 0.0 &&
                          r.correctness_score == 0.0 && r.notes == "FP16 baseline unavailable";
    }
    CHECK(all_unsupported, "no backend: everything unsupported, zeros, 'FP16 baseline unavailable'");
    CHECK(bench.get_results().size() == results.size(), "no backend: results stored");
}

// (b)+(c)+(e) Fake backend: FP16 baseline measures real numbers; FP8 correctness equals the
// hand-computed cosine; W4A8 stays unsupported.
void test_fake_backend_baseline_and_fp8() {
    FakeBackend* fake = new FakeBackend();
    register_quantized_vision_backend(fake);  // the registry takes ownership

    QuantizedVisionBenchmark bench(nullptr, make_samples(2));  // the fake ignores the projector
    auto results = bench.run_all(fast_config());

    CHECK(results.size() == 3, "fake backend: one result per format");

    const QuantizedVisionResult* fp16 = find_result(results, QuantizationFormat::FP16);
    CHECK(fp16 != nullptr, "FP16 baseline present");
    if (fp16) {
        CHECK(fp16->supported, "FP16 baseline supported");
        CHECK(fp16->throughput_images_per_sec > 0.0, "FP16 throughput > 0 (measured, not constant)");
        CHECK(fp16->latency_ms > 0.0, "FP16 latency > 0 (measured, not constant)");
        CHECK(std::fabs(fp16->correctness_score - 1.0) < 1e-9, "FP16 correctness == 1.0");
        CHECK(!fp16->is_win, "FP16 baseline is not its own win");
    }

    const QuantizedVisionResult* fp8 = find_result(results, QuantizationFormat::FP8);
    CHECK(fp8 != nullptr, "FP8 result present");
    if (fp8) {
        CHECK(fp8->supported, "FP8 supported by the backend");
        // Perturbed vs. clean vectors of length n_tokens * kDim = 4 * 8 = 32.
        const double expected = expected_cosine(32);
        CHECK(fp8->correctness_score > 0.9 && fp8->correctness_score < 1.0,
              "FP8 correctness in (0.9, 1.0)");
        CHECK(std::fabs(fp8->correctness_score - expected) < 1e-6,
              "FP8 correctness equals the hand-computed cosine within 1e-6");
        CHECK(fp8->throughput_images_per_sec > 0.0, "FP8 throughput > 0 (measured)");
    }

    const QuantizedVisionResult* w4a8 = find_result(results, QuantizationFormat::W4A8);
    CHECK(w4a8 != nullptr, "W4A8 result present");
    if (w4a8) {
        // (e) W4A8 unsupported -> supported false, zeros, no verdict.
        CHECK(!w4a8->supported, "W4A8 unsupported by the backend");
        CHECK(w4a8->throughput_images_per_sec == 0.0 && w4a8->latency_ms == 0.0 &&
                  w4a8->correctness_score == 0.0 && !w4a8->is_win,
              "W4A8 zeros, no verdict");
    }

    register_quantized_vision_backend(nullptr);  // registry deletes the fake
}

// (d) Win/lose verdicts follow the measured numbers.
void test_win_loss_verdicts() {
    FakeBackend* fake = new FakeBackend();
    register_quantized_vision_backend(fake);

    // FP8 sleeps longer than FP16 -> slower -> loss, and the notes say so.
    fake->set_fp8_sleep(std::chrono::milliseconds(10));
    {
        QuantizedVisionBenchmark bench(nullptr, make_samples(2));
        auto results = bench.run_all(fast_config());
        const QuantizedVisionResult* fp8 = find_result(results, QuantizationFormat::FP8);
        const QuantizedVisionResult* fp16 = find_result(results, QuantizationFormat::FP16);
        CHECK(fp8 && fp16, "win/loss: both results present");
        if (fp8 && fp16) {
            CHECK(!fp8->is_win, "FP8 sleeping longer: not a win");
            CHECK(fp8->notes.find("loss") != std::string::npos, "loss stated in the notes");
        }
    }

    // FP8 with no sleep: the verdict must be *consistent* with the measured numbers, whatever
    // the noise does to the ordering — is_win == (fp8 faster && correctness >= floor).
    fake->set_fp8_sleep(std::chrono::milliseconds(0));
    {
        QuantizedVisionConfig cfg = fast_config();
        QuantizedVisionBenchmark bench(nullptr, make_samples(2));
        auto results = bench.run_all(cfg);
        const QuantizedVisionResult* fp8 = find_result(results, QuantizationFormat::FP8);
        const QuantizedVisionResult* fp16 = find_result(results, QuantizationFormat::FP16);
        CHECK(fp8 && fp16, "consistency: both results present");
        if (fp8 && fp16) {
            const bool expected_win = fp8->throughput_images_per_sec > fp16->throughput_images_per_sec &&
                                      fp8->correctness_score >= cfg.min_correctness;
            CHECK(fp8->is_win == expected_win,
                  "is_win consistent with (tp_fp8 > tp_fp16 && cos >= min_correctness)");
        }
    }

    register_quantized_vision_backend(nullptr);
}

// (f) min_correctness is respected: a floor of 1.1 is unreachable, so FP8 loses even when fast.
void test_min_correctness_floor() {
    FakeBackend* fake = new FakeBackend();
    register_quantized_vision_backend(fake);
    fake->set_fp8_sleep(std::chrono::milliseconds(0));  // as fast as it gets

    QuantizedVisionConfig cfg = fast_config();
    cfg.min_correctness = 1.1;
    QuantizedVisionBenchmark bench(nullptr, make_samples(2));
    auto results = bench.run_all(cfg);

    const QuantizedVisionResult* fp8 = find_result(results, QuantizationFormat::FP8);
    CHECK(fp8 != nullptr, "min_correctness: FP8 result present");
    if (fp8) {
        CHECK(!fp8->is_win, "min_correctness 1.1: FP8 not a win even when faster");
        CHECK(fp8->notes.find("loss") != std::string::npos,
              "min_correctness floor stated in the notes");
    }

    register_quantized_vision_backend(nullptr);
}

}  // namespace

int main() {
    test_no_backend_registered();
    test_fake_backend_baseline_and_fp8();
    test_win_loss_verdicts();
    test_min_correctness_floor();
    return limbo::test::finish("quantized_vision_test");
}