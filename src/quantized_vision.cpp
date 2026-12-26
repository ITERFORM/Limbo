// Copyright (c) 2026 ITERFORM. SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-ITERFORM-Commercial
// src/quantized_vision.cpp — quantized vision execution benchmark implementation (LSP-24).
//
// The measurement loop is real: warmup, timed iterations through the registered backend,
// cosine-similarity correctness against the FP16 baseline, win/loss verdicts. Nothing is
// hardcoded — the default backend supports nothing, so an unwired build measures nothing and
// says so. See the header for invariants.
#include "limbo/quantized_vision.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <memory>

namespace limbo {

namespace {

// Default: no hardware wired yet. Honest about it — supports() is false for everything and
// encode() refuses. The pipeline registers the real backend (Ada FP8, W4A8 with checkpoint
// scales) when it comes up.
class DefaultQuantizedVisionBackend : public QuantizedVisionBackend {
public:
    bool supports(QuantizationFormat) override { return false; }
    bool encode(const vision::Projector&, const vision::Prepared&, QuantizationFormat,
                std::vector<float>*) override {
        return false;
    }
};

std::unique_ptr<QuantizedVisionBackend>& slot() {
    static std::unique_ptr<QuantizedVisionBackend> backend;
    return backend;
}

constexpr QuantizationFormat kAllFormats[] = {QuantizationFormat::FP16, QuantizationFormat::FP8,
                                              QuantizationFormat::W4A8};

const char* format_name(QuantizationFormat fmt) {
    switch (fmt) {
        case QuantizationFormat::FP16: return "FP16";
        case QuantizationFormat::FP8: return "FP8";
        case QuantizationFormat::W4A8: return "W4A8";
    }
    return "?";
}

// Cosine similarity of two embedding vectors in double: dot / (|a| |b|), 0 when either norm is 0.
double cosine_similarity(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size() || a.empty()) return 0.0;
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        dot += double(a[i]) * double(b[i]);
        na += double(a[i]) * double(a[i]);
        nb += double(b[i]) * double(b[i]);
    }
    if (na == 0.0 || nb == 0.0) return 0.0;
    return dot / (std::sqrt(na) * std::sqrt(nb));
}

struct TimedMeasures {
    double throughput_images_per_sec = 0.0;
    double latency_ms = 0.0;
    bool timed = false;  // whether the throughput/latency measurement actually ran
};

}  // namespace

void register_quantized_vision_backend(QuantizedVisionBackend* backend) {
    slot() = backend ? std::unique_ptr<QuantizedVisionBackend>(backend)
                     : std::unique_ptr<QuantizedVisionBackend>();
}

QuantizedVisionBackend* quantized_vision_backend() {
    if (!slot()) slot() = std::make_unique<DefaultQuantizedVisionBackend>();
    return slot().get();
}

QuantizedVisionBenchmark::QuantizedVisionBenchmark(
    std::shared_ptr<const vision::Projector> pj,
    std::vector<std::shared_ptr<const vision::Prepared>> samples)
    : pj_(std::move(pj)), samples_(std::move(samples)) {}

namespace {

// Warmup (untimed), then num_iterations timed batch passes through the backend. Throughput is
// (iterations * batch) / elapsed seconds; latency is the mean per-image ms of the timed loop.
TimedMeasures measure_timed(QuantizedVisionBackend* backend, const vision::Projector& pj,
                            const std::vector<std::shared_ptr<const vision::Prepared>>& samples,
                            QuantizationFormat fmt, int num_iterations, int warmup_iterations,
                            int batch_size) {
    TimedMeasures m;
    const int iters = std::max(1, num_iterations);
    const int warmup = std::max(0, warmup_iterations);
    const int batch = std::max(1, batch_size);

    std::vector<float> out;
    for (int i = 0; i < warmup; ++i) {
        if (!backend->encode(pj, *samples[size_t(i) % samples.size()], fmt, &out)) return m;
    }

    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) {
        for (int b = 0; b < batch; ++b) {
            const auto& img = *samples[(size_t(i) * size_t(batch) + size_t(b)) % samples.size()];
            if (!backend->encode(pj, img, fmt, &out)) return m;
        }
    }
    const auto t1 = std::chrono::steady_clock::now();

    const double seconds =
        std::chrono::duration<double>(t1 - t0).count();
    if (seconds <= 0.0) return m;  // clock too coarse to say anything honest
    const double images = double(iters) * double(batch);
    m.throughput_images_per_sec = images / seconds;
    m.latency_ms = seconds * 1000.0 / images;
    m.timed = true;
    return m;
}

// Mean cosine similarity of the format's embeddings against the FP16 baseline's, over the first
// n_samples prepared images. The FP16 reference is re-encoded per sample so the comparison is
// against a freshly measured baseline, not a stored vector.
double measure_correctness(QuantizedVisionBackend* backend, const vision::Projector& pj,
                           const std::vector<std::shared_ptr<const vision::Prepared>>& samples,
                           QuantizationFormat fmt, int n_samples) {
    // FP16 compared against itself still goes through the same measurement path: nothing assumed.
    double sum = 0.0;
    int counted = 0;
    std::vector<float> out_fmt, out_ref;
    for (int j = 0; j < n_samples; ++j) {
        const auto& img = *samples[size_t(j)];
        if (!backend->encode(pj, img, fmt, &out_fmt)) return 0.0;
        if (!backend->encode(pj, img, QuantizationFormat::FP16, &out_ref)) return 0.0;
        sum += cosine_similarity(out_fmt, out_ref);
        ++counted;
    }
    return counted > 0 ? sum / double(counted) : 0.0;
}

QuantizedVisionResult unsupported_result(QuantizationFormat fmt, const char* notes) {
    QuantizedVisionResult r;
    r.format = fmt;
    r.supported = false;
    r.notes = notes;
    return r;
}

}  // namespace

std::vector<QuantizedVisionResult> QuantizedVisionBenchmark::run_all(
    const QuantizedVisionConfig& config) {
    std::lock_guard<std::mutex> lock(mutex_);
    results_.clear();
    QuantizedVisionBackend* backend = quantized_vision_backend();

    // Refuse without samples: nothing to measure, so nothing is measured.
    if (samples_.empty()) {
        for (QuantizationFormat fmt : kAllFormats) {
            results_.push_back(unsupported_result(fmt, "no samples provided"));
        }
        return results_;
    }

    const int n_samples = std::clamp(config.num_samples, 1, int(samples_.size()));

    // FP16 baseline first: every later verdict is relative to it.
    if (!backend->supports(QuantizationFormat::FP16)) {
        for (QuantizationFormat fmt : kAllFormats) {
            results_.push_back(unsupported_result(fmt, "FP16 baseline unavailable"));
        }
        return results_;
    }

    QuantizedVisionResult baseline;
    baseline.format = QuantizationFormat::FP16;
    baseline.supported = true;
    bool baseline_timed = false;
    if (config.measure_throughput || config.measure_latency) {
        TimedMeasures m = measure_timed(backend, *pj_, samples_, QuantizationFormat::FP16,
                                        config.num_iterations, config.warmup_iterations,
                                        config.batch_size);
        baseline.throughput_images_per_sec = m.throughput_images_per_sec;
        baseline.latency_ms = m.latency_ms;
        baseline_timed = m.timed;
    }
    if (config.measure_correctness) {
        baseline.correctness_score =
            measure_correctness(backend, *pj_, samples_, QuantizationFormat::FP16, n_samples);
    }
    baseline.is_win = false;  // the baseline is the reference, never its own win
    {
        char buf[192];
        if (baseline_timed) {
            std::snprintf(buf, sizeof(buf), "FP16 baseline: %.2f img/s, %.3f ms/img, cos %.4f",
                          baseline.throughput_images_per_sec, baseline.latency_ms,
                          baseline.correctness_score);
        } else {
            std::snprintf(buf, sizeof(buf),
                          "FP16 baseline: timing unavailable (backend refused or clock too coarse), cos %.4f",
                          baseline.correctness_score);
        }
        baseline.notes = buf;
    }
    results_.push_back(baseline);

    // Every other format the backend supports gets the same treatment; unsupported ones are
    // reported as unsupported, never guessed at.
    for (QuantizationFormat fmt : {QuantizationFormat::FP8, QuantizationFormat::W4A8}) {
        if (!backend->supports(fmt)) {
            char buf[96];
            std::snprintf(buf, sizeof(buf), "%s: backend does not support this format",
                          format_name(fmt));
            results_.push_back(unsupported_result(fmt, buf));
            continue;
        }

        QuantizedVisionResult r;
        r.format = fmt;
        r.supported = true;

        bool throughput_ok = config.measure_throughput;
        bool correctness_ok = config.measure_correctness;
        if (throughput_ok || config.measure_latency) {
            TimedMeasures m = measure_timed(backend, *pj_, samples_, fmt, config.num_iterations,
                                            config.warmup_iterations, config.batch_size);
            r.throughput_images_per_sec = m.throughput_images_per_sec;
            r.latency_ms = m.latency_ms;
            throughput_ok = m.timed && config.measure_throughput;
            if (!m.timed) r.supported = true;  // backend ran; the timing itself was inconclusive
        }
        if (correctness_ok) {
            r.correctness_score = measure_correctness(backend, *pj_, samples_, fmt, n_samples);
            correctness_ok = true;
        }

        // Win only when both sides of the verdict were actually measured.
        if (throughput_ok && correctness_ok) {
            r.is_win = r.throughput_images_per_sec > baseline.throughput_images_per_sec &&
                       r.correctness_score >= config.min_correctness;
        }

        char buf[224];
        if (r.is_win) {
            std::snprintf(buf, sizeof(buf),
                          "%s: %.2f img/s vs FP16 %.2f, cos %.4f -> win", format_name(fmt),
                          r.throughput_images_per_sec, baseline.throughput_images_per_sec,
                          r.correctness_score);
        } else if (throughput_ok && correctness_ok) {
            if (r.throughput_images_per_sec <= baseline.throughput_images_per_sec) {
                std::snprintf(buf, sizeof(buf),
                              "%s: %.2f img/s vs FP16 %.2f, cos %.4f -> loss (throughput)",
                              format_name(fmt), r.throughput_images_per_sec,
                              baseline.throughput_images_per_sec, r.correctness_score);
            } else {
                std::snprintf(buf, sizeof(buf),
                              "%s: %.2f img/s vs FP16 %.2f, cos %.4f -> loss (correctness %.4f < %.4f)",
                              format_name(fmt), r.throughput_images_per_sec,
                              baseline.throughput_images_per_sec, r.correctness_score,
                              r.correctness_score, config.min_correctness);
            }
        } else {
            std::snprintf(buf, sizeof(buf),
                          "%s: measured%s%s (no win verdict: not all measurements ran)",
                          format_name(fmt),
                          throughput_ok ? "" : ", throughput not measured",
                          correctness_ok ? "" : ", correctness not measured");
        }
        r.notes = buf;
        results_.push_back(r);
    }

    return results_;
}

bool QuantizedVisionBenchmark::is_fp8_supported() {
    return quantized_vision_backend()->supports(QuantizationFormat::FP8);
}

bool QuantizedVisionBenchmark::is_w4a8_supported() {
    return quantized_vision_backend()->supports(QuantizationFormat::W4A8);
}

const std::vector<QuantizedVisionResult>& QuantizedVisionBenchmark::get_results() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return results_;
}

}  // namespace limbo