// Copyright (c) 2026 ITERFORM. SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-ITERFORM-Commercial
#pragma once
// limbo/quantized_vision.hpp — quantized vision execution benchmark (LSP-24).
//
// Benchmarks the vision tower under FP8 / W4A8-style quantization against an FP16 baseline and
// reports, per format, a real win or a clear loss: throughput (images/s), latency (ms/image) and
// correctness (cosine similarity of the projected embeddings against the FP16 baseline).
//
// The hardware seam is QuantizedVisionBackend: the benchmark owns the measurement loop (warmup,
// timed iterations, correctness sampling, win/loss verdict); the backend decides what the
// hardware + checkpoint scales can actually run and produces the embeddings. liblimbo.a stays
// CUDA-free — the default backend honestly supports nothing, and the real backend (Ada FP8,
// W4A8 with checkpoint scales) is registered via register_quantized_vision_backend() when the
// pipeline wires up. No measurement constant is hardcoded anywhere: every number in a result is
// measured through the registered backend.

#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "limbo/vision.hpp"

namespace limbo {

// Quantization format
enum class QuantizationFormat {
    FP16,  // baseline FP16
    FP8,   // FP8 quantization
    W4A8   // W4A8 quantization (weights 4-bit, activations 8-bit)
};

// Hardware seam: can the backend run the vision path in a format, and run it. The real backend
// (Ada FP8 / W4A8 with checkpoint scales) is registered at wiring time; the default backend
// supports nothing, so an unwired build reports every format unsupported instead of guessing.
class QuantizedVisionBackend {
public:
    virtual ~QuantizedVisionBackend() = default;
    // Whether this backend can run the vision path in fmt: hardware capability plus the
    // checkpoint scales being present. The default backend answers false for everything.
    virtual bool supports(QuantizationFormat fmt) = 0;
    // Run the vision path for img in fmt and write the projected embeddings (n_tokens x out_dim
    // floats) to out. Returns false when the run failed (the benchmark marks the format
    // unsupported). pj is passed through as registered; a backend that ignores it may be given a
    // null projector (tests do exactly that).
    virtual bool encode(const vision::Projector& pj, const vision::Prepared& img,
                        QuantizationFormat fmt, std::vector<float>* out) = 0;
};

// Takes ownership of backend (replaces any previous one). nullptr restores the default backend.
void register_quantized_vision_backend(QuantizedVisionBackend* backend);
// The active backend; never null (the default backend when nothing was registered).
QuantizedVisionBackend* quantized_vision_backend();

// Quantization benchmark result. Every measured field is zero when the format was not measured
// (unsupported, baseline unavailable, or the measurement disabled).
struct QuantizedVisionResult {
    QuantizationFormat format = QuantizationFormat::FP16;
    double throughput_images_per_sec = 0.0;
    double latency_ms = 0.0;
    double correctness_score = 0.0;  // cosine similarity to the FP16 baseline, in [0, 1]
    bool is_win = false;             // faster than the FP16 baseline AND correctness >= min
    bool supported = false;          // the backend could run this format at all
    std::string notes;               // human-readable verdict with the measured numbers
};

// Quantization benchmark configuration
struct QuantizedVisionConfig {
    int num_iterations = 20;        // timed encode calls per measurement (per batch slot)
    int warmup_iterations = 3;      // untimed encode calls before the timed loop
    int num_samples = 4;            // images used for the correctness average (clamped to what
                                    // was handed to the benchmark)
    int batch_size = 1;             // images processed per iteration
    double min_correctness = 0.98;  // correctness floor for a win verdict
    bool measure_throughput = true;
    bool measure_latency = true;
    bool measure_correctness = true;
};

// Quantized vision benchmark. The constructor takes the projector and the prepared images to
// measure over (shared, const — the benchmark only reads them). run_all() measures every format
// the registered backend supports, FP16 first; with no samples it refuses (every result marked
// unsupported) rather than measuring nothing. Thread-safe: run_all()/get_results() serialise on
// an internal mutex.
class QuantizedVisionBenchmark {
public:
    QuantizedVisionBenchmark(std::shared_ptr<const vision::Projector> pj,
                             std::vector<std::shared_ptr<const vision::Prepared>> samples);

    // Measure FP16 baseline first, then every format the backend supports. FP8/W4A8 results are
    // wins only when throughput beats the baseline AND correctness >= config.min_correctness,
    // and only when both were measured. Results are stored and returned; get_results() echoes
    // the last run.
    std::vector<QuantizedVisionResult> run_all(const QuantizedVisionConfig& config);

    // Delegated to the registered backend (false when the default backend is active).
    static bool is_fp8_supported();
    static bool is_w4a8_supported();

    // The results of the last run_all().
    const std::vector<QuantizedVisionResult>& get_results() const;

private:
    std::shared_ptr<const vision::Projector> pj_;
    std::vector<std::shared_ptr<const vision::Prepared>> samples_;
    std::vector<QuantizedVisionResult> results_;
    mutable std::mutex mutex_;
};

}  // namespace limbo