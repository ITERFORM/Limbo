// Copyright (c) 2026 ITERFORM. SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-ITERFORM-Commercial
#pragma once
// limbo/vision_tower.hpp — the vision tower facade (LSP-23): the qwen3vl-merger projector behind one door.
//
// The tower is a thin OOP facade over limbo/vision.hpp: it owns the mmproj Projector (opened from a
// mmproj GGUF), the preprocessing Limits, the thread count, and the separately budgeted activation
// scratch the doctor reports. It is NOT a second model: the weights are the mmproj file, the
// normalization/patching/merge rules are vision.hpp's (docs/vision.md), and the CPU reference
// encoding is vision::encode_ref.
//
// The GPU seam is injected through VisionTowerBackend (same pattern as L2WindowBackend, LSP-20):
// liblimbo.a stays CUDA-free, the pipeline registers the real GPU backend at wiring time, and the
// default backend is a documented CPU-reference fallback (vision::encode_ref) so a process without
// a registered backend always works.
//
// Invariants:
// - open() refuses anything Projector::open refuses (non-mmproj GGUF, missing file) and returns null
//   with *err set; the tower is only ever created over a mapped Projector.
// - Every process_* path preprocesses with the stored Limits and then calls the registered backend's
//   encode(); with the default backend that is vision::encode_ref at the tower's thread count.
//   encode_ref with threads == 1 is deterministic; with > 1 threads fp32 reduction order may vary,
//   so oracle comparisons must set_threads(1).
// - budget().weight_bytes is the mmproj file's real size; activation_bytes is the worst-case scratch
//   (max_tokens output rows plus the patch-embed buffer) clamped to the activation budget given to
//   open(). total_bytes is their sum.
// - set_threads clamps to >= 1; the default is std::thread::hardware_concurrency() (or 1 if that
//   reports 0).
// - register_vision_backend takes ownership of the backend; nullptr restores the default.
//   vision_backend() is never null.

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "limbo/vision.hpp"

namespace limbo {

// What the tower holds and what it may ask for at run time (the doctor's line).
struct VisionTowerBudget {
    size_t weight_bytes = 0;      // the mmproj file, mapped
    size_t activation_bytes = 0;  // worst-case scratch, clamped to the budget
    size_t total_bytes = 0;       // weight + activation
    uint64_t activation_budget = 0;  // what open() was given
};

// Encoding seam: one prepared image in, n_tokens x out_dim floats out. The real GPU tower
// (limbo/cuda/vision.hpp) is registered via register_vision_backend() when the pipeline wires up;
// the default backend is the CPU reference (vision::encode_ref), so CPU-only builds still encode.
class VisionTowerBackend {
public:
    virtual ~VisionTowerBackend() = default;
    // Encode one prepared image to out (n_tokens x hp.out_dim floats). False on failure.
    virtual bool encode(const vision::Projector& pj, const vision::Prepared& img, std::vector<float>* out) = 0;
};

// Takes ownership of backend (replaces any previous one). nullptr restores the CPU-reference default.
void register_vision_backend(VisionTowerBackend* backend);
// The active backend; never null.
VisionTowerBackend* vision_backend();

// The vision tower: the mmproj Projector plus the budget, limits and thread count around it.
class VisionTower {
public:
    // Map the mmproj GGUF and stand the tower up. Refuses (null + *err) if the file is not a
    // qwen3vl_merger mmproj Projector::open accepts. activation_budget_bytes caps the reported
    // activation scratch (the server lowers Limits::max_tokens to what the scratch holds).
    static std::unique_ptr<VisionTower> open(const std::string& mmproj_path, uint64_t activation_budget_bytes,
                                             std::string* err);

    // Decode-free path: an image already in memory. Preprocesses with the stored Limits, encodes.
    bool process(const vision::Image& img, std::vector<float>* out, std::string* err);
    // "data:image/png;base64,..." (or JPEG): decode, preprocess, encode.
    bool process_data_url(std::string_view url, std::vector<float>* out, std::string* err);
    // An image the caller already prepared (e.g. through a vision::Store). out = n_tokens x out_dim.
    bool process_prepared(const std::shared_ptr<const vision::Prepared>& img, std::vector<float>* out,
                          std::string* err);

    VisionTowerBudget budget() const;
    // One doctor line: "vision tower: <weights> weights, <activations> activations (budget <b>)".
    std::string doctor_line() const;

    const vision::Projector& projector() const { return *projector_; }

    // Encoding threads for the CPU-reference fallback; clamped to >= 1.
    void set_threads(int n);
    int threads() const { return threads_; }

private:
    explicit VisionTower(std::unique_ptr<vision::Projector> pj, uint64_t activation_budget);

    std::unique_ptr<vision::Projector> projector_;
    vision::Limits limits_;  // the qwen3vl grid limits (docs/vision.md §2); max_tokens is the tower's
    uint64_t activation_budget_ = 0;
    int threads_ = 1;
};

}  // namespace limbo