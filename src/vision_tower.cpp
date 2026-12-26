// Copyright (c) 2026 ITERFORM. SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-ITERFORM-Commercial
// src/vision_tower.cpp — the vision tower facade (LSP-23).
//
// Policy logic is real and tested; the GPU encode lives behind VisionTowerBackend (registered by
// the pipeline at wiring time). The default backend is the CPU reference (vision::encode_ref), so
// liblimbo.a stays CUDA-free and a process without a registered backend always works.
// See the header for invariants.
#include "limbo/vision_tower.hpp"

#include <algorithm>
#include <cstdio>
#include <mutex>
#include <thread>

namespace limbo {

namespace {

// Default: the fp32 CPU reference tower (vision::encode_ref). Deterministic at threads == 1; with
// more threads the fp32 reduction order may vary, so oracle comparisons use set_threads(1).
class CpuRefVisionBackend : public VisionTowerBackend {
public:
    bool encode(const vision::Projector& pj, const vision::Prepared& img, std::vector<float>* out) override {
        return vision::encode_ref(pj, img, threads_, out, &last_error_);
    }
    void set_threads(int n) { threads_ = n < 1 ? 1 : n; }
    const std::string& last_error() const { return last_error_; }

private:
    int threads_ = 1;
    std::string last_error_;
};

std::unique_ptr<VisionTowerBackend>& slot() {
    static std::unique_ptr<VisionTowerBackend> backend;
    return backend;
}

// Human-readable bytes for the doctor: GB at or above 1 GiB, MB below (the tower's scale).
std::string human_bytes(uint64_t bytes) {
    char buf[48];
    if (bytes >= (uint64_t(1) << 30)) {
        std::snprintf(buf, sizeof buf, "%.1f GB", double(bytes) / double(1u << 30));
    } else {
        std::snprintf(buf, sizeof buf, "%.1f MB", double(bytes) / double(1u << 20));
    }
    return buf;
}

std::mutex& vision_slot_mutex() {
    static std::mutex m;
    return m;
}

}  // namespace

void register_vision_backend(VisionTowerBackend* backend) {
    std::lock_guard<std::mutex> lock(vision_slot_mutex());
    slot() = backend ? std::unique_ptr<VisionTowerBackend>(backend) : std::unique_ptr<VisionTowerBackend>();
}

VisionTowerBackend* vision_backend() {
    std::lock_guard<std::mutex> lock(vision_slot_mutex());
    if (!slot()) slot() = std::make_unique<CpuRefVisionBackend>();
    return slot().get();
}

VisionTower::VisionTower(std::unique_ptr<vision::Projector> pj, uint64_t activation_budget)
    : projector_(std::move(pj)), activation_budget_(activation_budget) {
    const unsigned hw = std::thread::hardware_concurrency();
    threads_ = hw > 0 ? int(hw) : 1;
}

std::unique_ptr<VisionTower> VisionTower::open(const std::string& mmproj_path, uint64_t activation_budget_bytes,
                                               std::string* err) {
    auto pj = vision::Projector::open(mmproj_path, err);
    if (!pj) return nullptr;
    return std::unique_ptr<VisionTower>(new VisionTower(std::move(pj), activation_budget_bytes));
}

bool VisionTower::process(const vision::Image& img, std::vector<float>* out, std::string* err) {
    vision::Prepared prep;
    if (!vision::preprocess(img, projector_->hp(), limits_, &prep, err)) return false;
    return process_prepared(std::make_shared<const vision::Prepared>(std::move(prep)), out, err);
}

bool VisionTower::process_data_url(std::string_view url, std::vector<float>* out, std::string* err) {
    std::vector<uint8_t> bytes;
    if (!vision::decode_data_url(url, &bytes, err)) return false;
    vision::Image img;
    if (!vision::decode_image(bytes.data(), bytes.size(), &img, err)) return false;
    return process(img, out, err);
}

bool VisionTower::process_prepared(const std::shared_ptr<const vision::Prepared>& img, std::vector<float>* out,
                                   std::string* err) {
    if (!img || !out) {
        if (err) *err = "null image or output";
        return false;
    }
    VisionTowerBackend* be = vision_backend();
    // The CPU-reference fallback encodes at this tower's thread count; a registered GPU backend
    // owns its own threading.
    CpuRefVisionBackend* cpu = dynamic_cast<CpuRefVisionBackend*>(be);
    if (cpu) cpu->set_threads(threads_);
    if (!be->encode(*projector_, *img, out)) {
        if (err) *err = cpu && !cpu->last_error().empty() ? cpu->last_error() : "vision encode failed";
        return false;
    }
    return true;
}

VisionTowerBudget VisionTower::budget() const {
    const vision::Hparams& hp = projector_->hp();
    VisionTowerBudget b;
    b.weight_bytes = size_t(projector_->weight_bytes());
    // Worst-case scratch the tower may need: one output row per image token (n_tokens x out_dim
    // fp32) plus the patch-embed buffer behind it (merge^2 patches per token, embd fp32). The
    // server lowers limits_.max_tokens to what the scratch holds; until then the reported figure
    // is clamped to the budget open() was given.
    const int64_t ntok = std::max(1, limits_.max_tokens);
    const int64_t npatch = ntok * int64_t(hp.merge) * hp.merge;
    const uint64_t scratch = uint64_t(ntok) * uint64_t(hp.out_dim) * 4u + uint64_t(npatch) * uint64_t(hp.embd) * 4u;
    b.activation_bytes = size_t(std::min(scratch, activation_budget_));
    b.activation_budget = activation_budget_;
    b.total_bytes = b.weight_bytes + b.activation_bytes;
    return b;
}

std::string VisionTower::doctor_line() const {
    const VisionTowerBudget b = budget();
    return "vision tower: " + human_bytes(b.weight_bytes) + " weights, " + human_bytes(b.activation_bytes) +
           " activations (budget " + human_bytes(b.activation_budget) + ")";
}

void VisionTower::set_threads(int n) { threads_ = n < 1 ? 1 : n; }

}  // namespace limbo