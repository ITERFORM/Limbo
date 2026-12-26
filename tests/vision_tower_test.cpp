// Copyright (c) 2026 ITERFORM. SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-ITERFORM-Commercial
// tests/vision_tower_test.cpp — test the vision tower facade (LSP-23): the mmproj-backed tower,
// its budget and doctor line, the encoding seam, and the CPU-reference path against vision::encode_ref.
#include "limbo/vision_tower.hpp"
#include "limbo/vision.hpp"
#include "limbo/check.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>

using namespace limbo;

namespace {

// The real mmproj fixture (data/nvfp4/mmproj-Cyber-Frost-35B-BF16.gguf, qwen3vl-merger).
std::string fixture_path() {
    if (const char* e = std::getenv("LIMBO_TEST_MMPROJ"); e && *e) return e;
    return "data/nvfp4/mmproj-Cyber-Frost-35B-BF16.gguf";
}

// A deterministic noise image (LCG, no library RNG): 64x64 RGB, which preprocess upscales to
// 96x96 (>= Limits::min_tokens = 8 image tokens) -> a 3x3 token grid.
vision::Image synth_image() {
    vision::Image img;
    img.w = img.h = 64;
    img.rgb.resize(size_t(64) * 64 * 3);
    uint32_t s = 12345;
    for (auto& b : img.rgb) {
        s = s * 1664525u + 1013904223u;
        b = uint8_t(s >> 16);
    }
    return img;
}

std::shared_ptr<const vision::Prepared> prep_of(const std::unique_ptr<VisionTower>& t) {
    vision::Prepared prep;
    const vision::Image img = synth_image();
    if (!vision::preprocess(img, t->projector().hp(), vision::Limits{}, &prep, nullptr)) return nullptr;
    return std::make_shared<const vision::Prepared>(std::move(prep));
}

// ---- a fake backend: records the call and writes a known vector ------------------------------------------
class FakeBackend : public VisionTowerBackend {
public:
    bool encode(const vision::Projector& pj, const vision::Prepared& img, std::vector<float>* out) override {
        ++calls;
        saw_key = img.key;
        saw_w = img.w;
        saw_h = img.h;
        saw_nx = img.nx;
        saw_ny = img.ny;
        out->assign(size_t(img.n_tokens()) * size_t(pj.hp().out_dim), 0.25f);
        return true;
    }
    int calls = 0;
    uint64_t saw_key = 0;
    int saw_w = 0, saw_h = 0, saw_nx = 0, saw_ny = 0;
};

// (a) the fixture opens; the budget reports the real file size and a clamped scratch; the doctor says so.
void test_open_budget_doctor(const std::string& fx) {
    std::string err;
    const uint64_t activation_budget = uint64_t(64) << 20;  // 64 MiB, deliberately small
    auto tower = VisionTower::open(fx, activation_budget, &err);
    CHECK(tower != nullptr, "open the mmproj fixture");
    if (!tower) {
        std::printf("     open refused: %s\n", err.c_str());
        return;
    }
    const auto b = tower->budget();
    const uintmax_t file_size = std::filesystem::file_size(fx);
    CHECK(b.weight_bytes == size_t(file_size) && b.weight_bytes > 0, "weight_bytes is the mmproj file's real size");
    CHECK(b.activation_bytes <= size_t(activation_budget), "activation_bytes is clamped to the activation budget");
    CHECK(b.total_bytes == b.weight_bytes + b.activation_bytes, "total = weight + activation");
    const std::string line = tower->doctor_line();
    CHECK(line.find("vision tower") != std::string::npos, "doctor_line names the vision tower");
    CHECK(line.find("MB") != std::string::npos || line.find("GB") != std::string::npos,
          "doctor_line carries a human-readable size");
}

// (b) the seam: a registered backend is the one that encodes; nullptr restores the default.
void test_backend_seam(const std::unique_ptr<VisionTower>& tower) {
    auto prep = prep_of(tower);
    CHECK(prep != nullptr, "synthetic 64x64 image preprocesses to a token grid");
    if (!prep) return;

    // The slot takes ownership: the fake must be heap-allocated.
    FakeBackend* fake = new FakeBackend();
    register_vision_backend(fake);
    std::vector<float> out;
    std::string err;
    CHECK(tower->process_prepared(prep, &out, &err), "process_prepared goes through the registered backend");
    CHECK(fake->calls == 1, "the fake backend saw exactly one encode");
    CHECK(out.size() == size_t(prep->n_tokens()) * tower->projector().hp().out_dim,
          "the output is the fake's n_tokens x out_dim vector");
    bool all_fake = !out.empty();
    for (float v : out) all_fake = all_fake && v == 0.25f;
    CHECK(all_fake, "the output is exactly what the fake wrote");
    CHECK(fake->saw_nx == prep->nx && fake->saw_ny == prep->ny && fake->saw_key == prep->key &&
              fake->saw_w == prep->w && fake->saw_h == prep->h,
          "the fake saw the right Prepared grid");

    register_vision_backend(nullptr);
    CHECK(vision_backend() != nullptr, "register_vision_backend(nullptr) restores a non-null default");
}

// (c) the CPU-reference path: the default backend is vision::encode_ref, bitwise-identical at threads=1.
void test_cpu_reference_path(const std::unique_ptr<VisionTower>& tower) {
    auto prep = prep_of(tower);
    CHECK(prep != nullptr, "prepared image for the reference comparison");
    if (!prep) return;

    tower->set_threads(1);  // encode_ref is deterministic at one thread
    std::vector<float> via_tower, via_ref;
    std::string err;
    CHECK(tower->process_prepared(prep, &via_tower, &err), "process_prepared on the default backend encodes");
    CHECK(vision::encode_ref(tower->projector(), *prep, 1, &via_ref, &err), "vision::encode_ref encodes the same image");
    CHECK(via_tower.size() == via_ref.size() && !via_tower.empty(), "both paths return n_tokens x out_dim floats");
    if (via_tower.size() == via_ref.size() && !via_tower.empty()) {
        CHECK(std::memcmp(via_tower.data(), via_ref.data(), via_tower.size() * sizeof(float)) == 0,
              "the tower's default backend is bitwise the CPU reference at threads=1");
    }
}

// (d) the data-url path: a 128x128 PNG data url decodes, preprocesses (16 image tokens) and encodes.
void test_data_url(const std::unique_ptr<VisionTower>& tower) {
    // A 128x128 solid RGB (128, 96, 200) PNG, base64-encoded (306 bytes). 128 is a multiple of the
    // 32-px token unit and 128x128 >= Limits::min_tokens * 32^2, so the grid is 4x4 = 16 tokens.
    static const char* kPng =
        "iVBORw0KGgoAAAANSUhEUgAAAIAAAACACAIAAABMXPacAAAA+UlEQVR4nO3RQQ0AIAzAwElFCvKQ"
        "hYw9ekkFNLm552mxWT+IBwBAOwAA2gEA0A4AgHYAALQDAKAdAADtAABoBwBAOwAA2gEA0A4AgHYA"
        "ALQDAKAdAADtAABoBwBAOwAA2gEA0A4AgHYAALQDAKAdAADtAABoBwBAOwAA2gEA0A4AgHYAALQD"
        "AKAdAADtAABoBwBAOwAA2gEA0A4AgHYAALQDAKAdAADtAABoBwBAOwAA2gEA0A4AgHYAALQDAKAd"
        "AADtAABoBwBAOwAA2gEA0A4AgHYAALQDAKAdAADtAABoBwBAOwAA2gEA0A4AgHYAALQDAKAdAADt"
        "Pq/8BjdNhp0HAAAAAElFTkSuQmCC";
    const std::string url = std::string("data:image/png;base64,") + kPng;
    std::vector<float> out;
    std::string err;
    CHECK(tower->process_data_url(url, &out, &err), "process_data_url encodes the PNG data url");
    if (err.size()) std::printf("     data url: %s\n", err.c_str());
    const size_t want = size_t(4 * 4) * tower->projector().hp().out_dim;  // 128/32 = 4 tokens per side
    CHECK(out.size() == want, "128x128 -> 4x4 = 16 image tokens x out_dim floats");
}

// (e) a bogus path is refused with a non-empty error.
void test_refuses_bogus() {
    std::string err;
    auto tower = VisionTower::open("build/definitely-not-a-mmproj.gguf", uint64_t(1) << 20, &err);
    CHECK(tower == nullptr, "open refuses a nonexistent mmproj path");
    CHECK(!err.empty(), "open sets a non-empty error");
}

}  // namespace

int main() {
    const std::string fx = fixture_path();
    if (!std::filesystem::exists(fx)) {
        std::printf("--   mmproj fixture %s not found: the fixture-backed checks are skipped\n", fx.c_str());
        test_refuses_bogus();
        return limbo::test::finish("vision_tower_test");
    }

    std::string err;
    auto tower = VisionTower::open(fx, uint64_t(256) << 20, &err);
    if (!tower) {
        std::printf("FAIL cannot open %s: %s\n", fx.c_str(), err.c_str());
        ++limbo::test::failures();
        return limbo::test::finish("vision_tower_test");
    }

    test_open_budget_doctor(fx);
    test_backend_seam(tower);
    test_cpu_reference_path(tower);
    test_data_url(tower);
    test_refuses_bogus();

    return limbo::test::finish("vision_tower_test");
}