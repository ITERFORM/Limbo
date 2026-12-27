// Copyright (c) 2026 ITERFORM. SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-ITERFORM-Commercial
#pragma once
// limbo/cuda/vision_backend.hpp — Borrowed-VRAM CUDA VisionTowerBackend (0 B permanent VRAM).
// Streams mmproj BF16 weights through a single temporary staging buffer during encode(), frees all
// device scratch before returning, and falls back to vision::encode_ref if free VRAM is insufficient.
#include <cstdint>
#include <string>

#include "limbo/vision_tower.hpp"

namespace limbo::cuda {

// Allocates no VRAM at construction. Caller passes ownership to limbo::register_vision_backend().
VisionTowerBackend* make_cuda_vision_backend(int fallback_threads, uint64_t min_free_reserve_bytes = 64ull << 20);

}  // namespace limbo::cuda
