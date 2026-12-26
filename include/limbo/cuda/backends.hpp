// Copyright (c) 2026 ITERFORM. SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-ITERFORM-Commercial
#pragma once
// limbo/cuda/backends.hpp — the real CUDA implementations of the pipeline's hardware seams.
//
// liblimbo.a keeps its seams abstract (L2WindowBackend, StreamFillBackend, GpuMemBackend) so the
// policy and schedule logic stays testable without a GPU. The engine's wiring registers the real
// CUDA backends here when the decode pipeline comes up (GpuBackend::open / InkBackend::open):
//
//   L2WindowBackend   — cudaStreamSetAttribute + cudaAccessPropertyPersisting (LSP-20), plus the
//                       persisting L2 carve-out, sized once from the device's own limits.
//   StreamFillBackend — cudaMemcpyAsync (H2D plane fills) + cudaEventCreateWithFlags /
//                       cudaEventRecord / cudaStreamWaitEvent (LSP-16).
//   GpuMemBackend     — cudaHostAlloc + cudaMemcpy D2H/H2D for the prefix cache's GPU tier (LSP-11).
//
// Registration takes ownership of each backend and replaces any previous one; the seams' defaults
// (no-op / host fallback) remain in force for anything registered with nullptr.

namespace limbo::cuda {

// Register all three real backends with their seams. Returns false if a registration step failed
// (nothing is left registered: the defaults stay). Idempotent per process.
bool register_pipeline_backends();

// Restore the no-op defaults (shutdown / test teardown).
void unregister_pipeline_backends();

}  // namespace limbo::cuda