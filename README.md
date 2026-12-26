# Limbo

Independent C++20/CUDA inference engine for GGUF models on constrained hardware.

Limbo owns the full execution path: GGUF parsing and tensor validation, quantized compute, CPU/GPU placement, paged K/V and recurrent state, speculative decoding, and an OpenAI-compatible HTTP server. No embedded inference framework. No Python in the forward pass.

Part of [ITERFORM](https://github.com/ITERFORM).

[![C++20](https://img.shields.io/badge/C%2B%2B-20-blue.svg)](https://en.cppreference.com/)
[![CUDA](https://img.shields.io/badge/CUDA-12%2B-green.svg)](https://developer.nvidia.com/cuda-toolkit)
[![Build](https://img.shields.io/badge/build-GNU%20Make-orange.svg)](https://www.gnu.org/software/make/)
[![License](https://img.shields.io/badge/license-AGPL--3.0%20%2B%20commercial-blue.svg)](LICENSE)

---

## Requirements

- Linux, C++20 compiler, GNU Make.
- **GPU (optional):** CUDA Toolkit 12+ and an NVIDIA GPU (`sm_61`–`sm_120`).
  - Pascal (`sm_61`) and Volta (`sm_70`) require CUDA 12.x. CUDA 13 targets `sm_75+`.
  - GTX 16 (`sm_75`, TU116/TU117) has no Tensor Cores; `DeviceCaps` detects it at runtime and avoids `mma.sync`/`ldmatrix`/`wmma`.
  - `make cuda-info` prints the detected toolkit and target architectures.
- **Hugging Face downloads (`-hf`):** Python `huggingface_hub`.

---

## Build and run

```bash
make -j$(nproc) tools     # engine, servers, and CLI tools
make -j$(nproc) test      # host test suites (and CUDA tests when nvcc is present)
make install              # ~/.local/bin/limbo -> build/bin/tools/limbo_serve_gpu
```

```bash
# Daily driver (qwen4exp splice: NVFP4 experts, Q8 dense layers, PLE; pairs with Blackfrost-AI/Cyber-Frost-35B-DFlash2)
limbo -hf ITERFORM/Cyber-Frost-35B-NVFP4-Q8-PLE

# Or any other Hugging Face GGUF / local file with explicit settings
limbo -hf ISTA-DASLab/Qwen3.8-27B-GSQ-RCO-GGUF:IQ3_XXS
limbo -m /models/model.gguf --ctx 262144 --kv f16 --prefill-planes 3 --draft-quant native --slots auto --spec auto -v
```

```bash
curl -s http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' \
    -d '{"model": "limbo", "messages": [{"role": "user", "content": "Hello"}], "max_tokens": 128}'
```

- `-hf org/repo[:QUANT]` (or `org/repo/path/file.gguf`) checks `LIMBO_MODEL_DIRS` (default `~/models`) and the local Hugging Face cache first, downloads missing files (drafter included), and verifies cached hashes against upstream.
- `build/bin/tools/limbo_serve` serves the CPU reference over the same HTTP API.
- `models.json` records fitted configurations; launch helpers live in `scripts/serve/`.

---

## Supported models

| Architecture | Models | GPU execution |
|---|---|---|
| `qwen35moe` | Qwen3.6-35B-A3B, Qwen3.8-27B-MoE | graph decode, batched int8 prefill, MTP, DFlash2, verify windows |
| `qwen35` | Qwen3.8-27B, Signal-3.8-27B | int8 decode and verify windows, pipelined int8 prefill, MTP, DFlash2 |
| `qwen4exp` | [Cyber-Frost-35B-NVFP4-Q8-PLE](https://huggingface.co/ITERFORM/Cyber-Frost-35B-NVFP4-Q8-PLE) (daily driver), Qwen3.8-Flash-Next, Qwen4-35B-A3B | tiered experts (VRAM, pinned RAM, disk + CPU lane), layer-major prefill, sparse attention (QSA), vision (`--mmproj`) |
| `inkling2_loop` | Inkling-2-Mini, Verre-26B-A3B | resident single-graph decode, DSpark drafts, host-expert offload |
| `gemma4` | Gemma 4 (tokenizer/test) | CPU reference only |

Every architecture also runs on the CPU reference.

**Vision (`qwen4exp`):** `--mmproj` loads a `qwen3vl_merger` GGUF projector at boot. Data-URL image parts are encoded on the host into PLE pseudo-token rows with M-RoPE positions (`docs/vision.md`). Models must declare `ple.image_token_id`.

---

## Architecture

```mermaid
flowchart TD
    FILE["GGUF shards"] --> MODEL["limbo::model::Model"]
    MODEL --> CPU["limbo::step::Ref"]
    MODEL --> GPU["limbo::cuda::Gpu / InkGpu"]
    ORACLE["llama.cpp oracle"] -. "teacher-forced comparison" .-> CPU
    CPU --> GATE["Correctness gates"]
    GPU --> GATE
```

- **Strict loading:** GGUF shards are memory-mapped and checked tensor by tensor (type, byte count, shape, expected map). Unclaimed tensors fail load. Geometry is asserted from tensors, not metadata alone.
- **Arithmetic contract:** Fixed reduction order where parity requires it. Int8 kernels dispatch by weight format, width, and plane count — never batch size — so single decode steps and verify windows compute identical bits.
- **Quantization (written from scratch):** Hand-written native CUDA and CPU kernels — no ggml, no cuBLAS — for `F32`, `F16`, `BF16`, `Q8_0`, `Q2_0`, `Q2_K`–`Q6_K`, `IQ1_S`, `IQ1_M`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`, `IQ4_XS`, `IQ4_NL`, and `NVFP4`.
  *The system is never merely built. It participates in building what it becomes.*
- **Paged K/V & checkpoints:** One pool of 256-position pages shared across slots with refcounting, copy-on-write, prefix adoption, and recurrent-state rollback. Context up to 262,144 positions, bounded by model and free VRAM.
  - `f16`: exact reference storage.
  - `q8`: Q8_0, ~50% of `f16`.
  - `q4`: Q4_0 with rotated keys, 28% of `f16`.
- **Speculation (`--spec auto`):** Picks per cycle between MTP, n-gram matches, and DFlash2 (Qwen family) or DSpark (`inkling2_loop`). Drafts are verified in one window (up to 8 rows) before commit.
- **Multi-GPU & arch caps:** `include/limbo/cuda/arch_caps.hpp` (`DeviceCaps`, `KernelSmemCache`, `PerDeviceSlot`) tracks compute capability, Tensor Core availability (excluding GTX 16), L2 persistence, `cp.async`, and per-device dynamic shared memory limits.
- **Placement:** `qwen4exp` streams non-resident experts from pinned host RAM during the step. `inkling2_loop` places individual routed experts across VRAM and CPU. See `docs/flash-next.md`, `docs/inkling2.md`, and `docs/paged-kv.md`.

---

## Server flags

| Flag | Default | Purpose |
|---|---|---|
| `-m FILE`, `-hf org/repo[:QUANT]` | required | Local GGUF path or Hugging Face spec |
| `--host` | `127.0.0.1` | Bind address |
| `--port` | `8080` | HTTP port |
| `--ctx N\|auto\|max` | `auto` | Context length up to 262144 (`auto`: 65536 GPU, 4096 CPU) |
| `--kv auto\|f16\|q8\|q4` | `auto` | K/V cache format |
| `--prefill-planes 1\|2\|3` | `2` | `3`: fp32-like; `2`: faster default (1/16192 amplitude); `1`: Q8-style |
| `--spec auto\|mtp\|ngram\|dflash\|dspark\|off` | `auto` | Speculative decoding mode |
| `--draft-model FILE` | zoo default (`-hf`) | DFlash2 or DSpark drafter |
| `--draft-quant auto\|native\|q8\|bf16` | `auto` | Drafter weight precision |
| `--slots auto\|N` (`-np`, `--parallel`) | `auto` | Concurrent slots sharing the K/V pool (`auto`: up to 8) |
| `--checkpoints N` | `max(8, 2 * slots)` | Recurrent-state snapshots |
| `--min-free-gb G` | weights + 1 GiB | Minimum free GPU memory |
| `--vram-reserve-mib M` | `256` | VRAM reserved for desktop/OS |
| `--mmproj FILE` | off | Vision projector (`qwen3vl_merger` GGUF) |
| `--vision-max-tokens N` | `128` | Token cap per image (32x32 px/token) |
| `--vision-threads N` | `0` | Projector CPU threads (`0`: host default) |
| `--threads N` | `6` | CPU threads |
| `--temperature`, `--top-k`, `--top-p`, `--min-p` | model metadata / `1.0, off, 1.0, 0` | Default sampling |
| `--api-key KEY` | off | Bearer auth |
| `-v`, `-vv` | off | Event logging |

---

## Tools

| Tool | Purpose |
|---|---|
| `limbo_serve`, `limbo_serve_gpu` (`limbo`) | CPU and CUDA HTTP servers |
| `bench_decode`, `bench_prefill`, `lane_bench`, `dot_bench` | Decode, prefill, CPU-lane, and dot-product benchmarks |
| `ink_budget`, `ink_prof` | Inkling-2 memory accounting and kernel profiling |
| `oracle_gate`, `oracle_gate_gpu`, `ref_forward`, `gpu_forward` | Reference and oracle checks |
| `quant_parity`, `gguf_info`, `role_bytes`, `routing_stats`, `find_row`, `tok_dump` | File and tensor inspection |

- Isolate builds with `BUILD=/path`; tests write under `LIMBO_TEST_TMP` (default `build/tmp`).
- `make oracle` builds oracle tools against a local `llama.cpp`; `make parity` compares decoders.
- Benchmark harness and raw result JSONs live in `bench/README.md` and `bench/results/`.

---

## Cleanroom & provenance

Limbo is written independently in C++20/CUDA. Research drew on ideas from [llama.cpp](https://github.com/ggml-org/llama.cpp), llama-modchip, Strata, and kindi — captured as written specs with provenance, not copied or linked.

- [Plan of record](docs/PLAN.md) · [Cleanroom policy](docs/CLEANROOM.md) · [Donor specs](docs/donors/) · [DFlash2](docs/dflash2.md) · [Pre-Ampere](docs/pre-ampere.md) · [Vision](docs/vision.md)

---

## ITERFORM

| System | Owns |
|---|---|
| [ISOMORPH](https://github.com/ITERFORM/ISOMORPH) | Quantitative backtesting, forward, and live execution |
| [MazeMaker](https://github.com/ITERFORM/Mazemaker) | Semantic memory, knowledge graph, and consolidation |
| [Ariadne](https://github.com/ITERFORM/Ariadne) | Native C++20 agent harness |
| **Limbo** | Local model loading, quantized execution, placement, and serving |
| [Pulse](https://github.com/ITERFORM/Pulse) | Signal aggregation scored by verifiable metrics |

Ariadne and Limbo are independent; Ariadne calls Limbo over the standard HTTP API with two shared-pool slots by default.

---

## License

Dual-licensed under **AGPL-3.0-or-later** or a commercial license from ITERFORM.

- [LICENSE](LICENSE) — selection guide.
- [LICENSE-AGPL-3.0.txt](LICENSE-AGPL-3.0.txt) — full AGPL text.
- Commercial licensing: `info@mazemaker.dev`.
- [CONTRIBUTING.md](CONTRIBUTING.md) — contribution terms.
- [THIRD_PARTY_NOTICES](THIRD_PARTY_NOTICES) — third-party material (`third_party/stb`, ggml codebook tables).

SPDX: `AGPL-3.0-or-later OR LicenseRef-ITERFORM-Commercial`.
