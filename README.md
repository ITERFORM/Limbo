# Limbo

Independent C++20/CUDA inference engine for GGUF models on constrained hardware.

Limbo owns the full execution path: GGUF parsing and tensor validation, quantized compute, CPU/GPU placement, paged K/V and recurrent state, speculative decoding, and an OpenAI-compatible HTTP server. No embedded inference framework. No Python in the forward pass.

>Part of [ITERFORM ƨdɒ⅃](https://github.com/ITERFORM).
>
> Where the system is never merely built.  
> It participates in building what it becomes.

[![C++20](https://img.shields.io/badge/C%2B%2B-20-blue.svg)](https://en.cppreference.com/)
[![CUDA](https://img.shields.io/badge/CUDA-12%2B-green.svg)](https://developer.nvidia.com/cuda-toolkit)
[![Build](https://img.shields.io/badge/build-GNU%20Make-orange.svg)](https://www.gnu.org/software/make/)
[![License](https://img.shields.io/badge/license-AGPL--3.0%20%2B%20commercial-blue.svg)](LICENSE)

---

## GPU support

| Generation | Examples | Compute cap | Max smem/block | Toolkit | Status |
|---|---|---|---|---|---|
| **Kepler** | GTX 600 / 700, 2 GB+ | `sm_35`/`sm_37` | 48 KB | CUDA 11/12 legacy | Theoretical / untested (below `CUDA_ARCH_MIN=61`, needs scalar `dp4a`/`shfl_sync` port) |
| **Maxwell** | GTX 750 / 900, 2–6 GB | `sm_50`/`sm_52` | 48 KB | CUDA 12.x | Theoretical / untested (below `CUDA_ARCH_MIN=61`) |
| **Pascal** | GTX 10 series (1050–1080 Ti) | `sm_61` (`sm_60`: P100) | 48 KB | CUDA 12.x | Software MMA + native `dp4a` (`sm_61`); `q4e_qsa`/`df_scores_k` fallbacks wired (GTX 1080 reported) |
| **Volta** | Titan V, V100 | `sm_70` | 96 KB | CUDA 12.x | FP16 TC path, untested |
| **Turing (no TC)** | GTX 16 series (1650–1660 Ti) | `sm_75` | 64 KB | CUDA 12+ / 13 | Detected by `DeviceCaps`; `mma.sync`/`ldmatrix`/`wmma` avoided, untested |
| **Turing (TC)** | RTX 20 series (2060–2080 Ti, 2070 Mobile) | `sm_75` | 64 KB | CUDA 12+ / 13 | Native `ldmatrix` + `m16n8k8`/`m8n8k16` TC; cross-compiles clean on CUDA 13.5 (2070 Mobile / 2080 reported) |
| **Ampere** | RTX 30 series, A100 | `sm_86` (`sm_80`) | 99 KB (163 KB) | CUDA 12+ / 13 | Native `m16n8k16` + BF16 TC + `cp.async` + L2 persist |
| **Ada Lovelace** | RTX 40 series (4060 Ti, etc.) | `sm_89` | 99 KB | CUDA 12+ / 13 | Primary dev/test card (RTX 4060 Ti 16 GB) |
| **Blackwell** | RTX 50 series (`sm_100` DC) | `sm_120` | 99 KB (227 KB) | CUDA 12.8+ / 13 (12.4–12.7: PTX `compute_90`) | Cross-compiles clean on CUDA 13.5; untested on hardware |

No GPU required: `build/bin/tools/limbo_serve` runs every supported architecture on CPU.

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
# Zero-config daily driver: autofits HW once (writes ~/.config/limbo/profiles/*.conf),
# pairs Blackfrost-AI/Cyber-Frost-35B-DFlash2, and auto-generates/loads the suffix corpus beside the model.
limbo -hf ITERFORM/Cyber-Frost-35B-NVFP4-Q8-PLE:NVFP4
```

### Best-practice start — 256K context + max resident experts (every arg explained)

```bash
LIMBO_Q4E_HUGEPAGE=1 LIMBO_Q4E_DECAY=0.92 LIMBO_Q4E_DMA_MIN=3 \
limbo -hf ITERFORM/Cyber-Frost-35B-NVFP4-Q8-PLE:NVFP4 \
    --ctx 262144 \
    --kv limbus \
    --prefill-planes 2 \
    --slots auto \
    --vram-reserve-mib 256 \
    --spec dflash \
    --draft-quant bf16 \
    --suffix-corpus auto \
    --wide-horizon 127 \
    --ext-gate 1.015 \
    --ext-max 4 \
    --bypass-min 7 \
    --threads 14 \
    --temperature 0.666 \
    -v
```

> `--slots auto` and checkpoints (`max(8, 2 * slots)`, with spacing-aware eviction keeping mid-context anchors across the full 256K window) are sized automatically to your GPU & host RAM (`<= 4` slots on `<= 16 GB` VRAM / `<= 32 GB` RAM at 256K, `8+` above), and the Q4E expert slab fills every remaining byte right up to `--vram-reserve-mib`.

> **Limbus vs Q8 host-spill at 256K (16 GB VRAM, measured live on `4220065` / `9b58be6`):**
> - **Default 2-slot (`--kv auto` / `--kv limbus`, no `--kv-resident`):** Entire 256K KV stays in VRAM (**1.57 GiB** vs ~3.4 GiB Q8 / ~5.6 GiB F16) with exact FP16 sink `[0..128)` + exact FP16 recent ring, zero PCIe KV spills, **5,000 resident NVFP4 experts** alongside BF16 DFlash2 + 2 slots + 4 checkpoints (**83.4 tok/s** solo decode, **96.0%** drafts kept, **3/3** Inception escapes, **0** cross-slot bleed).
> - **8-agent concurrency (`--slots 8 --checkpoints 8`, `LIMBO_Q4E_HEADROOM_MB=512`):** Keeps all **8 of 8** agents resident simultaneously at 256K (`3,600` experts + `1.58 GiB` Limbus KV + `617 MiB` BF16 DFlash2 + `8` checkpoints), lifting `x8` aggregate decode from `56.3` → **152.0 tok/s** and cutting `x8` wall time from `900.9 s` (timeout) → **424.1 s** with **0** bleed.
> - **Max-expert spill mode (`--kv q8 --kv-resident 16384`):** Keeps only 16K Q8 KV pages in VRAM (~176 MiB) and spills older KV to pinned RAM (double-buffered H2D overlap), freeing another ~1.4 GiB for **~5,800+ resident NVFP4 experts** on 16 GB cards. Do **not** pass `--kv-resident` when you want Limbus — `--kv auto` switches to Q8 whenever `--kv-resident > 0`.
> - **Single-slot max residency:** Drop `--slots 1 --checkpoints 2` (or `--draft-quant q8`) for another ~500–900 MiB (+300–550 more resident NVFP4 experts).

### Measured progression on RTX 4060 Ti (16 GB) · `bench/inception.py`

Same model file (`Cyber-Frost-35B-NVFP4-Q8-PLE`, 40.86 GiB), same 16 GB card + Ryzen 7 3800X, live end-to-end agent runs (`bench/results/*.json`):

| Metric | Dec 15<br>`f16` · 256K · 2-slot · off | Dec 21<br>`q8` · 65K · 4-slot · DFlash2 | Dec 27 (`4220065`)<br>`limbus` · 256K · 2-slot · DFlash2 | Dec 27 (`9b58be6`)<br>`limbus` · 256K · 8-slot · DFlash2 |
|---|---:|---:|---:|---:|
| Context window | 262,144 | 65,536 | **262,144** | **262,144** |
| Resident NVFP4 experts | 2,400 / 10,240 | 5,160 / 10,240 | **5,000 / 10,240** | **3,600 / 10,240** |
| Concurrent slots (peak active) | 2 (2) | 4 (4) | 2 (2) | **8 (8)** |
| Solo escapes (3 seeds, depth/5) | 3/3 (5.00) | 3/3 (5.00) | **3/3 (5.00)** | 2/3 (4.33) |
| Solo decode / prefill | 39.1 / 596.6 tok/s | 86.5 / 847.9 tok/s | **83.4 / 734.7 tok/s** | 74.1 / **737.2 tok/s** |
| Solo wall (3 dreams) · cache · drafts | 5.4 min · 87.4% · — | 3.2 min · 82.7% · 90.6% | **2.6 min** · 87.0% · **96.0%** | 3.6 min · 82.7% · 68.4% |
| `x1` / `x2` / `x4` / `x8` aggregate decode | 37.0 / 56.5 / 96.1 / 209.8 tok/s | 76.7 / 165.5 / 84.9 / 69.3 tok/s | 74.6 / 67.2 / 64.2 / 56.3 tok/s | 59.5 / 59.5 / 73.7 / **152.0 tok/s** |
| `x4` wall · `x8` wall *(900 s cap)* | 109.1 s · 900.4 s | 49.0 s · 900.6 s | 76.9 s · 900.9 s | **69.0 s · 424.1 s** |
| Agents back (`x1·x2·x4·x8`) · bleed | 1/1 · 2/2 · 4/4 · 4/8 · 0 | 1/1 · 2/2 · 4/4 · 4/8 · 0 | 1/1 · 2/2 · 4/4 · 2/8 · **0** | 1/1 · 2/2 · 3/4 · **5/8** · **0** |

| Arg / Env | For | What it does |
|---|---|---|
| `LIMBO_Q4E_HUGEPAGE=1` | Host RAM tier | Backs the Q4E pinned expert RAM pool with hugepages (lower TLB overhead on >= 24 GB RAM hosts). |
| `LIMBO_Q4E_HEADROOM_MB=256` | Expert slab | Tightens Q4E internal VRAM headroom from `512` to `256` MiB (+155 more resident NVFP4 experts; still keeps `--vram-reserve-mib` free). |
| `LIMBO_Q4E_HYST=0.1` | Fast admission | Lowers VRAM eviction hysteresis (`0.5` default → `0.1`) so hot topic-shift experts promote faster. |
| `LIMBO_Q4E_DECAY=0.92` | Heat half-life | Speeds routing heat decay (`0.998` default → `0.92`) to adapt resident experts quickly across coding/prose shifts. |
| `LIMBO_Q4E_DMA_MIN=3` | PCIe DMA share | Offloads shared RAM-tier misses onto `dma_stream` in parallel with the CPU AVX2 lane when >= 3 unique experts miss in a window. |
| `-hf ITERFORM/Cyber-Frost-35B-NVFP4-Q8-PLE:NVFP4` | Model | Checks `LIMBO_MODEL_DIRS` (`~/models`) and HF cache first, downloads missing shards + matching drafter, verifies cached hashes against upstream. |
| `--ctx 262144` | 256K context | Full 256K context window (`auto` picks `65536` GPU / `4096` CPU; `max` fits to free VRAM). |
| `--kv limbus` | Sealed 4-bit KV | Default on `qwen4exp` (`--kv auto`). 16-token block-sealed 4-bit interior with per-channel BF16 means + exact FP16 sink & recent ring. Saves ~3.4 GiB vs F16 at 256K. |
| `--prefill-planes 2` | Prefill precision | Fast high-fidelity default (1/16192 amplitude). Use `3` for FP32-like (~3e-7 error). `1` is refused on recurrent/long-context models. |
| `--slots 2` | Concurrency | Parallel conversations sharing one paged K/V pool (`auto` picks up to `8`). `--slots 1` gives maximum resident experts. |
| `--checkpoints 4` | Prefix reuse | Shared recurrent-state snapshots (~63 MiB each on Cyber-Frost; `--checkpoints 2` saves ~126 MiB). Lets diverging turns rewind without re-prefilling. |
| `--vram-reserve-mib 256` | Desktop headroom | VRAM left untouched for the desktop/driver/compositor (`256` default). |
| `--spec dflash` | Speculation | Uses the paired DFlash2 drafter with async pre-launch overlap (`auto` picks per cycle between MTP, n-gram, and DFlash2/DSpark; `off` disables). |
| `--draft-quant bf16` | Drafter precision | Keeps DFlash2 weights in BF16 (`q8` saves ~600 MiB VRAM for +360 more experts; `native` preserves GGUF format). |
| `--suffix-corpus auto` | Wide speculation tape | Bare `--suffix-corpus` or `auto` loads or auto-builds `<stem>-limbo-corpus.bin` beside the model via `limbo_suffix_build`. |
| `--wide-horizon 127` | Suffix depth | Initial wide suffix-match draft horizon (`8`–`127`, default `16`). Higher catches longer verbatim/code spans. |
| `--ext-gate 1.015` | Tail gate | Minimum expected-rate gain to extend a draft tail (negative disables). |
| `--ext-max 4` | Tail length | Maximum extra suffix tail tokens (`0`–`4`, default `4`). |
| `--bypass-min 7` | Fast match | In-tape match length that bypasses the cost model (`0`–`64`, default `7`; `8` turns bypass off). |
| `--threads 14` | CPU threads | Host thread budget (HTTP/tokenizer/CPU ref; Q4E AVX2 expert lane auto-sizes to physical cores, override via `LIMBO_Q4E_WORKERS`). |
| `--temperature 0.666` | Sampling | Default sampling temperature for requests that omit one (`0` for greedy). DRY is opt-in (`--dry-multiplier`); catastrophic-loop think-orbit guard is on by default (`--think-orbit-guard on\|off`). |
| `-v` | Observability | Logs boot plan, Limbus residency, Linux RT scheduling (`LIMBO_RT=off` to disable), and per-request timings (`-vv` adds per-spec-cycle details). |

Any explicit `--flag` overrides the settled profile in `~/.config/limbo/profiles/`. See [docs/env.md](docs/env.md) for every `LIMBO_*` variable.

```bash
# Instant hardware probe + optimal command without booting a server
python3 bench/specbench/hw_autofit.py --model /path/to/model.gguf
```

```bash
curl -s http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' \
    -d '{"model": "limbo", "messages": [{"role": "user", "content": "Hello"}], "max_tokens": 128}'
```

- `build/bin/tools/limbo_serve` serves the CPU reference over the same HTTP API.
- `models.json` records fitted configurations; launch helpers live in `scripts/serve/`.

---

## Supported models

| Architecture | Models | GPU execution |
|---|---|---|
| `qwen35moe` | Qwen3.6-35B-A3B, Qwen3.8-27B-MoE *(dense 27B deformed into a MoE)* | graph decode, batched int8 prefill, MTP, DFlash2, verify windows |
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
- **Quantization (from scratch):** Native CUDA and CPU kernels written from scratch — no ggml, no cuBLAS — from ternary/1-bit and Trellis (`IQ1_S`, `IQ1_M`, `TQ2_T`, `TQK6`, `TQK7`, `TQP5`–`TQP7`) through 2/3/4-bit (`Q2_0`, `Q2_K`–`Q6_K`, `Q5_0`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`, `IQ4_XS`, `IQ4_NL`, `MXFP4`, `NVFP4`) up to `Q8_0`, `F16`, `BF16`, and `F32`. Next target: 100B+ MoEs on constrained hardware.
  *The system is never merely built. It participates in building what it becomes.*
- **Paged K/V & checkpoints:** One pool of 256-position pages shared across slots with refcounting, copy-on-write, prefix adoption, and recurrent-state rollback. Context up to 262,144 positions, bounded by model and free VRAM.
  - `limbus` *(default on `qwen4exp`)*: 16-token block-sealed 4-bit interior (per-channel BF16 means + per-block BF16 scale) with exact FP16 sink `[0..128)` and exact FP16 moving ring (~31% of `f16`).
  - `f16`: exact reference storage.
  - `q8`: Q8_0, ~50% of `f16` (supports `--kv-resident N` host-RAM spilling on `qwen4exp`).
  - `q4`: Q4_0 with rotated keys, 28% of `f16` (non-`qwen4exp`).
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
| `--kv auto\|limbus\|f16\|q8\|q4` | `auto` (`limbus` on `qwen4exp`) | K/V cache format (`seal4` is accepted as an alias for `limbus`) |
| `--kv-resident N` | `0` (all in VRAM) | Q8 VRAM positions before spilling older pages to pinned host RAM (Q8 only) |
| `--prefill-planes 2\|3` | `2` | `3`: fp32-like; `2`: faster default (1/16192 amplitude); `1` refused on recurrent/long-ctx models |
| `--spec auto\|mtp\|ngram\|dflash\|dspark\|off` | `auto` | Speculative decoding mode |
| `--draft-model FILE` | zoo default (`-hf`) | DFlash2 or DSpark drafter |
| `--draft-quant auto\|native\|q8\|bf16` | `auto` | Drafter weight precision |
| `--slots auto\|N` (`-np`, `--parallel`) | `auto` | Concurrent slots sharing the K/V pool (`auto`: up to 8) |
| `--checkpoints N` | `max(8, 2 * slots)` | Recurrent-state snapshots |
| `--min-free-gb G` | weights + 1 GiB | Minimum free GPU memory |
| `--vram-reserve-mib M` | `256` | VRAM reserved for desktop/OS |
| `--suffix-corpus [FILE\|auto]` | auto (beside model) | Token corpus for wide speculation (`auto` or bare flag discovers/builds beside the model) |
| `--mmproj FILE` | off | Vision projector (`qwen3vl_merger` GGUF) |
| `--vision-max-tokens N` | `128` | Token cap per image (32x32 px/token) |
| `--vision-threads N` | `0` | Projector CPU threads (`0`: host default) |
| `--threads N` | `6` | CPU threads |
| `--temperature`, `--top-k`, `--top-p`, `--min-p`, `--presence-penalty` | model metadata / `1.0, off, 1.0, 0, 0` | Default sampling |
| `--dry-multiplier`, `--dry-base`, `--dry-allowed-length`, `--dry-penalty-last-n` | `0` (off), `1.75`, `4`, `2048` | Opt-in DRY sequence repetition penalty (exempts EOG/`</think>`) |
| `--think-orbit-guard on\|off`, `--think-soft-budget`, `--think-hard-budget` | `on`, `0`, `0` | Catastrophic-loop `</think>` boundary guard (zero edit during normal reasoning) |
| `--api-key KEY` | off | Bearer auth |
| `-v`, `-vv`, `--dev-trace` | off | Event logging (`--dev-trace` / `LIMBO_DEV_TRACE=1` turns on every GPU kernel, DMA, MoE, QSA, GDN, PLE & DFlash2 micro-profiler) |

### Deep into the Limbus (developer telemetry)

Pass `--dev-trace` (or `LIMBO_DEV_TRACE=1`) to expose the entire execution stack live — PCIe `stage` vs GPU `compute`, per-op `moe` / `hc` / `gdn` / `full attention` (`index` / `dense` / `sparse`) / `PLE row cache` milliseconds, decode GPU-vs-CPU-lane timings, DFlash2 kernel timings, and L2 carve diagnostics:

```bash
limbo -hf ITERFORM/Cyber-Frost-35B-NVFP4-Q8-PLE:NVFP4 --dev-trace
```

Every individual profiler (`LIMBO_Q4E_PF_LOG=1`, `LIMBO_Q4E_TIME=1`, `LIMBO_DF_PROF=1`, `LIMBO_V=1`, `LIMBO_SPEC_RING=1`, `LIMBO_REF_TIME=1`) and how to read its output is documented in [docs/env.md](docs/env.md#deep-into-the-limbus--developer-telemetry--profiling).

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
- Instant hardware-aware autofit (no server boot, prunes incompatible knobs per GPU): `python3 bench/specbench/hw_autofit.py --model MODEL.gguf` (or `bench/specbench/specbench.py --autofit --model MODEL.gguf`).
- Full list of every `LIMBO_*` environment variable: [docs/env.md](docs/env.md).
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
| [Ariadne's desk](https://github.com/ITERFORM/ariadne-desktop) | Isolated native Linux desktop runtime for the agent herself (`desktopd` + Xvfb + i3 + x11vnc in rootless Podman) |
| **Limbo** | Local model loading, quantized execution, placement, and serving |
| [Pulse](https://github.com/ITERFORM/Pulse) | Signal aggregation scored by verifiable metrics |

Ariadne and Limbo are independent; Ariadne calls Limbo over the standard HTTP API with two shared-pool slots by default.

While every lab out there is busy larping about Electron "desktop apps" and shipping Android companion apps (we've already had ours 3×-sandboxed since May anyway) just to steer 08/15 agents, we gave **Ariadne** her **own native Linux desktop** ([`ariadne-desktop`](https://github.com/ITERFORM/ariadne-desktop)): Xvfb + i3 + x11vnc inside a rootless Podman pod driven by a native C++20 `desktopd` daemon over a Unix socket (i3 IPC, XTEST, MIT-SHM — zero Playwright, zero `xdotool`, zero shell wrappers, zero host X11/Wayland/SSH mounted), with her own live video stream where humans sit beside her and watch read-only.

*Merry Christmas — dear roleplayers. After our desktop rant, people will understand who is meant.*

---

## Philosophy

> **Do not worship the frontier. Instrument it.**

A transcript is a representation, not a mind.

A context window is working capacity, not persistent memory.

A tool is not sandboxed because its command was inspected.

A retry is not safe merely because a request failed.

A ported file is not a feature until the execution path reaches it.

A benchmark is a question, not a verdict.

The ITERFORM stack — Ariadne, Ariadne's desk, Limbo, MazeMaker — is built around these distinctions. Not another wrapper around a wrapper. Not another framework that hides its own execution.

*Build the substrate. Measure the frontier. Keep the system understandable.*

---

## License

Dual-licensed under **AGPL-3.0-or-later** or a commercial license from ITERFORM.

- [LICENSE](LICENSE) — selection guide.
- [LICENSE-AGPL-3.0.txt](LICENSE-AGPL-3.0.txt) — full AGPL text.
- Commercial licensing: `info@mazemaker.dev`.
- [CONTRIBUTING.md](CONTRIBUTING.md) — contribution terms.
- [THIRD_PARTY_NOTICES](THIRD_PARTY_NOTICES) — third-party material (`third_party/stb`, ggml codebook tables).

SPDX: `AGPL-3.0-or-later OR LicenseRef-ITERFORM-Commercial`.
