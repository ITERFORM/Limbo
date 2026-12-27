# Environment Variables & Hidden Knobs

Every `LIMBO_*` environment variable read by the engine, server, and tools. No knob is undocumented.

See also: [README.md](../README.md) · [arch_caps.hpp](../include/limbo/cuda/arch_caps.hpp) · [hw_autofit.py](../bench/specbench/hw_autofit.py)

---

## Deep Into The Limbus — Developer Telemetry & Profiling

Want **every** millisecond, DMA stream, kernel family, expert cache hit, and speculation ring dumped live? One flag turns on the entire stack:

```bash
limbo -hf ITERFORM/Cyber-Frost-35B-NVFP4-Q8-PLE:NVFP4 --dev-trace
# equivalent: LIMBO_DEV_TRACE=1
```

`--dev-trace` / `LIMBO_DEV_TRACE=1` sets `verbose=3` and exports all five live GPU trace hooks (`LIMBO_Q4E_PF_LOG=1`, `LIMBO_Q4E_TIME=1`, `LIMBO_DF_PROF=1`, `LIMBO_V=1`, `LIMBO_SPEC_RING=1`) without overriding any knob you explicitly set.

### Verbosity Tiers

| Flag / Env | Level | What You See |
|---|---|---|
| *(none)* | `0` | Single-line boot summary + errors only. |
| `-v` / `--verbose` | `1` | Full boot breakdown (VRAM table, K/V budget, slot/checkpoint fit, speculation calibration, scheduler niceness) + per-request summary. |
| `-vv` | `2` | Everything in `-v` + every prefill piece (`tok/s`), every checkpoint save/eviction, data-mask count, and every speculation cycle (`ngram`/`dflash` `k`, `kept`, `block ms`, `window ms`, `conf`, `acc`). |
| `--dev-trace` / `LIMBO_DEV_TRACE=1` | `3` | Everything in `-vv` + **all GPU kernel & DMA micro-profilers** below. |
| `--log-prompts` | additive | Dumps raw rendered prompts and completions. |

### Individual Kernel & Subsystem Profilers

| Variable | Trigger | What It Dumps | Source |
|---|---|---|---|
| `LIMBO_DEV_TRACE=1` | `1` | Master switch: enables `--dev-trace` (`verbose=3`) + `Q4E_PF_LOG`, `Q4E_TIME`, `DF_PROF`, `V`, `SPEC_RING`. | `src/serve.cpp` |
| `LIMBO_Q4E_PF_LOG=1` | any set value | Per-piece Q4E prefill CUDA-event breakdown: `stage` (PCIe copy stream) vs `compute` (`ple` + `host wait`, `hc-attn`, `mixer` + `full`, `hc-ffn`, `moe`), `moe` (`router+topk+build`, `quant`, `gate_up`, `quant h`, `down`, `shared`, `combine`), `hc` (`norms`, `down`, `silu+up`, `gate_mix`, `inject`), `gdn` (`qkv`, `conv+norm`, `alpha/beta`, `scan`, `gate`, `out`), `full attention` (`index`, `dense`, `sparse`), `PLE row cache` (`hits`/`reads`), and `q4e lend` (slots/layer, double vs single stage). | `src/cuda/gpu_q4e_pf.cu`, `src/cuda/gpu_q4e.cu` |
| `LIMBO_Q4E_TIME=1` | any set value | Per-token Q4E decode breakdown: dense vs routed GPU time, CPU lane time, DMA/wait stalls, expert VRAM hit rate, promotion/prefetch counters. | `src/cuda/gpu_q4e.cu` |
| `LIMBO_DF_PROF=1` | any set value | DFlash2 block drafter internal per-kernel CUDA timings. | `src/cuda/dflash.cu` |
| `LIMBO_V=1` | any set value | Low-level CUDA backend diagnostics (L2 persisting cache carve-out, hardware capability picks). | `src/cuda/backends.cu` |
| `LIMBO_SPEC_RING=1` | any set value | Speculative verification ring & acceptance telemetry. | `src/cuda/gpu_backend.cu` |
| `LIMBO_REF_TIME=1` | any set value | CPU reference forward pass (`limbo::step::Ref`) per-stage timing breakdown. | `src/step.cpp` |
| `LIMBO_TIMELINE_TOP=N` | int | Top-`N` slowest CUDA kernels in `bench_decode`. | `tools/bench_decode.cu` |
| `LIMBO_HF_DRY=1` | `1` | Print exact Hugging Face resolution & file sizes without downloading. | `src/hf.cpp` |

### Reading a `LIMBO_Q4E_PF_LOG=1` Trace

```text
q4e lend: 0 experts to RAM, 0 to the drive, 7 slots a layer (double stage)
q4e prefill: 4096 tokens at 93081, wall 3515 ms: stage 1456 ms (copy stream), compute 3467 ms [ple 16 (host wait 0), hc-attn 260, mixer 1970 (full 1410), hc-ffn 195, moe 1009]
q4e prefill moe: router+topk+build 47, quant 5, gate_up 532, quant h 43, down 264, shared 18, combine 55 ms
q4e prefill hc: norms 131, down 168, silu+up 65, gate_mix 71, inject 7 ms
q4e prefill gdn: qkv 137, conv+norm 57, alpha/beta 42, scan 111, gate 97, out 82 ms
q4e prefill: PLE row cache 3365016 hits, 765560 reads
q4e prefill: full attention: index 29 ms, dense 1 ms, sparse 1224 ms
```

- **`stage` vs `compute`:** `stage` runs asynchronously on the PCIe copy stream (`double stage`). As long as `stage < compute`, PCIe expert DMA is 100% hidden. If `stage > compute` (or `single stage`), you are PCIe-bound.
- **`host wait` (PLE):** time the GPU waited on host threads reading the 21.76 GiB PLE table. High on piece 1 while warming OS page cache; `0 ms` once `prompt_ahead` + row cache catch up.
- **`full attention: sparse`:** QSA indexer scoring (`qsa::select_rows`) + sparse attention (`qsa::attention_rows`). Grows linearly with context length (`nv_max = pos / 16`).
- **`moe` (`gate_up` + `down`):** NVFP4 Tensor Core MoE GEMM on all 256 experts × 4,096 tokens.

---

## CUDA Architecture, Memory & Kernel Dispatch

| Variable | Default | Values | Effect | Source |
|---|---|---|---|---|
| `LIMBO_ATTN_TC` | auto (on for `sm_75` TC & `sm_80+`) | `0` / `1` | Force scalar decode attention (`0`) instead of `attn_tc_kernel`. Auto-disabled on Pascal (`sm_61`) and GTX 16 (`sm_75` no-TC). | `src/cuda/attn_decode.cu` |
| `LIMBO_ATTN_WARPS` | auto (`4` on `sm_80+`, `2` on `sm_61`/`sm_75`) | `2`, `4` | Warps per block in `attention_rows_window` (`4` requires >= 67,584 B opt-in smem). | `src/cuda/ops_rows.cu` |
| `LIMBO_EMBD_VRAM` | `0` | `0`, `1` | Keep `token_embd` in VRAM (`1`) instead of pinned host memory (`0`). | `src/cuda/gpu.cu` |
| `LIMBO_L2_CARVE_MIB` | `0.5` MiB (if L2 persist supported) | `0`/`off` or MiB | Persisting L2 cache carve-out for routing metadata (`sm_80+` only; clamped to device limit). | `src/cuda/backends.cu` |
| `LIMBO_MAX_CTX` | model/auto | int | Override hard context ceiling. | `src/cuda/gpu.cu`, `src/serve.cpp` |
| `LIMBO_SWA_RING` | off | any set value | Enable sliding-window attention circular ring overlay. | `src/cuda/gpu_kv.cu` |
| `LIMBO_GEMV_STAGED` | auto (`1` on `sm_80+`, `0` below) | `0`, `1` | Use `cp.async`-staged GEMV (`1`) or direct GEMV (`0`). | `src/cuda/gemv.cu` |
| `LIMBO_GEMV_Q5K_FAST` | `1` (on) | `0`, `1` | Use L1-broadcast multi-row `Q5_K` GEMV (`gemv_q5k_ldg_k`, `n_out >= 1024`, `C = 1..16`). | `src/cuda/gemv.cu` |
| `LIMBO_GEMV_Q4K_FAST` | `1` (on) | `0`, `1` | Use L1-broadcast multi-row `Q4_K` GEMV (`gemv_q4k_ldg_k`, `n_out >= 1024`, `C = 1..16`, non-frag fallback). | `src/cuda/gemv.cu` |
| `LIMBO_GEMV_IQ4XS_FAST` | `1` (on) | `0`, `1` | Use L1-broadcast multi-row `IQ4_XS` GEMV (`gemv_iq4xs_ldg_k`, `n_out >= 1024`, `C = 1..16`, non-frag fallback). | `src/cuda/gemv.cu` |
| `LIMBO_GEMV_BF16_FAST` | `1` (on) | `0`, `1` | Use L1-broadcast multi-row `BF16` GEMV (`gemv_bf16_ldg_k`, `n_out >= 256`, `C = 1..16`, non-frag fallback). | `src/cuda/gemv.cu` |
| `LIMBO_GEMV_Q8_0_FAST` | `1` (on) | `0`, `1` | Use L1-broadcast multi-row `Q8_0` GEMV (`gemv_q8_0_ldg_k`, `n_out >= 256`, `C = 1..16`, non-frag fallback). | `src/cuda/gemv.cu` |
| `LIMBO_GEMV_R4_COLS` | `2` | int | Minimum columns to enable 4-rows-per-warp GEMV. | `src/cuda/gemv.cu` |
| `LIMBO_GEMV_R4_ROWS` | `2048` | int | Minimum rows to enable 4-rows-per-warp GEMV. | `src/cuda/gemv.cu` |
| `LIMBO_NARROW` | — | — | Narrow-matrix GEMV tuning switch. | `src/cuda/gemv.cu` |
| `LIMBO_FRAG` | on | `0` to disable | Enable/disable fragment-direct GEMM/decode kernels. | `src/cuda/gemm.cu` |
| `LIMBO_FRAG_BLOCKS` | auto | int | Override CTA count for fragment kernels. | `src/cuda/gemm.cu` |
| `LIMBO_FRAG_NT` | auto | `1`, `2`, `3` | Override activation plane count for fragment kernels. | `src/cuda/gemm.cu` |
| `LIMBO_FRAG_DENSE_MT2` | off | any set value | Use `MT=2` (4 warps) for dense `nt=1` fragment GEMM. | `src/cuda/gemm.cu` |
| `LIMBO_PF_FRAG` | on | `0` to disable | Use fragment-direct prefill GEMM when supported. | `src/cuda/gemm.cu` |
| `LIMBO_MOE_NO_FRAG_EXT` | off | any set value | Disable fragment-direct path for `IQ3_XXS` MoE. | `src/cuda/gemm.cu` |
| `LIMBO_WIN_MT2` | off | any set value | Use `MT=2` for verify-window fragment GEMM. | `src/cuda/gemm.cu` |

---

## Qwen4Exp / Q4E (Tiered MoE, Prefill & CPU Lane)

| Variable | Default | Values | Effect | Source |
|---|---|---|---|---|
| `LIMBO_Q4E_EXEC_MODE` | auto | mode string | Override Q4E execution plan mode. | `include/limbo/cuda/execution_plan.hpp` |
| `LIMBO_Q4E_CACHE_GB` | auto | float (GB) | Cap VRAM expert cache budget. | `src/cuda/gpu.cu` |
| `LIMBO_Q4E_RAM_GB` | auto | float (GB) | Cap pinned RAM expert tier budget. | `src/cuda/gpu.cu`, `src/cuda/gpu_q4e.cu` |
| `LIMBO_Q4E_RAM_HEADROOM_GB` | auto | float (GB) | Host RAM kept free before sizing Q4E pinned tier. | `src/cuda/gpu_q4e.cu` |
| `LIMBO_Q4E_HEADROOM_MB` | auto | int (MiB) | VRAM headroom reserve for Q4E allocator. | `src/cuda/gpu.cu`, `src/cuda/gpu_backend.cu` |
| `LIMBO_Q4E_HUGEPAGE` | off | `1` | Use transparent hugepages/hugetlb backing for Q4E RAM tier. | `src/cuda/gpu_q4e.cu` |
| `LIMBO_Q4E_PLE_CACHE_MB` | auto | int (MiB) | PLE embedding lookup cache size in MiB. | `src/cuda/gpu.cu` |
| `LIMBO_Q4E_WORKERS` | auto | int | CPU lane worker thread count for non-resident experts. | `src/cuda/gpu.cu` |
| `LIMBO_Q4E_RESERVE_OS` | off | `1` | Reserve OS/desktop cores when selecting CPU lane workers. | `src/cuda/gpu.cu` |
| `LIMBO_Q4E_SPIN_US` | auto | int (us) | Busy-spin duration before parking CPU lane workers. | `src/cuda/gpu.cu` |
| `LIMBO_Q4E_PLANES` | auto | `1`, `2`, `3` | Activation planes for Q4E CPU expert lane. | `src/cuda/gpu.cu` |
| `LIMBO_Q4E_SLICE_A` | auto | int | First slice size for CPU lane scheduling. | `src/cuda/gpu.cu` |
| `LIMBO_Q4E_SLICE_B` | auto | int | Second slice size for CPU lane scheduling. | `src/cuda/gpu.cu` |
| `LIMBO_Q4E_GROUPED` | auto | `0`, `1` | Enable/disable grouped expert probe. | `src/cuda/gpu_q4e.cu` |
| `LIMBO_Q4E_SPLIT_MIN` | auto | int | Minimum experts before splitting CPU/GPU work. | `src/cuda/gpu_q4e.cu` |
| `LIMBO_Q4E_PCIE_SHARE` | auto | float | Fraction of missed experts routed over PCIe vs CPU lane. | `src/cuda/gpu_q4e.cu` |
| `LIMBO_Q4E_DMA_MIN` | auto | int | Minimum miss count before triggering async DMA staging. | `src/cuda/gpu_q4e.cu` |
| `LIMBO_Q4E_PREFETCH` | auto | `0`–`kPf` | Expert prefetch queue depth. | `src/cuda/gpu_q4e.cu` |
| `LIMBO_Q4E_PREDICT` | off | any set value | Enable experimental next-layer expert prediction. | `src/cuda/gpu_q4e.cu` |
| `LIMBO_Q4E_PROMOTE` | `48` | int | Max experts promoted to VRAM per token. | `src/cuda/gpu_q4e.cu` |
| `LIMBO_Q4E_TAIL_SKIP` | auto | int | Skip tail expert promotion threshold. | `src/cuda/gpu_q4e.cu` |
| `LIMBO_Q4E_NO_PF` | off | any set value | Disable layer-major Q4E prefill pass. | `src/cuda/gpu_prefill.cu` |
| `LIMBO_Q4E_PF_MIN` | `256` | int | Minimum prompt length to enter layer-major Q4E prefill. | `src/cuda/gpu_prefill.cu` |
| `LIMBO_Q4E_PF_MB` | auto | int (MiB) | Override Q4E prefill staging buffer size. | `src/cuda/gpu.cu` |
| `LIMBO_Q4E_PF_PLANES` | auto | `1`, `2`, `3` | Override activation planes for Q4E prefill. | `src/cuda/gpu_q4e_pf.cu` |
| `LIMBO_Q4E_PF_BM32` | off | any set value | Force `BM=32` instead of `BM=64` in Q4E prefill MoE. | `src/cuda/gpu_q4e_pf.cu` |
| `LIMBO_Q4E_BF16_SIMT` | off | any set value | Force SIMT `bf16_gemm_k` instead of BF16/FP16 WMMA. | `src/cuda/gpu_q4e_pf.cu` |
| `LIMBO_Q4E_BF16_SPLIT` | off | any set value | Two-pass hi+lo BF16 activation split on Ampere+ (`sm_80+`). | `src/cuda/gpu_q4e_pf.cu` |
| `LIMBO_Q4E_F32_SIMT` | off | any set value | Force exact `gemm_f32` on Volta/Turing TC (`sm_70`/`sm_75`). | `src/cuda/gpu_q4e_pf.cu` |
| `LIMBO_Q4E_F32_FP16TC` | off | `1` | Opt into clamped FP16 WMMA for `Type::F32` on Ampere/Ada/Blackwell. | `src/cuda/gpu_q4e_pf.cu` |
| `LIMBO_Q4E_MTP` | auto | `0` or path | Disable (`0`) or override Q4E MTP drafter path. | `src/cuda/gpu_q4e_mtp.cu` |
| `LIMBO_MTP_HC_SHIFT` | `0.0`/`1.0` | float | Hyper-connection residual shift for Q4E MTP. | `src/cuda/gpu_q4e_mtp.cu` |
| `LIMBO_Q4E_PROFILE` | off | path | Enable Q4E profiling dump. | `src/cuda/gpu.cu` |
| `LIMBO_Q4E_PF_LOG` | off | any set value | Log Q4E prefill kernel choices and timings. | `src/cuda/gpu_q4e.cu`, `src/cuda/gpu_q4e_pf.cu` |
| `LIMBO_Q4E_TIME` | off | any set value | Print per-step Q4E timing breakdown. | `src/cuda/gpu_q4e.cu` |

---

## Speculation, DFlash2, MTP & Tree Verification

| Variable | Default | Values | Effect | Source |
|---|---|---|---|---|
| `LIMBO_SPEC_MIN_P` | `0.5` | float `0..1` | Minimum acceptance confidence for speculative continuation. | `src/cuda/gpu_backend.cu` |
| `LIMBO_SPEC_RING` | auto | int | Speculative ring buffer depth. | `src/cuda/gpu_backend.cu` |
| `LIMBO_MTP_K` | auto | int | Force MTP draft length. | `src/cuda/gpu_backend.cu` |
| `LIMBO_DFLASH_NGRAM` | off | `1` | Allow DFlash to combine with suffix n-gram proposals. | `src/cuda/gpu_backend.cu` |
| `LIMBO_EXT_GATE` | auto | float | Override extension gate threshold for suffix/spec selection. | `src/cuda/gpu_backend.cu` |
| `LIMBO_TREE` | `0` | `0`, `1` | Enable experimental tree-speculative verification. | `src/cuda/gpu_backend.cu` |
| `LIMBO_TREE_NODES` | auto | int | Maximum nodes in speculation tree. | `src/cuda/dflash.cu`, `src/cuda/gpu_backend.cu` |
| `LIMBO_TREE_DEPTH` | auto | int | Maximum depth of speculation tree. | `src/cuda/dflash.cu`, `src/cuda/gpu_backend.cu` |
| `LIMBO_TREE_BRANCHING` | auto | int | Branching factor of speculation tree. | `src/cuda/dflash.cu`, `src/cuda/gpu_backend.cu` |
| `LIMBO_DF_PROF` | off | any set value | Print DFlash2 kernel stage timings. | `src/cuda/dflash.cu` |

---

## Inkling-2 (`inkling2_loop`)

| Variable | Default | Values | Effect | Source |
|---|---|---|---|---|
| `LIMBO_INK_KV` | auto | `q8` | Force Q8 K/V cache on `InkGpu`. | `src/cuda/ink_gpu.cu` |
| `LIMBO_INK_PLANES` | auto | `1`, `2`, `3` | Activation planes for `InkGpu`. | `src/cuda/ink_gpu.cu` |
| `LIMBO_INK_GRAPH` | `1` | `0`, `1` | Enable/disable CUDA Graph replay on `InkGpu`. | `src/cuda/ink_gpu.cu` |
| `LIMBO_INK_SEG_GRAPH` | auto | `0`, `1` | Enable segmented CUDA Graphs on `InkGpu`. | `src/cuda/ink_gpu.cu` |
| `LIMBO_INK_ATTN` | auto | `rows` | Select row-batched attention path on `InkGpu`. | `src/cuda/ink_gpu.cu` |
| `LIMBO_INK_BIAS_GEMV` | off | `1` | Use GEMV instead of exact bias matrix path when `rel_length <= 16`. | `src/cuda/ink_gpu.cu` |
| `LIMBO_INK_DRAFT_CONF` | auto | float `0..1` | Minimum DSpark draft confidence to verify. | `src/cuda/ink_backend.cu` |
| `LIMBO_INK_HOST_EXPERTS` | auto | float `0..1` | Pin fraction of routed experts on host CPU. | `src/cuda/ink_gpu.cu` |
| `LIMBO_INK_HOST_LAYERS` | auto | `none` or list | Pin layers to host memory. | `src/cuda/ink_gpu.cu` |
| `LIMBO_INK_HOST_THREADS` | auto | int | CPU thread count for Inkling host MoE. | `src/ink_host_moe.cpp` |
| `LIMBO_INK_PLACEMENT` | auto | `layers` | Switch placement strategy (per-expert default vs whole layers). | `src/cuda/ink_gpu.cu` |
| `LIMBO_INK_PLAN_HANDOFF_US` | auto | int (us) | Modelled CPU/GPU handoff latency for placement planner. | `src/cuda/ink_gpu.cu` |
| `LIMBO_INK_PLAN_PRIOR` | auto | int | Prior weight for placement planner. | `src/cuda/ink_gpu.cu` |
| `LIMBO_INK_PLAN_HOST_GBPS` | auto | float | Assumed host bandwidth (GB/s) for placement planner. | `src/cuda/ink_gpu.cu` |
| `LIMBO_INK_PROFILE` | off | path | Enable Inkling placement/runtime profiling file. | `src/cuda/ink_gpu.cu` |

---

## Hugging Face, Corpus, Profile & Logging

| Variable | Default | Values | Effect | Source |
|---|---|---|---|---|
| `LIMBO_MODEL_DIRS` | `~/models` | path list | Local search paths checked before Hugging Face download. | `src/hf.cpp` |
| `LIMBO_HF_DRY` | off | `1` | Print what `-hf` would download and exit without fetching. | `src/hf.cpp` |
| `LIMBO_HF_NGRAM` | `q8_0` | `q8_0`, `bf16` | Preferred Qwen4 n-gram sidecar table quant. | `src/hf.cpp` |
| `LIMBO_HF_UPDATE` | prompt on tty | `yes`, `no` | Auto-accept or skip replacing outdated cached HF files. | `src/hf.cpp` |
| `LIMBO_HF_PARTIAL` | off | — | Allow partial HF fetch behavior. | `src/hf.cpp` |
| `LIMBO_HF_IDENTS` | unset | path | Override repo file-hash manifest (used by tests). | `src/hf.cpp` |
| `LIMBO_CORPUS_SRC` | `bench/prompts` (fallback) | path | Override source directory for auto-generated suffix corpus beside the model. | `src/serve.cpp` |
| `LIMBO_PROFILE_DIR` | `~/.config/limbo/profiles` | path | Directory for settled auto-fit profiles. | `src/profile.cpp`, `bench/specbench/hw_autofit.py` |
| `LIMBO_INTROLEVEL_SWEEP` | off | `1` | Opt into full `specbench.py --full-sweep` on first boot instead of instant `hw_autofit.py`. | `src/serve.cpp` |
| `LIMBO_V` | off | any set value | Enable verbose backend diagnostics (e.g. L2 carve log). | `src/cuda/backends.cu` |
| `LIMBO_LANE_GENERIC` | off | any set value | Force portable scalar CPU lane instead of AVX2. | `src/cpu_lane.cpp` |
| `LIMBO_Q4K_STEP` | — | — | Diagnostic switch for host Q4_K MoE stepping. | `src/ink_host_moe.cpp` |
| `LIMBO_QSA_TOPK` / `LIMBO_QSA_TOP_K` | model metadata | int | Override QSA indexer top-k block count. | `src/model.cpp`, `src/step.cpp` |
| `LIMBO_REF_TIME` | off | any set value | Print CPU reference timing breakdown. | `src/step.cpp` |

---

## Tests & Benchmarks

| Variable | Default | Effect | Source |
|---|---|---|---|
| `LIMBO_TEST_TMP` | `build/tmp` | Scratch directory for tests. | `include/limbo/check.hpp` |
| `LIMBO_TEST_REQUIRE_CUDA` | off | Turn CUDA `SKIP`s into test failures (for GPU CI). | `include/limbo/check.hpp` |
| `LIMBO_TEST_KV` | — | K/V format override for `oracle_gate_gpu`. | `tools/oracle_gate_gpu.cu` |
| `LIMBO_GATE_PREFILL` | off | Test batched prefill path in `oracle_gate_gpu`. | `tools/oracle_gate_gpu.cu` |
| `LIMBO_TEST_INK_GGUF` | — | Model path for `ink_budget` / `ink_prof`. | `tools/ink_budget.cu`, `tools/ink_prof.cu` |
| `LIMBO_LANE_PLANES` / `LIMBO_LANE_REPS` | `1` / `40` | Plane count and reps for `lane_bench`. | `tools/lane_bench.cpp` |
| `LIMBO_TIMELINE_TOP` | auto | Top-N kernels printed in `bench_decode`. | `tools/bench_decode.cu` |
| `LIMBO_SUFFIX_BUILD` | auto | Explicit path to `limbo_suffix_build` in `autotune.py`. | `bench/specbench/autotune.py` |
