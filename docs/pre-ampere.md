# Below Ampere: what runs, what changed, what is still open

Scope: Pascal (`sm_61`) and Turing (`sm_75`). Volta (`sm_70`) builds with the Pascal stand-ins and is not worked on. Tags as in
`docs/CLEANROOM.md`: READ (from our source), MEASURED (we ran it, machine named), REPORTED (someone else ran it), EST (reasoned, not run).
We have no card below Ampere. Everything MEASURED here ran on one RTX 4060 Ti (`sm_89`, driver-compiled PTX, CUDA 13.4.92), and
says so. REPORTED here means the contributor of PR #3 says they ran it on an RTX 2080. **No speed claim for a Turing or Pascal card is
made anywhere in this file.**

## 1. What a card below `sm_80` runs (READ, `src/cuda`)

| piece | `sm_80`+ | `sm_75` before this change | `sm_75` now | `sm_61` |
|---|---|---|---|---|
| `ldmatrix` (5 wrappers: `gemm_mmq.cuh`, `gemm_f16.cu`, `ops_rows.cu`) | the instruction | 16 warp shuffles per x4 (`emul_ldsm4`) | the instruction (it exists from `sm_75`; `emul_ldsm2` / `emul_ldsm4` are it from `sm_75`) | shuffles |
| `mma.m16n8k16` f16 -> f32 (3 wrappers: `gemm_f16.cu`, `attn_decode.cu`, `ops_rows.cu`) | the instruction | 32 shuffles + `fmaf` | two `m16n8k8` (`emul_mma_f16` is these from `sm_75`) | shuffles + `fmaf` |
| `mma.m16n8k16` int8 -> int32 (`mmq::mma_s8`, the prompt GEMM for every quant) | the instruction | 16 shuffles + 16 `dp4a` | two `m8n8k16` (`emul_mma_s8` is these from `sm_75`) | shuffles + `dp4a` |
| `cp.async` (`gemm.cu` 16 B, staged GEMV 4 B and 16 B) | async copy, 2-3 chunks in flight | synchronous load/store, nothing in flight | unchanged | unchanged |
| BF16 tensor-core GEMM (`gpu_q4e_pf.cu`) | wmma | compiled out; the host picks the SIMT kernel below `sm_80` (`dev_has_bf16_tc`) | unchanged (Turing has no BF16 tensor cores) | unchanged |
| prompt attention | 4 warps a block | 2 warps where shared memory is under 67,584 B (`attn_warps`) | unchanged | unchanged |

Two things in that table are not stand-ins but plain gaps, and neither has been measured on a card below Ampere:

- The staged GEMV (decode, and the verify window's columns) is chosen on every architecture (`g_staged = true`, `gemv.cu`), and below
  `sm_80` its weight copy is a synchronous 4-byte load with no copy in flight during the decode of the previous chunk. Whether it still
  beats the direct kernel there is open. `gemv_set_staged` had no caller, so it could not be tested without a rebuild; `LIMBO_GEMV_STAGED=0`
  now selects the direct kernel (default unchanged; both give the same bits by construction, `gemv.cu` header comment).
- The int8 prompt GEMM (`mmq::mma_s8`) carries the prompt for every format the prefill path supports, and below `sm_80` it ran entirely
  through the shuffle stand-in. Section 2 changes that for Turing. Pascal keeps it (section 4, item 3).

## 2. Native tensor cores on Turing (PR #3)

`sm_75` has `ldmatrix`, an f16 `mma.m16n8k8` and an int8 `mma.m8n8k16` (PTX ISA; format facts, `CLEANROOM.md` rule 3). Each Ampere
`m16n8k16` fragment layout is two of them, so the kernels keep their fragments:

- f16: the k16 product is `m16n8k8(a0 a1; b0)` then `m16n8k8(a2 a3; b1)`, accumulating in place.
- int8: rows 0-7 of the m16 tile are `m8n8k16(a0; b0; c0 c1 -> d0 d1)` and rows 8-15 are `m8n8k16(a1; b0; c2 c3 -> d2 d3)`: integer
  arithmetic, so the same numbers as the `m16n8k16` instruction.

Code, all of it PR #3's (`src/cuda/sm61_ptx.cuh`): from `__CUDA_ARCH__ >= 750` the `emul_ldsm2`, `emul_ldsm4`, `emul_mma_f16` and
`emul_mma_s8` that the kernels already call below `sm_80` issue those instructions; below 750 they are the shuffle stand-ins, as before.
The names are historical, and the wrappers in `gemm_mmq.cuh`, `gemm_f16.cu`, `attn_decode.cu` and `ops_rows.cu` are unchanged: their
`sm_80` branch is the instruction, their other branch is what Turing runs. An independent implementation of the same mapping (PR #4,
folded into this one) used the same instruction forms.

The rest of this change is what PR #3 did not have: `cuda_mma_test`, `scripts/bench-pre-ampere.sh`, the `LIMBO_GEMV_STAGED` switch and this file.

### Evidence

REPORTED (PR #3's contributor, an RTX 2080, `sm_75`, CUDA 13.1): builds with `-Wall -Wextra -Werror`; `cuda_dense_test`, `cuda_attn_test`,
`cuda_decode_attn_test` and `cuda_paged_test` pass. Not reproduced here. A GTX 1080 (`sm_61`, CUDA 12.4): the `#else` branch compiles.

MEASURED (RTX 4060 Ti, `sm_89`, nvcc 13.4.92, built `CUDA_ARCH=75`, so the driver compiles the `compute_75` PTX for this card and runs the
`__CUDA_ARCH__ == 750` branch; the Turing instructions are valid on Ampere and Ada):

| test | baseline (`c40f833`, shuffle stand-ins) | with the change |
|---|---|---|
| `cuda_mma_test` (new, no model) | n/a | all checks pass: 5 built for `compute_75`, 6 for `sm_89` (below) |
| `cuda_attn_test` | all passed | all passed |
| `cuda_paged_test` | all passed | all passed |
| `cuda_decode_attn_test` | all passed | all passed |
| `cuda_dense_test` | all passed | all passed |
| `cuda_gemm_test`, `cuda_gemv_test` | SKIP: no `Qwen3.6-35B-A3B-UD-IQ3_XXS.gguf` on this machine | SKIP, same reason |
| `cuda_decode_rows_test` | not run | SKIP: 15.40 GB free, 15.5 needed (the desktop) |

`cuda_gemm_test` is the one that checks the int8 GEMM against the CPU decoder on real rows, and it did not run. The int8 path is covered
by `cuda_dense_test` (a synthetic dense model) and by `cuda_mma_test`. **Run `cuda_gemm_test` and `cuda_gemv_test` with the rung-1 file before
merging.**

`cuda_mma_test` compares the implementations with a CPU reference built from the PTX fragment layouts, on random matrices: `ldmatrix`
x2/x4 (the kernels' wrappers, `emul_ldsm4` / `emul_ldsm2`), f16 `mma` (the native instruction on an `sm_80`+ build, `emul_mma_f16`) and int8
`mma` (the kernels' wrapper, `emul_mma_s8`; exact integers, including all -128 and all 127). Built for `sm_89` the `emul_*` functions are the
Turing instructions and are checked on one card against the native `m16n8k16` (worst f16 relative error 1.4e-07); built for `compute_75` the
driver runs the Turing branch. The shuffle stand-ins are only reachable in a build below `sm_75`, so this test checks them only on a real
Pascal or Volta card. It fails when the mapping is wrong: swapping the two halves of the int8 product, or the second k8's B fragment, was
caught by it in a scratch copy of PR #3's header (2 checks and 1 check failed).

Static, MEASURED: `cuobjdump -sass -arch sm_75` on the objects nvcc 13.4.92 built for `sm_75` (instruction counts in the file, not a run):

| object | `SHFL` before -> now | tensor / matrix-load instructions now |
|---|---|---|
| `gemm.o` | 195,305 -> 393 | `IMMA` 158,848, `LDSM` 14,376 (before: none; `IDP.4A` 5,088 -> 0) |
| `gemm_ext_a.o` | 24,384 -> 0 | `IMMA` 15,744, `LDSM` 2,088 |
| `gemm_f16.o` | 1,152 -> 0 | `HMMA` 192, `LDSM` 108 |
| `ops_rows.o` | 1,450 -> 418 | `HMMA` 3,840, `LDSM` 48 |
| `attn_decode.o` | 592 -> 528 | `HMMA` 128 |

That is what a Turing card is handed. How much faster it is, is not known: the shuffle count was the cost of the stand-in, and whether
shuffles or something else bound the prompt on a 2080 is exactly what the first run on that card decides (section 5).

Ampere and Ada are untouched, MEASURED: `gemm.cu`, `gemm_f16.cu`, `attn_decode.cu` and `ops_rows.cu` compiled for `sm_89` before and after, and
`cuobjdump -sass` of each (instruction addresses stripped) is identical, line for line (2,749,632 / 7,436 / 43,204 / 131,410 lines).

NOT checked: a Turing card; a CUDA 12 toolchain; `sm_61` (CUDA 13 cannot build it); the CUDA tests that need a model file or 15.5 GB free (they SKIP here). Of the 20, only `cuda_attn`, `cuda_paged`, `cuda_decode_attn`, `cuda_dense` and `cuda_mma` ran, and `cuda_arch_test.sh` passed.

## 3. What the donors say about older cards (READ, `docs/donors/kindi.md`)

| statement | where | for us |
|---|---|---|
| a dp4a twin of the tensor-core decode, "same names, layouts and numerics, bit-identical", two threads per row | `kindi.md:113-114` | the idea behind item 3 below; the implementation is ours, from the PTX ISA |
| speculation is off on Pascal and Maxwell: without tensor cores or dp4a batching T tokens cost about T steps (K1200: 1.80/2.61/3.42 steps for T=2/3/4) | `kindi.md:329-334` | MEASURED by the donor on Maxwell. Limbo's speculation (MTP, n-gram, DFlash) pays only when a T-row window costs less than T steps; `bench_decode --rows` measures that on any card |
| new defaults only for measured compute capabilities (`TESTED_CC = {8.0, 8.6}`); Ada and everything else keeps the older behaviour until measured | `kindi.md:206-212` | the same rule: nothing below changes a default without a run on the card |
| GTX 1080 / RTX 2060 / RTX 2070 SUPER with part of the experts on the host: read gains 1.9-2.7x over llama.cpp's CPU-expert offload, write gains small | `kindi.md:384-393` | MoE offload, not dense decode. Relevant to the 8 GB cards with the MoE models, which `docs/rung2-offload.md` already plans from this |
| the Kepler float-exact dot and the Pascal 5-trit LUT GEMVs are left | `kindi.md:550` | left, as there |

## 4. Open, in order, and what decides each

1. **Turing first run** (done in code, unmeasured): the prompt GEMM, prompt attention and the verify window on an RTX 2080. Decided by
   `scripts/bench-pre-ampere.sh` sections 3 and 4.
2. **Staged GEMV below `sm_80`** (switch added): staged or direct on a real card. If direct wins, make it the pre-Ampere default (one line in
   `launch_gemv`); if staged wins, give the copy a register-prefetch pipeline (load chunk i+1 into registers before decoding chunk i, store to
   shared after), the standard substitute for `cp.async`, bit-identical by construction. Decided by section 2 of the script (`LIMBO_GEMV_STAGED=1` against `=0`).
3. **Pascal int8 prompt GEMM without shuffles** (EST): `sm_61` has `dp4a` but no tensor core, so the stand-in's cost is the 16 shuffles it
   adds to each 16 `dp4a` per lane per 16x8x16 tile. A direct dp4a tile (weights and activations read from shared memory as 32-bit words,
   a register tile per thread, no fragment shuffles) removes them. Whether shuffles or shared-memory loads then bind needs NVIDIA's
   instruction-throughput table for compute capability 6.1 (not checked here) and a run on a GTX 1080. It is a new kernel family
   (`frag_decode` is built around mma fragments), so it waits for the data from item 1's twin run on Pascal.
4. **Speculation gating** (EST): if `--rows` on a card shows a T-row window costing about T steps (the donor's Pascal/Maxwell finding), the
   server should not draft there. A rule like that needs the curve from a real card first.
5. **FP16 arithmetic on GP104** (REPORTED by NVIDIA's public product specs, not checked here): FP16 runs at 1/64 of FP32 on `sm_61` consumer
   cards. The stand-ins convert to `float` before `fmaf`, which is right; any native `half2` arithmetic added to a kernel would be slow there.
6. **A 2026-12-03 run of this tree (`7636988`)** on an RTX 2080 (Qwen3.5-9B-UD-Q4_K_XL) and a GTX 1080 (Qwen3.5-9B-IQ4_XS), 8K context,
   2 slots, printed "chat 6.7 tok/s" and "3.7 tok/s" next to times to first token of 1.56 s and 2.23 s. That is not a decode rate: it is not
   stated to exclude the prompt. The same run's prompt rates, REPORTED and not reproduced here: 120.2 tok/s on the RTX 2080 and 54.9 tok/s
   on the GTX 1080 for a 4K prompt. For scale only (EST): at 2 x 9e9 operations a token that is about 2.2 and 1.0 TFLOP/s of useful
   arithmetic. Decode needs `bench_decode --ctx-sweep` and `--devbw` to be judged against the card's bandwidth.

## 5. Measuring

```
make cuda
scripts/bench-pre-ampere.sh /path/to/model.gguf      # writes build/pre-ampere-<gpu>-<date>.txt; paste it whole
```

The report names the card, driver, toolkit and commit, then: device bandwidth and weight bytes a decode token reads; decode against context
with the staged kernel on and off; verify-window cost against T single steps; prompt throughput. It changes no default. The fragment test is
`make build/bin/tests/cuda_mma_test && build/bin/tests/cuda_mma_test`, and runs on any card.

## 6. Clean room

No donor source was opened for this change. The Turing forms are NVIDIA's PTX ISA (instruction shapes and fragment layouts: format facts,
`CLEANROOM.md` rule 3). Section 3 uses only what `docs/donors/kindi.md` already records. The shuffle stand-ins are the contributor's (PR #1)
and keep their provenance note in `sm61_ptx.cuh`.
