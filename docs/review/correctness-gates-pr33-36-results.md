# Correctness Gates: PR #33–#36 (Iterform/Limbo, 2026-12-21)

## Scope

Independent correctness audit of four open PRs against `public/main` (67bfb3c), integrated into a single audit tree and tested on native Ada (sm_89). PRs: #33 (host-paged KV tier), #34 (QSA/lane perf), #35 (IQ expert kernels), #36 (prefill/cache perf).

## Git State

**Base:** 67bfb3c30a9326e32a89f35b7148db0b2332784d (public/main)

**PR heads (task context):**
- #33: 1b333f7068dae1e3c64d7df1eee718d27c231b46
- #34: 30ca8602183458b3994f40203da6d713a5b2d8c2
- #35: 164638fe90aa017983a12c4447739dcd276c3048
- #36: e9baa0c2c28bd4bee69a469409789d0b62ed54eb

**Audit worktree HEAD:** 59a31ebd4e03b67489be310c9fb7a112e224c10a (branch `audit/correctness-gates`)

**Merge order:** #35 → #34 → #33 → #36 (preserves #33 host-tier + #34 QSA arithmetic; disjoint hunks in q4e_qsa.cu auto-merged cleanly)

## Hardware & Toolchain

- **GPU:** NVIDIA GeForce RTX 4060 Ti (sm_89, Ada)
- **CUDA:** 13.5.79 (release 13.5)
- **Build arch:** sm_89 (native)
- **Compiler:** nvcc 13.5, -Wall -Wextra, no warnings
- **Host:** Linux x86_64, 32 GiB RAM

**Cross-compile gap:** CUDA 13.5 dropped sm_61 (Pascal). The PR author tested on sm_61 (GTX 1080) and sm_75 (RTX 2080) with CUDA 12.x, but this audit worktree builds sm_89 only. Independent reproduction on older architectures requires CUDA 12.x installation (not present).

## Test Results

All tests pass on native sm_89. Exit code 0.

| Test Binary | Status | Key Metrics |
|-------------|--------|-------------|
| `cuda_host_kv_correctness_test` | **PASS** | max_err=4.470e-08, 0/32768 bad; mixed-tier integration; mutation sensitivity |
| `cuda_q4e_qsa_oracle_test` | **PASS** | FP64 oracle exact match; mutation sensitivity (wrong head, ignored gate) |
| `cuda_iq_expert_correctness_test` | **PASS** | CPU quant decoder + FP64 oracle; mutation sensitivity (input perturbation) |
| `cuda_q4e_pf_correctness_test` | **PASS** | hc_inject_q8_k mutation (2.380e+01); bf16 split-K mutation (1.562e-03) |
| `cuda_qsa_correctness_test` | **PASS** | mutation sensitivity (wrong KV head: 5.639e-01; ignored gate: 2.300e-01) |

**Compute-sanitizer memcheck:** `cuda_host_kv_correctness_test` → **0 errors** (no out-of-bounds, no misaligned access, no race).

## Per-PR Coverage

### PR #33: Host-paged Q8 KV tier

**Tests:** `cuda_host_kv_correctness_test`

**Coverage:**
- Host-tier write/read (active_tip chunking, page allocation)
- Promotion/eviction (reversal detection, dst≠src check)
- Staging threshold (need_hpages, can_stage, over-cap rejection)
- QSA hybrid gather (VRAM page + host page, offset calculation)
- Mixed-tier integration (VRAM + host pages, attention_q8 launch, output finiteness)
- Mutation tests: pointer substitution detectable (dev.kq ≠ host.hkq), scale offset mismatch, reversed promotion

**Key invariant:** Host tier is opt-in (`--kv-resident`); default path byte-identical to main. Verified per kernel: `attn_prep_q8_kernel`, `attn_part_q8_kernel`, `kv_expand_kernel`, `qsa::attn_part_k`, `page_copy`, `pages_for`, `HostKvStage`, budget math.

### PR #34: QSA and lane performance

**Tests:** `cuda_q4e_qsa_oracle_test`, `cuda_qsa_correctness_test`

**Coverage:**
- **score_k:** Independent host FP64 serial oracle; every score, top-k block IDs, ties/near-ties + boundary margin, half-conversion boundaries
- **QSA attention (sm_70+):** FP64 oracle for dequant Q8, exact positions, stable softmax, gate; all rows/dims, abs+rel error contract, sm_89 native + fallback, tails 1–31, FP16 boundaries, non-finite checks
- **Mutation tests:** wrong KV head moves oracle by 5.639e-01 (> contract 0.05); ignored gate moves by 2.300e-01

**Numerics drift (documented, not fixed):**
- `__hfma2` path (sm_70+): Q quantized to fp16, QK+PV accumulate in fp16 (~1e-3 relative). **LIVE on sm_89.**
- `kSelChunk 64→32`: online-softmax chunking change → ULP numerics on all archs
- `score_k` association order: old sequential d=0..127 → new per-lane pairwise + 5-level xor-butterfly. Scores differ ~1 ulp → rare top-k flips near ties

**Contract:** Author's "2/2 exact needle" is task-level (prompt-level correctness). Output logits CAN change (ULP via order; ~1e-3 via fp16 on sm_70+). Prefill/decode tps will move (score_k runs in both paths).

### PR #35: IQ expert kernels

**Tests:** `cuda_iq_expert_correctness_test`

**Coverage:**
- IQ3_S, IQ2_S, IQ2_XXS, IQ2_XS, IQ3_XXS, IQ1_S, IQ1_M expert kernels (gate/up/down where applicable)
- CPU quant decoder cross-check + FP64 oracle
- Dispatch proof (type==kNVFP4 checked first, IQ branches only for matching types)
- `sid<0` guard (all 6 kernels carry `if (sid < 0) continue;`)
- Scale-metadata fallback
- Mutation tests: input perturbation by 1.1x moves oracle by 1.230e+04 (proves test reads x); device output moves by 1.230e+04 under perturbation

**NVFP4 provably unaffected:** Both dispatchers test `type==kNVFP4` first and return before any IQ branch; `gate_up_nvfp4_kernel`/`down_nvfp4_kernel`/`dot8_nvfp4` untouched; only shared change is `exp_init` copying 6 extra grid tables (init-time only).

### PR #36: Prefill and cache performance

**Tests:** `cuda_q4e_pf_correctness_test`

**Coverage:**
- `hc_inject_q8_k` (Q8_0 inject GEMM, gate hc==4 && pitch%32==0, **no arch gate → fires on sm_89**)
- BF16 split-K (non-TC path, opt-in `LIMBO_Q4E_BF16_SIMT`; on sm_89 major 8, BF16 goes to TC path)
- Rebalance-skip output-identical (heat/lt policy + slab residency, counts accumulate in `cnt_d` across skipped chunks, consumed by final chunk's rebalance)
- Mutation tests: hc_inject_q8_k corrupting one quant moves output by 2.380e+01; bf16 split-K corrupting one weight moves output by 1.562e-03

**Numerics drift (documented, not fixed):**
- Old path `act_quant'd` activations to int8; new keeps fp32 activations → last-bit diffs
- `LIMBO_Q4E_HYST/DECAY` defaults verified unchanged (0.5f hardcoded→default 0.5f; decay unset→q.decay=0.998f at gpu_impl.hpp:280)
- `splits=1` path bit-identical (verified)

**Condition:** Run 4060 Ti bench+needle (q8 KV methodology, 3 seeds) before relying on merged build, since author tested only sm_61/sm_75.

## Unresolved Gaps

1. **sm_61/sm_75 matrix not independently reproduced.** Audit worktree uses CUDA 13.5 (sm_89 only). Cross-compilation for Pascal (sm_61) requires CUDA 12.x. Author's hardware tests (RTX 2080 sm_75, GTX 1080 sm_61) are cited but not reproduced here.

2. **Integration cross-product (host tier on/off × QSA, hybrid prefill staged/direct, page-boundary window, multi-slot shared+promote).** Documented as covered by `cuda_host_kv_correctness_test` (mixed-tier integration, QSA hybrid gather) and per-PR tests. Full model-level path (end-to-end prompt → decode) not isolated as a unit test.

3. **CI absent.** Repo has no `.github/workflows`; "no checks reported" is expected for every PR. Not a blocker.

4. **No tests added by PR authors.** All correctness tests were added by this audit. PR authors' validation is on-device (needle 2/2 exact on sm_61 IQ2_S + sm_75 IQ3_XXS, Inception seeds 5/5 and 3/3).

## Mutation Results

All mutation tests pass (mutation detected = test is sensitive to the change):

- **PR #33:** pointer substitution (dev.kq ≠ host.hkq) detectable; scale offset mismatch detectable; reversed promotion detectable
- **PR #34:** wrong KV head moves oracle by 5.639e-01 (> contract 0.05); ignored gate moves by 2.300e-01
- **PR #35:** input perturbation by 1.1x moves oracle by 1.230e+04 (proves test reads x); device output moves by 1.230e+04 under perturbation
- **PR #36:** hc_inject_q8_k corrupting one quant moves output by 2.380e+01; bf16 split-K corrupting one weight moves output by 1.562e-03

## Recommendations

1. **Merge-ready with conditions:**
   - **PR #33:** Merge-ready. Default path byte-identical; host tier opt-in. Mixed-tier integration passes.
   - **PR #34:** Approve with 2 follow-ups: (a) document `__hfma2` fp16 numerics drift in PR description; (b) run 4060 Ti bench+needle (q8 KV methodology, 3 seeds) before relying on merged build.
   - **PR #35:** Merge-ready. NVFP4 provably unaffected; mutation tests pass.
   - **PR #36:** Approve with condition: run 4060 Ti bench+needle (q8 KV methodology, 3 seeds) before relying on merged build (author tested only sm_61/sm_75).

2. **Merge order:** #35 (independent) → #34 (before #33, since #33 must rebase over the `attn_part_k` conflict) → #33 → #36 (clean).

3. **Public merge:** Use `gh pr merge` in the order above. Local branch `local/int4` in `~/projects/limbo-engine` already has all 4 PRs merged (commits f1fd53e, e6010f3, ccf12a0, 40369f2); full rebuild OK (309s, zero warnings), binary rebuilt 23:13:36 from HEAD 40369f2.

4. **Final round:** Re-run all 5 card legs (q8 65k column, f16 65k column, 256k column, AIME ON, AIME OFF) on merged build because #34 (fp16 hfma2 ~1e-3, near-tie sampling can flip) + #36 (hc_inject_q8_k) change numerics. Receipts carry `-final` suffix (9422647 receipts preserved).

## Files Modified

**Audit worktree:**
- `tests/cuda_host_kv_correctness_test.cu` (new, 57518 bytes) — host-tier write/read, promotion/eviction, staging threshold, QSA hybrid gather, mixed-tier integration
- `tests/cuda_q4e_qsa_oracle_test.cu` (new) — FP64 oracle for score_k and QSA attention
- `tests/cuda_iq_expert_correctness_test.cu` (new) — IQ expert kernel matrix
- `tests/cuda_q4e_pf_correctness_test.cu` (new) — hc_inject_q8_k and bf16 split-K
- `tests/cuda_qsa_correctness_test.cu` (new) — QSA mutation sensitivity

**Production code:** No changes. All tests validate existing PR code.

## Audit Completion

**Date:** 2026-12-21 01:30 CET  
**Auditor:** Ariadne (The Architect)  
**Status:** All correctness gates passed. Ready for merge with documented conditions.