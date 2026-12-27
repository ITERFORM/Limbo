#!/usr/bin/env bash
# Copyright (c) 2026 ITERFORM. SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-ITERFORM-Commercial
# scripts/cuda_contract_gate.sh — Mandatory all-CUDA-kernels correctness & parity gate.
#
# Runs every zero-model-file CUDA kernel test suite covering:
#   - GEMV / GEMV_COLS / GEMV_DUAL / GEMV_EXP / GEMV_Q6K / FRAG / GEMM (all 21 formats, C=1..16, accumulate, odd bounds, strides)
#   - IQ / MXFP4 / Trellis (TQ) / MMA / MoE fast experts & DeviceExpertGrouper
#   - Attention / Decode Attention / Limbus 4-bit KV / QSA / Host-KV / SWA Ring / Elastic KV / Paged KV
#   - Prefill Q4E / Batched Ops / ops.cu / ops_rows.cu / dec_small.cu / DFlash2 / Inkling-2
#
# Zero tolerance: ANY failure OR unexpected SKIP on a GPU host fails the gate (exit 1).
set -euo pipefail

BUILD_DIR="${BUILD:-build}"
BIN_DIR="${BUILD_DIR}/bin/tests"

SUITES=(
    cuda_kernel_contract_test
    cuda_gemv_synth_test
    cuda_iq_expert_correctness_test
    cuda_mxfp4_test
    cuda_tq_parity_test
    cuda_mma_test
    cuda_attn_test
    cuda_decode_attn_test
    cuda_limbus_test
    cuda_qsa_correctness_test
    cuda_host_kv_correctness_test
    cuda_swa_ring_test
    cuda_elastic_kv_test
    cuda_paged_test
    cuda_q4e_pf_correctness_test
    cuda_batch_opt_test
    cuda_dflash_test
    cuda_ink_attn_test
    cuda_ink_elem_test
    cuda_ink_flow_test
    cuda_ink_moe_test
)

HAS_GPU=0
if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi -L >/dev/null 2>&1; then
    HAS_GPU=1
fi

pass=0
fail=0
skip=0
t_start=$(date +%s%3N)

printf "%-34s %-8s %8s  %s\n" "SUITE" "STATUS" "TIME" "SUMMARY"
printf "%-34s %-8s %8s  %s\n" "----------------------------------" "--------" "--------" "----------------------------------------"

for s in "${SUITES[@]}"; do
    bin="${BIN_DIR}/${s}"
    if [ ! -x "$bin" ]; then
        printf "%-34s %-8s %8s  %s\n" "$s" "MISSING" "-" "binary not built ($bin)"
        fail=$((fail + 1))
        continue
    fi
    t0=$(date +%s%3N)
    set +e
    out=$("$bin" 2>&1)
    rc=$?
    set -e
    t1=$(date +%s%3N)
    dt=$((t1 - t0))
    last=$(printf '%s\n' "$out" | tail -n 1)

    if [ "$rc" -ne 0 ]; then
        printf "%-34s %-8s %6dms  %s\n" "$s" "FAIL" "$dt" "$last"
        printf '%s\n' "$out" | grep -E "FAIL|error|Error" | head -n 12 | sed 's/^/    /'
        fail=$((fail + 1))
    elif printf '%s\n' "$out" | grep -q "^SKIP "; then
        if [ "$HAS_GPU" -eq 1 ]; then
            printf "%-34s %-8s %6dms  %s\n" "$s" "FAIL-SKP" "$dt" "unexpected SKIP on GPU host: $last"
            fail=$((fail + 1))
        else
            printf "%-34s %-8s %6dms  %s\n" "$s" "SKIP" "$dt" "$last"
            skip=$((skip + 1))
        fi
    else
        printf "%-34s %-8s %6dms  %s\n" "$s" "PASS" "$dt" "$last"
        pass=$((pass + 1))
    fi
done

t_end=$(date +%s%3N)
echo ""
printf "CUDA KERNEL CONTRACT GATE: %d passed, %d failed, %d skipped (total %d ms)\n" \
    "$pass" "$fail" "$skip" "$((t_end - t_start))"

if [ "$fail" -ne 0 ]; then
    echo "GATE DENIED: fix every failing CUDA kernel contract before opening or merging a PR."
    exit 1
fi
