#!/usr/bin/env bash
# Copyright (c) 2026 ITERFORM. SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-ITERFORM-Commercial
# scripts/bench-pre-ampere.sh — what a card below Ampere (Pascal sm_61, Turing sm_75) does with Limbo, in one pasteable report.
#
#   scripts/bench-pre-ampere.sh <model.gguf> [report.txt]
#
# Build first (`make cuda` builds build/bin/tools/bench_decode and bench_prefill for the GPU nvidia-smi reports). Close the
# desktop's GPU load where you can: the figures move with it. The report is written to report.txt (default
# build/pre-ampere-<gpu>-<date>.txt) and echoed; paste it whole, it names the card, the toolkit and the commit.
#
# It answers four questions, each with the tool that already measures it:
#   1. How much of the card's memory bandwidth can a decode step hope for?   bench_decode --devbw, --bytes
#   2. What does decode reach, and does the staged GEMV help or hurt here?   --ctx-sweep with LIMBO_GEMV_STAGED=1 and =0
#   3. What does a verify window of T rows cost against T single steps?      --rows (speculation pays only if it is < T)
#   4. What does a prompt cost?                                              bench_prefill
# Nothing here changes a default: LIMBO_GEMV_STAGED only chooses between two kernels that give the same bits.
# The tools' own free-VRAM floor (14 GB) is for the 16 GB development card; here it is MIN_FREE_GB (default 0: what the model
# needs, its weights and 1 GiB, as Gpu::open reads it). Raise it to leave the desktop room.
set -u
here="$(cd "$(dirname "$0")" && pwd)"
root="$(cd "$here/.." && pwd)"
model=${1:?usage: bench-pre-ampere.sh <model.gguf> [report.txt]}
bin=${BIN:-$root/build/bin/tools}
free=${MIN_FREE_GB:-0}
[ -x "$bin/bench_decode" ] && [ -x "$bin/bench_prefill" ] || { echo "build first: make cuda   (looked in $bin)" >&2; exit 1; }
[ -f "$model" ] || { echo "no model $model" >&2; exit 1; }

gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -n 1 | tr ' ' '_')
out=${2:-$root/build/pre-ampere-${gpu:-gpu}-$(date +%Y%m%d-%H%M).txt}
mkdir -p "$(dirname "$out")"
: >"$out"

say() { printf '%s\n' "$*" | tee -a "$out"; }
run() {  # run <label> <command...>: the command line, then its output, both into the report
    say ""; say "## $1"; shift
    say "\$ $*"
    "$@" 2>&1 | tee -a "$out"
}

say "# Limbo below Ampere: $(date -Is)"
say "commit: $(git -C "$root" rev-parse --short HEAD 2>/dev/null) $(git -C "$root" status --short 2>/dev/null | wc -l) uncommitted file(s)"
say "model:  $model"
say "gpu:    $(nvidia-smi --query-gpu=name,compute_cap,memory.total,memory.used,driver_version,clocks.max.sm,clocks.max.mem --format=csv,noheader 2>&1 | head -n 1)"
say "nvcc:   $(nvcc --version 2>/dev/null | tail -n 1)"
say "host:   $(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2 | sed 's/^ //'), $(nproc) threads"
say "$(make -s -C "$root" cuda-info 2>&1 | head -n 4)"
say "gpu load before: $(nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader 2>&1 | head -n 1)"

run "1a. device bandwidth" "$bin/bench_decode" --devbw
run "1b. weight bytes one decode token reads" "$bin/bench_decode" -m "$model" --min-free-gb "$free" --bytes
for staged in 1 0; do
    run "2. decode against context, LIMBO_GEMV_STAGED=$staged" env LIMBO_GEMV_STAGED=$staged \
        "$bin/bench_decode" -m "$model" --min-free-gb "$free" --ctx-sweep 512,4096 --gen 128
done
run "3. verify window of T rows against T single steps" "$bin/bench_decode" -m "$model" --min-free-gb "$free" --rows 1,2,4,8 --ctx 512
run "4. prompt throughput" "$bin/bench_prefill" -m "$model" --min-free-gb "$free" --ctx 4608 --bench 512,2048,4096 --reps 3

say ""
say "gpu load after: $(nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader 2>&1 | head -n 1)"
say "report: $out"
