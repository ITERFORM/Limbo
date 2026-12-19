#!/usr/bin/env bash
# Copyright (c) 2026 ITERFORM, Michiel Breur (mwbreur). SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-ITERFORM-Commercial
# Qwen4-35B-A3B (qwen4exp, 3-tier VRAM + pinned RAM + page cache): requires fused qwen4exp tensor support in Limbo.
CTX=${CTX:-65536}
KV=${KV:-q8}
RESERVE=${RESERVE:-128}
export LIMBO_Q4E_HEADROOM_MB=${LIMBO_Q4E_HEADROOM_MB:-850}
export LIMBO_Q4E_RAM_HEADROOM_GB=${LIMBO_Q4E_RAM_HEADROOM_GB:-2}
if [ -n "${RAM_HEADROOM_GB:-}" ]; then export LIMBO_Q4E_RAM_HEADROOM_GB="$RAM_HEADROOM_GB"; fi
if [ -n "${RAM_GB:-}" ]; then export LIMBO_Q4E_RAM_GB="$RAM_GB"; fi
. "$(dirname "$0")/_common.sh"
MODEL=$(ls "$HOME/ariadne/models/Qwen4-35B-A3B-UD-IQ1_S/Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf" \
           "$HOME/.cache/huggingface/hub/models--unsloth--Qwen4-35B-A3B-GGUF/snapshots/"*/UD-IQ1_S/Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf 2>/dev/null | head -n 1 || true)
if [ -n "$MODEL" ]; then
    exec "$BIN" -m "$MODEL" --min-free-gb 0 --temperature 0.7 --top-k 20 --top-p 0.95 --min-p 0.05 "${args[@]}" "$@"
else
    exec "$BIN" -hf unsloth/Qwen4-35B-A3B-GGUF:UD-IQ1_S --min-free-gb 0 --temperature 0.7 --top-k 20 --top-p 0.95 --min-p 0.05 "${args[@]}" "$@"
fi
