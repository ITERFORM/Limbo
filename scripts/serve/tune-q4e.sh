#!/usr/bin/env bash
# Copyright (c) 2026 ITERFORM, Michiel Breur (mwbreur). SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-ITERFORM-Commercial
# Tune-test sweep for Limbo qwen4exp models on 8 GB VRAM / 14 GB RAM GTX 1080 box.
# Usage: scripts/serve/tune-q4e.sh [model_script_name] [tokens]
set -eu
here="$(cd "$(dirname "$0")" && pwd)"
model="${1:-qwen4-35b-a3b}"
tokens="${2:-150}"

CONFIGS=(
  "CTX=16384 KV=q8 RESERVE=128 LIMBO_Q4E_RAM_HEADROOM_GB=4"
  "CTX=16384 KV=q8 RESERVE=128 LIMBO_Q4E_RAM_HEADROOM_GB=4"
  "CTX=16384 KV=q8 RESERVE=128 LIMBO_Q4E_RAM_HEADROOM_GB=2"
  "CTX=65536 KV=q8 RESERVE=128 LIMBO_Q4E_RAM_HEADROOM_GB=2"
  "CTX=16384 KV=q8 RESERVE=128 LIMBO_Q4E_RAM_GB=0"
)

echo "=== Limbo q4e tune-test: model=$model tokens=$tokens ==="
for cfg in "${CONFIGS[@]}"; do
  echo ""
  echo "--- Testing: $cfg ---"
  if ! env $cfg TURNS=2 "$here/bench.sh" "$model" 1 "$tokens"; then
    echo "FAILED: $cfg"
  fi
done
