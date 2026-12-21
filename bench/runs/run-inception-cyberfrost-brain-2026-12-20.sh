#!/usr/bin/env bash
# Autonomous inception run: the brain WITHOUT the splice (2026-12-20).
# Saiko016's unspliced Cyber-Frost-35B-NVFP4-Q8.gguf (20.6 GiB, already in the
# HF cache — zero download) through the same harness and settings as the card's
# q8 column: same engine build (9422647), same card, same 65k / 8-slot /
# 3-seed / 1-2-4-8 protocol, --spec off. The only variable against the PLE
# file is the 21.76 GB per-layer token embedding table — this is the
# "what does the splice buy" column for hf/README.md.
# Stops the :8080 daily driver, runs, restores it with its exact cmdline.
set -u
cd "$(dirname "$(readlink -f "$0")")/../.."
BRAIN=$(find -L ~/.cache/huggingface/hub/models--Saiko016--Cyber-Frost-35B-NVFP4-GGUF/snapshots \
  -name 'Cyber-Frost-35B-NVFP4-Q8.gguf' 2>/dev/null | head -1)

# fail fast on a wrong cwd or a missing input — a silent no-op is worse than an error
for f in ./build/bin/tools/limbo_serve_gpu bench/inception.py; do
  [ -f "$f" ] || { echo "[script] FATAL: $f missing (cwd: $PWD)"; exit 1; }
done
[ -n "$BRAIN" ] && [ -f "$BRAIN" ] || { echo "[script] FATAL: no unspliced brain gguf in the HF cache"; exit 1; }

drain_vram() {
  local used
  for _ in $(seq 1 90); do
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)
    [ "${used:-99999}" -lt 2000 ] && return 0
    sleep 5
  done
  echo "[script] WARNING: VRAM still ${used:-?} MiB after drain wait"
}

echo "[script] $(date -Is) brain comparison run starting (model: $BRAIN)"

echo "[script] giving the in-flight turn 120 s before touching :8080"
sleep 120

echo "[script] stopping the daily driver: $(pgrep -af 'Cyber-Frost-35B-NVFP4' | tr '\n' '; ')"
pkill -TERM -f 'Cyber-Frost-35B-NVFP4' || true
for _ in $(seq 1 30); do pgrep -f 'Cyber-Frost-35B-NVFP4' >/dev/null || break; sleep 2; done
pkill -KILL -f 'Cyber-Frost-35B-NVFP4' 2>/dev/null || true
drain_vram
echo "[script] VRAM now: $(nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader)"

echo "[script] $(date -Is) inception run: cyber-frost-brain-nvfp4-q8-nople (q8 KV, same settings as the card's q8 column)"
python3 bench/inception.py run "$BRAIN" --spec off --name cyber-frost-brain-nvfp4-q8-nople
rc=$?
echo "[script] $(date -Is) brain column exit code: $rc"
drain_vram

echo "[script] $(date -Is) restarting the daily driver"
setsid nohup limbo -hf ITERFORM/Cyber-Frost-35B-NVFP4-Q8-PLE:NVFP4 \
  --spec dflash --draft-model /home/alca/models/dflash2-cyber-frost --draft-quant bf16 \
  -v -vv --vvv --ctx 142000 --mmproj "$PWD/data/nvfp4/mmproj-Cyber-Frost-35B-BF16.gguf" \
  >> ~/limbo-8080-restart.log 2>&1 &
echo "[script] restart pid $!"
out=""
for _ in $(seq 1 60); do
  out=$(curl -s -m 5 http://127.0.0.1:8080/props)
  [ -n "$out" ] && break
  sleep 10
done
echo "[script] :8080 check: ${out:0:200}"
echo "[script] done $(date -Is)"