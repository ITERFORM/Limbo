#!/usr/bin/env bash
# 256k-section re-run for hf/README.md (2026-12-20, engine build 9422647).
# Methodology: the card's canonical column (q8 KV, --spec off, solo 3 seeds,
# greedy) at the 256k rig: 2 slots @ ctx 262144, reasoning none,
# --vram-reserve-mib 450 (the operator's 2026-12-15 256k config: leave ~450 MB
# desktop margin, the rest goes to resident experts). The 2026-12-15 256k data
# point was f16 KV; this is the q8 re-run so every card number comes from one
# methodology. Undertow ladder x1/x2/x4/x8 rides along as in prior runs.
# Frees the GPU (stops the :8080 daily driver), runs, restarts it with its
# exact cmdline, verifies /props.
set -u
# repo root is TWO levels up from bench/runs/ (the cd-depth rule, 410c0e8)
cd "$(dirname "$(readlink -f "$0")")/../.."
MODEL=$PWD/data/nvfp4/Cyber-Frost-35B-NVFP4-Q8-ple.gguf
[ -f "$MODEL" ] || MODEL=$(find -L ~/.cache/huggingface/hub/models--ITERFORM--Cyber-Frost-35B-NVFP4-Q8-PLE/snapshots \
  -name 'Cyber-Frost-35B-NVFP4-Q8-ple.gguf' 2>/dev/null | head -1)

for f in ./build/bin/tools/limbo_serve_gpu bench/inception.py "$MODEL"; do
  [ -f "$f" ] || { echo "[script] FATAL: $f missing (cwd: $PWD)"; exit 1; }
done

drain_vram() {
  local used
  for _ in $(seq 1 90); do
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)
    [ "${used:-99999}" -lt 2000 ] && return 0
    sleep 5
  done
  echo "[script] WARNING: VRAM still ${used:-?} MiB after drain wait"
}

echo "[script] $(date -Is) 256k q8 2-slot re-run starting"

echo "[script] giving the in-flight turn 120 s before touching :8080"
sleep 120

echo "[script] stopping the daily driver: $(pgrep -af 'Cyber-Frost-35B-NVFP4' | tr '\n' '; ')"
pkill -TERM -f 'Cyber-Frost-35B-NVFP4' || true
for _ in $(seq 1 30); do pgrep -f 'Cyber-Frost-35B-NVFP4' >/dev/null || break; sleep 2; done
pkill -KILL -f 'Cyber-Frost-35B-NVFP4' 2>/dev/null || true
drain_vram
echo "[script] VRAM now: $(nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader)"

echo "[script] $(date -Is) inception run: cyber-frost-nvfp4-ple-2slot-256k-noreason (q8 KV)"
python3 bench/inception.py run "$MODEL" --ctx 262144 --spec off --effort none \
  --slots 2 --vram-reserve-mib 450 \
  --name cyber-frost-nvfp4-ple-2slot-256k-noreason
# rc captured immediately: an inline $(date) in the next echo resets $? (the
# 15:01 run masked two rc=2 deaths this way)
rc=$?
echo "[script] $(date -Is) 256k run exit code: $rc"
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