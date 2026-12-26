#!/usr/bin/env bash
# Autonomous fresh inception run for the hf/README.md comparison (2026-12-20).
# Produces the q8-vs-f16 KV columns of record on the binary rebuilt 2026-12-20 14:44
# from HEAD 9422647 (post-PR-merge), and closes the open ledger's build-test item
# (e2e -hf drafter auto-promotion) in the same GPU window.
#
# Sequence (one GPU window, single restart at the end):
#   1. grace: give in-flight :8080 turns 120 s   (the server IS the Ariadne backend)
#   2. stop the daily driver, wait for VRAM drain
#   3. e2e build-test: boot -hf WITHOUT --spec, record drafter auto-promotion evidence
#   4. q8 KV column:  inception run — solo 3 seeds + undertow x1/x2/x4/x8 @ 65k, 8 slots
#   5. f16 KV column: identical, --kv f16
#   6. restart the daily driver with its exact cmdline (captured 2026-12-20 from /proc),
#      verify /props
# Methodology of record (hf/README.md): solo one agent, 3 seeds, greedy, 8 slots @ 65k,
# no speculative decoding; weights identical, KV precision the only variable.
set -u
# This script lives in bench/runs/ — the repo root is TWO levels up (the 2026-12-14
# scripts sat one level shallower in bench/ and their cd depth must not be copied).
cd "$(dirname "$(readlink -f "$0")")/../.."
MODEL=$PWD/data/nvfp4/Cyber-Frost-35B-NVFP4-Q8-ple.gguf
E2E_LOG=build/tmp/e2e-autopromo-20261220.log

# the on-disk PLE gguf is gone — the weights live in the HF cache now (same
# resolution as run-inception-final-2026-12-20.sh, lines 125-127)
[ -f "$MODEL" ] || MODEL=$(find -L ~/.cache/huggingface/hub/models--ITERFORM--Cyber-Frost-35B-NVFP4-Q8-PLE/snapshots \
  -name 'Cyber-Frost-35B-NVFP4-Q8-ple.gguf' 2>/dev/null | head -1)

# fail fast on a wrong cwd or a missing input — a silent no-op is worse than an error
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

echo "[script] $(date -Is) fresh README comparison run starting"

echo "[script] giving the in-flight turn 120 s before touching :8080"
sleep 120

echo "[script] stopping the daily driver: $(pgrep -af 'Cyber-Frost-35B-NVFP4' | tr '\n' '; ')"
pkill -TERM -f 'Cyber-Frost-35B-NVFP4' || true
for _ in $(seq 1 30); do pgrep -f 'Cyber-Frost-35B-NVFP4' >/dev/null || break; sleep 2; done
pkill -KILL -f 'Cyber-Frost-35B-NVFP4' 2>/dev/null || true
drain_vram
echo "[script] VRAM now: $(nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader)"

# ---- 3. e2e build-test: -hf auto-promotion on the rebuilt binary (HEAD 9422647).
# Boot WITHOUT --spec: the server must promote the drafter the model came with
# (dflash + bf16) if the repo carries one. Evidence is recorded, not fatal:
# promotion depends on what the HF repo ships.
mkdir -p build/tmp
echo "[script] $(date -Is) e2e: booting -hf without --spec (expect drafter auto-promotion)"
setsid nohup ./build/bin/tools/limbo_serve_gpu -hf ITERFORM/Cyber-Frost-35B-NVFP4-Q8-PLE:NVFP4 -v \
  > "$E2E_LOG" 2>&1 &
ready=""
for _ in $(seq 1 90); do
  ready=$(curl -s -m 3 http://127.0.0.1:8080/props)
  [ -n "$ready" ] && break
  sleep 5
done
if [ -n "$ready" ]; then
  echo "[script] e2e: server ready: ${ready:0:160}"
else
  echo "[script] e2e: server NOT ready in ~450 s; log tail:"
  tail -20 "$E2E_LOG"
fi
echo "[script] e2e: drafter evidence from $E2E_LOG:"
grep -Ei 'dflash|drafter|draft|spec' "$E2E_LOG" | head -25 || echo "(no drafter lines in log)"
pkill -TERM -f 'limbo_serve_gpu -hf' 2>/dev/null || true
for _ in $(seq 1 15); do pgrep -f 'limbo_serve_gpu -hf' >/dev/null || break; sleep 2; done
drain_vram

# ---- 4. q8 KV column (the default; same invocation as the 2026-12-14 column)
echo "[script] $(date -Is) inception run: cyber-frost-nvfp4-ple (q8 KV)"
python3 bench/inception.py run "$MODEL" --spec off --name cyber-frost-nvfp4-ple
# rc must be captured on the line right after: an inline $(date) in the echo below
# would expand first and reset $? to 0 (the 15:01 run masked two rc=2 deaths this way).
rc=$?
echo "[script] $(date -Is) q8 column exit code: $rc"
drain_vram

# ---- 5. f16 KV column (same invocation as the 2026-12-14 f16 column)
echo "[script] $(date -Is) inception run: cyber-frost-nvfp4-ple-kv-f16 (--kv f16)"
python3 bench/inception.py run "$MODEL" --kv f16 --spec off --name cyber-frost-nvfp4-ple-kv-f16
rc=$?
echo "[script] $(date -Is) f16 column exit code: $rc"
drain_vram

# ---- 6. restart the daily driver with its exact cmdline (captured 2026-12-20 from /proc/621758)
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