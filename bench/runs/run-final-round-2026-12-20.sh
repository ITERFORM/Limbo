#!/usr/bin/env bash
# Final-round re-run for hf/README.md on the LOCAL 4-PR integration build
# (local/int4 = public/main 67bfb3c + PR #33 #34 #35 #36, nothing pushed).
# Every number in the card comes from ONE binary and ONE methodology:
#   - q8 KV column:  solo 3 seeds + undertow x1/x2/x4/x8 @ 65k, 8 slots, --spec off
#   - f16 KV column: identical, --kv f16
#   - 256k column:   2 slots @ ctx 262144, reasoning none, --vram-reserve-mib 450, q8 KV
#   - AIME 256k 2-slot: thinking ON (leg A) then OFF (leg B), frozen aime2024_30 traces
# AIME IS re-run this time: PR #34 (warp-coalesced score_k + kSelChunk=32 + sm_70+ __hfma2
# QK/PV) is NOT bit-identical on sm_89 (~1e-3 rel; near-tie sampling can flip), and PR #36's
# hc_inject_q8_k changes numerics too. So the capability scores are build-dependent and must
# be re-measured on the merged binary to stay honest.
# Names carry a -final suffix: same-day reruns must NOT clobber the earlier 9422647 receipts.
# Frees the GPU (stops the :8080 daily driver), runs, restarts it with its exact cmdline.
set -u
# repo root is TWO levels up from bench/runs/ (the cd-depth rule, 410c0e8)
cd "$(dirname "$(readlink -f "$0")")/../.."
MODEL=$PWD/data/nvfp4/Cyber-Frost-35B-NVFP4-Q8-ple.gguf
[ -f "$MODEL" ] || MODEL=$(find -L ~/.cache/huggingface/hub/models--ITERFORM--Cyber-Frost-35B-NVFP4-Q8-PLE/snapshots \
  -name 'Cyber-Frost-35B-NVFP4-Q8-ple.gguf' 2>/dev/null | head -1)
TRACE=$PWD/bench/capability/aime2024_30_traces.jsonl
RES=$PWD/bench/capability/results
mkdir -p "$RES"

for f in ./build/bin/tools/limbo_serve_gpu bench/inception.py bench/capability/run_capability.py "$MODEL" "$TRACE"; do
  [ -f "$f" ] || { echo "[script] FATAL: $f missing (cwd: $PWD)"; exit 1; }
done

ts() { date -Is; }
log() { echo "[final-round] $(ts) $*"; }

drain_vram() {
  local used
  for _ in $(seq 1 90); do
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)
    [ "${used:-99999}" -lt 2000 ] && return 0
    sleep 5
  done
  log "WARNING: VRAM still ${used:-?} MiB after drain wait"
}

log "final-round run starting (local/int4 = 4-PR integration build)"
log "binary: $(ls -la --time-style=+%F_%T build/bin/tools/limbo_serve_gpu)"
log "HEAD: $(git rev-parse --short HEAD) $(git log -1 --format=%s)"

log "giving the in-flight turn 120 s before touching :8080"
sleep 120

# Capture the daily driver's exact cmdline BEFORE killing it, so the restart is faithful
# even if the operator changed the config since this script was written.
DPID="$(pgrep -f 'Cyber-Frost-35B-NVFP4' | head -1 || true)"
DRIVER_CMD=""
if [ -n "${DPID:-}" ] && [ -r "/proc/$DPID/cmdline" ]; then
  DRIVER_CMD="$(tr '\0' ' ' < "/proc/$DPID/cmdline")"
fi
log "driver pid ${DPID:-none}; cmdline: ${DRIVER_CMD:-<none>}"

log "stopping the daily driver: $(pgrep -af 'Cyber-Frost-35B-NVFP4' | tr '\n' '; ')"
pkill -TERM -f 'Cyber-Frost-35B-NVFP4' || true
for _ in $(seq 1 30); do pgrep -f 'Cyber-Frost-35B-NVFP4' >/dev/null || break; sleep 2; done
pkill -KILL -f 'Cyber-Frost-35B-NVFP4' 2>/dev/null || true
drain_vram
log "VRAM now: $(nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader)"

# ---- 1. q8 KV column (the canonical column of record)
log "inception run: cyber-frost-nvfp4-ple-final (q8 KV)"
python3 bench/inception.py run "$MODEL" --spec off --name cyber-frost-nvfp4-ple-final
rc=$?
log "q8 column exit code: $rc"
drain_vram

# ---- 2. f16 KV column (weights identical, KV precision the only variable)
log "inception run: cyber-frost-nvfp4-ple-final-kv-f16 (--kv f16)"
python3 bench/inception.py run "$MODEL" --kv f16 --spec off --name cyber-frost-nvfp4-ple-final-kv-f16
rc=$?
log "f16 column exit code: $rc"
drain_vram

# ---- 3. 256k column (2 slots @ 262144, reasoning none, 450 MiB desktop margin)
log "inception run: cyber-frost-nvfp4-ple-2slot-256k-final-noreason"
python3 bench/inception.py run "$MODEL" --ctx 262144 --spec off --effort none \
  --slots 2 --vram-reserve-mib 450 \
  --name cyber-frost-nvfp4-ple-2slot-256k-final-noreason
rc=$?
log "256k column exit code: $rc"
drain_vram

# ---- 4. AIME 256k 2-slot legs (capability, frozen traces) — build-dependent, re-measured
log "booting AIME bench server: 2 slots @ 262144, --spec off (KV auto)"
SRVLOG="$RES/server-final-round-256k.log"
./build/bin/tools/limbo_serve_gpu -m "$MODEL" --host 127.0.0.1 --port 8080 \
  --ctx 262144 --slots 2 --spec off -v > "$SRVLOG" 2>&1 &
SRV=$!
ready=0
for _ in $(seq 1 240); do
  kill -0 "$SRV" 2>/dev/null || break
  curl -sf http://127.0.0.1:8080/props >/dev/null 2>&1 && { ready=1; break; }
  sleep 5
done
if [ "$ready" != 1 ]; then
  log "FATAL: AIME bench server did not come up; tail:"; tail -8 "$SRVLOG"
else
  log "AIME bench server up: $(curl -s http://127.0.0.1:8080/props | head -c 160)"
  log "AIME leg A: thinking ON (xhigh), concurrency 2"
  python3 bench/capability/run_capability.py \
    --trace "$TRACE" --suite aime2024_30 \
    --url http://127.0.0.1:8080/v1 --concurrency 2 --thinking on \
    --out "$RES/2026-12-20-aime2024-30-nvfp4-q8-ple-limbo-4060ti-256k-2slot-final-thinking.jsonl" \
    --summary "$RES/2026-12-20-aime2024-30-nvfp4-q8-ple-limbo-4060ti-256k-2slot-final-thinking-summary.json"
  log "AIME leg A exit code: $?"
  log "AIME leg B: thinking OFF, concurrency 2"
  python3 bench/capability/run_capability.py \
    --trace "$TRACE" --suite aime2024_30 \
    --url http://127.0.0.1:8080/v1 --concurrency 2 --thinking off \
    --out "$RES/2026-12-20-aime2024-30-nvfp4-q8-ple-limbo-4060ti-256k-2slot-final-nothinking.jsonl" \
    --summary "$RES/2026-12-20-aime2024-30-nvfp4-q8-ple-limbo-4060ti-256k-2slot-final-nothinking-summary.json"
  log "AIME leg B exit code: $?"
  kill "$SRV" 2>/dev/null
  wait "$SRV" 2>/dev/null
fi
drain_vram

# ---- 5. restart the daily driver with its exact cmdline, verify /props
if [ -n "$DRIVER_CMD" ]; then
  log "restarting the daily driver: $DRIVER_CMD"
  setsid nohup bash -c "$DRIVER_CMD" >> ~/limbo-8080-restart.log 2>&1 &
  log "restart pid $!"
else
  log "WARNING: driver cmdline was not captured; restarting with the recorded default"
  setsid nohup limbo -hf ITERFORM/Cyber-Frost-35B-NVFP4-Q8-PLE:NVFP4 \
    --spec dflash --draft-model /home/alca/models/dflash2-cyber-frost --draft-quant bf16 \
    -v -vv --vvv --ctx 142000 --mmproj "$PWD/data/nvfp4/mmproj-Cyber-Frost-35B-BF16.gguf" \
    >> ~/limbo-8080-restart.log 2>&1 &
  log "restart pid $!"
fi
out=""
for _ in $(seq 1 60); do
  out=$(curl -s -m 5 http://127.0.0.1:8080/props)
  [ -n "$out" ] && break
  sleep 10
done
log ":8080 check: ${out:0:160}"
log "done $(ts)"