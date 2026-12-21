#!/usr/bin/env bash
# Replay the frozen AIME-2024-30 traces (Blackfrost-AI/Cyber-Frost-35B evidence/traces) against the
# local PLE file on the 4060 Ti, same sampling as the reference (t=1.0, top_p=0.95, top_k=20,
# reasoning_effort=xhigh, thinking ON, 64k budget): stop the :8080 daily driver -> bench server
# 8 slots @ 65536 q8 KV --spec off -> score -> restore the driver with its exact cmdline.
# Log via tee: bench/runs/run-20261220-capability-aime.log
set -u
REPO="$(cd "$(dirname "$(readlink -f "$0")")/../.." && pwd)"
cd "$REPO"
GGUF="$HOME/.cache/huggingface/hub/models--ITERFORM--Cyber-Frost-35B-NVFP4-Q8-PLE/snapshots/7a2df4e88c35c187412798544e7f4bf5a0705771/Cyber-Frost-35B-NVFP4-Q8-ple.gguf"
TRACE="$REPO/bench/capability/aime2024_30_traces.jsonl"
OUT="$REPO/bench/capability/results/2026-12-20-aime2024-30-nvfp4-q8-ple-limbo-4060ti.jsonl"
SUM="$REPO/bench/capability/results/2026-12-20-aime2024-30-nvfp4-q8-ple-limbo-4060ti-summary.json"
SRVLOG="$REPO/bench/capability/results/server-20261220-capability.log"
mkdir -p "$REPO/bench/capability/results"

for f in ./build/bin/tools/limbo_serve_gpu bench/capability/run_capability.py "$TRACE" "$GGUF"; do
  [ -e "$f" ] || { echo "FATAL: missing $f"; exit 1; }
done

ts() { date -Is; }
log() { echo "[capability] $(ts) $*"; }

# capture the driver's exact cmdline before touching it
DPID="$(pgrep -f 'Cyber-Frost-35B-NVFP4' | head -1 || true)"
DRIVER_CMD=""
if [ -n "${DPID:-}" ] && [ -r "/proc/$DPID/cmdline" ]; then
  DRIVER_CMD="$(tr '\0' ' ' < "/proc/$DPID/cmdline")"
fi
log "driver pid ${DPID:-none}; cmdline: ${DRIVER_CMD:-<none>}"

log "stopping the daily driver"
[ -n "${DPID:-}" ] && kill "$DPID" 2>/dev/null
for _ in $(seq 1 90); do
  used="$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)"
  [ "${used:-9999}" -lt 1500 ] && break
  sleep 2
done
log "VRAM now: $(nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader)"

log "booting bench server: -m PLE gguf, 8 slots @ 65536, --spec off (q8 KV default)"
./build/bin/tools/limbo_serve_gpu -m "$GGUF" --host 127.0.0.1 --port 8080 --ctx 65536 --slots 8 --spec off -v > "$SRVLOG" 2>&1 &
SRV=$!
ready=0
for _ in $(seq 1 240); do
  kill -0 "$SRV" 2>/dev/null || break
  curl -sf http://127.0.0.1:8080/props >/dev/null 2>&1 && { ready=1; break; }
  sleep 5
done
if [ "$ready" != 1 ]; then
  log "FATAL: bench server did not come up; tail:"; tail -8 "$SRVLOG"
  kill "$SRV" 2>/dev/null
else
  log "bench server up: $(curl -s http://127.0.0.1:8080/props | head -c 220)"
  python3 bench/capability/run_capability.py \
    --trace "$TRACE" --suite aime2024_30 \
    --url http://127.0.0.1:8080/v1 --concurrency 8 \
    --out "$OUT" --summary "$SUM"
  log "capability run exit code: $?"
  kill "$SRV" 2>/dev/null
  wait "$SRV" 2>/dev/null
fi

for _ in $(seq 1 90); do
  used="$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)"
  [ "${used:-9999}" -lt 1500 ] && break
  sleep 2
done
if [ -n "$DRIVER_CMD" ]; then
  log "restarting the daily driver: $DRIVER_CMD"
  nohup bash -c "$DRIVER_CMD" >/dev/null 2>&1 &
  log "restart pid $!"
  for _ in $(seq 1 120); do
    curl -sf http://127.0.0.1:8080/props >/dev/null 2>&1 && break
    sleep 5
  done
  log ":8080 check: $(curl -s http://127.0.0.1:8080/props | head -c 220)"
else
  log "WARNING: driver cmdline was not captured; restart it by hand"
fi
log "done $(ts)"