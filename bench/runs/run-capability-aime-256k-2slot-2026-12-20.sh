#!/usr/bin/env bash
# AIME-2024-30 replay, apple-to-apples with the reference's headroom: 2 slots @ 256k ctx,
# q8 KV (auto), --spec off. Leg A: thinking ON (xhigh, t=1.0, top_p=0.95, top_k=20, 64k budget,
# concurrency 2 — each stream gets the whole 262k-position pool, no reasoning cutoffs from
# pool pressure). Leg B: identical rig, thinking OFF. Then the daily driver comes back with its
# exact cmdline. Log via tee: bench/runs/run-20261220-capability-aime-256k.log
set -u
REPO="$(cd "$(dirname "$(readlink -f "$0")")/../.." && pwd)"
cd "$REPO"
GGUF="$HOME/.cache/huggingface/hub/models--ITERFORM--Cyber-Frost-35B-NVFP4-Q8-PLE/snapshots/7a2df4e88c35c187412798544e7f4bf5a0705771/Cyber-Frost-35B-NVFP4-Q8-ple.gguf"
TRACE="$REPO/bench/capability/aime2024_30_traces.jsonl"
RES="$REPO/bench/capability/results"
OUT_A="$RES/2026-12-20-aime2024-30-nvfp4-q8-ple-limbo-4060ti-256k-2slot-thinking.jsonl"
SUM_A="$RES/2026-12-20-aime2024-30-nvfp4-q8-ple-limbo-4060ti-256k-2slot-thinking-summary.json"
OUT_B="$RES/2026-12-20-aime2024-30-nvfp4-q8-ple-limbo-4060ti-256k-2slot-nothinking.jsonl"
SUM_B="$RES/2026-12-20-aime2024-30-nvfp4-q8-ple-limbo-4060ti-256k-2slot-nothinking-summary.json"
SRVLOG="$RES/server-20261220-capability-256k.log"
mkdir -p "$RES"

for f in ./build/bin/tools/limbo_serve_gpu bench/capability/run_capability.py "$TRACE" "$GGUF"; do
  [ -e "$f" ] || { echo "FATAL: missing $f"; exit 1; }
done

ts() { date -Is; }
log() { echo "[capability-256k] $(ts) $*"; }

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

log "booting bench server: -m PLE gguf, 2 slots @ 262144, --spec off (KV auto)"
./build/bin/tools/limbo_serve_gpu -m "$GGUF" --host 127.0.0.1 --port 8080 --ctx 262144 --slots 2 --spec off -v > "$SRVLOG" 2>&1 &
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
  grep -m2 'pool\|kv' "$SRVLOG" | head -2

  log "leg A: thinking ON (xhigh), concurrency 2"
  python3 bench/capability/run_capability.py \
    --trace "$TRACE" --suite aime2024_30 \
    --url http://127.0.0.1:8080/v1 --concurrency 2 --thinking on \
    --out "$OUT_A" --summary "$SUM_A"
  log "leg A exit code: $?"

  log "leg B: thinking OFF, concurrency 2"
  python3 bench/capability/run_capability.py \
    --trace "$TRACE" --suite aime2024_30 \
    --url http://127.0.0.1:8080/v1 --concurrency 2 --thinking off \
    --out "$OUT_B" --summary "$SUM_B"
  log "leg B exit code: $?"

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