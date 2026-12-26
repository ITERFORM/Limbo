#!/usr/bin/env bash
# Final inception suite, 2026-12-20: five models, one harness, the ariadne build gate,
# and :8080 restored on the new server binary.
#
# Rewritten after the 03:09 relaunch died at step 3 with
#   cp: cannot create regular file '/tmp/limbo_serve_gpu.pre-final-20261220': Text file busy
# -- the backup could not be overwritten while the running :8080 server was executing that
# very file. So this script STOPS the server FIRST, then rm -f, then cp.
#
# Sequence: give the in-flight turn 120 s -> stop :8080 (recording its cmdline) -> back up
# the server binary -> ariadne ff-merge + make all + make test (fatal gate) -> stage the
# ariadne binaries into ~/ariadne -> limbo make tools (fatal gate) -> the five-model suite
# via bench/inception.py run (defaults: kv q8, ctx 65536, 8 slots, seeds 1-3, ladder 1/2/4/8)
# -> restore :8080 on the new binary (the backup as fallback) -> report.
#
# Safe to run headless; every step echoed with a [final-HH:MM:SS] prefix, as the logs of
# the 2026-12-20 launches have.
set -u
cd "$(dirname "$(readlink -f "$0")")/../.."

log()  { echo "[final-$(date +%H:%M:%S)] $*"; }
die()  { log "FATAL: $*"; exit 1; }

BACKUP=/tmp/limbo_serve_gpu.pre-final-20261220
NEWBIN=$PWD/build/bin/tools/limbo_serve_gpu
ARIADNE=/home/alca/projects/mazemaker-stack/agent/ariadne
DFLASH=/home/alca/models/dflash2-cyber-frost
# the production cmdline of the :8080 Cyber-Frost server, as recorded from /proc/<pid>/cmdline
PROD_ARGS=(-hf ITERFORM/Cyber-Frost-35B-NVFP4-Q8-PLE:NVFP4 --spec dflash
           --draft-model "$DFLASH" --draft-quant bf16
           -v -vv --vvv --ctx 142000
           --mmproj data/nvfp4/mmproj-Cyber-Frost-35B-BF16.gguf)

restore_8080() {   # restart :8080 on the given binary; returns nonzero when it does not answer
  local bin=$1 out=""
  log "restarting :8080 with the production cmdline ($bin)"
  ( setsid nohup "$bin" "${PROD_ARGS[@]}" >> ~/limbo-8080-restart.log 2>&1 & )
  for _ in $(seq 1 60); do
    out=$(curl -s -m 5 http://127.0.0.1:8080/health || true)
    [ -n "$out" ] && break
    sleep 5
  done
  log ":8080 check: ${out:0:200}"
  [ -n "$out" ]
}

abort_restored() { # a fatal step: put :8080 back on the backed-up (known-good) binary, exit
  log "$1"
  if ! restore_8080 "$BACKUP"; then
    log "the backup did not answer; falling back to $NEWBIN"
    restore_8080 "$NEWBIN" || log "FATAL: :8080 did not come back at all"
  fi
  exit 1
}

wait_vram() {
  sleep 15
  for _ in $(seq 1 40); do
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)
    [ "${used:-99999}" -lt 2000 ] && break
    sleep 5
  done
}

run_model() {      # one fleet entry; the harness defaults are the suite settings
  local name=$1 model=$2; shift 2
  log "inception run starting (name: $name)"
  python3 bench/inception.py run "$model" "$@" --name "$name"
  log "inception ($name) exit code: $?"
  wait_vram
}

log "=== FINAL INCEPTION RUN 2026-12-20 -- giving the in-flight turn 120 s ==="
sleep 120

# --- stop the :8080 server, recording what it was -------------------------------
PID=$(ss -tlnp 2>/dev/null | grep ':8080 ' | grep -o 'pid=[0-9]*' | head -1 | cut -d= -f2)
if [ -n "${PID:-}" ]; then
  log "stopping server(s): $PID $(tr '\0' ' ' < "/proc/$PID/cmdline");"
  kill -TERM "$PID"
  for _ in $(seq 1 30); do kill -0 "$PID" 2>/dev/null || break; sleep 2; done
  kill -KILL "$PID" 2>/dev/null || true
else
  log "no :8080 listener found; continuing"
fi
for _ in $(seq 1 40); do
  ss -tln 2>/dev/null | grep -q ':8080 ' || break
  sleep 2
done
log "VRAM now: $(nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader)"

# --- back up the server binary (the file is no longer busy: the server is stopped) --
rm -f "$BACKUP"
if ! cp "$NEWBIN" "$BACKUP"; then
  log "FATAL: backup failed; restoring :8080 with the current binary, suite aborted"
  restore_8080 "$NEWBIN" || restore_8080 "$BACKUP" || log "FATAL: :8080 did not come back at all"
  exit 1
fi

# --- ariadne: the merge, the build, the test gate -------------------------------
if ! git -C "$ARIADNE" merge-base --is-ancestor fix/say-card-markdown-dispatch main; then
  log "ariadne: merging fix/say-card-markdown-dispatch into main (fast-forward)"
  git -C "$ARIADNE" checkout main || abort_restored "ariadne: cannot checkout main"
  git -C "$ARIADNE" merge --ff-only fix/say-card-markdown-dispatch \
    || abort_restored "ariadne: fast-forward merge failed"
else
  log "ariadne: fix/say-card-markdown-dispatch already merged into main"
fi
log "ariadne: make all"
( cd "$ARIADNE" && make all ) || abort_restored "ariadne: make all failed; :8080 restored, suite aborted"
log "ariadne: make test (fatal on failure)"
( cd "$ARIADNE" && make test ) || abort_restored "ariadne test suite failed; restoring :8080 from backup, suite aborted"

# --- stage the ariadne binaries (rename: never half-swapped) ---------------------
log "ariadne: staging ariadne, ariadne-agent, ariadne-skills into ~/ariadne"
mkdir -p ~/ariadne
for b in ariadne ariadne-agent ariadne-skills; do
  mv -f "$ARIADNE/build/$b" ~/ariadne/"$b" || abort_restored "ariadne: staging $b failed"
done

# --- limbo: rebuild the tools ---------------------------------------------------
log "limbo: make tools"
make tools || abort_restored "limbo: make tools failed; :8080 restored from the backup binary, suite aborted"

# --- the fleet (same harness for all: kv q8, ctx 65536, 8 slots, seeds 1-3, ladder 1/2/4/8) --
PLE=$PWD/data/nvfp4/Cyber-Frost-35B-NVFP4-Q8-ple.gguf
[ -f "$PLE" ] || PLE=$(find -L ~/.cache/huggingface/hub/models--ITERFORM--Cyber-Frost-35B-NVFP4-Q8-PLE/snapshots \
  -name 'Cyber-Frost-35B-NVFP4-Q8-ple.gguf' 2>/dev/null | head -1)
[ -n "$PLE" ] && [ -f "$PLE" ] || die "no Cyber-Frost PLE gguf found"
run_model final-cyber-frost-ple-dflash   "$PLE" --spec dflash --draft-model "$DFLASH" --draft-quant bf16
run_model final-cyber-frost-ple-spec-off "$PLE" --spec off

BASE=$(find -L ~/.cache/huggingface/hub/models--*Cyber-Frost*/snapshots -name '*.gguf' -size +20000M -size -24000M 2>/dev/null | head -1)
[ -n "$BASE" ] || die "no 22 GB unspliced Cyber-Frost Q8 base in the HF cache"
run_model final-cyber-frost-base-q8 "$BASE" --spec off

AP=$(find -L ~/.cache/huggingface/hub/models--*AP*/snapshots -name '*Q4_K_XL*.gguf' 2>/dev/null | head -1)
[ -n "$AP" ] || die "no Qwen4-35B-A3B-AP-Q4_K_XL in the HF cache"
run_model final-ap-q4-k-xl-origin "$AP" --spec off

MINI=$(find -L ~/.cache/huggingface/hub/models--*MiniCPM*/snapshots -name '*Q4_K_M*.gguf' 2>/dev/null | head -1)
if [ -z "$MINI" ]; then
  log "final-mincpm5-15b-q4-k-m: not on this machine, skipped"
else
  log "inception run starting (name: final-mincpm5-15b-q4-k-m)"
  # a boot refusal here is a data point, not an abort: the log is kept either way
  python3 bench/inception.py run "$MINI" --spec off --name final-mincpm5-15b-q4-k-m \
    || log "inception (final-mincpm5-15b-q4-k-m) refused or failed; kept as a data point"
  wait_vram
fi

# --- :8080 back on the NEW binary, then the report ------------------------------
if ! restore_8080 "$NEWBIN"; then
  log "the new binary did not answer; falling back to $BACKUP"
  restore_8080 "$BACKUP" || log "FATAL: :8080 did not come back at all"
fi
log "report:"
python3 bench/inception.py report
log "done"