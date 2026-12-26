#!/bin/sh
# profile_dryrun.sh — verify the settled profile loads end-to-end, without disturbing the live serve.
#
# The GPU is occupied by the operator's serve, so this dry-run lets limbo_serve_gpu boot far enough to
# open the GGUF and apply the profile (the "profile ... applied" line on stderr), then stops ITSELF.
# Per the operator's rule: never kill first — start, wait on a timer for the line, kill LAST, and only
# this script's own PID (never the live serve's).
set -u
REPO=/home/alca/projects/limbo-engine
BIN="$REPO/build/bin/tools/limbo_serve_gpu"
LOG=$(mktemp /tmp/limbo_profile_dryrun.XXXXXX.log)
TIMEOUT=${1:-90}   # seconds to wait for the profile line before giving up

echo "dry-run: $BIN"
echo "log:     $LOG"

# Start the serve in the background. No --kv/--spec/--ctx flags: let the profile supply them, so the
# dry-run proves the autoloader, not the command line.
"$BIN" -hf ITERFORM/Cyber-Frost-35B-NVFP4-Q8-PLE:NVFP4 --threads 4 >"$LOG" 2>&1 &
PID=$!
echo "started pid=$PID (the live serve is a different pid; this one is the only one we kill)"

# Wait on a timer for the profile line. Poll, do not sleep blindly.
i=0
while [ "$i" -lt "$TIMEOUT" ]; do
    if grep -q "profile .* applied" "$LOG" 2>/dev/null; then
        echo "--- profile line found after ${i}s ---"
        grep -n "profile\|applied\|arch\|embd\|vocab" "$LOG" | head -20
        break
    fi
    if ! kill -0 "$PID" 2>/dev/null; then
        echo "--- serve exited on its own after ${i}s (before the profile line?) ---"
        break
    fi
    sleep 1
    i=$((i + 1))
done

# KILL LAST: only our own PID, after the timer.
if kill -0 "$PID" 2>/dev/null; then
    echo "--- stopping dry-run pid=$PID (timer elapsed: ${i}s) ---"
    kill -TERM "$PID" 2>/dev/null
    sleep 2
    kill -KILL "$PID" 2>/dev/null
fi

echo "--- full log tail ---"
tail -30 "$LOG"
echo "--- log kept at $LOG ---"