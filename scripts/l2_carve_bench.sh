#!/usr/bin/env bash
# Copyright (c) 2026 ITERFORM.
# SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-ITERFORM-Commercial
#
# scripts/l2_carve_bench.sh
#
# Persisting-L2 carve-out vs prefill throughput.
# One engine start per carve, identical prompt and configuration.
# Piece 1 is excluded as cold start.
#
# Usage:
#   scripts/l2_carve_bench.sh [off 0.5 1 16 ...]
#
# Environment:
#   BIN, MODEL, PORT, ROOT
#   LIMBO_BENCH_TIMEOUT (seconds, default 1800)
#   LIMBO_START_TIMEOUT (seconds, default 180)
#   LIMBO_STOP_TIMEOUT (seconds, default 20)

set -Eeuo pipefail
cd "$(dirname "$0")/.."

carves=("$@")
((${#carves[@]})) || carves=(off 0.5 1 16)

ROOT=${ROOT:-build/tmp/bench}
BIN=${BIN:-build/bin/tools/limbo_serve_gpu}
PORT=${PORT:-8091}
MODEL=${MODEL:-/home/alca/.cache/huggingface/hub/models--ITERFORM--Cyber-Frost-35B-NVFP4-Q8-PLE/snapshots/7a2df4e88c35c187412798544e7f4bf5a0705771/Cyber-Frost-35B-NVFP4-Q8-ple.gguf}

START_TIMEOUT=${LIMBO_START_TIMEOUT:-180}
BENCH_TIMEOUT=${LIMBO_BENCH_TIMEOUT:-1800}
STOP_TIMEOUT=${LIMBO_STOP_TIMEOUT:-20}

mkdir -p "$ROOT"

[[ -x "$BIN" ]] || {
    echo "ERROR: engine not executable: $BIN" >&2
    exit 1
}

[[ -f "$MODEL" ]] || {
    echo "ERROR: model not found: $MODEL" >&2
    exit 1
}

PROMPT="$ROOT/l2carve_prompt.txt"

if [[ ! -s "$PROMPT" ]]; then
    python3 - "$PROMPT" <<'PY'
import sys

para = (
    "The routing layer keeps every expert out of the card when it can: "
    "a non-resident expert is computed from pinned RAM through the stage "
    "when few rows read it in a step, and promoted over PCIe with 1.5x "
    "hysteresis when more do. The KV pool pages positions in blocks of 256 "
    "shared by all slots, and a checkpoint snapshots the recurrent state "
    "at a page boundary so a later request with the same prefix restores "
    "instead of recomputing. "
)

with open(sys.argv[1], "w") as f:
    f.write(
        "Summarise this document in one sentence.\n\n"
        + para * 900
        + "\n\nOne-sentence summary: "
    )
PY
fi

REQUEST="$ROOT/request.json"

python3 - "$PROMPT" "$REQUEST" <<'PY'
import json
import sys

with open(sys.argv[1]) as f:
    prompt = f.read()

request = {
    "messages": [{"role": "user", "content": prompt}],
    "max_tokens": 1,
    "temperature": 0,
    "top_k": 1,
    "enable_thinking": False,
}

with open(sys.argv[2], "w") as f:
    json.dump(request, f)
PY

ENGINE_PID=
ENGINE_PGID=
ACTIVE_LOG=

stop_engine() {
    if [[ -n "${ENGINE_PID:-}" ]] && kill -0 "$ENGINE_PID" 2>/dev/null; then
        echo "Stopping engine PID $ENGINE_PID"

        kill -TERM -- "-$ENGINE_PGID" 2>/dev/null || true

        local deadline=$((SECONDS + STOP_TIMEOUT))

        while kill -0 "$ENGINE_PID" 2>/dev/null &&
              ((SECONDS < deadline)); do
            sleep 0.2
        done

        if kill -0 "$ENGINE_PID" 2>/dev/null; then
            echo "WARNING: graceful shutdown timed out; sending SIGKILL"
            kill -KILL -- "-$ENGINE_PGID" 2>/dev/null || true
        fi

        wait "$ENGINE_PID" 2>/dev/null || true
    fi

    ENGINE_PID=
    ENGINE_PGID=
}

cleanup() {
    local rc=$?
    trap - EXIT INT TERM
    stop_engine
    return "$rc"
}

trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

port_free() {
    ! curl -sS --max-time 1 \
        "http://127.0.0.1:$PORT/health" >/dev/null 2>&1
}

for carve in "${carves[@]}"; do
    tag="l2carve_${carve//[^a-zA-Z0-9_.-]/_}"

    log="$ROOT/$tag.log"
    response="$ROOT/$tag.response.json"
    metrics="$ROOT/$tag.metrics.txt"

    echo
    echo "=================================================="
    echo "L2 carve: $carve MiB"
    echo "=================================================="

    if ! port_free; then
        echo "ERROR: port $PORT already responds; refusing to benchmark another engine."
        exit 1
    fi

    : > "$log"
    : > "$response"
    : > "$metrics"

    export LIMBO_L2_CARVE_MIB="$carve"

    setsid "$BIN" \
        -m "$MODEL" \
        --host 127.0.0.1 \
        --port "$PORT" \
        --ctx 142000 \
        --slots 6 \
        --checkpoints 16 \
        --vram-reserve-mib 256 \
        -v -vv --vvv \
        --threads 14 \
        >"$log" 2>&1 &

    ENGINE_PID=$!
    ENGINE_PGID=$ENGINE_PID

    echo "Engine PID: $ENGINE_PID"
    echo "Log: $log"

    up=0

    for ((i=0; i<START_TIMEOUT; i++)); do
        if curl -sf --max-time 2 \
            "http://127.0.0.1:$PORT/health" >/dev/null; then
            up=1
            break
        fi

        if ! kill -0 "$ENGINE_PID" 2>/dev/null; then
            echo "ERROR: engine exited during startup"
            tail -60 "$log"
            break
        fi

        sleep 1
    done

    if (( ! up )); then
        echo "ERROR: engine failed to become healthy"
        stop_engine
        continue
    fi

    echo "Engine healthy. Starting benchmark request."

    request_start=$SECONDS

    http_code=000

    if http_code=$(
        curl -sS \
            --max-time "$BENCH_TIMEOUT" \
            --output "$response" \
            --write-out '%{http_code}' \
            -X POST \
            "http://127.0.0.1:$PORT/v1/chat/completions" \
            -H 'Content-Type: application/json' \
            --data-binary "@$REQUEST"
    ); then
        :
    else
        curl_rc=$?
        echo "ERROR: benchmark request failed (curl=$curl_rc)"
        echo "HTTP status: $http_code"
        tail -60 "$log"
        stop_engine
        continue
    fi

    request_elapsed=$((SECONDS - request_start))

    if [[ "$http_code" != 200 ]]; then
        echo "ERROR: HTTP $http_code"
        cat "$response"
        stop_engine
        continue
    fi

    echo "Request completed: ${request_elapsed}s"

    # Verify the server is still alive before considering the run valid.
    if ! kill -0 "$ENGINE_PID" 2>/dev/null; then
        echo "ERROR: engine exited after request"
        tail -60 "$log"
        stop_engine
        continue
    fi

    # Give asynchronous log flushing a moment.
    sleep 1

    stop_engine

    # Parse engine-owned prefill timings.
    python3 - "$log" "$carve" "$metrics" <<'PY'
import re
import sys

log_path, carve, metrics_path = sys.argv[1:]

with open(log_path, errors="replace") as f:
    lines = f.read().splitlines()

# Accept comma-formatted or plain numeric values.
number = r"[\d,]+(?:\.\d+)?"

patterns = [
    re.compile(
        rf"prefill\s+piece\s+(\d+)/(\d+).*?"
        rf"({number})\s+s.*?({number})\s+tok/s",
        re.I,
    ),
    re.compile(
        rf"prefill\s+piece\s+(\d+)/(\d+).*?"
        rf"({number})\s+tok/s",
        re.I,
    ),
]

rows = []

for line in lines:
    for pattern in patterns:
        m = pattern.search(line)
        if not m:
            continue

        piece = int(m.group(1))

        if len(m.groups()) == 4:
            speed = float(m.group(4).replace(",", ""))
        else:
            speed = float(m.group(3).replace(",", ""))

        rows.append((piece, speed, line))
        break

# Deduplicate repeated logging of the same piece.
unique = {}
for piece, speed, line in rows:
    unique[piece] = (speed, line)

steady = [
    (piece, speed, line)
    for piece, (speed, line) in sorted(unique.items())
    if piece >= 2
]

with open(metrics_path, "w") as out:
    if steady:
        speeds = [r[1] for r in steady]
        mean = sum(speeds) / len(speeds)

        out.write(
            f"carve {carve:>4} MiB: "
            f"{len(steady)} steady pieces, "
            f"mean {mean:.1f} tok/s, "
            f"min {min(speeds):.1f}, "
            f"max {max(speeds):.1f}\n"
        )

        for piece, speed, line in steady:
            out.write(f"  piece {piece}: {speed:.1f} tok/s\n")
    else:
        out.write(
            f"carve {carve:>4} MiB: NO PREFILL PIECES PARSED\n"
            f"Inspect: {log_path}\n"
        )

print(open(metrics_path).read(), end="")
PY

    sleep 3
done

echo
echo "=================================================="
echo "BENCHMARK COMPLETE"
echo "Results: $ROOT/l2carve_*.metrics.txt"
echo "Logs:    $ROOT/l2carve_*.log"
echo "=================================================="
