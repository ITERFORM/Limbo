#!/usr/bin/env bash
# Autonomous inception run for the spliced Cyber-Frost PLE GGUF — f16 KV column
# (2026-12-14, completes the suite vs the GSQ kv-f16/kv-q8 baseline).
# Frees the GPU (stops the :8080 server — it IS the Ariadne agent backend),
# runs bench/inception.py alone+undertow with --kv f16, restarts :8080.
set -u
cd "$(dirname "$(readlink -f "$0")")/../.."
MODEL=$PWD/data/nvfp4/Cyber-Frost-35B-NVFP4-Q8-ple.gguf

echo "[script] $(date -Is) giving the in-flight turn 120 s before touching :8080"
sleep 120

echo "[script] stopping :8080 server(s): $(pgrep -af limbo_serve_gpu | tr '\n' '; ')"
pkill -TERM -f 'limbo_serve_gpu.*Cyber-Frost' || true
for i in $(seq 1 30); do pgrep -f 'limbo_serve_gpu.*Cyber-Frost' >/dev/null || break; sleep 2; done
pkill -KILL -f 'limbo_serve_gpu.*Cyber-Frost' 2>/dev/null || true
for i in $(seq 1 40); do
  used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)
  [ "${used:-99999}" -lt 2000 ] && break
  sleep 3
done
echo "[script] VRAM now: $(nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader)"

echo "[script] $(date -Is) inception run starting (name: cyber-frost-nvfp4-ple-kv-f16, kv f16)"
python3 bench/inception.py run "$MODEL" --kv f16 --spec off --name cyber-frost-nvfp4-ple-kv-f16
rc=$?
echo "[script] $(date -Is) inception exit code: $rc"

echo "[script] waiting for benchmark server VRAM drain"
sleep 15
for i in $(seq 1 40); do
  used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)
  [ "${used:-99999}" -lt 2000 ] && break
  sleep 5
done

echo "[script] restarting :8080 with the original cmdline"
setsid nohup ./build/bin/tools/limbo_serve_gpu -m data/nvfp4/Cyber-Frost-35B-NVFP4-Q8-ple.gguf -v -vv --vvv \
  >> ~/limbo-8080-restart.log 2>&1 &
echo "[script] restart pid $!"
out=""
for i in $(seq 1 30); do
  out=$(curl -s -m 5 http://127.0.0.1:8080/props)
  [ -n "$out" ] && break
  sleep 10
done
echo "[script] :8080 check: ${out:0:200}"
echo "[script] done $(date -Is)"
