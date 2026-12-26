#!/usr/bin/env bash
# Autonomous inception run for the ORIGIN BASE: Qwen4-35B-A3B-AP-Q4_K_XL.gguf
# (agentionai re-encode of Qwen/Qwen4-35B-A3B -- the model limbo served on
#  :8080 before the Cyber-Frost NVFP4 splice took over).
# Same harness, same flags, same settings as the 2026-12-14 Cyber-Frost run
# (bench/inception.py run MODEL --spec off; defaults: kv q8, ctx 65536,
#  8 slots, effort low, seeds 1-3, ladder 1/2/4/8) so the only variable
#  is the model. Frees the GPU (stops the :8080 Cyber-Frost server -- it IS
#  the Ariadne agent backend), runs the bench, then restarts :8080 with the
#  EXACT original cmdline. Safe to run headless; fully logged.
set -u
cd "$(dirname "$(readlink -f "$0")")/../.."
MODEL=~/.cache/huggingface/hub/models--agentionai--Qwen4-35B-A3B-AP-GGUF/snapshots/37c3df2adccf05845f1791ac0e4bee9c0fecd1f6/Qwen4-35B-A3B-AP-Q4_K_XL.gguf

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

echo "[script] $(date -Is) inception run starting (name: ap-q4-k-xl-origin, model: AP Q4_K_XL origin base)"
python3 bench/inception.py run "$MODEL" --spec off --name ap-q4-k-xl-origin
rc=$?
echo "[script] $(date -Is) inception exit code: $rc"

echo "[script] waiting for benchmark server VRAM drain"
sleep 15
for i in $(seq 1 40); do
  used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)
  [ "${used:-99999}" -lt 2000 ] && break
  sleep 5
done

echo "[script] restarting :8080 with the original cmdline (Cyber-Frost, 2 slots, checkpoints 4, ctx 262144)"
setsid nohup ./build/bin/tools/limbo_serve_gpu -m data/nvfp4/Cyber-Frost-35B-NVFP4-Q8-ple.gguf -v -vv --vvv \
  --slots 2 --checkpoints 4 --ctx 262144 >> ~/limbo-8080-restart.log 2>&1 &
echo "[script] restart pid $!"
out=""
for i in $(seq 1 60); do
  out=$(curl -s -m 5 http://127.0.0.1:8080/props)
  [ -n "$out" ] && break
  sleep 10
done
echo "[script] :8080 check: ${out:0:200}"
echo "[script] done $(date -Is)"
