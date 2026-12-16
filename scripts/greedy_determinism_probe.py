#!/usr/bin/env python3
"""Is greedy decode deterministic on the q4e path? Starts ONE --spec off server, asks the same prompt
twice in a row (and a trivial prompt twice), prints whether the texts match and where they first diverge.

Run under `flock build/gpu.lock` with no other server holding the card:
  scripts/greedy_determinism_probe.py --model data/nvfp4/Cyber-Frost-35B-NVFP4-Q8-ple.gguf
"""
import argparse, pathlib, signal, subprocess, sys, time, urllib.request

ROOT = pathlib.Path(__file__).resolve().parent.parent

PROSE = "Write a short story (about 200 words) about a lighthouse keeper who finds a message in a bottle."

def ask(port, text, max_tokens=64, temperature=0):
    body = {"model": "limbo", "messages": [{"role": "user", "content": text}], "max_tokens": max_tokens,
            "temperature": temperature, "chat_template_kwargs": {"enable_thinking": False}, "cache_prompt": False}
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions",
                                 data=__import__("json").dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        return __import__("json").loads(r.read())["choices"][0]["message"]["content"]

def firstdiff(a, b):
    for i in range(min(len(a), len(b))):
        if a[i] != b[i]:
            return i
    return None

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--port", type=int, default=8391)
    ap.add_argument("--server", default=str(ROOT / "build/bin/tools/limbo_serve_gpu"))
    a = ap.parse_args()
    log = open(ROOT / "build/tmp/greedy-determinism.log", "w")
    cmd = [a.server, "-m", a.model, "--slots", "1", "--ctx", "262144", "--port", str(a.port)]
    srv = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, cwd=ROOT)
    try:
        for _ in range(600):
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{a.port}/health", timeout=1); break
            except Exception:
                if srv.poll() is not None: raise SystemExit("server exited: " + open(log.name).read()[-2000:])
                time.sleep(1)
        else:
            raise SystemExit("server did not come up")
        ask(a.port, "Say hi.", 8)  # warm
        for label, text in [("prose", PROSE), ("trivial", "Say hi.")]:
            t1 = ask(a.port, text)
            t2 = ask(a.port, text)
            d = firstdiff(t1, t2)
            print(f"{label:8s} run1==run2: {d is None}", end="")
            if d is not None:
                print(f"  first diff at char {d}: {t1[max(0,d-30):d+15]!r} vs {t2[max(0,d-30):d+15]!r}")
            else:
                print()
    finally:
        srv.send_signal(signal.SIGTERM)
        try: srv.wait(timeout=60)
        except subprocess.TimeoutExpired: srv.kill()
        log.close()

if __name__ == "__main__":
    main()
