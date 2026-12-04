#!/usr/bin/env python3
# Copyright (c) 2026 ITERFORM. SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-ITERFORM-Commercial
"""
humaneval.py -- the drafter zoo against LoopCD-Hidden on Inkling-2-Mini: HumanEval pass@1 and speed.

One server per arm, greedy (temperature 0), the same 164 problems:

  zoo        limbo's autofit as it is: the zoo's DSpark drafter, no guidance
  plain      --spec off: the control (the drafter must give the same text; the guidance is judged against this)
  loopcd=W   --spec off --loopcd-omega W: LoopCD-Hidden, h' = h_R + W (h_R - h_1) before the coda (arXiv:2610.02185
             Eq. 2, docs/inkling2.md A.1). The paper's window for generation is W 0.2..0.3.

The replies are model-written code. It runs only inside a Podman container: no network, a read-only root, no
capabilities, and memory, process and time limits. The problem set is openai/human-eval (MIT), fetched once into
~/.cache/limbo-bench and checked against its sha256.

    bench/specbench/humaneval.py --self-test [--full]      # no GPU: extraction, statistics, the sandbox, canonical solutions
    bench/specbench/humaneval.py --out DIR [--limit N]     # run the arms
    bench/specbench/humaneval.py --out DIR --resume        # continue an interrupted run, or extend a --limit one
    bench/specbench/humaneval.py --out DIR --report-only

The card must be free. A process holding it is reported; nothing of yours is stopped.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import os
import re
import secrets
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import specbench as sb

DATA_URL = "https://github.com/openai/human-eval/raw/master/data/HumanEval.jsonl.gz"
DATA_SHA256 = "b796127e635a67f93fb35c04f4cb03cf06f38c8072ee7cee8833d7bee06979ef"
DATA = Path.home() / ".cache" / "limbo-bench" / "humaneval" / "HumanEval.jsonl.gz"
IMAGE = "docker.io/library/python:3.12-slim"
MODEL = "agentionai/Inkling-2-Mini-AP-GGUF:Q3_K_XL"
ARMS = "zoo,plain,loopcd=0.3,loopcd=0.5"
ASK = ("Complete the following Python function. Reply with the whole function, signature included, "
       "in one ```python code block.\n\n```python\n{prompt}```")


def load_problems(path: Path = DATA) -> list[dict]:
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_suffix(".part")
        with urllib.request.urlopen(DATA_URL, timeout=60) as r:
            part.write_bytes(r.read())
        part.rename(path)
    got = hashlib.sha256(path.read_bytes()).hexdigest()
    if got != DATA_SHA256:
        sys.exit(f"{path}: sha256 {got} is not the pinned problem set; remove the file and run again")
    with gzip.open(path, "rt") as f:
        return [json.loads(line) for line in f if line.strip()]


# --------------------------------------------------------------------------- #
# from a reply to a verdict
# --------------------------------------------------------------------------- #


def extract_code(reply: str, entry: str) -> str:
    """The last fenced block that defines the function, else the last block, else the reply itself."""
    blocks = re.findall(r"```[ \t]*(?:python3?|py)?[ \t]*\n(.*?)```", reply, re.S)
    defining = [b for b in blocks if re.search(rf"^[ \t]*def[ \t]+{re.escape(entry)}\b", b, re.M)]
    if defining:
        return defining[-1]
    return blocks[-1] if blocks else reply


def build_program(problem: dict, reply: str, token: str) -> str:
    entry = problem["entry_point"]
    code = extract_code(reply, entry)
    body_only = code[:1] in (" ", "\t") and not re.search(rf"^def[ \t]+{re.escape(entry)}\b", code, re.M)
    # The prompt's own imports and helpers stay; its unfinished function is closed and then redefined by the reply.
    head = problem["prompt"] + (code if body_only else "    pass\n\n" + code)
    return f"{head}\n\n{problem['test']}\n\ncheck({entry})\nprint({token!r})\n"


def run_sandboxed(program: str, token: str, seconds: int = 10) -> tuple[bool, str]:
    name = "limbo-he-" + secrets.token_hex(6)
    cmd = ["podman", "run", "--rm", "-i", "--pull=never", "--name", name, "--network=none", "--read-only",
           "--tmpfs", "/tmp:rw,size=64m", "--memory=1g", "--memory-swap=1g", "--pids-limit=64", "--cap-drop=all",
           "--security-opt=no-new-privileges", "--user=65534:65534", "--workdir=/tmp", f"--timeout={seconds + 20}",
           IMAGE, "sh", "-c", f"timeout {seconds} python -I - 2>&1 | tail -c 2000"]
    try:
        p = subprocess.run(cmd, input=program.encode(), capture_output=True, timeout=seconds + 60)
    except subprocess.TimeoutExpired:
        subprocess.run(["podman", "rm", "-f", name], capture_output=True)
        return False, "timeout"
    if p.returncode == 125:
        raise RuntimeError("podman could not run the sandbox: " + p.stderr.decode(errors="replace")[-300:])
    out = p.stdout.decode(errors="replace").rstrip()
    if out.endswith(token):                          # printed only after check() returned
        return True, "passed"
    return False, (out.splitlines()[-1][:200] if out else f"no output (exit {p.returncode}; timeout or killed)")


# --------------------------------------------------------------------------- #
# arms and the card
# --------------------------------------------------------------------------- #


def arm_flags(name: str) -> list[str]:
    if name == "zoo":
        return []
    if name == "plain":
        return ["--spec", "off"]
    m = re.fullmatch(r"loopcd=([0-9]*\.?[0-9]+)", name)
    if m and 0 < float(m.group(1)) <= 4:
        return ["--spec", "off", "--loopcd-omega", m.group(1)]
    sys.exit(f"unknown arm {name!r}: zoo, plain or loopcd=W with 0 < W <= 4")


def card_holders(min_mib: int = 1024) -> list[str]:
    try:
        out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory,process_name",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=20).stdout
    except Exception:
        return []
    held = []
    for line in out.splitlines():
        f = [x.strip() for x in line.split(",")]
        if len(f) >= 3 and f[1].isdigit() and int(f[1]) >= min_mib:
            held.append(f"pid {f[0]} ({f[2]}, {f[1]} MiB)")
    return held


def require_free_card(wait: float = 30.0) -> None:
    t0 = time.time()
    while (held := card_holders()) and time.time() - t0 < wait:
        time.sleep(1.0)                              # the previous arm's server may still be letting go
    if held:
        sys.exit("the card is held by " + "; ".join(held) + ". Stop it or wait, then run again with --resume.")


def read_rows(path: Path) -> dict[str, dict]:
    rows = {}
    if path.exists():
        for line in path.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                rows[r["task_id"]] = r               # a retried problem replaces its failed attempt
    return rows


def run_arm(args, arm: str, problems: list[dict], outdir: Path) -> None:
    path = outdir / f"{arm}.jsonl"
    done = {k for k, r in read_rows(path).items() if "error" not in r} if args.resume else set()
    if not args.resume and path.exists():
        path.unlink()
    todo = [p for p in problems if p["task_id"] not in done]
    if not todo:
        print(f"-- {arm}: all {len(problems)} problems recorded")
        return
    if not args.no_card_check:
        require_free_card()
    if sb.pids_on_port(args.port):
        sys.exit(f"port {args.port} is in use; pick another with --port")
    model = ["-m", args.model] if os.path.exists(args.model) else ["-hf", args.model]
    cmd = [args.server, *model, "--host", "127.0.0.1", "--port", str(args.port), "--ctx", str(args.ctx), *arm_flags(arm)]
    log = outdir / "logs" / f"{arm}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    log.write_bytes(b"")
    print(f"\n== {arm}: {len(todo)} problems\n   {' '.join(cmd)}")
    base = f"http://127.0.0.1:{args.port}"
    proc = sb.start_server(cmd, log)
    sb._PROC["proc"] = proc                          # specbench's atexit hook stops it if we die
    try:
        if not sb.wait_ready(base, proc, args.boot_timeout):
            sys.exit(f"{arm}: the server did not come up:\n" + log.read_text(errors="replace")[-1500:])
        extra = {"chat_template_kwargs": {"reasoning_effort": args.effort}}
        sb.completion(base, "Reply with OK.", 8, 0.0, args.request_timeout, extra)   # warm the page cache
        t0 = time.time()
        for i, p in enumerate(todo, 1):
            row = {"task_id": p["task_id"]}
            try:
                r = sb.completion(base, ASK.format(prompt=p["prompt"]), args.max_tokens, 0.0, args.request_timeout, extra)
                token = "LIMBO-PASS-" + secrets.token_hex(8)
                passed, detail = run_sandboxed(build_program(p, r["content"], token), token)
                row |= {"passed": passed, "detail": detail, "finish": r["finish"], "output_tokens": r["output_tokens"],
                        "prompt_tokens": r["prompt_tokens"], "eval_tps": r["eval_tps"], "wall": r["wall"],
                        "text_sha": hashlib.sha256(r["text"].encode()).hexdigest()[:16], "content": r["content"]}
            except Exception as e:                   # a failed request is a recorded row, retried by --resume
                row |= {"error": f"{type(e).__name__}: {e}"[:300]}
            with path.open("a") as f:
                f.write(json.dumps(row) + "\n")
            eta = (time.time() - t0) / i * (len(todo) - i) / 60
            verdict = row.get("error") or ("pass" if row["passed"] else "fail")
            print(f"   {i:3d}/{len(todo)} {p['task_id']:16s} {verdict[:60]:60s} eta {eta:5.1f} min", flush=True)
            if proc.poll() is not None:
                sys.exit(f"{arm}: the server died:\n" + log.read_text(errors="replace")[-1500:])
    finally:
        sb.stop_server(proc)


# --------------------------------------------------------------------------- #
# the report
# --------------------------------------------------------------------------- #


def mcnemar_exact(gained: int, lost: int) -> float:
    """Two-sided exact McNemar: do the problems that flipped lean one way more than a coin would?"""
    n = gained + lost
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(gained, lost) + 1)) / 2 ** n)


def summarise_arm(rows: dict[str, dict]) -> dict:
    ok = [r for r in rows.values() if "error" not in r]
    timed = [r for r in ok if r.get("eval_tps") and r.get("output_tokens")]
    seconds = sum(r["output_tokens"] / r["eval_tps"] for r in timed)
    return {"n": len(ok), "errors": len(rows) - len(ok), "passed": sum(r["passed"] for r in ok),
            "truncated": sum(r.get("finish") == "length" for r in ok),
            "tokens": sum(r.get("output_tokens") or 0 for r in ok),
            "tps": sum(r["output_tokens"] for r in timed) / seconds if seconds else None,
            "minutes": sum(r.get("wall") or 0 for r in ok) / 60}


def paired(arm: dict[str, dict], ref: dict[str, dict]) -> dict:
    both = [k for k in arm if k in ref and "error" not in arm[k] and "error" not in ref[k]]
    gained = sum(arm[k]["passed"] and not ref[k]["passed"] for k in both)
    lost = sum(ref[k]["passed"] and not arm[k]["passed"] for k in both)
    return {"n": len(both), "gained": gained, "lost": lost, "p": mcnemar_exact(gained, lost),
            "same_text": sum(arm[k]["text_sha"] == ref[k]["text_sha"] for k in both)}


def report(outdir: Path) -> str:
    header = json.loads((outdir / "header.json").read_text())
    arms = {a: read_rows(outdir / f"{a}.jsonl") for a in header["arms"]}
    lines = [f"# Inkling-2-Mini: drafter zoo vs LoopCD-Hidden, HumanEval", "",
             f"{header['started']} · {header['machine'].get('gpu')} · repo {header['machine'].get('repo_head')} · "
             f"server binary built {header.get('server_built', '?')}",
             f"model `{header['model']}` · ctx {header['ctx']} · greedy · reasoning effort {header['effort']} · "
             f"max {header['max_tokens']} tokens · {header['problems']} problems", "",
             "| arm | done | pass@1 | cut at the token limit | tokens generated | decode tok/s | request time (min) |",
             "|---|---|---|---|---|---|---|"]
    for a, rows in arms.items():
        s = summarise_arm(rows)
        if not s["n"]:
            lines.append(f"| {a} | 0 | not run | | | | |")
            continue
        err = f" (+{s['errors']} errors)" if s["errors"] else ""
        lines.append(f"| {a} | {s['n']}{err} | {s['passed']} = {100 * s['passed'] / s['n']:.1f}% | {s['truncated']} | "
                     f"{s['tokens']} | {sb.fmt(s['tps'], 1)} | {s['minutes']:.1f} |")
    ref = arms.get("plain") or {}
    if ref:
        lines += ["", "## Against plain, problem by problem", "",
                  "| arm | shared | same text | newly solved | newly failed | exact McNemar p | reading |",
                  "|---|---|---|---|---|---|---|"]
        for a, rows in arms.items():
            if a == "plain" or not rows:
                continue
            c = paired(rows, ref)
            if a == "zoo":
                reading = "identical, as a drafter must be" if c["same_text"] == c["n"] else \
                          f"{c['n'] - c['same_text']} texts differ from plain"
            else:
                reading = "differs from plain" if c["p"] < 0.05 else "not distinguishable from plain at this sample size"
            lines.append(f"| {a} | {c['n']} | {c['same_text']} | {c['gained']} | {c['lost']} | {c['p']:.3f} | {reading} |")
    lines += ["", "## How each server placed itself", ""]
    for a in arms:
        log = outdir / "logs" / f"{a}.log"
        if log.exists():
            boot = [l for l in log.read_text(errors="replace").splitlines() if re.search(r"InkGpu|drafter|listening", l)]
            lines += [f"**{a}**", "", "```", *[l.replace(str(Path.home()), "~") for l in boot[:6]], "```", ""]
    lines += ["One greedy run of 164 problems: a few flipped problems are not evidence. The paper's HumanEval gain for "
              "LoopCD-Hidden is on Huginn, not on Inkling.", ""]
    text = "\n".join(lines)
    (outdir / "report.md").write_text(text)
    return text


# --------------------------------------------------------------------------- #
# the harness's own gate
# --------------------------------------------------------------------------- #


def self_test(full: bool) -> int:
    fails = 0

    def check(ok, what):
        nonlocal fails
        print(("ok   " if ok else "FAIL ") + what)
        fails += 0 if ok else 1

    two = "```python\ndef other():\n    pass\n```\ntext\n```py\ndef f(x):\n    return x\n```\n```\nf(1)\n```"
    check(extract_code(two, "f").startswith("def f(x)"), "extract: the block that defines the function wins")
    check(extract_code("def f(x):\n    return 1\n", "f").startswith("def f"), "extract: an unfenced reply is taken whole")
    check(arm_flags("zoo") == [] and arm_flags("loopcd=0.3") == ["--spec", "off", "--loopcd-omega", "0.3"],
          "arms: the zoo is autofit, the guided arm runs without a drafter")
    check(mcnemar_exact(0, 5) == 0.0625 and mcnemar_exact(4, 4) == 1.0 and mcnemar_exact(0, 0) == 1.0 and
          mcnemar_exact(0, 8) < 0.05, "statistics: exact McNemar")

    problems = load_problems()
    check(len(problems) == 164, "data: the pinned problem set")
    toy = {"entry_point": "f", "prompt": "def f(x):\n    \"\"\"x\"\"\"\n", "test": "def check(c):\n    assert c(2) == 4\n"}

    def verdict(problem, reply):
        t = "LIMBO-PASS-" + secrets.token_hex(8)
        return run_sandboxed(build_program(problem, reply, t), t, 5)

    check(verdict(toy, "```python\ndef f(x):\n    return x * 2\n```")[0], "sandbox: a right function passes")
    check(verdict(toy, "```python\n    return x * 2\n```")[0], "sandbox: a bare body passes")
    check(not verdict(toy, "```python\ndef f(x):\n    return x\n```")[0], "sandbox: a wrong function fails")
    check(not verdict(toy, "")[0], "sandbox: an empty reply fails")
    check(not verdict(toy, "```python\nimport sys\nsys.exit(0)\n```")[0], "sandbox: a clean early exit is not a pass")
    check(not verdict(toy, "```python\nwhile True:\n    print('x' * 1000)\n```")[0], "sandbox: a printing loop is cut off")
    net = "```python\nimport socket\ndef f(x):\n    socket.create_connection(('1.1.1.1', 443), 3)\n    return 4\n```"
    ok, why = verdict(toy, net)
    check(not ok and "unreachable" in why.lower(), f"sandbox: no network ({why[:60]})")
    chosen = problems if full else problems[:8]
    good = sum(verdict(p, "```python\n" + p["prompt"] + p["canonical_solution"] + "\n```")[0] for p in chosen)
    check(good == len(chosen), f"scoring: {good}/{len(chosen)} canonical solutions pass")
    bad = sum(verdict(p, "```python\n" + p["prompt"] + "    return None\n```")[0] for p in chosen[:8])
    check(bad == 0, "scoring: a function that returns nothing passes none")
    print(f"self-test: {'FAIL' if fails else 'all green'}")
    return 1 if fails else 0


def main() -> int:
    ap = argparse.ArgumentParser(description="drafter zoo vs LoopCD-Hidden on HumanEval (see the file's head)")
    ap.add_argument("--out", help="results directory")
    ap.add_argument("--arms", default=ARMS)
    ap.add_argument("--server", default=sb.DEFAULT_SERVER)
    ap.add_argument("--model", default=MODEL, help="a GGUF path or org/repo:QUANT")
    ap.add_argument("--ctx", type=int, default=65536)
    ap.add_argument("--port", type=int, default=49471)
    ap.add_argument("--effort", default="low", help="reasoning_effort of the chat template (its own default is 0.9)")
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--limit", type=int, default=0, help="the first N problems only (0: all)")
    ap.add_argument("--request-timeout", type=float, default=600.0)
    ap.add_argument("--boot-timeout", type=float, default=300.0)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--report-only", action="store_true")
    ap.add_argument("--no-card-check", action="store_true", help="for a stub server that needs no card")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--full", action="store_true", help="--self-test over all 164 canonical solutions")
    args = ap.parse_args()
    if args.self_test:
        return self_test(args.full)
    if not args.out:
        ap.error("--out DIR")
    outdir = Path(args.out)
    if not args.report_only:
        arms = [a.strip() for a in args.arms.split(",") if a.strip()]
        for a in arms:
            arm_flags(a)                             # a typo fails before the first boot
        problems = load_problems()
        if args.limit:
            problems = problems[:args.limit]
        header = {"arms": arms, "model": args.model, "ctx": args.ctx, "effort": args.effort,
                  "max_tokens": args.max_tokens, "problems": len(problems), "server": args.server,
                  "started": time.strftime("%Y-%m-%d %H:%M"), "machine": sb.machine_fingerprint(),
                  "server_built": time.strftime("%Y-%m-%d %H:%M", time.localtime(os.path.getmtime(args.server)))}
        outdir.mkdir(parents=True, exist_ok=True)
        old = outdir / "header.json"
        if args.resume and old.exists():
            was = json.loads(old.read_text())
            # A longer --limit only adds problems (they are taken in order), so a quick look grows into the full run.
            drift = [k for k in ("model", "ctx", "effort", "max_tokens") if was[k] != header[k]]
            if drift:
                sys.exit(f"--resume with a different {', '.join(drift)} would mix two experiments; use a new --out")
            header = was | {"arms": was["arms"] + [a for a in arms if a not in was["arms"]],
                            "problems": max(was["problems"], header["problems"])}
        elif old.exists():
            sys.exit(f"{outdir} holds a run already: --resume continues it, or pick a new --out")
        old.write_text(json.dumps(header, indent=1))
        for a in arms:
            run_arm(args, a, problems, outdir)
    print(report(outdir))
    return 0


if __name__ == "__main__":
    sys.exit(main())
