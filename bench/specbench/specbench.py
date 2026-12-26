#!/usr/bin/env python3
# Copyright (c) 2026 ITERFORM. SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-ITERFORM-Commercial
"""
specbench.py — the fitting harness: which limbo configuration is the best practical one for a given
model, machine and workload, measured on real prompts against the real server.

Migrated from our specbench project (the llama.cpp-adaptive-kv-streaming harness) and adapted to
limbo: the lifecycle, sweep and ranking machinery is specbench's; the server surface is
`limbo_serve` / `limbo_serve_gpu`, and every timing comes from the response's own `timings` block
rather than from scraped logs.

DEFAULT — tune this host (autotune.py): search for the fastest correct configuration, within 15 minutes:
        bench/specbench/specbench.py --model MODEL.gguf

The manual modes:

  1. ATTACHED  — benchmark a limbo server you already started yourself:
        bench/specbench/specbench.py --url http://127.0.0.1:8090 --profile tools

  2. MANAGED   — specbench starts/stops limbo_serve_gpu itself and sweeps the fitting space:
        bench/specbench/specbench.py --launch --model MODEL.gguf --profile tools \
            --sweep kv=f16,q8,q4 --sweep spec=off,auto --sweep prefill-planes=2,3

The combination space is the cartesian product of the sweeps (--sweep FLAG=v1,v2 or --sweep-file
grid.json); `--sweep-limbo` is the full practical grid (kv x spec x prefill-planes). Every
configuration runs warmup + N completions on the selected profile's real prompt at temperature 0.
`--dry-run` prints the plan without running; `--resume` continues a killed campaign, re-running only
rows that are missing or failed.

"Survives contact with reality" is a set of gates, not a claim:

  * CORRECTNESS — the greedy text of every speculative configuration must equal its plain twin
    (same numerics, --spec off). Missing twins are run automatically. A configuration that diverges
    is marked `correct: false`, excluded from the ranking, and printed first in the report.
  * STABILITY — every run of one configuration must produce the same greedy text; a configuration
    that flip-flops between runs is marked `stable: false` and likewise excluded.
  * REALITY — refusals, OOMs, server deaths and request errors become the row's `status` / `oom`
    fields with their logs, never dropped rows. results.json / results.csv are rewritten after every
    row. The server file descriptor lifecycle is leak-free across long campaigns.
  * THE MACHINE — every row carries the fingerprint (GPU, driver, CPU, RAM, kernel, repo HEAD), and
    per-row min/max/stddev are recorded so the report can state ties instead of inventing winners.

`--self-test` exercises the whole planning/correctness/report machinery on synthetic rows (the
harness's own gate: it must be able to fail before it is trusted to pass).

The report ranks by --objective (default: the server's eval tok/s) and prints the winning launch
command verbatim, plus one fittings table per profile.
"""

from __future__ import annotations

import argparse
import atexit
import csv
import hashlib
import itertools
import json
import os
import re
import shlex
import signal
import socket
import statistics
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent                      # bench/specbench/ -> repo root
PROMPTS = REPO / "bench" / "prompts"           # the real-workload prompt set
DEFAULT_SERVER = str(REPO / "build" / "bin" / "tools" / "limbo_serve_gpu")

# The flags the limbo server accepts (managed mode validates sweeps against this before the first
# boot, so a typo fails fast instead of costing a server lifecycle).
SERVER_FLAGS = {
    "-m", "--model", "--host", "--port", "--model-name", "--max-tokens", "--temperature", "--top-k",
    "--top-p", "--min-p", "--log-prompts", "--quiet", "--threads", "--min-free-gb", "--kv",
    "--prefill-planes", "--spec", "--ngram-n", "--ngram-max", "--draft-model", "--draft-quant",
    "--draft-vocab", "--draft-k", "--slots", "--checkpoints", "--vram-reserve-mib", "--api-key",
    "--loopcd-omega", "--loopcd-ref-iter", "--ctx", "-v", "-vv",
    "--suffix-corpus", "--wide-horizon", "--ext-gate", "--ext-max", "--bypass-min",
    "--max-ctx", "--checkpoint-gap", "--presence-penalty", "--preserve-thinking",
    "--vision-max-tokens", "--vision-threads", "--vvv",
}
# Flags whose values change numerics (the correctness family of a config).
LOOPCD_FLAGS = {"--loopcd-omega", "--loopcd-ref-iter"}   # inkling2_loop's LoopCD-Hidden (docs/inkling2.md A.1)
NUMERIC_FLAGS = {"--kv", "--prefill-planes", "--ctx", "--presence-penalty"} | LOOPCD_FLAGS
# specbench sets these itself, or they take no value: sweeping them would emit a broken command line.
NOT_SWEEPABLE = {"-m", "--model", "--host", "--port", "--api-key", "--quiet", "--log-prompts", "-v", "-vv", "--vvv"}
# Flags that only change speculation (the correctness twin is this config with them off).
SPEC_FLAGS = {"--spec", "--ngram-n", "--ngram-max", "--draft-model", "--draft-quant",
              "--draft-vocab", "--draft-k",
              "--suffix-corpus", "--wide-horizon", "--ext-gate", "--ext-max", "--bypass-min"}

# Server flag -> the settled-profile key it settles (src/profile.cpp applies these; a flag the
# command line already set wins over the profile). Flags absent here are not profile-able.
PROFILE_KEYS = {
    "--kv": "kv", "--spec": "spec", "--ngram-n": "ngram_n", "--ngram-max": "ngram_max",
    "--draft-quant": "draft_quant", "--slots": "slots", "--checkpoints": "checkpoints",
    "--vram-reserve-mib": "vram_reserve_mib", "--ctx": "ctx", "--suffix-corpus": "corpus",
    "--wide-horizon": "wide_horizon", "--ext-gate": "ext_gate", "--ext-max": "ext_max",
    "--bypass-min": "bypass_min",
    "--draft-model": "draft_model",
    "--prefill-planes": "prefill_planes", "--draft-vocab": "draft_vocab",
    "--draft-k": "draft_k", "--loopcd-omega": "loopcd_omega",
    "--loopcd-ref-iter": "loopcd_ref_iter", "--min-free-gb": "min_free_gb",
    "--max-ctx": "max_ctx", "--checkpoint-gap": "checkpoint_gap",
    "--max-tokens": "max_tokens", "--vision-max-tokens": "vision_max_tokens",
    "--vision-threads": "vision_threads", "--preserve-thinking": "preserve_thinking",
}


# --------------------------------------------------------------------------- #
# small helpers
# --------------------------------------------------------------------------- #


def last(xs):
    return xs[-1] if xs else None


def avg(xs):
    return sum(xs) / len(xs) if xs else None


def med(xs):
    return statistics.median(xs) if xs else None


def stdev(xs):
    return statistics.pstdev(xs) if len(xs) > 1 else 0.0


def fmt(x, digits=2):
    return "-" if x is None else f"{x:.{digits}f}"


def http_json(url: str, payload: dict | None = None, timeout: float = 600.0):
    data = None
    headers = {}
    if payload is not None:
        data = json.dumps(payload).encode()
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.load(r)
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"HTTP {e.code} from {url}: {e.read()[:400].decode(errors='replace')}") from e


def is_healthy(base: str, timeout: float = 2.0) -> bool:
    try:
        with urllib.request.urlopen(base + "/health", timeout=timeout) as r:
            return r.status == 200
    except Exception:
        return False


def wait_ready(base: str, proc: subprocess.Popen, timeout: float) -> bool:
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc.poll() is not None:
            return False
        if is_healthy(base):
            return True
        time.sleep(0.4)
    return False


def gpu_mem_used_mib() -> int | None:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5).stdout.strip()
        return int(out.splitlines()[0])
    except Exception:
        return None


def gpu_mem_free_mib() -> int | None:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5).stdout.strip()
        return int(out.splitlines()[0])
    except Exception:
        return None


def machine_fingerprint() -> dict:
    def sh(cmd):
        try:
            return subprocess.run(cmd, capture_output=True, text=True, timeout=5).stdout.strip()
        except Exception:
            return ""
    mem = ""
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemTotal"):
                mem = line.split(":", 1)[1].strip()
                break
    except Exception:
        pass
    cpu = ""
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                cpu = line.split(":", 1)[1].strip()
                break
    except Exception:
        pass
    return {
        "gpu": sh(["nvidia-smi", "--query-gpu=name,memory.total,driver_version",
                   "--format=csv,noheader"]),
        "cpu": cpu,
        "ram": mem,
        "kernel": sh(["uname", "-sr"]),
        "repo_head": sh(["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"]),
        "vram_used_at_start_mib": gpu_mem_used_mib(),
    }


# --------------------------------------------------------------------------- #
# prompt sizing: real prompts filled to the depth the benchmark wants
# --------------------------------------------------------------------------- #


_TOK_COUNT_CACHE: dict = {}


def token_count(model: str | None, text: str) -> int | None:
    """Exact token count through tools/tok_dump (offline: the GGUF's own tokenizer, no server).
    None when the tool or the model is unavailable."""
    if not model:
        return None
    key = (model, hashlib.sha256(text.encode()).hexdigest()[:16])
    if key in _TOK_COUNT_CACHE:
        return _TOK_COUNT_CACHE[key]
    try:
        out = subprocess.run([str(REPO / "build" / "bin" / "tools" / "tok_dump"), "-m", model, "--stdin"],
                             input=text, capture_output=True, text=True, timeout=300).stdout
        n = len(json.loads(out.strip().splitlines()[-1]))
    except Exception:
        n = None
    _TOK_COUNT_CACHE[key] = n
    return n


def fill_prompt(base: str, model: str | None, target: int, counter=None) -> str:
    """Repeat the real prompt to ~target tokens (the bench/prompts/long.txt idiom: repeated to
    length). Never exceeds the target: the server's context limit is hard. Token counts come from
    the GGUF's own tokenizer (tools/tok_dump, offline); the row records the depth actually reached
    either way, so an estimate is visible rather than assumed."""
    count = counter or token_count
    if target <= 0:
        return base
    unit = count(model, base)
    if not unit:
        est = max(1, int(target / max(1.0, len(base) / 2.5)))   # conservative: better short than rejected
        return "\n\n".join([base] * est)
    if unit > target:
        return base  # the base alone already exceeds the target: it is the shortest honest prompt
    repeats = max(1, target // unit)
    while True:      # the separators cost tokens too: count the real text and shrink until it fits
        text = "\n\n".join([base] * repeats)
        n = count(model, text)
        if n is None or n <= target or repeats == 1:
            return text
        repeats = max(1, min(repeats - 1, repeats * target // n))


def prompt_fits(base: str, model: str | None, target: int, counter=None) -> int | None:
    """The base prompt's token count when it cannot fit the target (the row is refused without a
    server boot); None when it fits. The fitting question includes 'can this workload run here at
    all', and the answer is recorded, not assumed."""
    count = counter or token_count
    unit = count(model, base)
    return unit if (target > 0 and unit and unit > target) else None


# --------------------------------------------------------------------------- #
# completions: one request, measured client-side; the server's own timings ride the response
# --------------------------------------------------------------------------- #


def log_tail(logfile: Path | None, off: int = 0, n: int = 600) -> str:
    """What the server said after `off` bytes into its log — the part this request caused. The log is
    opened in append mode and shared by every config of a campaign, so everything before `off` belongs
    to the config before this one."""
    if logfile is None:
        return "no server log was kept"
    try:
        txt = logfile.read_bytes()[off:].decode(errors="replace").strip()
    except OSError as e:
        return f"the server log cannot be read ({e})"
    if not txt:
        return "the server said nothing at all before it went away"
    return " | ".join(l.strip() for l in txt[-n:].splitlines() if l.strip())


def completion(base: str, prompt: str, max_tokens: int, temperature: float, timeout: float,
               extra: dict | None = None, proc: subprocess.Popen | None = None,
               logfile: Path | None = None, log_off: int = 0, api_key: str = "") -> dict:
    body = {"model": "limbo", "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens, "temperature": temperature, "stream": True} | (extra or {})
    t0 = time.time()
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = "Bearer " + api_key
    req = urllib.request.Request(base + "/v1/chat/completions", data=json.dumps(body).encode(), headers=headers)
    ttft = None
    reasoning, answer, calls = [], [], {}
    fin, usage = {}, {}
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            for raw in r:
                # A wall-clock deadline, not a socket timeout: the server's SSE keepalives trickle
                # every few seconds and would defeat a per-read timeout while a run wedges.
                if time.time() - t0 > timeout:
                    raise RuntimeError(f"wall-clock deadline ({timeout:.0f}s) exceeded mid-stream")
                line = raw.decode(errors="replace").strip()
                if not line.startswith("data: ") or line == "data: [DONE]":
                    continue
                chunk = json.loads(line[6:])
                if chunk.get("error"):
                    # The server answers a request it could not serve with an error object, not a delta.
                    # Left alone it reads as "the stream ended" and sends everyone hunting a timeout.
                    e = chunk["error"]
                    raise RuntimeError("the server reported an error mid-stream: " +
                                       (e.get("message", str(e)) if isinstance(e, dict) else str(e)))
                if "timings" in chunk:
                    fin = chunk              # no `continue`: the chunk may still carry a delta
                usage = chunk.get("usage") or usage
                d = (chunk.get("choices") or [{}])[0].get("delta") or {}
                think, say = d.get("reasoning_content") or "", d.get("content") or ""
                tool = d.get("tool_calls") or []
                if (think or say or tool) and ttft is None:
                    ttft = time.time() - t0
                reasoning.append(think)
                answer.append(say)
                # Reassemble: speculation changes how deltas are cut, and call ids are random.
                for i, tc in enumerate(tool):
                    call = calls.setdefault(tc.get("index", i), {"name": "", "arguments": ""})
                    f = tc.get("function") or {}
                    call["name"] = f.get("name") or call["name"]
                    call["arguments"] += f.get("arguments") or ""
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"HTTP {e.code}: {e.read()[:400].decode(errors='replace')}") from e
    wall = time.time() - t0
    if not fin:
        # The stream ended with no timings chunk. Three things cause that and only one of them is the
        # stream's fault; name the one that happened. A server that died mid-request is the common one,
        # and its own log says why — the request is almost never the reason.
        rc = proc.poll() if proc is not None else None
        if rc is not None:
            raise RuntimeError(f"the server exited (rc={rc}) during the request: {log_tail(logfile, log_off)}")
        raise RuntimeError("the stream ended without a timings chunk (no completion recorded)")
    t = fin.get("timings") or {}
    out = usage.get("completion_tokens") or 0
    text = json.dumps(["".join(reasoning), "".join(answer), [calls[k] for k in sorted(calls)]])
    return {"wall": wall, "ttft": ttft, "text": text, "content": "".join(answer),
            "output_tokens": out or None,
            "prompt_tokens": usage.get("prompt_tokens"),
            "cached": (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0),
            "client_tps": out / wall if wall > 0 and out else None,
            "eval_tps": t.get("predicted_per_second"),
            "prompt_tps": t.get("prompt_per_second"),
            "finish": (fin.get("choices") or [{}])[0].get("finish_reason")}


# --------------------------------------------------------------------------- #
# server lifecycle (managed mode)
# --------------------------------------------------------------------------- #


def pids_on_port(port: int) -> list[int]:
    try:
        out = subprocess.run(["ss", "-ltnp", f"sport = :{port}"], capture_output=True,
                             text=True, timeout=5).stdout
        return [int(m) for m in re.findall(r"pid=(\d+)", out)]
    except Exception:
        return []


def port_busy(port: int) -> bool:
    try:
        socket.create_connection(("127.0.0.1", port), 0.5).close()
        return True
    except OSError:
        return False


def kill_stale_on_port(port: int) -> None:
    """Kill only our own leftover probes (they carry --no-introlevel); refuse to run beside anything else,
    because /health would answer for the foreign server and its numbers would be filed as ours."""
    for pid in pids_on_port(port):
        try:
            argv = Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0")
            if b"--no-introlevel" in argv and any(b"limbo_serve" in a for a in argv):
                print(f"    killing stale specbench probe pid {pid} on port {port}")
                os.kill(pid, signal.SIGTERM)
        except OSError:
            continue
    t0 = time.time()
    while port_busy(port) and time.time() - t0 < 15:
        time.sleep(0.3)
    if port_busy(port):
        sys.exit(f"port {port} is in use by a process specbench will not kill; stop it or pass --port")


_PROC = {"proc": None}


_NO_PROFILE = {"dir": None}


def probe_env() -> dict:
    """A probe must measure the flags it was given: an already installed profile would silently fill in every
    flag we did not set. Point the server at an empty profile directory."""
    if _NO_PROFILE["dir"] is None:
        _NO_PROFILE["dir"] = tempfile.mkdtemp(prefix="specbench-noprofile-")
    return dict(os.environ, LIMBO_PROFILE_DIR=_NO_PROFILE["dir"])


def start_server(tokens: list[str], logfile: Path, env: dict | None = None, preexec=None) -> subprocess.Popen:
    log = open(logfile, "ab")
    try:
        return subprocess.Popen(tokens, stdout=log, stderr=subprocess.STDOUT, env=env or probe_env(),
                                preexec_fn=preexec)
    finally:
        log.close()  # the child owns its dup; the parent must not leak the handle per config


def stop_server(proc: subprocess.Popen | None, grace: float = 10.0) -> None:
    if proc is None or proc.poll() is not None:
        return
    proc.send_signal(signal.SIGTERM)
    t0 = time.time()
    while proc.poll() is None and time.time() - t0 < grace:
        time.sleep(0.2)
    if proc.poll() is None:
        proc.kill()
        proc.wait()


def _cleanup():
    stop_server(_PROC["proc"])


atexit.register(_cleanup)


# --------------------------------------------------------------------------- #
# sweep planning, correctness families and commands
# --------------------------------------------------------------------------- #


def normalise_flag(flag: str) -> str:
    f = flag.strip()
    return f if f.startswith("-") else "--" + f


def label_for(overrides: dict) -> str:
    return "-".join(f"{k.lstrip('-')}={v}" for k, v in overrides.items()) or "baseline"


def loopcd_normalise(ov: dict) -> dict | None:
    """Omega 0 is the unguided engine: its LoopCD flags are dropped. A guided config runs with speculation off
    (added when --spec is not swept); one that asks for a drafter beside the guidance is None, the server refuses it."""
    if float(ov.get("--loopcd-omega", 0) or 0) == 0:
        return {k: v for k, v in ov.items() if k not in LOOPCD_FLAGS}
    if ov.get("--spec", "off") != "off":
        return None
    return ov | {"--spec": "off"}


def family_key(overrides: dict) -> tuple:
    """Everything that changes numerics: the correctness twin of a config shares this key."""
    return tuple(sorted((k, v) for k, v in overrides.items() if k in NUMERIC_FLAGS))


def spec_flags_off(overrides: dict) -> dict:
    """This config with speculation off — its correctness reference."""
    return {k: v for k, v in overrides.items() if k not in SPEC_FLAGS} | {"--spec": "off"}


def compose_configs(args) -> list[tuple[str, dict]]:
    dims: dict[str, list[str]] = {}
    for spec in args.sweep or []:
        if "=" not in spec:
            sys.exit(f"bad --sweep spec (need FLAG=v1,v2,...): {spec!r}")
        flag, _, vals = spec.partition("=")
        dims[normalise_flag(flag)] = [v.strip() for v in vals.split(",") if v.strip()]
    if args.sweep_file:
        obj = json.loads(Path(args.sweep_file).read_text())
        for flag, vals in obj.items():
            dims[normalise_flag(flag)] = [str(v) for v in vals]
    if args.sweep_limbo:
        dims.setdefault("--kv", ["f16", "q8", "q4"])
        dims.setdefault("--spec", ["off", "mtp", "ngram", "auto"])
        dims.setdefault("--prefill-planes", ["2", "3"])
        if getattr(args, "corpus", ""):
            # the wide speculation tape is on: sweep its primary knob too. The rest of the wide
            # knobs (--ext-gate, --ext-max, --bypass-min) stay explicit --sweep dims to keep the
            # cartesian product practical.
            dims.setdefault("--wide-horizon", ["16", "64", "127"])
    for flag in dims:
        if flag not in SERVER_FLAGS or flag in NOT_SWEEPABLE:
            sys.exit(f"unknown server flag in sweep: {flag} (known: {' '.join(sorted(SERVER_FLAGS))})")

    if "--loopcd-ref-iter" in dims and "--loopcd-omega" not in dims:
        sys.exit("sweeping loopcd-ref-iter needs loopcd-omega too (it would be silently dropped)")
    configs: list[tuple[str, dict]] = [("baseline", {})]
    keys = list(dims)
    seen, refused = {"{}"}, 0
    for combo in itertools.product(*(dims[k] for k in keys)):
        ov = loopcd_normalise(dict(zip(keys, combo)))
        if ov is None:
            refused += 1
            continue
        if ov.get("--spec") == "off":     # speculation knobs are inert when it is off: no duplicate boots
            ov = {k: v for k, v in ov.items() if k == "--spec" or k not in SPEC_FLAGS}
        if json.dumps(ov, sort_keys=True) not in seen:
            seen.add(json.dumps(ov, sort_keys=True))
            configs.append((label_for(ov), ov))
    if refused:
        print(f"-- {refused} combination(s) left out: LoopCD runs only with --spec off (the server refuses a drafter beside it)")

    # correctness needs every config's plain twin: add the missing ones (marked with an -off suffix
    # when the twin is not itself part of the grid).
    have = {json.dumps(ov, sort_keys=True) for _, ov in configs}
    for label, ov in list(configs):
        twin = spec_flags_off(ov)
        if json.dumps(twin, sort_keys=True) not in have:
            configs.append((label_for(twin), twin))
            have.add(json.dumps(twin, sort_keys=True))
    # baseline first, then the references: an interrupted campaign can still verify what it measured
    configs.sort(key=lambda c: (c[0] != "baseline", c[1].get("--spec") != "off"))
    return configs


def command_for(args, overrides: dict) -> list[str]:
    """Compose a managed Limbo launch without duplicating flags."""
    opts = {"--ctx": str(args.ctx), "--slots": str(args.slots)}
    if args.server.endswith("limbo_serve_gpu"):
        opts["--min-free-gb"] = str(args.min_free_gb)
        opts["--vram-reserve-mib"] = str(args.vram_reserve_mib)
        opts["--threads"] = str(getattr(args, "threads", max(1, (os.cpu_count() or 2) - 2)))
        opts["--max-ctx"] = str(max(int(args.ctx), int(getattr(args, "max_ctx", 262144))))
        # Runtime sampling default is retained in winner.sh. Autotune probes
        # explicitly send bench_temperature (normally zero) through the API.
        opts["--temperature"] = str(getattr(args, "temperature", 0.0))
    opts.update(overrides)

    if args.server.endswith("limbo_serve_gpu"):
        corpus = getattr(args, "corpus", "")
        mode = overrides.get("--spec")
        arch = getattr(args, "_autotune_arch", "")
        draft_model = overrides.get("--draft-model")
        if mode is None:
            mode = {"qwen4exp": "dflash", "inkling2_loop": "dspark"}.get(arch, "auto")
        if arch == "qwen4exp" and mode == "auto" and draft_model != "none":
            mode = "dflash"
        elif arch == "inkling2_loop" and mode == "auto":
            mode = "dspark"
        if corpus and mode in ("auto", "ngram", "dflash"):
            opts["--suffix-corpus"] = corpus
        elif "--suffix-corpus" not in overrides:
            opts.pop("--suffix-corpus", None)

    # Prefer the exact locally resolved GGUF when autotune found one; otherwise
    # preserve the HF identifier so Limbo's own resolver handles the model.
    resolved = getattr(args, "model_path", None)
    source = resolved or str(args.model)
    model_path = Path(os.path.expanduser(source))
    if model_path.is_file() and model_path.suffix.lower() == ".gguf":
        model_flag, model_value = "-m", str(model_path.resolve())
    else:
        model_flag, model_value = "-hf", str(args.model)

    tokens = [args.server, model_flag, model_value, "-v", "-vv", "--vvv",
              "--host", "127.0.0.1", "--port", str(args.port), "--no-introlevel"]
    for key, value in opts.items():
        tokens += [key, str(value)]
    if args.api_key:
        tokens += ["--api-key", args.api_key]
    return tokens

def shown(tokens: list[str]) -> str:
    """The command line for humans and result files: never with the API key in it."""
    return " ".join('"$LIMBO_API_KEY"' if i and tokens[i - 1] == "--api-key" else shlex.quote(t)
                    for i, t in enumerate(tokens))


def safe_name(name: str) -> str:
    s = re.sub(r"[^A-Za-z0-9._=-]+", "_", name)
    return s if len(s) <= 180 else s[:160] + "-" + hashlib.sha256(name.encode()).hexdigest()[:12]


# --------------------------------------------------------------------------- #
# measurement, summarising and the correctness engine
# --------------------------------------------------------------------------- #


def summarise(results: list[dict], pre: dict | None = None) -> dict:
    def col(key):
        return [r[key] for r in results if r.get(key) is not None]
    ev, cl = col("eval_tps"), col("client_tps")
    texts = [r["text"] for r in results if r.get("text") is not None]
    seen = texts + ([pre["text"]] if pre and pre.get("text") is not None else [])   # cached vs uncached too
    probe = pre or (results[0] if results else {}) or {}
    return {
        "n_runs": len(results),
        "depth": probe.get("prompt_tokens"),
        "prefill_tps": probe.get("prompt_tps"),
        "ttft_uncached": pre.get("ttft") if pre else None,
        "ttft_med": med(col("ttft")),
        "eval_tps_mean": avg(ev),
        "eval_tps_med": med(ev),
        "eval_tps_min": min(ev) if ev else None,
        "eval_tps_max": max(ev) if ev else None,
        "eval_tps_std": round(stdev(ev), 3) if ev else None,
        "client_tps_mean": avg(cl),
        "client_tps_med": med(cl),
        "client_tps_min": min(cl) if cl else None,
        "client_tps_max": max(cl) if cl else None,
        "prompt_tps_mean": avg(col("prompt_tps")),
        "cached_max": max(col("cached"), default=None),
        "out_tokens_med": med(col("output_tokens")),
        "stable": len(set(seen)) == 1 if len(seen) > 1 else None,
        "text_sha": hashlib.sha256(texts[0].encode()).hexdigest()[:16] if texts else None,
    }


def is_reference(r: dict) -> bool:
    return r.get("overrides", {}).get("--spec") == "off"


def correctness_pass(rows: list[dict]) -> None:
    """Set `correct` on every row: same family (numerics), compared to the family's first usable --spec off
    row, through the recorded text hashes so the verdict is derivable from the artifact alone."""
    by_family: dict[tuple, dict] = {}
    for r in rows:
        r["correct"] = None            # recomputed every time; None = nothing to compare against
        if is_reference(r) and r.get("status") == "ok" and r.get("stable") is not False and r.get("text_sha"):
            by_family.setdefault((r["profile"],) + family_key(r.get("overrides", {})), r)
    for r in rows:
        twin = by_family.get((r["profile"],) + family_key(r.get("overrides", {})))
        if twin is not None and r is not twin and r.get("text_sha"):
            r["correct"] = r["text_sha"] == twin["text_sha"]


def passes(r: dict) -> bool:
    """Rankable: completed, stable and VERIFIED. No proof of divergence is not proof of correctness."""
    if r.get("status") != "ok" or r.get("stable") is False or r.get("correct") is False:
        return False
    return is_reference(r) or r.get("label") == "attached" or r.get("correct") is True


def load_profiles(which: str) -> dict[str, str]:
    wanted = ["tools", "code", "prose", "long", "hi"] if which == "all" else which.split(",")
    out = {}
    for name in wanted:
        p = PROMPTS / f"{name}.txt"
        if not p.exists():
            sys.exit(f"no such profile prompt: {p}")
        out[name] = p.read_text()
    return out


def write_results(outdir: Path, header: dict, rows: list[dict]) -> None:
    header = dict(header, finished=time.strftime("%Y-%m-%d %H:%M:%S"), n_rows=len(rows))
    tmp = outdir / "results.json.tmp"        # atomic: a kill mid-write must not cost the campaign
    tmp.write_text(json.dumps({"header": header, "rows": rows}, indent=1))
    os.replace(tmp, outdir / "results.json")
    if rows:
        keys = sorted({k for r in rows for k in r})
        with open(outdir / "results.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            for r in rows:
                w.writerow({k: json.dumps(v) if isinstance(v, (dict, list)) else v
                            for k, v in r.items()})


# --------------------------------------------------------------------------- #
# the campaign
# --------------------------------------------------------------------------- #


# Set when the sweep stops early; the --full-sweep driver reads it to decide whether another pass with
# a longer boot timeout could learn anything.
_SWEEP = {"aborted": None, "interrupted": False}
# a resumed campaign may only reuse rows measured under identical conditions
RESUME_KEYS = ("model", "server", "max_tokens", "temperature", "runs", "warmup", "ctx", "prompt_tokens",
               "slots", "corpus", "vram_reserve_mib", "min_free_gb", "hash_format")


def same_failure(rows: list[dict], every: int = 3) -> bool:
    """True when the last `every` rows failed with one and the same error and none of them timed out.

    A sweep varies flags to find a configuration the card likes. When the server dies the same way
    every time, the death is a property of the model and the card, not of the flags being varied: the
    remaining configs would each spend a boot to learn what the first few already taught. Stop, and say
    what was learned — a sweep that cannot measure one configuration cannot measure 767 more."""
    if len(rows) < every or any(r.get("status") == "ok" for r in rows):
        return False   # something ran: the failures belong to the flags, not to model + card
    errs = {str(r.get("error") or r.get("status") or "?") for r in rows[-every:]}
    if len(errs) != 1:
        return False
    e = errs.pop()
    if "deadline" in e or "timeout" in e.lower() or "timed out" in e.lower():
        return False   # slow, not broken: a longer timeout really might be the answer
    if e == "no-health":
        # The server is alive but silent within the boot timeout: that is a slow boot, and the
        # adaptive-timeout pass (60s -> 120s -> 300s) is its remedy, not a stop. CPU-hybrid models
        # boot past 60s and must get their longer passes.
        return False
    _SWEEP["aborted"] = e
    print(f"\n-- the last {every} configurations failed identically; stopping the sweep instead of "
          f"spending a boot on each of the rest:")
    print(f"   {e}")
    return True


def run_campaign(args, outdir: Path, header: dict) -> list[dict]:
    base = f"http://127.0.0.1:{args.port}"
    prompts = load_profiles(args.profile)
    configs = compose_configs(args)
    rows: list[dict] = []

    if args.resume and (outdir / "results.json").exists():
        data = json.loads((outdir / "results.json").read_text())
        was, old = data.get("header", {}), data.get("rows", [])
        diff = [k for k in RESUME_KEYS if was.get(k) != header.get(k)]
        diff += [n for n, p in header["profiles"].items()
                 if n in was.get("profiles", {}) and was["profiles"][n]["sha256"] != p["sha256"]]
        if diff:
            sys.exit(f"--resume refused, these differ from the recorded campaign: {', '.join(diff)}")
        rows = [r for r in old if r.get("status") in ("ok", "prompt-too-long") and
                (r.get("n_runs") or r.get("status") == "prompt-too-long")]
        done = {(r["profile"], r["label"]) for r in rows}
        print(f"-- resume: keeping {len(rows)} finished rows")
    else:
        done = set()

    (outdir / "logs").mkdir(parents=True, exist_ok=True)
    write_results(outdir, header, rows)

    interrupted = False
    try:
        for profile, prompt in prompts.items():
            if _SWEEP["aborted"]:
                break
            print(f"\n=== profile {profile} ({len(prompt)} chars of real prompt) ===")
            for label, overrides in configs:
                if _SWEEP["aborted"]:
                    break
                if (profile, label) in done:
                    print(f"\n-- {profile}__{label}: already recorded, skipped")
                    continue
                name = f"{profile}__{label}"
                c = str(overrides.get("--ctx", args.ctx))
                eff_ctx = int(c) if c.isdigit() else args.ctx
                headroom = args.max_tokens + 1024
                target = min(args.prompt_tokens or (eff_ctx - headroom), max(eff_ctx - headroom, 0))
                print(f"\n-- {name}  (prompt filled to ~{target} tokens)")
                too_big = prompt_fits(prompts[profile], args.model, target)
                if too_big:
                    row = {"label": label, "profile": profile, "overrides": overrides,
                           "command": "(not launched)", "status": "prompt-too-long", "oom": False,
                           "base_tokens": too_big, "target_tokens": target}
                    print(f"    the base prompt is {too_big} tokens, over the {target}-token target: "
                          f"recorded without booting a server")
                    rows.append(row)
                    write_results(outdir, header, rows)
                    continue
                prompt = fill_prompt(prompts[profile], args.model, target)
                kill_stale_on_port(args.port)
                logfile = outdir / "logs" / f"{safe_name(name)}.log"
                tokens = command_for(args, overrides)
                print("    " + shown(tokens))
                vram_before, vram_free = gpu_mem_used_mib(), gpu_mem_free_mib()
                # The log is appended to by every config of the campaign; remember where this one starts
                # so a failure can quote what THIS server said and not the config before it.
                log_off = logfile.stat().st_size if logfile.exists() else 0
                t0 = time.time()
                proc = start_server(tokens, logfile)
                _PROC["proc"] = proc
                row = {"label": label, "profile": profile, "overrides": overrides,
                       "command": shown(tokens), "status": "ok",
                       "oom": False, "vram_used_mib": None, "load_s": None,
                       # The pool sizing is sensitive to ~100 MiB of desktop VRAM jitter (a full-256k
                       # pool has been seen fit and not fit at the same flags): record what the row
                       # had to work with, so a marginal fit is explainable from results.json alone.
                       "vram_free_at_boot_mib": vram_free}
                if not wait_ready(base, proc, args.boot_timeout):
                    rc = proc.poll()
                    log = logfile.read_bytes()[log_off:].decode(errors="replace")[-2000:]
                    row["status"] = "died" if rc is not None else "no-health"
                    row["oom"] = bool(re.search(r"out of (device )?memory|cudaMalloc", log, re.I))
                    if rc == 3:
                        row["status"] = "refused"
                    last_line = next((ln.strip() for ln in reversed(log.splitlines()) if ln.strip()), "")
                    row["error"] = f"{row['status']} rc={rc} oom={row['oom']}: {last_line[:160]}"
                    print(f"    server did not come up (rc={rc}, oom={row['oom']}) — recorded")
                    stop_server(proc)
                    rows.append(row)
                    write_results(outdir, header, rows)
                    # A boot failure that repeats identically is a property of the model and the card,
                    # not of the flags being varied: stop instead of spending 765 more boots to learn
                    # what the first few already taught. ("died" and "refused" qualify; "no-health"
                    # is exempt above — a slow boot earns its longer timeout passes.)
                    if same_failure(rows):
                        break
                    continue
                row["load_s"] = round(time.time() - t0, 2)
                after = gpu_mem_used_mib()
                row["vram_used_mib"] = (after - vram_before) if (
                    after is not None and vram_before is not None) else None

                results = []
                pre = None
                try:
                    pre = completion(base, prompt, args.max_tokens, args.temperature, args.request_timeout,
                                     proc=proc, logfile=logfile, log_off=log_off,
                                     api_key=args.api_key)
                    print(f"    [probe] depth={pre['prompt_tokens']} "
                          f"prefill={fmt(pre['prompt_tps'])} tok/s "
                          f"ttft_uncached={fmt(pre['ttft'])}s")
                except Exception as e:
                    print(f"    [probe] ERROR: {e}")
                    row["status"] = "error"
                    row["error"] = str(e)
                    stop_server(proc)
                    rows.append(row)
                    write_results(outdir, header, rows)
                    if same_failure(rows):
                        break
                    continue
                for i in range(args.warmup):
                    try:
                        completion(base, prompt, args.max_tokens, args.temperature,
                                   args.request_timeout, proc=proc, logfile=logfile, log_off=log_off,
                                     api_key=args.api_key)
                    except Exception as e:
                        print(f"[warmup {i+1}] ERROR: {e}")
                for i in range(args.runs):
                    try:
                        r = completion(base, prompt, args.max_tokens, args.temperature,
                                   args.request_timeout, proc=proc, logfile=logfile, log_off=log_off,
                                     api_key=args.api_key)
                    except Exception as e:
                        print(f"[run {i+1}] ERROR: {e}")
                        row["status"] = "error"
                        row["error"] = str(e)
                        break
                    results.append(r)
                    print(f"    [run {i+1}/{args.runs}] ttft={fmt(r['ttft'])} "
                          f"out={r['output_tokens']} client={fmt(r['client_tps'])} "
                          f"eval={fmt(r['eval_tps'])} cached={r['cached']}")

                row.update(summarise(results, pre))
                stop_server(proc)
                rows.append(row)
                write_results(outdir, header, rows)
    except KeyboardInterrupt:
        interrupted = _SWEEP["interrupted"] = True
        stop_server(_PROC["proc"])
        print("\n-- interrupted: stopping the server, keeping every recorded row")

    correctness_pass(rows)
    write_results(outdir, header, rows)
    if interrupted:
        print("-- partial campaign; run again with --resume to finish it")
    return rows


# --------------------------------------------------------------------------- #
# report: rank, disclose, and print the winning command verbatim
# --------------------------------------------------------------------------- #


OBJECTIVE_KEY = {"eval_tps": "eval_tps_mean", "client_tps": "client_tps_mean",
                 "ttft": "ttft_med", "prompt_tps": "prefill_tps"}   # prefill = the uncached probe


def emit_profile(row: dict, args, outdir: Path, arch: str, n_embd: int, n_vocab: int) -> Path | None:
    """Write the winning config as a settled profile (src/profile.cpp loads it at boot, keyed by the
    model's arch+geometry). The profile carries only the profile-able flags the winner set; --ctx is
    written as `max` so the context autofits to the card. Returns the path, or None when there is
    nothing to settle (no profile-able flag in the winner)."""
    ov = row.get("overrides", {})
    body = [f"# settled profile — {row.get('label', '?')} ({args.objective} winner, "
            f"{time.strftime('%Y-%m-%d')})",
            f"# machine: {header_machine(args)}",
            "arch       = " + arch,
            f"n_embd     = {n_embd}",
            f"n_vocab    = {n_vocab}",
            "ctx        = max"]
    for flag, key in PROFILE_KEYS.items():
        if flag == "--ctx":
            continue  # always `max`: autofit to the card
        if flag in ov:
            body.append(f"{key:<10} = {ov[flag]}")
    if len(body) <= 6:
        return None  # only the key + ctx: nothing was settled, no point writing a profile
    name = f"{arch}-{n_embd}-{n_vocab}.conf"
    path = outdir / name        # one file per model: never overwrite another model's profile
    path.write_text("\n".join(body) + "\n")
    return path


def header_machine(args) -> str:
    m = getattr(args, "machine", None) or {}
    return " ".join(f"{m.get('gpu') or '?'} · {m.get('cpu') or '?'}".split())   # multi-GPU: one comment line


def profile_dir() -> Path:
    """The directory the serve reads settled profiles from (src/profile.cpp): $LIMBO_PROFILE_DIR when
    set, else ~/.config/limbo/profiles. --install-profile copies the winner here."""
    env = os.environ.get("LIMBO_PROFILE_DIR", "").strip()
    if env:
        return Path(env).expanduser()
    return Path.home() / ".config" / "limbo" / "profiles"


def gguf_geometry(model: str) -> tuple[str, int, int]:
    """(arch, n_embd, n_vocab) of a GGUF — the same key the profile and the zoo use. Read by the C++
    gguf_info tool (the engine's own parser), never by hand in Python: the model is not unpacked here,
    only its header metadata is asked for. Returns ("", 0, 0) when the tool or the file is unavailable
    (the caller then warns and leaves the profile unkeyed)."""
    tool = REPO / "build" / "bin" / "tools" / "gguf_info"
    if not tool.exists() or not model:
        return ("", 0, 0)
    try:
        out = subprocess.run([str(tool), model], capture_output=True, text=True, timeout=120).stdout
    except Exception:
        return ("", 0, 0)
    kv: dict[str, str] = {}
    for line in out.splitlines():
        if "=" not in line:
            continue
        k, _, v = line.partition("=")
        kv[k.strip()] = v.strip()
    arch = kv.get("general.architecture", "").strip('"')
    n_embd = 0
    if arch:
        try:
            n_embd = int(kv.get(f"{arch}.embedding_length", "0"))
        except ValueError:
            n_embd = 0
    n_vocab = 0
    # tokenizer.ggml.tokens prints as: array[string] x 248320  first: "!", """
    toks = kv.get("tokenizer.ggml.tokens", "")
    if " x " in toks:
        num = toks.split(" x ", 1)[1].split()[0]
        if num.isdigit():
            n_vocab = int(num)
    return (arch, n_embd, n_vocab)


def emit_profile_for_winner(rows: list[dict], args, outdir: Path, header: dict) -> None:
    """Pick one config for the model and write it as a settled profile. It must pass every gate on every
    profile and failed none; profiles are compared as ratios to each profile's best, not as raw tok/s."""
    key, low = OBJECTIVE_KEY[args.objective], args.objective == "ttft"
    tainted = {r["label"] for r in rows if r.get("correct") is False or r.get("stable") is False}
    table: dict[str, dict] = {}
    for r in rows:
        if passes(r) and r.get(key) and r["label"] not in tainted:
            table.setdefault(r["label"], {})[r["profile"]] = r
    names = {p for d in table.values() for p in d}
    best = {p: (min if low else max)(d[p][key] for d in table.values() if p in d) for p in names}
    score = {label: statistics.geometric_mean(best[p] / d[p][key] if low else d[p][key] / best[p] for p in names)
             for label, d in table.items() if set(d) == names}
    if not score:
        print("-- emit-profile: no correct, stable winner to settle")
        return
    w = dict(next(iter(table[max(score, key=score.get)].values())))
    ov = dict(w.get("overrides", {}))
    # what the winner was measured with but came from the command line, not the sweep
    if header.get("corpus") and ov.get("--spec") != "off":
        ov.setdefault("--suffix-corpus", os.path.abspath(header["corpus"]))
    if header.get("vram_reserve_mib", 142) != 142:
        ov.setdefault("--vram-reserve-mib", header["vram_reserve_mib"])
    if header.get("slots", 1) != 1:
        ov.setdefault("--slots", header["slots"])
    w["overrides"] = ov
    lost = [f for f in ov if f not in PROFILE_KEYS]
    if lost:
        print(f"-- emit-profile: WARNING, the winner also used {' '.join(lost)}, which a profile cannot carry")
    args.machine = header.get("machine")
    model = args.model or ""
    arch, n_embd, n_vocab = gguf_geometry(model) if model.endswith(".gguf") else ("", 0, 0)
    if not (arch and n_embd and n_vocab):
        print("-- emit-profile: cannot key the profile — the model's arch/geometry is unknown.")
        print("   In managed mode pass --model <file.gguf> and build the C++ reader:")
        print("     make build/bin/tools/gguf_info")
        print("   (or add arch/n_embd/n_vocab to the profile by hand; the serve matches on them.)")
        return
    path = emit_profile(w, args, outdir, arch, n_embd, n_vocab)
    if path is None:
        print("-- emit-profile: the winner set no profile-able flag; nothing to settle")
    else:
        print(f"-- emit-profile: settled profile written to {path}")
        if getattr(args, "install_profile", False):
            # --install-profile: copy the winner straight into the profile dir the serve reads, so the
            # very next `limbo -hf <model>` loads it (this is how the serve's introlevel path settles a
            # profile and reloads it in one boot).
            import shutil
            pdir = profile_dir()
            pdir.mkdir(parents=True, exist_ok=True)
            dest = pdir / path.name
            shutil.copyfile(path, dest)
            print(f"-- emit-profile: installed into the profile dir at {dest}")
        else:
            print(f"   (install it: mkdir -p {profile_dir()} && cp {path} "
                  f"{profile_dir() / path.name})")


def report(rows: list[dict], args, outdir: Path, header: dict) -> None:
    key = OBJECTIVE_KEY[args.objective]
    correctness_pass(rows)      # --report-only on a killed campaign must not skip the gate
    lines = [f"# specbench fittings — {time.strftime('%Y-%m-%d')}", ""]
    m = header.get("machine", {})
    lines += [f"machine: {m.get('gpu')} · {m.get('cpu')} · {m.get('ram')} · {m.get('kernel')}",
              f"model: {header.get('model')} · repo {m.get('repo_head')} · "
              f"objective: {args.objective} · {header.get('runs', args.runs)} runs x "
              f"{header.get('max_tokens', args.max_tokens)} tokens",
              "", "Correctness: every speculative config must match its plain twin's greedy text; "
              "stability: all runs of a config must agree. Failed rows leave the ranking and lead "
              "the report. One campaign is one sample: treat gaps inside the run spread as ties.", ""]
    for profile in sorted({r["profile"] for r in rows}):
        pr = [r for r in rows if r["profile"] == profile]
        bad = [r for r in pr if r.get("correct") is False or r.get("stable") is False]
        good = [r for r in pr if passes(r)]
        sign = 1 if args.objective == "ttft" else -1
        good.sort(key=lambda r: (r.get(key) is None, sign * (r.get(key) or 0)))     # unmeasured last
        lines.append(f"## profile {profile}")
        if bad:
            lines.append("**Excluded (failed the gates):**")
            for r in bad:
                why = []
                if r.get("correct") is False:
                    why.append("greedy text diverged from its plain twin")
                if r.get("stable") is False:
                    why.append("runs disagree with each other")
                lines.append(f"- `{r['label']}`: {'; '.join(why)}")
            lines.append("")
        if not good:
            lines.append("no configuration completed.\n")
        else:
            lines.append("| rank | config | objective | depth | prefill tok/s | eval tok/s (min-max) | "
                         "client | ttft | out | kv/planes/spec | correct | stable |")
            lines.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
            for i, r in enumerate(good, 1):
                o = r.get("overrides", {})
                knob = f"{o.get('--kv', 'auto')}/{o.get('--prefill-planes', '2')}/{o.get('--spec', 'auto')}"
                spread = (f"{fmt(r.get('eval_tps_min'))}-{fmt(r.get('eval_tps_max'))}"
                          if r.get("eval_tps_min") is not None else "-")
                corr = r.get("correct")
                lines.append(f"| {i} | `{r['label']}` | {fmt(r.get(key))} "
                             f"| {r.get('depth') or '-'} | {fmt(r.get('prefill_tps'))} | {spread} "
                             f"| {fmt(r.get('client_tps_mean'))} | {fmt(r.get('ttft_med'))} "
                             f"| {r.get('out_tokens_med')} | {knob} "
                             f"| {'-' if corr is None else corr} | {r.get('stable')} |")
        w = good[0] if good and good[0].get(key) is not None else None
        if w:
            lines += ["", f"**WINNER ({profile}):** `{w['label']}` — {fmt(w.get(key))} {args.objective}",
                      "```bash", w["command"], "```", ""]
            if args.objective == "eval_tps" and w.get("eval_tps_min") is not None:
                ties = [f"`{r['label']}`" for r in good[1:]
                        if r.get("eval_tps_max") is not None and r["eval_tps_max"] >= w["eval_tps_min"]]
                if ties:
                    lines += [f"Tied with the winner (run spreads overlap): {', '.join(ties)}", ""]
        unverified = [r for r in pr if r.get("status") == "ok" and r.get("stable") is not False
                      and r.get("correct") is None and not passes(r)]
        if unverified:
            lines += ["**Unverified, not ranked (no usable --spec off twin):** "
                      + ", ".join(f"`{r['label']}`" for r in unverified), ""]
        unmeasured = [r for r in pr if r.get("status") != "ok" and
                      not (r.get("correct") is False or r.get("stable") is False)]
        if unmeasured:
            lines.append("**Not measured (reality rows — the boundaries, kept as recorded):**")
            for r in unmeasured:
                why = r.get("status", "?")
                if why == "prompt-too-long":
                    why += (f" — the base prompt is {r.get('base_tokens')} tokens, over the "
                            f"{r.get('target_tokens')}-token target")
                elif why == "error" and r.get("error"):
                    why += f" — {str(r['error'])[:120]}"
                lines.append(f"- `{r['label']}`: {why}")
            lines.append("")
        misses = [r for r in pr if r.get("depth") and r.get("cached_max") == 0]
        if misses:
            lines.append("**Tape misses (the cache served nothing — every run re-prefilled the full "
                         "prompt; a divergence that lost the tape, worth an engine look):**")
            for r in misses:
                lines.append(f"- `{r['label']}`: depth {r['depth']}, cached 0 of it, "
                             f"ttft_uncached {fmt(r.get('ttft_uncached'))}s")
            lines.append("")
    text = "\n".join(lines)
    print("\n" + text)
    (outdir / "fittings.md").write_text(text + "\n")
    if getattr(args, "emit_profile", False) and not _SWEEP["interrupted"]:
        emit_profile_for_winner(rows, args, outdir, header)


# --------------------------------------------------------------------------- #
# the harness's own gate
# --------------------------------------------------------------------------- #


def self_test() -> int:
    """Exercise planning, correctness, stability and reporting on synthetic rows. Every check must
    be able to fail: the mutations at the end prove the gate is not decorative."""
    fails = 0
    import contextlib
    import io

    def check(ok, what):
        nonlocal fails
        print(("ok   " if ok else "FAIL ") + what)
        fails += 0 if ok else 1

    class A:
        sweep = ["kv=f16,q8", "spec=off,auto"]
        sweep_file = None
        sweep_limbo = False
    configs = compose_configs(A())
    check(len(configs) == 6, "grid: 2x2 plus the baseline, plus the baseline's missing plain twin")
    twin_missing = [c for c in configs if c[1].get("--spec") == "off"]
    check(len(twin_missing) == 3, "grid: a --spec off row exists for every numerics family")

    class Args:
        server = DEFAULT_SERVER
        model = "m.gguf"
        port = 8090
        ctx = 65536
        slots = 1
        min_free_gb = 0.0
        vram_reserve_mib = 142
        api_key = ""
    cmd = command_for(Args(), {"--ctx": "262144", "--kv": "q4"})
    check(cmd.count("--ctx") == 1 and "262144" in cmd and "65536" not in cmd,
          "command: a swept flag replaces the default exactly once")
    check(cmd.count("--kv") == 1 and "q4" in cmd, "command: swept values ride along")

    class L:
        sweep = ["spec=off,auto", "loopcd-omega=0,0.3"]
        sweep_file = None
        sweep_limbo = False
    with contextlib.redirect_stdout(io.StringIO()):
        guided = compose_configs(L())
    ovs = [ov for _, ov in guided]
    check({"--spec": "off", "--loopcd-omega": "0.3"} in ovs and
          not any(o.get("--spec") == "auto" and "--loopcd-omega" in o for o in ovs),
          "loopcd: a guided config runs with speculation off, never beside a drafter")
    check(not any(o.get("--loopcd-omega") == "0" for o in ovs) and len(ovs) == 4,
          "loopcd: omega 0 is the unguided engine, not a second config")
    L.sweep = ["loopcd-omega=0.3"]
    ovs = [ov for _, ov in compose_configs(L())]
    check({"--loopcd-omega": "0.3", "--spec": "off"} in ovs, "loopcd: --spec off is added when it is not swept")
    check(family_key({"--spec": "off", "--loopcd-omega": "0.3"}) != family_key({"--spec": "off"}),
          "loopcd: a guided text is never judged against the unguided twin")

    filled = fill_prompt("word " * 100, None, 500)   # no tokenizer: the documented estimate path
    check(len(filled) > 400, "fill: the estimate path reaches the requested scale")
    check(fill_prompt("word " * 100, None, 0) == "word " * 100, "fill: target 0 keeps the prompt as is")

    # the hard-limit invariants, on a stub counter: one prompt unit = 100 tokens
    stub = lambda model, text: 100 * (text.count("BASE") or 1) + 9 * text.count("\n\n")
    check(prompt_fits("BASE", None, 50, counter=stub) == 100,
          "fit: a base prompt over the target is reported before any boot")
    check(prompt_fits("BASE", None, 250, counter=stub) is None, "fit: a base prompt that fits passes")
    check(fill_prompt("BASE", None, 150, counter=stub).count("BASE") == 1,
          "fill: a single repeat is the floor — never a partial prompt, never an overshoot")
    check(stub(None, fill_prompt("BASE", None, 300, counter=stub)) <= 300, "fill: separators never push past the limit")
    grown = fill_prompt("BASE", None, 350, counter=stub)
    check(stub(None, grown) <= 350, "fill: growing whole repeats never exceeds the hard target")

    rows = []
    for label, ov in configs:
        rows.append({"profile": "tools", "label": label, "overrides": ov, "status": "ok",
                     "n_runs": 2, "eval_tps_mean": 100.0, "client_tps_mean": 90.0,
                     "ttft_med": 0.05, "out_tokens_med": 64, "text_sha": "A" if ov.get("--kv") == "f16" else "B",
                     "stable": True, "command": "cmd"})
    correctness_pass(rows)
    check(all(r["correct"] in (True, None) for r in rows), "correctness: identical family texts pass")

    # mutation 1: a speculative row's text drifts -> it must be excluded and lead the report
    mut = json.loads(json.dumps(rows))
    for r in mut:
        if r["label"] == "kv=f16-spec=auto":
            r["text_sha"] = "X"
    correctness_pass(mut)
    check(next(r for r in mut if r["label"] == "kv=f16-spec=auto")["correct"] is False,
          "mutation: a drifted twin is caught")
    # mutation 2: runs disagree -> unstable rows leave the ranking
    for r in mut:
        if r["label"] == "kv=q8-spec=auto":
            r["stable"] = False
        if r["label"] in ("kv=f16-spec=auto", "kv=q8-spec=auto"):
            r["eval_tps_mean"] = 999.0          # would rank first if the gate leaked
    class B:
        objective = "eval_tps"
        runs = 2
        max_tokens = 64
    buf = io.StringIO()
    out = Path(tempfile.mkdtemp())
    with contextlib.redirect_stdout(buf):
        report(mut, B(), out, {"machine": {"gpu": "test"}, "model": "test"})
    text = (out / "fittings.md").read_text()
    check("Excluded (failed the gates)" in text and "kv=f16-spec=auto" in text.split("## profile")[1],
          "report: the failed twin leads the report")
    table = [l for l in text.splitlines() if re.match(r"\| \d", l)]
    check(table and not any("`kv=f16-spec=auto`" in l or "`kv=q8-spec=auto`" in l for l in table),
          "report: unstable and diverged rows are not rankable")
    check("WINNER" in text and "```bash" in text, "report: the winning command is printed verbatim")

    # the reality rows must stay in the report: a boundary is a result, not a gap
    for r in mut:
        if r["label"] == "kv=q8-spec=off":
            r.update({"status": "prompt-too-long", "base_tokens": 4977, "target_tokens": 2560})
        if r["label"] == "spec=off":
            r.update({"status": "refused"})
    with contextlib.redirect_stdout(buf):
        report(mut, B(), out, {"machine": {"gpu": "test"}, "model": "test"})
    text = (out / "fittings.md").read_text()
    check("Not measured (reality rows" in text and "prompt-too-long" in text and "4977" in text,
          "report: reality rows stay in the table with their numbers")
    check("`spec=off`: refused" in text, "report: the refused boundary is listed")
    check("Unverified, not ranked" in text, "report: a row without a twin is not ranked")
    for r in mut:
        if r["label"] == "kv=f16-spec=off":
            r.update({"status": "ok", "correct": True, "stable": True, "depth": 258813,
                      "cached_max": 0, "ttft_uncached": 506.3})
    with contextlib.redirect_stdout(buf):
        report(mut, B(), out, {"machine": {"gpu": "test"}, "model": "test"})
    text = (out / "fittings.md").read_text()
    check("Tape misses" in text and "cached 0 of it" in text,
          "report: a tape miss (every run re-prefilled) is disclosed")
    import shutil
    shutil.rmtree(out)
    sys.path.insert(0, str(HERE))
    import autotune
    fails += autotune.self_test(sys.modules[__name__])
    print(f"self-test: {'FAIL' if fails else 'all green'}")
    return 1 if fails else 0


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #


def build_argparser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="limbo fitting harness (see bench/specbench/README.md)")
    ap.add_argument("--url", default=None, help="ATTACHED mode: server to hit")
    ap.add_argument("--launch", action="store_true", help="MANAGED mode: start/stop the server per config")
    ap.add_argument("--server", default=DEFAULT_SERVER, help="the server binary (managed mode)")
    ap.add_argument("--model", help="the GGUF (managed mode)")
    ap.add_argument("--out", help="results directory (default bench/specbench/results/<stamp>)")
    ap.add_argument("--profile", default=None, help="prompt set: tools, code, prose, long, hi, all")
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--prompt-tokens", type=int, default=0,
                    help="fill the real prompt to N tokens (0: fill the window — ctx minus the "
                         "generation headroom); the exact depth reached is recorded per row")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--ctx", type=int, default=65536)
    ap.add_argument("--port", type=int, default=8090)
    ap.add_argument("--slots", type=int, default=1)
    ap.add_argument("--min-free-gb", type=float, default=0.0)
    ap.add_argument("--vram-reserve-mib", type=int, default=142)
    ap.add_argument("--api-key", default="")
    ap.add_argument("--corpus", default="",
                    help="the suffix corpus for the wide speculation path (--suffix-corpus); when set, "
                         "--sweep-limbo adds the wide-horizon dimension and every config gets the tape")
    ap.add_argument("--request-timeout", type=float, default=600.0,
                    help="per completion, seconds (a hung request becomes a recorded error)")
    ap.add_argument("--boot-timeout", type=float, default=180.0,
                    help="seconds to wait for /health after a launch")
    ap.add_argument("--sweep", action="append", metavar="FLAG=v1,v2,...")
    ap.add_argument("--sweep-file", help="json grid {flag: [values]}")
    ap.add_argument("--sweep-limbo", action="store_true",
                    help="the full practical grid: kv x spec x prefill-planes")
    ap.add_argument("--objective", default=None,
                    choices=["eval_tps", "client_tps", "ttft", "prompt_tps"])
    ap.add_argument("--resume", action="store_true",
                    help="continue an interrupted campaign: keep finished rows, re-run the rest")
    ap.add_argument("--report-only", action="store_true",
                    help="re-render fittings.md from an existing results.json without running")
    ap.add_argument("--dry-run", action="store_true", help="print the plan and exit")
    ap.add_argument("--self-test", action="store_true", help="run the harness's own gate and exit")
    ap.add_argument("--emit-profile", action="store_true",
                    help="write the winning config as a settled profile (src/profile.cpp loads it at "
                         "boot, keyed by the model's arch+geometry; --ctx is written as `max` so the "
                         "context autofits to the card)")
    ap.add_argument("--install-profile", action="store_true",
                    help="with --emit-profile: copy the winner straight into the profile dir the serve "
                         "reads ($LIMBO_PROFILE_DIR or ~/.config/limbo/profiles), so the next boot "
                         "loads it without a manual cp (the serve's introlevel path uses this)")
    ap.add_argument("--quick", action="store_true",
                    help="a small first-settle sweep: kv=auto,f16 x spec=off,auto x prefill-planes=2,3, "
                         "1 run, 128 tokens (the serve's introlevel path uses this to settle a profile "
                         "fast; a full --sweep-limbo campaign is the thorough re-tune)")
    ap.add_argument("--full-sweep", action="store_true",
                    help="kv x spec x prefill-planes x slots x checkpoints (768 configs), 1 run, 128 tokens, "
                         "boot timeout at least 300s; other knobs need an explicit --sweep")
    tune = ap.add_argument_group("autotune (the default when only --model is given)")
    tune.add_argument("--budget-minutes", type=float, default=15.0,
                      help="wall-clock budget; autotune is hard-capped at 15 minutes (0 uses 15 minutes)")
    tune.add_argument("--min-kv", default="f16", choices=["f16", "q8", "q4"],
                      help="lowest KV precision the winner may use")
    tune.add_argument("--turn", default="2048:512", help="NEW_INPUT:OUTPUT tokens of the turn being minimised")
    tune.add_argument("--knob", action="append", metavar="NAME=v1,v2", help="add or override a searched knob")
    tune.add_argument("--draft-model", default="", help="draft GGUF(s) to try, comma separated")
    tune.add_argument("--filler", default="", help="directory of text used as prompt context (default: the repo)")
    tune.add_argument("--power-max", action="store_true", help="raise the GPU power limit to its maximum")
    tune.add_argument("--no-host-tune", action="store_true", help="leave governor / persistence / power alone")
    tune.add_argument("--fresh", action="store_true", help="forget earlier evaluations")
    ap.add_argument("--no-tune", action="store_true", help="only benchmark the server defaults")
    ap.add_argument("--autofit", action="store_true",
                    help="instant hardware probe + highest-fidelity autofit plan (no server boot)")
    ap.add_argument("--bench-temperature", type=float, default=0.0,
                    help="temperature used by autotune measurements; keep 0 for deterministic correctness gates")
    ap.add_argument("--max-ctx", type=int, default=262144,
                    help="GPU context ceiling explored by autotune")
    ap.add_argument("--threads", type=int, default=max(1, (os.cpu_count() or 2) - 2),
                    help="host threads passed to Limbo; defaults to CPU count minus two")
    return ap


def _interrupt(signum, frame):
    raise KeyboardInterrupt      # SIGTERM takes the Ctrl+C path: no orphaned server holding the VRAM


def main() -> int:
    args = build_argparser().parse_args()
    if args.self_test:
        return self_test()
    if args.autofit:
        sys.path.insert(0, str(HERE))
        import hw_autofit
        hw = hw_autofit.HardwareProfile.detect(0)
        plan = hw_autofit.build_autofit_plan(hw, model=args.model or "", target_ctx=args.max_ctx)
        print(f"HW   : {hw.gpu_name} (sm_{hw.sm}, {hw.vram_free_mib}/{hw.vram_total_mib} MiB free, smem {hw.max_smem_optin // 1024} KiB, RAM {hw.ram_avail_mib}/{hw.ram_total_mib} MiB, {hw.cpu_physical}c/{hw.cpu_logical}t, AVX2={hw.has_avx2})")
        print(f"PLAN : kv={plan.kv} planes={plan.prefill_planes} ctx={plan.ctx} slots={plan.slots} spec={plan.spec} draft_quant={plan.draft_quant}")
        print(f"CMD  : {plan.command_line(args.server, args.model or '')}")
        if plan.pruned_knobs:
            print(f"PRUNE: {', '.join(plan.pruned_knobs)}")
        for r in plan.reasons:
            print(f"WHY  : {r}")
        return 0
    signal.signal(signal.SIGTERM, _interrupt)
    if args.model and args.url is None:
        args.launch = True                      # a model and no server to attach to: we start it
    manual = (args.sweep or args.sweep_file or args.sweep_limbo or args.full_sweep or args.quick
              or args.report_only or args.no_tune)
    if args.launch and args.model and not manual:
        sys.path.insert(0, str(HERE))
        import autotune
        args.profile = args.profile or autotune.DEFAULT_PROFILES
        if (args.runs, args.warmup, args.max_tokens) != (5, 1, 512):
            print("-- note: --runs / --warmup / --max-tokens only apply to --no-tune and --sweep campaigns")
        return autotune.run(sys.modules[__name__], args)
    args.url = args.url or "http://127.0.0.1:8090"
    args.profile = args.profile or "tools"
    args.objective = args.objective or "eval_tps"
    if args.launch and not args.model:
        sys.exit("--launch needs --model")
    if not args.launch and not args.report_only and (args.sweep or args.sweep_file or args.sweep_limbo
                                                     or args.full_sweep or args.quick):
        sys.exit("--sweep / --sweep-file / --sweep-limbo / --full-sweep / --quick need --launch")
    args.emit_profile = args.emit_profile or args.install_profile
    custom = args.sweep or args.sweep_file or args.sweep_limbo
    if args.full_sweep:
        if not custom:
            args.sweep = ["kv=auto,f16,q8,q4", "spec=off,mtp,ngram,auto", "prefill-planes=1,2,3",
                          "slots=1,2,4,8", "checkpoints=0,4,8,16"]
        # wait_ready returns as soon as /health answers, so a long timeout costs fast boots nothing
        args.boot_timeout = max(args.boot_timeout, 300.0)
        args.request_timeout = max(args.request_timeout, 1200.0)    # CPU-hybrid models are slow
    elif args.quick and not custom:
        args.sweep = ["kv=auto,f16", "spec=off,auto", "prefill-planes=2,3"]
    if args.quick or args.full_sweep:
        args.runs = min(args.runs, 1)
        args.warmup = 0
        args.max_tokens = min(args.max_tokens, 128)

    prompts = load_profiles(args.profile)
    if args.dry_run:             # before anything is created or written
        configs = compose_configs(args) if args.launch else [("attached", {})]
        n_rows = len(configs) * len(prompts)
        print(f"-- dry run: {len(configs)} configs x {len(prompts)} profiles = {n_rows} rows, "
              f"~{n_rows * (args.warmup + args.runs + bool(args.launch)) * args.max_tokens} generated tokens")
        for label, _ in configs:
            print(f"   {label}")
        return 0

    stem = Path(args.model).stem if args.model else "attached"
    results_dir = HERE / "results"
    if args.out:
        outdir = Path(args.out)
    elif args.resume or args.report_only:        # the newest campaign of this model, whatever day it was
        pat = re.compile(r"\d{4}-\d\d-\d\d(-\d{6})?-" + re.escape(stem))
        prev = sorted((p for p in results_dir.glob("*/results.json") if pat.fullmatch(p.parent.name)),
                      key=lambda p: p.stat().st_mtime)
        if not prev:
            sys.exit(f"no earlier campaign for {stem} under {results_dir}; pass --out")
        outdir = prev[-1].parent
    else:
        outdir = results_dir / f"{time.strftime('%Y-%m-%d-%H%M%S')}-{stem}"
    outdir.mkdir(parents=True, exist_ok=True)

    header = {"objective": args.objective, "runs": args.runs, "warmup": args.warmup,
              "max_tokens": args.max_tokens, "temperature": args.temperature,
              "model": args.model or args.url, "server": args.server, "ctx": args.ctx,
              "prompt_tokens": args.prompt_tokens, "slots": args.slots, "corpus": args.corpus,
              "vram_reserve_mib": args.vram_reserve_mib, "min_free_gb": args.min_free_gb, "hash_format": 2,
              "machine": machine_fingerprint(), "started": time.strftime("%Y-%m-%d %H:%M:%S"),
              "profiles": {n: {"chars": len(p), "sha256": hashlib.sha256(p.encode()).hexdigest()[:16]}
                           for n, p in prompts.items()}}

    if args.report_only:
        data = json.loads((outdir / "results.json").read_text())
        report(data["rows"], args, outdir, data.get("header", header))
        print(f"\nresults: {outdir}")
        return 0

    if not args.launch:
        url = args.url.rstrip("/")
        print(f"ATTACHED against {url}")
        rows = []
        for profile, prompt in prompts.items():
            if args.prompt_tokens:
                prompt = fill_prompt(prompt, args.model, args.prompt_tokens)
            row = {"label": "attached", "profile": profile, "overrides": {}, "status": "ok",
                   "command": f"(server at {url})"}
            rs = []
            try:
                for i in range(args.warmup + args.runs):
                    r = completion(url, prompt, args.max_tokens, args.temperature, args.request_timeout,
                                   api_key=args.api_key)
                    if i >= args.warmup:
                        rs.append(r)
            except KeyboardInterrupt:
                return 130
            except Exception as e:
                row.update(status="error", error=str(e))
                print(f"  {profile}: ERROR: {e}")
            row.update(summarise(rs))
            rows.append(row)
            write_results(outdir, header, rows)
            print(f"  {profile}: eval={fmt(row['eval_tps_mean'])} "
                  f"client={fmt(row['client_tps_mean'])} ttft={fmt(row['ttft_med'])}")
    else:
        rows = run_campaign(args, outdir, header)
    report(rows, args, outdir, header)
    print(f"\nresults: {outdir}")
    if _SWEEP["interrupted"]:
        return 130
    return 0 if any(passes(r) for r in rows) else 1


if __name__ == "__main__":
    sys.exit(main())