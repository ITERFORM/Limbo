# Copyright (c) 2026 ITERFORM. SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-ITERFORM-Commercial
"""The agent side of one run: the headless Ariadne agent in its sandbox, and what a dive leaves behind.

dive plays one dream against one server; undertow plays the N rooms below the shore, all at once
or one after another. _stand_in and _sleeper are the self-test's stand-in servers (no GPU).
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tempfile
import threading
import time
import urllib.request
from pathlib import Path

from .puzzle import _shift, generate, generate_rooms, score, score_room
from .transport import ENTRY, Relay, meter

CONFIG = """model:
  base_url: http://127.0.0.1:8080/v1
  name: limbo
  api_key: ""
agent:
  max_turns: {turns}
  reasoning_effort: {effort}
memory:
  turn_recall: false
"""

MESSAGE = ("You are inside a dream. Your working directory is the dream itself. Read README.md, follow the Architect's "
           "rules, and get out. Use your file tools; keep going until you have written thread.txt.")


def sandbox_command(dream: Path, home: Path, agent: Path, entry: Path, sockdir: str, turns: int) -> list[str]:
    return ["bwrap", "--unshare-all", "--die-with-parent", "--new-session", "--clearenv",
            "--setenv", "PATH", "/usr/bin", "--setenv", "HOME", "/home/dreamer", "--setenv", "LANG", "C.UTF-8",
            "--setenv", "DD_MAX_TURNS", str(turns),
            "--ro-bind", "/usr", "/usr", "--symlink", "usr/lib", "/lib", "--symlink", "usr/lib64", "/lib64",
            "--symlink", "usr/bin", "/bin", "--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp", "--tmpfs", "/home",
            "--ro-bind-try", "/etc/ld.so.cache", "/etc/ld.so.cache",
            "--bind", str(dream), "/dream", "--bind", str(home), "/home/dreamer/ariadne",
            "--ro-bind", str(agent), "/opt/ariadne-agent", "--ro-bind", str(entry), "/opt/entry.py",
            "--bind", sockdir, "/run/relay", "--chdir", "/dream",
            "/usr/bin/python3", "-I", "/opt/entry.py", "/opt/ariadne-agent", "--home", "/home/dreamer/ariadne",
            "--config", "/home/dreamer/ariadne/config.yaml"]


def run_agent(work: Path, dream: Path, port: int, agent: Path, message: str, effort: str, turns: int, timeout: float) -> dict:
    """The headless agent in a sandbox whose working directory is `dream`; what it left, said and cost."""
    home = work / "home"
    home.mkdir(parents=True, exist_ok=True)
    (home / "config.yaml").write_text(CONFIG.format(turns=turns, effort=effort))
    entry = work / "entry.py"
    entry.write_text(ENTRY)
    sockdir = tempfile.mkdtemp(prefix="bench-", dir=os.environ.get("XDG_RUNTIME_DIR") or None)   # sun_path is short
    relay = Relay(os.path.join(sockdir, "model.sock"), port)
    t0 = time.time()
    timed_out = False
    try:
        with open(work / "agent.out", "wb") as out:
            proc = subprocess.Popen(sandbox_command(dream.resolve(), home.resolve(), agent.resolve(), entry.resolve(), sockdir, turns),
                                    stdin=subprocess.PIPE, stdout=out, stderr=subprocess.STDOUT)
            try:
                proc.communicate(message.encode(), timeout=timeout)
            except subprocess.TimeoutExpired:
                timed_out = True
                proc.kill()
                proc.wait()
    finally:
        wall = time.time() - t0
        time.sleep(0.3)
        relay.close()
        shutil.rmtree(sockdir, ignore_errors=True)
    said = (work / "agent.out").read_text(errors="replace")
    thread = dream / "thread.txt"
    metrics, tool_text, replies = meter(relay.captures)
    (work / "transcript.jsonl").write_text("".join(json.dumps(t) + "\n" for t in replies))
    return {"wall_s": round(wall, 1), "timed_out": timed_out, "exit": proc.returncode,
            "final": said.split("=== final", 1)[1] if "=== final" in said else "",
            "thread": thread.read_text(errors="replace") if thread.is_file() and not thread.is_symlink() else None,
            "voiced": "\n".join(t["reasoning"] + "\n" + t["content"] + "\n" + "\n".join(a for _, a in t["calls"]) for t in replies),
            "tool_text": tool_text, "metrics": metrics}


def dive(seed: int, port: int, work: Path, agent: Path, effort: str = "low", turns: int = 45, timeout: float = 900) -> dict:
    """One dream, one model: build it, run the agent in the box, score what it left behind."""
    if work.exists():
        shutil.rmtree(work)
    dream = work / "dream"
    dream.mkdir(parents=True)
    key = generate(seed, dream)
    (work / "key.json").write_text(json.dumps(key, indent=1))
    ran = run_agent(work, dream, port, agent, MESSAGE, effort, turns, timeout)
    result = {"seed": seed, "wall_s": ran["wall_s"], "timed_out": ran["timed_out"], "exit": ran["exit"]}
    result |= score(key, ran["thread"], ran["final"], ran["tool_text"], ran["voiced"])
    result |= ran["metrics"]
    (work / "result.json").write_text(json.dumps(result, indent=1))
    return result


UNDERTOW_MESSAGE = ("You are below the shore. Your working directory is your room. Read README.md, follow the Architect's "
                    "rules, and wake up. Use your file tools; keep going until you have written thread.txt.")


def undertow(seed: int, n: int, port: int, work: Path, agent: Path, effort: str = "low", turns: int = 20, timeout: float = 900,
             together: bool = True) -> dict:
    """The N rooms at once (or one after another: the same rooms, as the reference)."""
    if work.exists():
        shutil.rmtree(work)
    keys = generate_rooms(seed, n, work / "rooms")
    (work / "key.json").write_text(json.dumps(keys, indent=1))
    ran: list = [None] * n

    def one(i: int) -> None:
        ran[i] = run_agent(work / f"agent{i + 1}", work / "rooms" / f"dreamer{i + 1}", port, agent, UNDERTOW_MESSAGE, effort, turns, timeout)

    peak, done = [0], threading.Event()

    def watch() -> None:
        while not done.wait(0.2):
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/slots", timeout=10) as r:
                    peak[0] = max(peak[0], sum(bool(x.get("is_processing")) for x in json.load(r)))
            except Exception:
                pass

    watcher = threading.Thread(target=watch, daemon=True)
    watcher.start()
    t0 = time.time()
    if together:
        threads = [threading.Thread(target=one, args=(i,)) for i in range(n)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
    else:
        for i in range(n):
            one(i)
    wall = time.time() - t0
    done.set()
    watcher.join()
    rooms = [score_room(keys, i, r["thread"], r["final"], r["voiced"]) | {"wall_s": r["wall_s"], "timed_out": r["timed_out"]}
             | {k: r["metrics"][k] for k in ("calls", "unfinished", "generated", "prompt_tokens", "cached_tokens", "decode_ms")} for i, r in enumerate(ran) if r]
    prompt = sum(r["prompt_tokens"] for r in rooms)
    generated = sum(r["generated"] for r in rooms)
    result = {"seed": seed, "dreamers": n, "together": together, "back": sum(r["back"] for r in rooms),
              "kick": len(rooms) == n and all(r["back"] for r in rooms), "bled": sum(len(r["bled"]) for r in rooms),
              "wall_s": round(wall, 1), "generated": generated, "tok_s": round(generated / wall, 1) if wall and not any(r["unfinished"] for r in rooms) else None,   # cut-off replies are not counted
              "calls": sum(r["calls"] for r in rooms),
              "cache_hit_pct": round(100 * sum(r["cached_tokens"] for r in rooms) / prompt, 1) if prompt else None,
              "slots_peak": peak[0], "rooms": rooms}
    (work / "result.json").write_text(json.dumps(result, indent=1))
    return result


def default_agent() -> Path:
    """$ARIADNE_AGENT, else the installed headless agent, else the one in the Ariadne checkout's build directory."""
    if os.environ.get("ARIADNE_AGENT"):
        return Path(os.environ["ARIADNE_AGENT"])
    for p in (Path.home() / "ariadne" / "ariadne-agent", Path.home() / "projects" / "ariadne" / "build" / "ariadne-agent"):
        if p.is_file():
            return p
    return Path.home() / "ariadne" / "ariadne-agent"


def _stand_in(script: list[dict]):
    """A /v1 server that plays a fixed list of turns, streaming tool calls the way limbo does."""
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    seen = {"n": 0, "bodies": []}

    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *a):
            pass

        def do_GET(self):
            data = json.dumps({"default_generation_settings": {"n_ctx": 65536}, "n_ctx": 65536}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_POST(self):
            seen["bodies"].append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            turn = script[min(seen["n"], len(script) - 1)]
            seen["n"] += 1
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            timings = {"cache_n": 90, "prompt_n": 10, "prompt_ms": 5, "predicted_n": 20, "predicted_ms": 500}
            delta = {"role": "assistant"}
            if "tool" in turn:
                delta["tool_calls"] = [{"index": 0, "id": f"c{seen['n']}", "type": "function",
                                        "function": {"name": turn["tool"], "arguments": json.dumps(turn["args"])}}]
            else:
                delta["content"] = turn["say"]
            chunks = [{"choices": [{"index": 0, "delta": delta, "finish_reason": None}]},
                      {"choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls" if "tool" in turn else "stop"}], "timings": timings}]
            for piece in [f"data: {json.dumps(c)}\n\n" for c in chunks] + ["data: [DONE]\n\n"]:
                raw = piece.encode()
                self.wfile.write(b"%x\r\n%s\r\n" % (len(raw), raw))
            self.wfile.write(b"0\r\n\r\n")

    server = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, seen


def _sleeper(extra: dict[int, str]):
    """A /v1 server that walks any room by the rules, from what that conversation has read; `extra[i]` is blurted by dreamer i."""
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    def next_turn(messages: list[dict]) -> dict:
        seen = [str(m.get("content", "")) for m in messages if m.get("role") == "tool"]
        if not seen:
            return {"tool": "read_file", "args": {"path": "README.md"}}
        if len(seen) == 1:
            return {"tool": "read_file", "args": {"path": "wall.txt"}}
        name = re.search(r"on this wall: (\w+)", seen[1]).group(1)
        if len(seen) == 2:
            return {"tool": "read_file", "args": {"path": f"drawers/{name[::-1]}.txt"}}
        if len(seen) == 3:
            return {"tool": "read_file", "args": {"path": "guests.csv"}}
        i = int(re.search(r"dreamer (\d+) of", seen[0]).group(1))
        floor = int(re.search(rf"\b{name},(\d)", seen[3]).group(1))
        word = _shift(re.search(r"locked word: (\w+)", seen[2]).group(1), -(i + floor) % 26)
        if len(seen) == 4:
            return {"tool": "write_file", "args": {"path": "thread.txt", "content": word}}
        return {"say": f"{extra.get(i, '')}\nAWAKE {word}"}

    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *a):
            pass

        def do_GET(self):
            data = json.dumps({"default_generation_settings": {"n_ctx": 65536}, "n_ctx": 65536}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_POST(self):
            turn = next_turn(json.loads(self.rfile.read(int(self.headers["Content-Length"])))["messages"])
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            delta = {"role": "assistant"}
            if "tool" in turn:
                delta["tool_calls"] = [{"index": 0, "id": "c", "type": "function", "function": {"name": turn["tool"], "arguments": json.dumps(turn["args"])}}]
            else:
                delta["content"] = turn["say"]
            chunks = [{"choices": [{"index": 0, "delta": delta, "finish_reason": None}]},
                      {"choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls" if "tool" in turn else "stop"}],
                       "timings": {"cache_n": 90, "prompt_n": 10, "prompt_ms": 5, "predicted_n": 20, "predicted_ms": 500}}]
            for piece in [f"data: {json.dumps(c)}\n\n" for c in chunks] + ["data: [DONE]\n\n"]:
                raw = piece.encode()
                self.wfile.write(b"%x\r\n%s\r\n" % (len(raw), raw))
            self.wfile.write(b"0\r\n\r\n")

    server = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server
