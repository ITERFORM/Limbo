# Copyright (c) 2026 ITERFORM. SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-ITERFORM-Commercial
"""The server side of one run: Boot (limbo_serve_gpu on a port of its own) and the facts read off it.

Boot stops only what it started. card_holders says who else is on the card; a run never stops one.
"""
from __future__ import annotations

import json
import os
import re
import socket
import subprocess
import time
import urllib.request
from pathlib import Path

BENCH = Path(__file__).resolve().parents[1]
REPO = BENCH.parent

SERVER = REPO / "build" / "bin" / "tools" / "limbo_serve_gpu"


def card_holders(min_mib: int = 1024) -> list[str]:
    """Processes that hold the card. A run never stops one of them: it says who it is and ends."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory,process_name", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=20).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    held = []
    for line in out.splitlines():
        f = [x.strip() for x in line.split(",")]
        if len(f) >= 3 and f[1].isdigit() and int(f[1]) >= min_mib:
            held.append(f"pid {f[0]} ({f[2]}, {f[1]} MiB)")
    return held


def get_json(port: int, path: str, timeout: float = 10):
    with urllib.request.urlopen(f"http://127.0.0.1:{port}{path}", timeout=timeout) as r:
        return json.load(r)


def server_facts(log: str) -> dict:
    """What the server's own log says about where the weights went, and how many drafts it kept."""
    facts: dict = {"kv": None, "experts_on_card": None, "experts_in_host_ram": None, "drafts_kept_pct": None}
    m = re.search(r"K/V (f16|q8|q4)\b", log)
    if m:
        facts["kv"] = m.group(1)
    m = re.search(r"q4e experts: (\d+) in VRAM.*?, (\d+) in pinned RAM", log)
    if m:
        facts["experts_on_card"], facts["experts_in_host_ram"] = int(m.group(1)), int(m.group(2))
    kept = made = 0
    for m in re.finditer(r"dspark \d+ cycles, (\d+)/(\d+) drafts kept|tokens a pass, (\d+) of (\d+) drafts kept", log):
        a, b = (m.group(1), m.group(2)) if m.group(1) else (m.group(3), m.group(4))
        kept, made = kept + int(a), made + int(b)
    if made:
        facts["drafts_kept_pct"] = round(100 * kept / made, 1)
    return facts


class Boot:
    """limbo_serve_gpu on a port of its own for the length of the run. Stops only what it started."""

    def __init__(self, model: str, ctx: int, slots: int, flags: list[str], log: Path, timeout: float = 900):
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            self.port = s.getsockname()[1]
        # greedy: the agent in the dreams sends no temperature and the server's own default samples at 1.0
        self.cmd = [str(SERVER), "-m", model, "--host", "127.0.0.1", "--port", str(self.port), "--ctx", str(ctx), "--slots", str(slots),
                    "--temperature", "0", "-v", *flags]
        self.log, self.timeout, self.proc, self.boot = log, timeout, None, {}

    def text(self) -> str:
        return self.log.read_text(errors="replace") if self.log.exists() else ""

    def alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def __enter__(self):
        self.log.parent.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        with open(self.log, "wb") as f:
            self.proc = subprocess.Popen(self.cmd, stdout=f, stderr=subprocess.STDOUT)
        while time.time() - t0 < self.timeout:
            if self.proc.poll() is not None:
                break
            try:
                get_json(self.port, "/props", 3)
                self.boot = {"ready_s": round(time.time() - t0, 1)} | server_facts(self.text())
                return self
            except (OSError, ValueError):
                time.sleep(0.5)
        tail = self.text()[-1500:]
        self.__exit__()
        raise RuntimeError("the server did not come up: " + tail)

    def __exit__(self, *exc):
        if self.proc is None or self.proc.poll() is not None:
            return
        self.proc.terminate()
        try:
            self.proc.wait(30)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait()
