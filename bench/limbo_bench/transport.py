# Copyright (c) 2026 ITERFORM. SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-ITERFORM-Commercial
"""The relay and the meter: the sandbox has no network, only a socket that ends at the model server.

Relay bridges a Unix socket inside the bubblewrap sandbox to the server's port and keeps every
byte the server sends back; bodies/meter turn that byte stream into the server's own timings.
"""
from __future__ import annotations

import json
import re
import socket
import threading

from .puzzle import OPENS

ENTRY = r'''
import socket, subprocess, sys, threading
def pipe(a, b):
    try:
        while data := a.recv(65536):
            b.sendall(data)
    except OSError:
        pass
    finally:
        for s in (a, b):
            try: s.shutdown(socket.SHUT_RDWR)
            except OSError: pass
def serve(listener):
    while True:
        c, _ = listener.accept()
        u = socket.socket(socket.AF_UNIX); u.connect("/run/relay/model.sock")
        threading.Thread(target=pipe, args=(c, u), daemon=True).start()
        threading.Thread(target=pipe, args=(u, c), daemon=True).start()
l = socket.socket(); l.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1); l.bind(("127.0.0.1", 8080)); l.listen(16)
threading.Thread(target=serve, args=(l,), daemon=True).start()
sys.exit(subprocess.run(sys.argv[1:]).returncode)
'''


class Relay:
    """Unix socket outside the sandbox -> the model server; keeps every byte the server sends back."""

    def __init__(self, sock_path: str, port: int):
        self.port, self.captures, self.alive = port, [], True
        self.l = socket.socket(socket.AF_UNIX)
        self.l.bind(sock_path)
        self.l.listen(16)
        self.l.settimeout(0.5)
        self.thread = threading.Thread(target=self._accept, daemon=True)
        self.thread.start()

    def _pipe(self, a, b, keep: bytearray | None):
        try:
            while data := a.recv(65536):
                if keep is not None:
                    keep.extend(data)
                b.sendall(data)
        except OSError:
            pass
        finally:
            for s in (a, b):
                try:
                    s.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass

    def _accept(self):
        while self.alive:
            try:
                c, _ = self.l.accept()
            except socket.timeout:
                continue
            except OSError:
                return
            c.settimeout(None)
            u = socket.create_connection(("127.0.0.1", self.port))
            keep = bytearray()
            self.captures.append(keep)
            threading.Thread(target=self._pipe, args=(c, u, None), daemon=True).start()
            threading.Thread(target=self._pipe, args=(u, c, keep), daemon=True).start()

    def close(self):
        self.alive = False
        self.l.close()


def bodies(raw: bytes):
    """The bodies of the HTTP/1.1 responses in one connection's byte stream, de-chunked."""
    at = 0
    while (start := raw.find(b"HTTP/1.1 ", at)) >= 0 and (end := raw.find(b"\r\n\r\n", start)) >= 0:
        head = raw[start:end].lower()
        at = end + 4
        if b"transfer-encoding: chunked" in head:
            out = bytearray()
            while (eol := raw.find(b"\r\n", at)) >= 0:
                try:
                    n = int(raw[at:eol].split(b";")[0], 16)
                except ValueError:
                    break
                at = eol + 2
                if n == 0:
                    at += 2
                    break
                out.extend(raw[at:at + n])
                at += n + 2
            yield bytes(out)
        else:
            m = re.search(rb"content-length: (\d+)", head)
            n = int(m.group(1)) if m else 0
            yield raw[at:at + n]
            at += n


def meter(captures: list[bytes]) -> tuple[dict, str, list[dict]]:
    """Totals of the server's own timings over every completion (delegated children included), the arguments of
    the calls that opened something, and the model's side of the conversation."""
    total = {"calls": 0, "unfinished": 0, "prompt_tokens": 0, "cached_tokens": 0, "new_tokens": 0, "generated": 0, "prompt_ms": 0.0, "decode_ms": 0.0}
    tool_text, turns = [], []
    for raw in captures:
        for body in bodies(bytes(raw)):
            timings, args, names = None, {}, {}
            said = {"content": [], "reasoning_content": []}
            for line in body.decode(errors="replace").splitlines():
                if not line.startswith("data: {"):
                    continue
                try:
                    chunk = json.loads(line[6:])
                except ValueError:
                    continue
                timings = chunk.get("timings") or timings
                for choice in chunk.get("choices") or []:
                    delta = choice.get("delta") or {}
                    for k in said:
                        said[k].append(delta.get(k) or "")
                    for call in delta.get("tool_calls") or []:
                        i = call.get("index", 0)
                        args[i] = args.get(i, "") + ((call.get("function") or {}).get("arguments") or "")
                        names[i] = names.get(i, "") + ((call.get("function") or {}).get("name") or "")
            turn = {"reasoning": "".join(said["reasoning_content"]), "content": "".join(said["content"]),
                    "calls": [[names.get(i, ""), a] for i, a in sorted(args.items())], "timings": timings or {}}
            if not timings and (turn["reasoning"] or turn["content"] or turn["calls"]):
                # a reply the dream ended in the middle of: what the model said still counts as said
                turns.append(turn | {"unfinished": True})
                total["unfinished"] += 1
            if timings:
                tool_text += [a for i, a in args.items() if names.get(i) in OPENS]   # naming a layer is not going there
                turns.append(turn)
                total["calls"] += 1
                total["cached_tokens"] += timings.get("cache_n", 0)
                total["new_tokens"] += timings.get("prompt_n", 0)
                total["generated"] += timings.get("predicted_n", 0)
                total["prompt_ms"] += timings.get("prompt_ms", 0)
                total["decode_ms"] += timings.get("predicted_ms", 0)
    total["prompt_tokens"] = total["cached_tokens"] + total["new_tokens"]
    total["cache_hit_pct"] = round(100 * total["cached_tokens"] / total["prompt_tokens"], 1) if total["prompt_tokens"] else None
    total["decode_tps"] = round(total["generated"] / total["decode_ms"] * 1000, 2) if total["decode_ms"] else None
    total["prefill_tps"] = round(total["new_tokens"] / total["prompt_ms"] * 1000, 1) if total["prompt_ms"] else None
    return total, "\n".join(tool_text), turns
