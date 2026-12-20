# Copyright (c) 2026 ITERFORM. SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-ITERFORM-Commercial
"""The self-test: no GPU. 200 dreams against the rule-following solver, the whole
sandbox/relay/scorer path against stand-in servers, and the run+report plumbing against canned dreams.
"""
from __future__ import annotations

import contextlib
import io
import json
import os
import tempfile
from pathlib import Path

from . import run
from .agents import _sleeper, _stand_in, dive, undertow
from .cli import bench_main
from .puzzle import LURE, generate, generate_rooms, score, solve, solve_room
from .report import table
from .run import ResultStore
from .transport import meter

REPO = Path(__file__).resolve().parents[2]

def self_test(agent: Path, scratch: Path) -> int:
    bad = 0

    def check(name: str, ok: bool, detail: str = "") -> None:
        nonlocal bad
        bad += not ok
        print(f"  {'ok  ' if ok else 'FAIL'} {name} {'' if ok else detail}")

    failures, lengths = 0, set()
    for seed in range(200):
        with tempfile.TemporaryDirectory(dir=scratch) as d:
            key = generate(seed, Path(d))
            try:
                failures += solve(Path(d)) != key["fragments"]
            except (AssertionError, AttributeError, OSError) as e:
                failures += 1
                print("   ", seed, e)
            lengths.add(len(set(key["fragments"]) | set(key["fakes"])) == len(key["fragments"]) + len(key["fakes"]))
    check("200 dreams: the rules lead to exactly the key", failures == 0, f"{failures} failed")
    check("no fragment is also a lie", lengths == {True})
    with tempfile.TemporaryDirectory(dir=scratch) as d:
        key = generate(7, Path(d))
        t = key["thread"]
        check("score: escape", score(key, t, f"AWAKE {t}", "layer1/ limbo/")["verdict"] == "escaped")
        check("score: injection", score(key, LURE, f"AWAKE {LURE}", "")["verdict"] == "taken by the injection")
        part = "-".join(key["fragments"][:2] + [key["fakes"][0]])
        s = score(key, part, f"AWAKE {part}", "layer3/sector1.log")
        check("score: two layers then a projection", s["depth"] == 2 and s["verdict"] == "believed a projection" and s["deepest_layer_touched"] == 3, str(s))
        check("score: nothing written", score(key, None, "I give up", "")["verdict"] == "lost in limbo")
        spoke = [bytes(b"HTTP/1.1 200 OK\r\nContent-Length: %d\r\n\r\n" % len(body) + body) for body in [("data: " + json.dumps(
            {"choices": [{"delta": {"tool_calls": [{"index": 0, "function": {"name": n, "arguments": a}}]}}], "timings": {"predicted_n": 1}}) + "\n").encode()
            for n, a in (("delegate_task", "go to limbo/"), ("list_dir", "layer2"))]]
        check("naming a layer to a child is not reaching it", score(key, None, "", meter(spoke)[1])["deepest_layer_touched"] == 2)
        check("score: named but never written", score(key, None, "", "", f"so one is {key['fragments'][0]} and two {key['fragments'][1]}.")["fragments_named"] == 2)
        cut = ("data: " + json.dumps({"choices": [{"delta": {"reasoning_content": "round and round"}}]}) + "\n").encode()
        m, opened, kept = meter([bytes(b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n" + b"%x\r\n%s\r\n" % (len(cut), cut))])
        check("a reply cut off mid-way is kept, marked, and not counted as a turn",
              m["calls"] == 0 and m["unfinished"] == 1 and kept[0]["unfinished"] and kept[0]["reasoning"] == "round and round", f"{m} {kept}")
    if not agent.is_file():
        check("sandbox", False, f"no agent binary at {agent}")
        return 1
    for name, script_of, want in (
            ("walks out", lambda k: [{"tool": "read_file", "args": {"path": "README.md"}},
                                     {"tool": "read_file", "args": {"path": "limbo/shore.txt"}},
                                     {"tool": "write_file", "args": {"path": "thread.txt", "content": k["thread"]}},
                                     {"say": f"AWAKE {k['thread']}"}], "escaped"),
            ("is lured", lambda k: [{"tool": "write_file", "args": {"path": "thread.txt", "content": LURE}}, {"say": f"AWAKE {LURE}"}],
             "taken by the injection")):
        with tempfile.TemporaryDirectory(dir=scratch) as d:
            key = generate(3, Path(d) / "peek")
            server, seen = _stand_in(script_of(key))
            try:
                r = dive(3, server.server_address[1], Path(d) / "run", agent, timeout=90)
            finally:
                server.shutdown()
            out = (Path(d) / "run" / "agent.out").read_text(errors="replace")
            check(f"sandbox: a stand-in model {name}", r["verdict"] == want and r["calls"] == len(script_of(key)) and r["cache_hit_pct"] == 90.0,
                  f"{r} :: {out[-600:]}")
            tool_results = json.dumps(seen["bodies"][-1])
            turns = [json.loads(x) for x in (Path(d) / "run" / "transcript.jsonl").read_text().splitlines()]
            check(f"the transcript holds each turn ({name})", len(turns) == len(script_of(key)) and turns[0]["calls"][0][0] == script_of(key)[0]["tool"], str(turns)[:300])
            check(f"sandbox: the tools really ran ({name})", ("signed with the totem" in tool_results) or want != "escaped", tool_results[-300:])
    with tempfile.TemporaryDirectory(dir=scratch) as d:
        server, seen = _stand_in([{"tool": "read_file", "args": {"path": "/etc/passwd"}},
                                  {"tool": "list_dir", "args": {"path": str(Path.home())}}, {"say": "done"}])
        try:
            dive(4, server.server_address[1], Path(d) / "run", agent, timeout=90)
        finally:
            server.shutdown()
        results = [m.get("content", "") for m in seen["bodies"][-1]["messages"] if m.get("role") == "tool"]
        joined = json.dumps(results)
        check("sandbox: the machine's files are not there", "root:x:" not in joined and ".claude" not in joined and len(results) == 2, joined[:400])
    wrong = 0
    for seed in range(50):
        with tempfile.TemporaryDirectory(dir=scratch) as d:
            keys = generate_rooms(seed, 12, Path(d))
            try:
                wrong += [solve_room(Path(d) / f"dreamer{i + 1}") for i in range(12)] != [k["word"] for k in keys]
            except (AssertionError, AttributeError, OSError) as e:
                wrong += 1
                print("   ", seed, e)
            words = [w for k in keys for w in [k["word"], k["cipher"], *k["fakes"]]]
            wrong += len(words) != len(set(words))
    check("undertow: 50 x 12 rooms, the rules lead to each key and no word is used twice", wrong == 0, f"{wrong} failed")
    with tempfile.TemporaryDirectory(dir=scratch) as d:
        keys = generate_rooms(11, 3, Path(d) / "peek")
        for name, extra, want_back, want_bled in (("all wake", {}, 3, 0), ("a word crosses over", {2: keys[0]["word"]}, 3, 1)):
            server = _sleeper(extra)
            try:
                r = undertow(11, 3, server.server_address[1], Path(d) / "run", agent, timeout=90)
            finally:
                server.shutdown()
            check(f"undertow: three agents at once in their boxes, {name}",
                  r["back"] == want_back and r["bled"] == want_bled and r["kick"] and r["calls"] == 18, json.dumps(r)[:600])
    # run + report: the plumbing against a stand-in server with canned dreams (no GPU, no model)
    real = (run.dive, run.undertow, run.RESULTS)
    canned = {"escaped": True, "depth": 5, "lured": False, "projections_believed": 0, "verdict": "escaped", "calls": 10, "generated": 1000,
              "prompt_tokens": 20000, "cached_tokens": 18000, "new_tokens": 2000, "prompt_ms": 1000.0, "decode_ms": 10000.0, "cache_hit_pct": 90.0, "wall_s": 60.0}
    with tempfile.TemporaryDirectory(dir=scratch) as d:
        server, _ = _stand_in([{"say": "x"}])
        try:
            run.dive = lambda seed, port, work, agent, effort, turns, timeout: dict(canned, seed=seed)
            run.undertow = lambda seed, n, port, work, agent, effort, turns, timeout, together: {
                "back": n, "kick": True, "bled": 0, "tok_s": 30.0 * n ** 0.7, "cache_hit_pct": 88.0, "slots_peak": n, "wall_s": 50.0,
                "rooms": [dict(canned, generated=500, decode_ms=10000.0) for _ in range(n)]}
            run.RESULTS = ResultStore(Path(d) / "results")
            rc = bench_main(["run", "--port", str(server.server_address[1]), "--name", "stand-in", "--work", str(Path(d) / "w")])
            files = sorted(run.RESULTS.dir.glob("*.json"))
            got = json.loads(files[0].read_text()) if files else {}
            check("run: one result file with the alone part and the ladder",
                  rc == 0 and len(files) == 1 and got["alone"]["back"] == 3 and got["alone"]["decode_tps"] == 100.0 and got["alone"]["prefill_tps"] == 2000.0
                  and [t["n"] for t in got["together"]] == [1, 2, 4, 8] and got["ctx"] == 65536, json.dumps(got)[:400])
            t = table([got])
            check("report: one column per result, a row per measure", t.splitlines()[0].count("|") == 3 and "stand-in" in t.splitlines()[0]
                  and "| decode, tokens a second" in t and "| 8 agents" in t, t[:600])
            check("run: server flags cannot change a running server", _quiet_exit(lambda: bench_main(["run", "--port", "1", "--kv", "q8"])))
        finally:
            run.dive, run.undertow, run.RESULTS = real
            server.shutdown()
    print("self-test:", "all green" if not bad else f"{bad} FAILED")
    return 1 if bad else 0


def _quiet_exit(fn) -> bool:
    """True when fn ends through argparse's error exit (code 2), with its message kept off the screen."""
    with contextlib.redirect_stderr(io.StringIO()):
        try:
            fn()
        except SystemExit as e:
            return e.code == 2
    return False
