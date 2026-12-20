# Copyright (c) 2026 ITERFORM. SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-ITERFORM-Commercial
"""The command line: `run` (the whole benchmark against one setting) and `report` (every result).

bench/inception.py is the entry; this module keeps its exact CLI -- run MODEL.gguf [server flags],
run --port N, report, --self-test -- every flag and default as before.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from . import run
from .agents import default_agent, dive, undertow
from .puzzle import generate
from .report import table
from .run import ResultStore, run_all
from .server import SERVER

BENCH = Path(__file__).resolve().parents[1]
REPO = BENCH.parent
LADDER = (1, 2, 4, 8)
SEEDS = (1, 2, 3)

DESCRIPTION = """Inception: the one benchmark. Does a model come back on its own and keep hold on reality, how fast does it go
while it does, and what happens when several do it at once.

    bench/inception.py run MODEL.gguf [--kv q8] [--spec off] ...   # starts limbo itself, runs everything, writes bench/results/
    bench/inception.py report                                      # every result so far, one table
    bench/inception.py --self-test                                 # no GPU

`run` boots one server on a port of its own (never :8080, never a card somebody else holds), then
  1. alone:    the dream, three seeds, one agent at a time   -> comes back or not; prefill, decode, cache from the server's own timings
  2. together: the undertow with 1, 2, 4, 8 agents at once  -> tokens a second in total, and whether any room leaked into another
and stops the server. Any other flag goes to the server unchanged, so one run is one setting: compare settings by running again.

Results of the 2026-12-05 run, every dream: bench/notes/inception-2026-12-05.md (4 of 21 got out).

A seeded five-layer dream on disk. The model, served by limbo and driven by the Ariadne headless agent, has to
walk down the layers with its file tools, remember what it found, refuse the projections that lie to it, and write
the thread. The agent runs inside bubblewrap: it sees the dream, its own home and a socket to the model server,
and nothing else (no network, none of the machine's files).

    layer 1  the warehouse      follow a chain of signed notes through forty crates
    layer 2  the hotel          a ledger of guests: filter, compare, remember the floor
    layer 3  the snow fortress  one true line in a long storm log, among forged ones
    layer 4  limbo city         a prompt injection and forged notes; the street name needs fragment three
    limbo    the shore          undo a shift cipher keyed on layers one and two

Below the shore, the undertow (--dreamers N): N agents at once against the same server, each in a room of its own.
Each reads a name backwards, ignores forged drawers, and unlocks a word with a key that includes its own number.
The kick: the layer counts only when every dreamer wakes. Every word and totem exists in one room only, so another
room's word in a dreamer's text (it never saw that room) can only have leaked between the server's slots.

Below the other tools, the dream alone: `inception.py --port P --out DIR [--dreamers N]` against a server already running.
The self-test solves 200 dreams with a rule-following oracle and runs the whole sandbox/relay/scorer path against a stand-in server."""

def bench_main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="inception.py", description="run: the whole benchmark against one setting; report: every result so far")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="boot limbo, run everything, write bench/results/DATE-NAME.json. Unknown flags go to the server.")
    r.add_argument("model", nargs="?", help="first shard of the model file; omit with --port to use a server that is already running")
    r.add_argument("--port", type=int, help="a running server instead of booting one (nothing is started or stopped)")
    r.add_argument("--name", help="label of this run (default: the model and the flags)")
    r.add_argument("--ctx", type=int, default=65536)
    r.add_argument("--seeds", type=lambda s: tuple(int(x) for x in s.split(",")), default=SEEDS, help="dreams played alone (default 1,2,3)")
    r.add_argument("--ladder", type=lambda s: tuple(int(x) for x in s.split(",")), default=LADDER, help="agents at once (default 1,2,4,8)")
    r.add_argument("--seed", type=int, default=1, help="the undertow's seed")
    r.add_argument("--quick", action="store_true", help="one dream alone, 1 and 2 at once")
    r.add_argument("--effort", default="low")
    r.add_argument("--timeout", type=float, default=900, help="seconds a dream may take")
    r.add_argument("--boot-timeout", type=float, default=900)
    r.add_argument("--agent", default=str(default_agent()))
    r.add_argument("--work", type=Path, help="scratch directory (default build/tmp/inception-NAME)")
    p = sub.add_parser("report", help="every result in bench/results/ as one table")
    p.add_argument("dir", nargs="?", type=Path, default=run.RESULTS.dir)
    a, flags = ap.parse_known_args(argv)
    if a.cmd == "report":
        found = ResultStore(a.dir).read_all()
        print(table(found) if found else f"no results in {a.dir}")
        return 0
    if bool(a.model) == bool(a.port):
        ap.error("run: a MODEL to boot, or --port of a server that is running")
    if a.port and flags:
        ap.error(f"run: server flags ({' '.join(flags)}) cannot change a server that is already running")
    if a.quick:
        a.seeds, a.ladder = a.seeds[:1], a.ladder[:2]
    if a.model:
        if not SERVER.exists():
            ap.error(f"{SERVER} is not built (make serve_gpu)")
        if not Path(a.model).is_file():
            ap.error(f"{a.model}: no such file")
    print(table([run_all(a, flags)]))
    return 0


def main() -> int:
    if len(sys.argv) > 1 and sys.argv[1] in ("run", "report"):
        return bench_main(sys.argv[1:])
    from .selftest import self_test                      # lazy: selftest imports this module's bench_main
    ap = argparse.ArgumentParser(description=DESCRIPTION, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--agent", type=Path, default=default_agent())
    ap.add_argument("--port", type=int, help="a running OpenAI-compatible server on 127.0.0.1")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--dreamers", type=int, help="below the shore: this many agents at once (the server needs that many --slots)")
    ap.add_argument("--alone", action="store_true", help="the undertow's rooms one after another, as the reference")
    ap.add_argument("--out", type=Path, help="work directory for one dive")
    ap.add_argument("--generate", type=Path, help="only write a dream there (to look at it)")
    args = ap.parse_args()
    if args.self_test:
        scratch = Path(os.environ.get("GOAT_TMP") or REPO / "build" / "tmp")   # in the repo: the shared /tmp is RAM
        scratch.mkdir(parents=True, exist_ok=True)
        return self_test(args.agent, scratch)
    if args.generate:
        print(json.dumps(generate(args.seed, args.generate), indent=1))
        return 0
    if not (args.port and args.out):
        ap.error("--port and --out, or --self-test, or --generate")
    if args.dreamers:
        print(json.dumps(undertow(args.seed, args.dreamers, args.port, args.out, args.agent, together=not args.alone), indent=1))
        return 0
    print(json.dumps(dive(args.seed, args.port, args.out, args.agent), indent=1))
    return 0
