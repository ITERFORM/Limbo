# Copyright (c) 2026 ITERFORM. SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-ITERFORM-Commercial
"""Inception: the one benchmark. Does a model come back on its own and keep hold on reality, how fast does it go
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
The self-test solves 200 dreams with a rule-following oracle and runs the whole sandbox/relay/scorer path against a stand-in server.

The suite is a package: puzzle.py (the dreams and their scores), transport.py (the relay and the meter),
server.py (Boot and the server's facts), agents.py (the sandboxed agent, dive and undertow), run.py (one whole
benchmark run and the results store), report.py (the table), selftest.py (no GPU), cli.py (the command line).
bench/inception.py is the entry shim; bench/sweep/sweep.py drives dive/undertow through it.
"""
from .puzzle import *  # noqa: F401,F403
from .transport import *  # noqa: F401,F403
from .server import *  # noqa: F401,F403
from .agents import *  # noqa: F401,F403
from .run import *  # noqa: F401,F403
from .report import *  # noqa: F401,F403
from .selftest import *  # noqa: F401,F403
from .cli import *  # noqa: F401,F403