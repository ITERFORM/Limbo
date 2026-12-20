#!/usr/bin/env python3
# Copyright (c) 2026 ITERFORM. SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-ITERFORM-Commercial
"""Inception, the entry point. The suite itself lives in limbo_bench/ beside this file.

    bench/inception.py run MODEL.gguf [--kv q8] [--spec off] ...   # starts limbo itself, runs everything, writes bench/results/
    bench/inception.py report                                      # every result so far, one table
    bench/inception.py --self-test                                 # no GPU

This shim keeps the historical module name: bench/sweep/sweep.py puts bench/ on sys.path, does
`import inception` and calls inception.dive / inception.undertow. Everything the old flat
inception.py exposed is re-exported here, so both entry points see the same API.
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from limbo_bench import *  # noqa: F401,F403
from limbo_bench.agents import _sleeper, _stand_in  # noqa: F401  (the old module's privates, for parity)
from limbo_bench.puzzle import _shift, _word  # noqa: F401
from limbo_bench.run import _sum  # noqa: F401
from limbo_bench.selftest import _quiet_exit  # noqa: F401

if __name__ == "__main__":
    sys.exit(main())  # noqa: F405