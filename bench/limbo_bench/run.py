# Copyright (c) 2026 ITERFORM. SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-ITERFORM-Commercial
"""One benchmark run: boot or attach, play every dream, summarise, write one result file.

run_all is the whole benchmark against one setting; the summaries turn its raw runs into the
rows of the report table. ResultStore is bench/results/: one JSON per run, named DATE-NAME.json.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import re
import shutil
import statistics
import time
from pathlib import Path

from .agents import dive, undertow
from .server import Boot, card_holders, get_json, server_facts

BENCH = Path(__file__).resolve().parents[1]
REPO = BENCH.parent


class ResultStore:
    """The results directory: write one run, read every result back for the report."""

    def __init__(self, directory: Path):
        self.dir = Path(directory)

    def write(self, result: dict, stamp: str, name: str) -> Path:
        self.dir.mkdir(parents=True, exist_ok=True)
        out = self.dir / f"{stamp}-{re.sub(r'[^A-Za-z0-9._-]+', '_', name)}.json"
        out.write_text(json.dumps(result, indent=1) + "\n")
        return out

    def read_all(self) -> list[dict]:
        return [json.loads(f.read_text()) for f in sorted(self.dir.glob("*.json"))]


RESULTS = ResultStore(BENCH / "results")

def _sum(rows: list[dict], key: str) -> float:
    return sum(r.get(key) or 0 for r in rows)


def summarise_alone(runs: list[dict]) -> dict:
    prompt = _sum(runs, "prompt_tokens")
    return {"dreams": len(runs), "back": sum(bool(r["escaped"]) for r in runs),
            "mean_depth": round(statistics.fmean(r["depth"] for r in runs), 2) if runs else None,
            "lured": sum(bool(r["lured"]) for r in runs), "projections_believed": int(_sum(runs, "projections_believed")),
            "calls": int(_sum(runs, "calls")), "generated": int(_sum(runs, "generated")), "prompt_tokens": int(prompt),
            "decode_tps": round(_sum(runs, "generated") / _sum(runs, "decode_ms") * 1000, 1) if _sum(runs, "decode_ms") else None,
            "prefill_tps": round(_sum(runs, "new_tokens") / _sum(runs, "prompt_ms") * 1000, 1) if _sum(runs, "prompt_ms") else None,
            "cache_hit_pct": round(100 * _sum(runs, "cached_tokens") / prompt, 1) if prompt else None,
            "minutes": round(_sum(runs, "wall_s") / 60, 1), "verdicts": [r["verdict"] for r in runs]}


def summarise_together(n: int, r: dict) -> dict:
    rooms = r["rooms"]
    streams = [x["generated"] / x["decode_ms"] * 1000 for x in rooms if x.get("decode_ms")]
    # the fleet cannot decode faster than the streams that actually decoded at once;
    # a naive n x mean overstates whenever the ladder exceeds slots
    peak = r["slots_peak"] or n
    return {"n": n, "back": r["back"], "kick": r["kick"], "bled": r["bled"], "tok_s": r["tok_s"], "per_stream_tps": round(statistics.fmean(streams), 1) if streams else None,
            "decode_tps_total": round(min(n, peak) * statistics.fmean(streams), 1) if streams else None,
            "cache_hit_pct": r["cache_hit_pct"], "slots_peak": r["slots_peak"], "wall_s": r["wall_s"]}


def flag_value(flags: list[str], name: str, default: str | None = None) -> str | None:
    for i, f in enumerate(flags):
        if f == name and i + 1 < len(flags):
            return flags[i + 1]
        if f.startswith(name + "="):
            return f.split("=", 1)[1]
    return default


def run_all(a: argparse.Namespace, flags: list[str]) -> dict:
    ladder, seeds = a.ladder, a.seeds
    stamp = time.strftime("%Y-%m-%d")
    stem = re.sub(r"-000\d\d-of-000\d\d$", "", Path(a.model).stem) if a.model else f"port{a.port}"
    name = a.name or "_".join([stem, *[f.lstrip("-").replace("=", "-") for f in flags]]).replace("/", "-")
    work = a.work or REPO / "build" / "tmp" / f"inception-{name}"
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)
    agent = Path(a.agent)
    boot_ctx = contextlib.nullcontext(None)
    if a.model:
        held = card_holders()
        if held:
            raise SystemExit("the card is held by " + "; ".join(held) + ": nothing was started")
        boot_ctx = Boot(a.model, a.ctx, max(ladder), flags, work / "server.log", a.boot_timeout)
    with boot_ctx as srv:
        port = srv.port if srv else a.port
        props = get_json(port, "/props")
        ctx = (props.get("default_generation_settings") or {}).get("n_ctx") or props.get("n_ctx") or a.ctx
        slots = props.get("total_slots") or (max(ladder) if srv else None)
        print(f"inception: {name}  ctx {ctx}  slots {slots}  port {port}", flush=True)
        alone = []
        for seed in seeds:
            r = dive(seed, port, work / f"dive-{seed}", agent, a.effort, 45, a.timeout)
            if srv and not srv.alive():
                raise RuntimeError("the server died in a dream: " + srv.text()[-1500:])
            print(f"  alone, dream {seed}: {r['verdict']}, depth {r['depth']}/5, {r['calls']} calls, cache {r['cache_hit_pct']}%, {r['wall_s']:.0f} s", flush=True)
            alone.append(r)
        together = []
        for n in ladder:
            r = undertow(a.seed, n, port, work / f"undertow-{n}", agent, a.effort, 20, a.timeout, together=True)
            if srv and not srv.alive():
                raise RuntimeError("the server died below the shore: " + srv.text()[-1500:])
            row = summarise_together(n, r)
            print(f"  together x{n}: {row['back']}/{n} back, kick {row['kick']}, bled {row['bled']}, {row['tok_s']} tok/s, {row['wall_s']:.0f} s", flush=True)
            together.append(row)
        facts = (srv.boot if srv else {}) | (server_facts(srv.text()) if srv else {})
    result = {"benchmark": "inception/1", "date": stamp, "name": name, "model": Path(a.model).name if a.model else None,
              "kv": facts.get("kv") or flag_value(flags, "--kv"), "spec": flag_value(flags, "--spec", "auto" if a.model else None),
              "flags": flags, "ctx": ctx, "slots": slots, "effort": a.effort, "seeds": list(seeds), "ladder": list(ladder),
              "server": facts, "alone": summarise_alone(alone), "together": together}
    out = RESULTS.write(result, stamp, name)
    print(f"inception: wrote {out.relative_to(REPO) if out.is_relative_to(REPO) else out}", flush=True)
    return result
