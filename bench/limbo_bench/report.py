# Copyright (c) 2026 ITERFORM. SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-ITERFORM-Commercial
"""The report: one table, one column per run, one row per measure."""
from __future__ import annotations

def table(results: list[dict]) -> str:
    """One column per run and one row per measure: there are few runs and many measures, so it reads down, not across.
    The columns are padded to one width, so it reads the same in a terminal and rendered as markdown."""
    runs = sorted(results, key=lambda r: (r["date"], r["name"]))
    ladder = sorted({t["n"] for r in runs for t in r["together"]})

    def num(v, nd=1, unit=""):
        if v is None:
            return "-"
        return (f"{v:,.{nd}f}" if isinstance(v, (int, float)) else str(v)) + unit

    def together(r, n):
        t = {t["n"]: t for t in r["together"]}.get(n)
        return num(round(n * t["per_stream_tps"], 1)) if t and t.get("per_stream_tps") else "-"

    groups = [
        ("the setting", [
            ("date", lambda r: r["date"]),
            ("K/V cache", lambda r: num(r["kv"])),
            ("speculation", lambda r: num(r["spec"])),
            ("context", lambda r: num(r["ctx"], 0)),
            ("slots", lambda r: num(r["slots"], 0)),
            ("experts on the card", lambda r: num(r["server"].get("experts_on_card"), 0)),
        ]),
        ("one agent, alone", [
            ("dreams escaped", lambda r: f"{r['alone']['back']} of {r['alone']['dreams']}"),
            ("layers right", lambda r: f"{r['alone']['mean_depth']:.2f} of 5"),
            ("decode, tokens a second", lambda r: num(r["alone"]["decode_tps"])),
            ("prefill, tokens a second", lambda r: num(r["alone"]["prefill_tps"], 0)),
            ("answered from the cache", lambda r: num(r["alone"]["cache_hit_pct"], 1, " %")),
        ]),
        ("agents at once, tokens a second in total", [
            (f"{n} agent{'s' if n > 1 else ''}", lambda r, n=n: together(r, n)) for n in ladder
        ]),
        ("did they all get out", [
            ("agents back, per step", lambda r: " · ".join(f"{t['back']}/{t['n']}" for t in r["together"])),
            ("words that crossed rooms (must be 0)", lambda r: str(sum(t["bled"] for t in r["together"]))),
        ]),
    ]
    rows = [["run", *[r["name"] for r in runs]]]
    for title, measures in groups:
        rows.append([f"**{title}**", *[""] * len(runs)])
        rows += [[name, *[fn(r) for r in runs]] for name, fn in measures]
    w = [max(len(row[c]) for row in rows) for c in range(len(rows[0]))]
    line = lambda row: "| " + " | ".join(row[0].ljust(w[0]) if c == 0 else row[c].rjust(w[c]) for c in range(len(row))) + " |"
    lines = [line(rows[0]), "|:" + "-" * (w[0] + 1) + "|" + "|".join("-" * (w[c] + 1) + ":" for c in range(1, len(w))) + "|"]
    lines += [line(row) for row in rows[1:]]
    lines += ["", "Alone: one agent plays the puzzle three times by itself; decode and prefill are the server's own timings while it plays.",
              "At once: tokens a second decoded in total with that many agents on the server (agents times the mean speed of one stream",
              "while it generates, server timings; a room that thinks for ever cannot hold it up). Back: agents that got out, per step.",
              "Crossed rooms: words that moved from one agent's room into another's. Compare columns of one model file only."]
    return "\n".join(lines)
