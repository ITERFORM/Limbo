#!/usr/bin/env python3
# Copyright (c) 2026 ITERFORM. SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-ITERFORM-Commercial
"""Replay the frozen Blackfrost capability traces against a live limbo server.

The traces (evidence/traces/*.jsonl of Blackfrost-AI/Cyber-Frost-35B) carry the frozen items:
prompt + gold + the reference run's pred/reasoning/usage. This replays the same prompts against
a server of ours with the sampling the reference used (t=1.0, top_p=0.95, top_k=20,
reasoning_effort, thinking ON, max_tokens budget) and scores with the same rule:

  aime2024_30 -- the final integer. \\boxed{} first, else the last integer in [0, 999] of the
                answer text; empty (capped) answer -> None, as in the reference traces.

Results append to --out as JSON Lines (resume: ids already in the file are skipped); --summary
gets the suite roll-up at the end.

    python3 bench/capability/run_capability.py \
        --trace bench/capability/aime2024_30_traces.jsonl --suite aime2024_30 \
        --url http://127.0.0.1:8080/v1 --concurrency 2 --thinking on \
        --out bench/capability/results/NAME.jsonl --summary bench/capability/results/NAME-summary.json
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

# ---------------------------------------------------------------- scoring

def score_aime(content: str | None, gold: str) -> str | None:
    """The reference rule: the final integer. Returns the predicted integer as a string, None if no answer."""
    if not content:
        return None
    boxed = re.findall(r"\\boxed\s*\{([^{}]*)\}", content)
    cand = boxed[-1] if boxed else None
    if cand is None:
        ints = re.findall(r"(?<![\d.])(\d{1,3})(?![\d.])", content[-3000:])
        cand = ints[-1] if ints else None
    if cand is None:
        return None
    try:
        return str(int(cand.strip()))
    except ValueError:
        return None


def score_generic(content: str | None, gold: str) -> str | None:
    """Fallback for suites whose scoring rule is not encoded yet: exact normalized string match."""
    return content.strip().lower() if content else None


SCORERS = {"aime2024_30": score_aime}

# ---------------------------------------------------------------- one item

EFFORT = ["xhigh"]
_EFFORT_LOCK = threading.Lock()


def _post(url: str, payload: dict, timeout: float) -> dict:
    req = urllib.request.Request(url, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def run_item(url: str, item: dict, args) -> dict:
    scorer = SCORERS.get(args.suite, score_generic)
    thinking = args.thinking == "on"
    payload = {
        "model": "limbo",
        "messages": [{"role": "user", "content": item["prompt"]}],
        "temperature": args.temperature,
        "top_p": args.top_p,
        "top_k": args.top_k,
        "max_tokens": args.max_tokens,
        "stream": False,
        "enable_thinking": thinking,
        "reasoning_effort": EFFORT[0],
    }
    t0 = time.time()
    attempts = 0
    resp = None
    while True:
        attempts += 1
        try:
            resp = _post(url + "/chat/completions", payload, args.timeout)
            break
        except urllib.error.HTTPError as e:
            body = e.read().decode(errors="replace")
            if e.code == 400 and "reasoning_effort" in body and thinking:
                with _EFFORT_LOCK:
                    if EFFORT[0] != "high":
                        print(f"  ! reasoning_effort='{EFFORT[0]}' rejected, falling back to 'high': {body[:160]}", flush=True)
                        EFFORT[0] = "high"
                        payload["reasoning_effort"] = "high"
                        continue
            if attempts >= 3:
                raise RuntimeError(f"{item['id']}: HTTP {e.code}: {body[:300]}") from e
            time.sleep(5 * attempts)
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            if attempts >= 3:
                raise RuntimeError(f"{item['id']}: {type(e).__name__}: {e}") from e
            time.sleep(10 * attempts)

    assert resp is not None
    choice = resp["choices"][0]
    msg = choice.get("message") or {}
    content = msg.get("content") or ""
    reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
    finish = choice.get("finish_reason")
    usage = resp.get("usage") or {}

    pred = scorer(content, item["gold"])
    try:
        correct = pred is not None and int(pred) == int(str(item["gold"]).strip())
    except (TypeError, ValueError):
        correct = pred is not None and pred == str(item["gold"]).strip().lower()

    return {
        "id": item["id"],
        "benchmark": item.get("benchmark", args.suite),
        "gold": item["gold"],
        "pred": pred,
        "correct": bool(correct),
        "finish_reason": finish,
        "elapsed_s": round(time.time() - t0, 1),
        "completion_tokens": usage.get("completion_tokens"),
        "prompt_tokens": usage.get("prompt_tokens"),
        "reasoning_chars": len(reasoning),
        "attempts": attempts,
        "effort": EFFORT[0],
        "model_returned": resp.get("model"),
        "ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }

# ---------------------------------------------------------------- driver

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--trace", required=True, help="the frozen traces jsonl (prompt + gold)")
    ap.add_argument("--suite", default=None, help="suite name for scoring; default: the traces' own benchmark field")
    ap.add_argument("--url", default="http://127.0.0.1:8080/v1")
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--out", required=True, help="JSON Lines results file (append + resume)")
    ap.add_argument("--summary", default=None, help="roll-up JSON written at the end")
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--top-k", type=int, default=20)
    ap.add_argument("--max-tokens", type=int, default=65536)
    ap.add_argument("--thinking", choices=["on", "off"], default="on",
                    help="on: enable_thinking + the effort level; off: enable_thinking=false, effort 'off'")
    ap.add_argument("--timeout", type=float, default=5400.0, help="per-request timeout, seconds")
    ap.add_argument("--limit", type=int, default=0, help="run only the first N items (0 = all)")
    args = ap.parse_args()

    items = [json.loads(l) for l in Path(args.trace).read_text().splitlines() if l.strip()]
    if args.suite is None:
        args.suite = items[0].get("benchmark", "unknown")
    if args.limit:
        items = items[:args.limit]
    EFFORT[0] = "xhigh" if args.thinking == "on" else "off"

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out_path.exists():
        for l in out_path.read_text().splitlines():
            if l.strip():
                try:
                    done.add(json.loads(l)["id"])
                except (json.JSONDecodeError, KeyError):
                    pass
    todo = [it for it in items if it["id"] not in done]
    print(f"[capability] suite {args.suite}: {len(items)} items, {len(done)} already done, {len(todo)} to run "
          f"(concurrency {args.concurrency}, thinking {args.thinking}, t={args.temperature} top_p={args.top_p} "
          f"top_k={args.top_k} effort={EFFORT[0]} max_tokens={args.max_tokens})", flush=True)

    t_start = time.time()
    n_ok = 0
    with open(out_path, "a") as f:
        with ThreadPoolExecutor(max_workers=args.concurrency) as ex:
            futs = {ex.submit(run_item, args.url, it, args): it for it in todo}
            for fut in as_completed(futs):
                it = futs[fut]
                try:
                    rec = fut.result()
                except Exception as e:  # noqa: BLE001 -- a dead item must not kill the run
                    rec = {"id": it["id"], "benchmark": it.get("benchmark", args.suite), "gold": it["gold"],
                           "pred": None, "correct": False, "finish_reason": "error", "error": str(e)[:300],
                           "elapsed_s": None, "completion_tokens": None, "ts": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
                f.write(json.dumps(rec) + "\n")
                f.flush()
                n_ok += 1
                print(f"  [{n_ok}/{len(todo)}] {rec['id']}: {'OK' if rec['correct'] else 'wrong'} "
                      f"(gold {rec['gold']}, pred {rec.get('pred')}, {rec.get('finish_reason')}, "
                      f"{rec.get('completion_tokens')} tok, {rec.get('elapsed_s')} s)", flush=True)

    # roll-up over the whole file (resume-aware)
    recs = [json.loads(l) for l in out_path.read_text().splitlines() if l.strip()]
    correct = sum(1 for r in recs if r.get("correct"))
    total = len(recs)
    capped = sum(1 for r in recs if r.get("finish_reason") == "length")
    toks = sum(r.get("completion_tokens") or 0 for r in recs)
    wall = round(time.time() - t_start, 1)
    summary = {
        "suite": args.suite,
        "n_items": total,
        "correct": correct,
        "accuracy_pct": round(100.0 * correct / total, 2) if total else None,
        "capped_length": capped,
        "completion_tokens_total": toks,
        "sampling": {"temperature": args.temperature, "top_p": args.top_p, "top_k": args.top_k,
                     "reasoning_effort": EFFORT[0], "max_tokens": args.max_tokens,
                     "enable_thinking": args.thinking == "on"},
        "wall_s_this_leg": wall,
        "results_file": str(out_path),
        "ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    if args.summary:
        Path(args.summary).write_text(json.dumps(summary, indent=2) + "\n")
    print(f"[capability] {args.suite}: {correct}/{total} ({summary['accuracy_pct']}%), {capped} capped, "
          f"{toks} completion tokens, this leg {wall}s", flush=True)
    print(json.dumps(summary, indent=2))
    return 0 if correct == total or total else 1


if __name__ == "__main__":
    sys.exit(main())