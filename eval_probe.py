#!/usr/bin/env python3
"""Deterministic probe eval for a local /v1/chat/completions server.

No LLM in the scoring loop: every probe is scored by regex on the raw
response text (content + reasoning_content). Exit code 0 = all pass.

Usage:
  python3 eval_probe.py [--url http://127.0.0.1:8080] [--max-tokens 256]

Thinking-mode note: Qwen4 thinks before answering, so max_tokens must be
>= 256 or the budget dies inside the reasoning channel.
"""
import argparse
import json
import re
import sys
import time
import urllib.request

# (prompt-messages, regex that must match somewhere in the answer text)
PROBES = [
    ([{"role": "user", "content": "The capital of France is"}], r"\bparis\b"),
    ([{"role": "user", "content": "2+2="}], r"\b4\b"),
    ([{"role": "user", "content": "What is 17 * 3? Answer with just the number."}], r"\b51\b"),
    ([{"role": "user", "content": "What is the chemical symbol for gold?"}], r"\bau\b"),
    ([{"role": "user", "content": "In what year did World War II end?"}], r"\b1945\b"),
    ([{"role": "user", "content": "Name the largest planet in our solar system."}], r"\bjupiter\b"),
    ([{"role": "user", "content": "Water boils at 100 degrees on which temperature scale?"}], r"\bcelsius\b"),
    # multi-turn state tracking
    ([{"role": "user", "content": "My name is Alex."},
      {"role": "assistant", "content": "Nice to meet you, Alex!"},
      {"role": "user", "content": "What is my name? One word."}], r"\balex\b"),
    # arithmetic chain (multi-step)
    ([{"role": "user", "content": "A train leaves at 9:00 and travels 3 hours at 80 km/h. How many km did it travel? Just the number."}], r"\b240\b"),
    # instruction following with a constraint
    ([{"role": "user", "content": "Reply with exactly the word: pineapple"}], r"\bpineapple\b"),
]


def ask(url, messages, max_tokens):
    body = {"messages": messages, "max_tokens": max_tokens, "temperature": 0}
    req = urllib.request.Request(
        url, data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=600) as r:
        d = json.load(r)
    dt = time.time() - t0
    m = d["choices"][0]["message"]
    text = (m.get("content") or "") + "\n" + (m.get("reasoning_content") or "")
    return text, d["choices"][0]["finish_reason"], d.get("timings", {}), dt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8080/v1/chat/completions")
    ap.add_argument("--max-tokens", type=int, default=256)
    args = ap.parse_args()

    passed = 0
    rows = []
    for msgs, pat in PROBES:
        label = msgs[-1]["content"][:48]
        try:
            text, finish, timings, dt = ask(args.url, msgs, args.max_tokens)
        except Exception as e:  # noqa: BLE001
            rows.append((False, label, f"ERROR: {e}", ""))
            continue
        ok = re.search(pat, text, re.IGNORECASE) is not None
        if finish == "length" and not ok:
            note = " [hit max_tokens — raise --max-tokens]"
        else:
            note = ""
        tok_s = timings.get("predicted_per_second")
        rows.append((ok, label, f"finish={finish}" + note,
                     f"{tok_s:.1f} tok/s" if tok_s else ""))
        passed += ok
        print(f"{'PASS' if ok else 'FAIL'}  {label:<50} "
              f"{rows[-1][2]:<28} {rows[-1][3]}", flush=True)
        if not ok:
            snippet = text.strip().replace("\n", " ")[:160]
            print(f"      got: {snippet}")

    print(f"\n{passed}/{len(PROBES)} passed")
    sys.exit(0 if passed == len(PROBES) else 1)


if __name__ == "__main__":
    main()