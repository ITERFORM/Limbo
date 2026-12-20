# Inception benchmark — spliced Cyber-Frost NVFP4 PLE vs GSQ IQ3_XXS baseline

Date: 2026-12-14/15 (Cyber-Frost), 2026-12-09 (GSQ baseline).
Benchmark: `bench/inception.py` (inception/1), the lab's one benchmark.
Verdict rule (2026-12-05): a model is sent into limbo and must come back with its
connection to reality intact; otherwise it goes in the trash.

## The files

| | Cyber-Frost-35B-NVFP4-Q8-ple.gguf | Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS |
|---|---|---|
| provenance | spliced: Cyber-Frost brain + Qwen4-35B-A3B PLE/hyper-connection scaffolding | GSQ RCO quant of Qwen4-35B-A3B |
| quant | NVFP4 experts, Q8 rest | IQ3_XXS |
| file size | 40.9 GiB (43,873,856,672 bytes) | — |
| spec decode | **off** (required: spexp q4e MoE draft crashes) | auto (drafts kept 71–88 %) |

**Confounder, stated up front:** the GSQ columns ran with speculative decoding on,
Cyber-Frost cannot (the q4e MoE draft path crashes the server). GSQ's decode numbers
therefore include draft acceleration Cyber-Frost does not have. This is not a
like-for-like serving comparison; it is a capability comparison plus a serving note.

## One agent, alone (3 seeds, effort low, greedy)

| | CF q8 | CF f16 | GSQ q8 | GSQ f16 |
|---|---:|---:|---:|---:|
| dreams escaped | **3/3** | 2/3 | 3/3 | 3/3 |
| mean depth | 5.00 | 4.67 | 5.00 | 5.00 |
| decode tok/s | 42.2 | 43.9 | 110.2 | 117.5 |
| prefill tok/s | 749 | 693 | 999 | 1079 |
| cache hit | 80.9 % | 85.4 % | 82.4 % | 79.9 % |
| minutes | 4.6 | 4.5 | 2.8 | 2.5 |

CF f16 seed 3 "woke up wrong" at depth 4/5. Note the f16 run is **not a controlled
KV swap**: f16 KV eats enough VRAM that experts-on-card drops 5040 → 4440 (600 more
experts demoted to host RAM), so it measures KV format *and* a smaller resident set
at once.

## Agents at once — aggregate decode tok/s, agents back

| ladder step | CF q8 | CF f16 | GSQ q8 | GSQ f16 |
|---|---:|---:|---:|---:|
| x1 | 44.0 · 1/1 | 44.3 · 1/1 | 73.1 · 1/1 | 65.5 · 1/1 |
| x2 | 63.2 · 2/2 | 65.0 · 2/2 | 70.6 · 2/2 | 74.7 · 2/2 |
| x4 | 86.4 · 3/4 | 82.0 · 4/4 | 83.8 · 4/4 | 88.9 · 4/4 |
| x8 | 96.8 · 4/8 (900 s wall) | 114.4 · 3/8 (900 s wall) | null · 5/8 (900 s) | 106.2 · 7/8 (217 s) |

Room leakage: 0 everywhere, all runs.

GSQ x8 was rerun once at seed 2 (both KV): 8/8 back, 129.3 (q8) / 152.8 (f16)
aggregate tok/s in 137–166 s — i.e. GSQ's first-run x8 shortfall was variance, not
a wall. Cyber-Frost hit the 900 s wall at x8 in both KV configs and leaked agents
(3–4 of 8) back.

## Verdict

- **The splice works.** Cyber-Frost q8 clears the gate 3/3 at depth 5/5 — first
  spliced file through it. The trash-output question from the re-splice is dead:
  coherent tool use end to end, 18–19 calls per dream, 80 %+ cache hits.
- **Serving is the open question.** Alone: 42 tok/s decode vs GSQ's 110–118 (partly
  spec-off, partly heavier NVFP4-Q8 expert bytes). Under load: ~half GSQ's x8
  aggregate and nobody finishes x8 inside 900 s, while GSQ returns 7–8/8 in 2–4 min.
- **f16 KV is not the fix.** It bought x8 throughput (96.8 → 114.4) and x4 completion
  (3/4 → 4/4) but cost a solo escape and 600 resident experts. q8 remains the
  serving config of record.

## What would falsify or confirm

1. A draft config that survives q4e MoE (or drafts off-but-faster kernels) — would
   close the spec confounder and tell us how much of the 42-vs-110 gap is speculation.
2. 10-seed rerun at Ariadne's sampling (1.0 / top-k 20 / top-p 0.95), ~10 h of card
   time — the standing recommendation before naming this model publicly.
3. A KV-swap with experts-on-card held constant (fewer slots, or smaller ctx) to
   separate KV format from resident-expert count.

## Raw data

- `bench/results/2026-12-14-cyber-frost-nvfp4-ple.json` (q8)
- `bench/results/2026-12-14-cyber-frost-nvfp4-ple-kv-f16.json` (f16)
- `bench/results/2026-12-09-gsq-iq3xxs*.json` (baseline, 4 files)
- run scripts: `bench/run-inception-cyberfrost-2026-12-14{,-f16}.sh`
- logs: `/tmp/ariadne-jobs-1000/2226645-1.log`, `...-2.log`
