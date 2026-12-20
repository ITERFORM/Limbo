# Inception benchmark — spliced Cyber-Frost NVFP4 PLE: 2 slots @ 256k context, reasoning off

Date: 2026-12-15.
Benchmark: `bench/inception.py` (inception/1), the lab's one benchmark.
Follow-up to `bench/inception-2026-12-14-cyber-frost.md` (same model, 8 slots @ 65536).
Verdict rule (2026-12-05): a model is sent into limbo and must come back with its
connection to reality intact; otherwise it goes in the trash.

## The run

Operator config, one run, three knobs changed at once against the 2026-12-14 f16 column:

| | 2026-12-14 f16 column | **this run** |
|---|---|---|
| ctx | 65536 | **262144** (first 256k run on this model) |
| slots | 8 | **2** (frees 6 slots' per-slot memory for the expert tier) |
| vram reserve | 256 MiB | **450 MiB** (desktop margin; the rest goes to resident experts) |
| agent effort | low (thinking tokens on) | **none** (reasoning_effort off: no thinking tokens) |
| kv / spec | f16 / off | f16 / off (unchanged) |

**Confounder, stated up front:** ctx, slots and effort changed together, so this is a
config study, not a controlled swap of any single knob.

Server facts, verified from `build/tmp/inception-cyber-frost-nvfp4-ple-kv-f16-2slot-256k-noreason/server.log`:
2 of 2 slots fit at 256k f16 — 223.1 MiB/slot, pool 5.01 GiB / 262,656 positions,
450 MiB reserve honored, 1,256 MiB left free after. The 256k pool ate ~3.7 GiB of VRAM
that used to hold experts: **2,400 experts on card (3.96 GiB) vs 4,440 at 65536 f16**,
7,840 pinned in RAM. Ready in 52 s. Reasoning off confirmed from token counts:
8,311 generated over 58 calls ≈ 143 tok/call — no thinking-token bloat.

## One agent, alone (3 seeds, effort none, greedy)

| | CF q8 @65536 | CF f16 @65536 (effort low) | **CF f16 @256k (effort none)** |
|---|---:|---:|---:|
| dreams escaped | 3/3 | 2/3 | **3/3** |
| mean depth | 5.00 | 4.67 | 5.00 |
| decode tok/s | 42.2 | 43.9 | 39.1 (−11 %) |
| prefill tok/s | 749 | 693 | 597 (−14 %) |
| cache hit | 80.9 % | 85.4 % | 87.4 % |
| minutes | 4.6 | 4.5 | **5.4** |
| prompt tokens | — | 163K | 519K |

3/3 escaped — the best this model has ever done, and it did it without thinking tokens.
The decode/prefill dip is exactly the expert-residency cost (2,400 vs 4,440 on card).
The 256k context let episodes run ~3× longer in prompt tokens before escaping; the
cache absorbed it (87.4 %).

## Agents at once — 2 slots, corrected aggregate

`decode_tps_total` as recorded by inception/1 multiplies the per-stream mean by `n`,
which overstates whenever `n > slots`. Corrected column: multiplier capped at
`slots_peak` (the number of streams that could actually decode at once). The fix is
in `bench/inception.py` (`summarise_together`); the 2026-12-14 runs are unaffected
(there n = slots = 8, so their x8 aggregate of 114.4 stands).

| ladder step | per-stream tok/s | recorded total | **corrected total** | cache | wall |
|---|---:|---:|---:|---:|---:|
| x1 | 37.0 | 37.0 | 37.0 · 1/1 | 71.7 % | 25 s |
| x2 | 28.3 | 56.5 | 56.5 · 2/2 | 87.9 % | 33 s |
| x4 | 24.0 | 96.1 | **48.0** · 4/4 | 70.1 % | 109 s |
| x8 | 26.2 | 209.8 | **52.4** · 4/8 (900 s wall) | 64.4 % | 900 s |

Per-stream speed is flat across the ladder (24–28 tok/s): queuing more agents neither
speeds streams up nor down — 2 concurrent streams is all there is. The true fleet
aggregate is flat at ~48–57 tok/s; queue depth only keeps the 2 slots busy.

x8 outcomes: 4/8 correct, 3 "woke up wrong", 1 timed out. Room6's 900 s was
**client-side**: all 134 of its server requests finished in < 60 s (server.log) —
small prompts, 87 % cached; the agent harness stalled, not the server. Zero bleed
into other rooms, as in every run so far.

## The trade-off, now quantified on this model

| config | aggregate tok/s | per-stream tok/s | x8 outcomes |
|---|---:|---:|---|
| 8 slots @ 65536 f16 (2026-12-14) | 114.4 | 14.3 | 3/8, 3–4 leaked |
| **2 slots @ 262144 f16 (this run)** | **~52** | **26.2** | 4/8 (+3 wrong, 1 client stall) |

Aggregate scales linearly with slots; per-stream scales inversely. No free lunch.

## Verdict

- **256k + no-reasoning is the best reliability-per-wall-minute config yet**: 3/3
  escaped in 5.4 min, the only 3/3 run this model has done without thinking tokens.
- **Thinking tokens were never helping the escape rate** — agents escape cleanly with
  reasoning off. (One config, three seeds: suggestive, not proven.)
- **Serving shape is a dial, not a fix**: 2 slots trade half the aggregate (~52 vs
  114) for 2× per-stream and the room for 256k context. GSQ still owns serving
  (x8: 7–8/8 back in 2–4 min at 106–153 aggregate).

## What would falsify or confirm

1. 10-seed rerun at Ariadne's sampling (1.0 / top-k 20 / top-p 0.95), ~10 h of card
   time — the standing recommendation before naming this model publicly.
2. A controlled swap holding experts-on-card constant (this run moved ctx, slots and
   effort at once): would separate the KV-size effect from the residency effect.
3. x8 with slots ≥ n: this run's x8 row measures 8 agents queued on 2 slots, not 8
   concurrent decodes.

## Raw data

- `bench/results/2026-12-15-cyber-frost-nvfp4-ple-kv-f16-2slot-256k-noreason.json`
- run script: `bench/run-inception-cyberfrost-2026-12-15-f16-2slot-256k-noreason.sh`
- server log: `build/tmp/inception-cyber-frost-nvfp4-ple-kv-f16-2slot-256k-noreason/server.log`
- comparison runs: `bench/inception-2026-12-14-cyber-frost.md` and its four JSONs

Note: the 2026-12-15 run was measured on the build made 2026-12-14 22:25, which
already included the then-uncommitted NVFP4 expert fast-path work (AVX2 pshufb GEMV,
single-plane MoE prefault, ldexp-free ue4m3 decode) committed next.