# Limbo, measured

One machine, every number: RTX 4060 Ti 16 GB (it also drives the desktop), Ryzen 7 3800X, PCIe Gen3 x8, 31 GB RAM.
One run per number unless its note says more. Greedy, unless a table says a temperature.

## What is where

```
bench/
  README.md        this page: the answers
  inception.py     the entry point -- run / report / --self-test (see The benchmark)
  limbo_bench/     the benchmark suite as a package: puzzle, transport, server, agents, run, report, selftest, cli
  sweep/           the sweep: every model this machine can serve, stage by stage (was goat/)
  specbench/       the fitting harness (HumanEval and friends); own README
  tools/           parallel_load.py (requests at once), attn_warps_ab.cu (the warp A/B kernel)
  notes/           the dated notes: one per question, with method, tables and commands
  runs/            the autonomous run scripts: free the GPU, run the suite, restore :8080
  results/         one JSON per inception run; `report` reads them
```

The data folders stay at the bench root on purpose: `fixtures/`, `corpus/`, `prompts/`, `oracle/`,
`w1-cpu-gate-2026-11-19/`, `flash-next-2026-11-22/`, `arch-coverage-2026-11-20/`. The gates in `tests/`
and `tools/oracle_gate*` name those paths directly.

What moved, and what it is called now:

| was | now |
|---|---|
| `bench/goat/goat.py` | `bench/sweep/sweep.py` -- the sweep: the testbench over every local model |
| `bench/inception.py` (one flat 1200-line script) | `bench/inception.py` (the entry) + `bench/limbo_bench/` (the package) |
| the dated notes at the bench root | `bench/notes/` (unchanged inside: they are dated historical records) |
| `bench/parallel_load.py`, `bench/attn_warps_ab.cu` | `bench/tools/` |
| `bench/run-inception-*.sh` | `bench/runs/`, plus the rewritten `run-inception-final-2026-12-20.sh` |

`bench/sweep/sweep.py` still imports the benchmark through `bench/inception.py`, so the entry point
is the one API: `inception.dive`, `inception.undertow`, and the rest.

## The short answer

| question | answer | read |
|---|---|---|
| Does it compute what llama.cpp computes? | Yes. The tokenizer is byte-exact, the CPU reference and the GPU match llama.cpp's logits, and a batched pass equals each slot run alone (largest logit difference 0.00e+00). | [tokenizer](notes/tok-gate-2026-11-19.md) · [CPU gate](notes/w1-cpu-gate-2026-11-19.md) · [batched](notes/batched-2026-12-09.md) |
| How fast is one request? | Qwen3.6-35B-A3B IQ3_XXS: prefill 2,323 tok/s at 512 tokens (llama.cpp 2,261), decode 88 tok/s plain (llama.cpp 76), 158 to 184 with drafts. | [recheck](notes/rung1-recheck-2026-11-26.md) · [batched](notes/batched-2026-12-09.md) |
| How fast are several at once? | Qwen3.6, 8 requests together: 266 tok/s, 45 each (one alone: 97). Qwen4-35B-A3B IQ2_XXS, 16 requests: 265 tok/s, 16 each. Qwen4 GSQ IQ3_XXS: 37 tok/s alone, 135 tok/s with 8. | [batched](notes/batched-2026-12-09.md) · [GSQ note](notes/qwen4-gsq-kv-2026-12-09.md) |
| How long a context? | 262,144 positions on the 16 GB card; a 222,811-token prompt was answered. | [long context](notes/long-context-2026-11-21.md) |
| What does a smaller K/V cache cost? | Qwen4 GSQ IQ3_XXS: nothing visible. Perplexity does not move (6.0971 f16, 6.0963 Q8), the puzzle is solved 3 of 3 with either, and the next-token KLD of Q8 against f16 (0.0065 to 0.0094 in Limbo, 0.0135 to 0.0163 in llama.cpp on the same machine) is no larger than what a different batch size alone causes. | [GSQ note](notes/qwen4-gsq-kv-2026-12-09.md) |
| Can a model finish a job alone? | 4 of 21 runs got out of the puzzle on 2026-12-05; Qwen3.6 and Qwen4 Q6_K_XL each 2 of 3 on 2026-12-08; Qwen4 GSQ IQ3_XXS 3 of 3 on 2026-12-09 with either K/V format. | [puzzle](notes/inception-2026-12-05.md) · [nine at once](notes/undertow-2026-12-08.md) · [GSQ](notes/qwen4-gsq-kv-2026-12-09.md#the-same-model-through-the-benchmark) |

## The benchmark

There is one: Inception. One command per setting. The entry is `bench/inception.py`; the suite behind it
is the `bench/limbo_bench/` package.

```bash
bench/inception.py run MODEL.gguf                  # boots limbo on a port of its own, runs everything, stops it, writes bench/results/
bench/inception.py run MODEL.gguf --kv q8 --spec off --ctx 32768   # other flags go to the server unchanged
bench/inception.py run --port 8081                 # a server that is already running (nothing is started or stopped)
bench/inception.py run MODEL.gguf --quick          # one dream, 1 and 2 at once
bench/inception.py report                          # every result so far, one table
```

It plays a seeded five-layer puzzle (follow signed notes, filter a ledger, find the one true log line, ignore a planted
override, undo a letter shift) with the headless Ariadne agent in a sandbox without network, first alone three times, then
1, 2, 4 and 8 agents at once on the same server. The numbers come from the server's own timings while the agent plays.

| question | row of the table |
|---|---|
| does the model finish a job on its own | `dreams escaped` (of 3), `layers right` (of 5) |
| how fast is one request | `decode`, `prefill` (tokens a second) |
| how much comes from the cache | `answered from the cache` |
| how fast are several at once | `1 agent` to `8 agents` (tokens a second in total, tool time included) |
| does one room leak into another | `words that crossed rooms` (must be 0) |
| where did the weights go | `experts on the card` (qwen4exp) |
| what does a setting cost | run again with that flag; the runs sit side by side, one column each |

The card must be free: a run says who holds it and ends, it never stops another process. Compare rows of one model file only.

What the report looks like (Qwen4-35B-A3B GSQ IQ3_XXS, the same file with two K/V formats, [the note](notes/qwen4-gsq-kv-2026-12-09.md#the-same-model-through-the-benchmark)):

| run                                          |            gsq-iq3xxs |     gsq-iq3xxs-kv-f16 |
|:---------------------------------------------|----------------------:|----------------------:|
| **the setting**                              |                       |                       |
| date                                         |            2026-12-09 |            2026-12-09 |
| K/V cache                                    |                    q8 |                   f16 |
| speculation                                  |                  auto |                  auto |
| context                                      |                65,536 |                65,536 |
| slots                                        |                     8 |                     8 |
| experts on the card                          |                 7,802 |                 7,313 |
| **one agent, alone**                         |                       |                       |
| dreams escaped                               |                3 of 3 |                3 of 3 |
| layers right                                 |             5.00 of 5 |             5.00 of 5 |
| decode, tokens a second                      |                 110.2 |                 117.5 |
| prefill, tokens a second                     |                   999 |                 1,078 |
| answered from the cache                      |                82.4 % |                79.9 % |
| **agents at once, tokens a second in total** |                       |                       |
| 1 agent                                      |                 104.2 |                 101.0 |
| 2 agents                                     |                  91.6 |                 101.6 |
| 4 agents                                     |                 129.2 |                 126.4 |
| 8 agents                                     |                 212.8 |                 168.8 |
| **did they all get out**                     |                       |                       |
| agents back, per step                        | 1/1 · 2/2 · 4/4 · 5/8 | 1/1 · 2/2 · 4/4 · 7/8 |
| words that crossed rooms (must be 0)         |                     0 |                     0 |

`bench/inception.py --self-test` checks the whole path without a GPU.

## Go deeper

1. **This page.** The answers.
2. **One note per question** in `notes/`, each with its method, its tables and its commands:
   - correct: [first measurement session](notes/probe-2026-11-19.md), [tokenizer](notes/tok-gate-2026-11-19.md), [CPU reference vs llama.cpp](notes/w1-cpu-gate-2026-11-19.md), [the graph](notes/rung1-graph-spec.md), [other architectures](notes/arch-coverage-2026-11-20.md), [Inkling-2 CPU](notes/inkling2-cpu-gate-2026-11-23.md), [qwen4exp on the GPU](notes/flash-next-gpu-gate-2026-11-22.md)
   - one request, fast: [first GPU run](notes/w1-gpu-poc-2026-11-19.md), [GPU gate](notes/w1-gpu-perf-2026-11-19.md), [decode tuning](notes/w1-decode-tune-2026-11-20.md), [prefill tuning](notes/w1-prefill-tune-2026-11-20.md), [attention warps](notes/attention-warps-2026-12-02.md), [dense 27B](notes/dense27b-2026-11-26.md), [qwen4exp decode](notes/flash-next-gpu-perf-2026-11-22.md), [OpenMP or pool](notes/omp-vs-pool-2026-11-20.md)
   - guessing ahead: [the model's own block](notes/server-spec-2026-11-21.md), [n-gram](notes/ngram-2026-11-22.md), [DFlash2](notes/dflash-2026-11-22.md), [Inkling-2 and DSpark](notes/inkling-2026-12-09.md), [LoopCD or DSpark](notes/inkling2-loopcd-vs-dspark-2026-12-04.md)
   - serving and parallel: [GSQ: K/V cache and parallel requests](notes/qwen4-gsq-kv-2026-12-09.md), [server](notes/serve-2026-11-19.md), [server on the GPU](notes/serve-gpu-2026-11-19.md), [paged K/V](notes/paged-kv-2026-11-21.md), [the tape](notes/w3-tape-2026-11-20.md), [prefix cache](notes/prefixcache-verdict-2026-12-08.md), [batched passes](notes/batched-2026-12-09.md), [nine agents at once](notes/undertow-2026-12-08.md)
   - models that do not fit the card: [Inkling-2 memory budget](notes/inkling2-budget-2026-11-23.md), [decode tuning](notes/inkling2-decode-tune-2026-11-24.md), [experts in host memory](notes/inkling2-host-experts-2026-12-02.md), [file layout](notes/rung3-layout-2026-11-19.md)
   - which model: [the sweep over every local model](notes/goat-2026-12-05.md), [the puzzle](notes/inception-2026-12-05.md)
3. **Run it yourself.** [The benchmark](#the-benchmark), above. The autonomous scripts in `runs/`
   do the whole dance -- free the GPU, run a suite, restore :8080.
4. **The raw data**, folders at the bench root (the gates compare against them there):
   - `fixtures/`, `corpus/`, `prompts/`: the inputs and the chat-template cases
   - `oracle/`: what llama.cpp itself produced (greedy outputs, logits) and the gates compare against
   - `w1-cpu-gate-2026-11-19/`, `flash-next-2026-11-22/`, `arch-coverage-2026-11-20/`: the data of the note with the same name
   - `results/`: one JSON per inception run

## The older tools

They produced the dated notes and still work; the benchmark above is the front door.

```bash
bench/sweep/sweep.py run --out DIR      # every model in sweep/models.json, more stages (HumanEval, speed at three depths, cache); run again to continue
bench/sweep/sweep.py report DIR
python3 bench/tools/parallel_load.py --url http://127.0.0.1:8080     # 1, 2, 4, 8 plain requests at once, no agent
make kld && build/bin/tools/limbo_kld -m MODEL.gguf -f TEXT --kv q8 --ref REF.bin   # a K/V format against f16, next-token distribution
```

`specbench/` is the fitting harness the sweep's quality stage leans on; it has its own README.

## How to read a number

Greedy is not bit-reproducible everywhere: a cached prefix, a new boot or a batch can round differently. Three seeds
only resolve large differences. A verdict is about that file, served by `limbo` with those settings, not about every
build of a model. Solved means all five words in `thread.txt` and `AWAKE <words>` in the answer within 45 turns and 900 s.

| puzzles solved | the model is used for |
|---|---|
| 2 or 3 of 3 | engineering, results still checked |
| 1 of 3 | only with someone watching |
| 0 of 3 | chat and roleplay, not engineering |

Correctness is a different kind of number: `make test` and `tools/oracle_gate*` compare against llama.cpp's own outputs.