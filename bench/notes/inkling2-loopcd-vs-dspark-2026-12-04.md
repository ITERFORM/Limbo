# Inkling-2-Mini: the zoo's drafter against LoopCD-Hidden

Status 2026-12-05: **measured.** The drafter stays autofit's choice: it is faster and writes the plain server's text on
all 164 HumanEval problems, and LoopCD-Hidden showed no gain on this model.

## The question

limbo's autofit gives Inkling the DSpark drafter (speed, the same greedy text). LoopCD-Hidden (`--loopcd-omega`,
docs/inkling2.md A.1) is the paper's guidance (it changes the text and claims better answers). The two exclude each
other: the drafter reads captured features, capture is refused under the guidance, so a guided server runs `--spec off`.
The comparison therefore needs the unguided `--spec off` server as its control.

## What the paper says

arXiv:2610.02185, "Decoding Looped Transformers Better for (Almost) Free", read from its HTML version (the main text and
Appendix A; the later appendices were not read verbatim).

- LoopCD-Hidden is h' = h_R + w (h_R - h_1), w >= 0, applied before the coda layers: what `loopcd_blend_kernel` does.
- The sign extrapolates away from the first pass. Section 5.3: moving toward the reference (w < 0) degrades accuracy.
- For generation the gains sit at w 0.2..0.3; beyond about 0.6 the curves fall steeply (Figure 9).
- Reported on HumanEval: Huginn pass@1 22.56 -> 31.71 with the hidden variant. Inkling was not found among its models.
- A third party's notes on Inkling-2-Mini (github.com/mattbucci/m4-sglang-inference, issue 49) use hidden w 0.25; their
  26-instance SWE-bench cell moved from 5 to 6 resolved (exact McNemar p = 1.0), which they call no evidence.

## Arms

| arm | server flags beyond `--ctx 65536` | what it shows |
|---|---|---|
| zoo | none | autofit as it is: DSpark |
| plain | `--spec off` | the control |
| loopcd=0.3 | `--spec off --loopcd-omega 0.3` | the paper's generation value |
| loopcd=0.5 | `--spec off --loopcd-omega 0.5` | above the paper's window |

## Running it

The card must be free. Both harnesses start and stop their own server.

```bash
bench/specbench/humaneval.py --self-test --full        # no GPU: the sandbox and all 164 reference solutions
bench/specbench/humaneval.py --out bench/specbench/results/2026-12-05-inkling2-loopcd-humaneval   # quality and speed
bench/specbench/specbench.py --launch --model ~/.cache/huggingface/hub/models--agentionai--Inkling-2-Mini-AP-GGUF/snapshots/*/Inkling-2-Mini-AP-Q3_K_XL.gguf --ctx 65536 --profile code,prose,tools --prompt-tokens 2048 \
    --sweep spec=off --sweep loopcd-omega=0,0.3,0.5 --runs 3 --port 49472 \
    --out bench/specbench/results/2026-12-05-inkling2-loopcd-speed                                 # speed on the repo's prompts
```

In the second command `baseline` is the zoo and `spec=off` is plain. A guided row is its own correctness twin.

HumanEval runs greedy at reasoning effort `low` (the template's own default is 0.9) with at most 2,048 tokens a reply.
The model's code runs only in a Podman container without network. One run of 164 problems can only resolve a large
effect: the report prints the problems that flipped each way and the exact McNemar p.

## Results

Inkling-2-Mini AP Q3_K_XL, RTX 4060 Ti 16 GB, ctx 65,536, greedy, 2026-12-05.

### HumanEval, all 164 problems

| arm | pass@1 | cut at the token limit | tokens generated | decode tok/s | request time |
|---|---|---|---|---|---|
| zoo (DSpark) | 153 = 93.3% | 6 | 90,224 | 47.1 | 33.9 min |
| plain | 153 = 93.3% | 6 | 90,224 | 38.9 | 40.2 min |
| LoopCD 0.3 | 154 = 93.9% | 4 | 87,742 | 39.6 | 38.4 min |
| LoopCD 0.5 | 145 = 88.4% | 8 | 93,668 | 39.9 | 40.6 min |

| against plain | same text | newly solved | newly failed | exact McNemar p |
|---|---|---|---|---|
| zoo (DSpark) | 164 of 164 | 0 | 0 | 1.000 |
| LoopCD 0.3 | 4 of 164 | 5 | 4 | 1.000 |
| LoopCD 0.5 | 2 of 164 | 2 | 10 | 0.039 |

At 0.3, the paper's generation value, nothing can be told apart from plain. At 0.5 the guidance lost eight problems net.
Full report: [specbench/results/2026-12-05-inkling2-loopcd-humaneval](specbench/results/2026-12-05-inkling2-loopcd-humaneval/report.md).

### Speed on the repo's prompts

About 2,050 prompt tokens, up to 512 generated, median of 3 runs.

| arm | code prefill / decode | prose | tools |
|---|---|---|---|
| zoo (DSpark) | 356 / 40.1 | 329 / 35.0 | 331 / 35.8 |
| plain | 502 / 38.3 | 445 / 36.5 | 436 / 36.6 |
| LoopCD 0.3 | 492 / 38.3 | 430 / 36.3 | 438 / 36.8 |
| LoopCD 0.5 | 488 / 38.5 | 453 / 36.2 | 434 / 36.8 |

The harness marks the drafter here: its text differed from the plain server's on all three prompts. The cause is the
placement, not the drafter. This file exceeds the card, and the fit sends experts to the CPU according to the free VRAM:
471 with the drafter loaded in this run, 276 without. The drafter's prefill figures carry that difference too.

| experts on the CPU | greedy text |
|---|---|
| drafter at 331, plain at 188, 276, 343, 345, 367 and 374 | one and the same on all three prompts |
| plain at 456, 470, 509 and 912 | each differs from that text |
| drafter and plain, both pinned at 456 | identical to each other |
| drafter and plain, both pinned at 912 | identical to each other |

So the drafter writes the plain loop's text at the same placement, and **this file's greedy text depends on how many
experts run on the CPU**. `LIMBO_INK_HOST_EXPERTS` pins the placement (0.15 gave 456, 0.3 gave 912):

```bash
LIMBO_INK_HOST_EXPERTS=0.15 bench/specbench/specbench.py --launch --model <the file> --ctx 65536 \
    --profile code,prose,tools --prompt-tokens 2048 --sweep spec=off --runs 3
```

[Raw results](specbench/results/2026-12-05-inkling2-loopcd-speed/fittings.md).

One run per arm on one machine. The paper's HumanEval gain is on Huginn; this is the first measurement on this model
here, and it is a negative one.
