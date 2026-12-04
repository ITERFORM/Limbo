# Inkling-2-Mini: the zoo's drafter against LoopCD-Hidden

Status 2026-12-04: **harness ready, no results yet.** The numbers go below once a run has had the card to itself.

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
bench/specbench/humaneval.py --out bench/specbench/results/2026-12-04-inkling2-loopcd-humaneval   # quality and speed
bench/specbench/specbench.py --launch --model ~/.cache/huggingface/hub/models--agentionai--Inkling-2-Mini-AP-GGUF/snapshots/*/Inkling-2-Mini-AP-Q3_K_XL.gguf --ctx 65536 --profile code,prose,tools --prompt-tokens 2048 \
    --sweep spec=off --sweep loopcd-omega=0,0.3,0.5 --runs 3 --port 49472 \
    --out bench/specbench/results/2026-12-04-inkling2-loopcd-speed                                 # speed on the repo's prompts
```

In the second command `baseline` is the zoo and `spec=off` is plain. A guided row is its own correctness twin.

HumanEval runs greedy at reasoning effort `low` (the template's own default is 0.9) with at most 2,048 tokens a reply.
The model's code runs only in a Podman container without network. One run of 164 problems can only resolve a large
effect: the report prints the problems that flipped each way and the exact McNemar p.

## Results

Not run yet.

One observation that is not a benchmark: a live agent session on 2026-12-04 (Q3_K_XL, RTX 4060 Ti 16 GB, ctx 65,536,
`--loopcd-omega 0.5 --spec off`) decoded 31.34, 31.31 and 30.07 tok/s over 273, 214 and 1,967 tokens and prefilled
30,514 tokens at 349 tok/s. No unguided or drafted run of the same session exists to compare with.
