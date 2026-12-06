# LoopCD-Hidden Is Not a Throughput Knob

> Subject: 30 tok/s via the DSpark drafter versus 30 tok/s via LoopCD-Hidden — and why that agreement was the expected result all along.
> Machine: RTX 4060 Ti 16 GB · Model: Inkling-2-Mini-AP-GGUF Q3_K_XL · Server: limbo, single slot, 65,536 ctx, partial host placement of experts, per `bench/inkling2-host-experts-2026-12-02.md`

## Abstract

A loop that speeds the model up by drafting many tokens per target pass and a loop that guides repeated core passes with a final blended coda are not the same class of object. One is a throughput mechanism. The other is a quality mechanism. Concluding that LoopCD "didn't do anything" because tokens-per-second did not move is a category mistake, not a measurement. Same box, same Q3_K_XL profile, 30 vs 30 tok/s: that is the feature behaving exactly as the physics predicts, not failing.

## The taxonomy of the knob in question

The DSpark drafter is a speculative decoding accelerator. A drafter proposes k tokens, the target verifies them in one pass, and where acceptance holds, each target pass emits k tokens. Its cost model is arithmetic: every token you add to a round divides the work of that pass. Honest throughput gains of roughly 1.5–3× are the expectation, but only when acceptance holds — and that condition is not a guess we have.

LoopCD-Hidden is the state guide from the LoopCD literature. After the surrogate loops finish, the final representation is blended toward the captured reference state — `h′ = h + ω·(h − h_ref)` — before the coda layers. It skips no compute, streams no fewer bytes, and drafts no tokens ahead. It is one blend kernel over a `kPiece × n_embd` slice per pass, microseconds of work that the tok/s counter will never surface. ω is an axis of output distribution, not an axis of cost.

| Knob | Mechanism class | What it changes | Cost per pass | Expected effect |
|---|---|---|---|---|
| DSpark (drafter zoo) | Throughput | Why more than one token per round | Extra draft work, verified against the target pass | tok/s ↑ or ≪0, depending on acceptance |
| LoopCD-Hidden | Quality (state guidance) | How the repeat loop converges | One blend kernel, µs-scale | Text quality ±; tok/s unchanged, by construction |

The DSpark knob moves the *how many*, LoopCD moves the *where*. There is no shared axis to test against — and none was seen.

## Where the 30 tok/s actually lives

The box runs a host-resident MoE split with CPU-side spans of the routing profile: 13,157 MiB of weights, six split layers, one slot at 65,536 ctx. Decode is then bounded, in order, by weight bandwidth, host↔device hand-off per layer, and KV read cost — with the loop cadence a constant. The engine states this itself: "the decode number is bounded by what the hand-off costs" (`bench/inkling2-host-experts-2026-12-02.md`), and the table it contains shows the ordering loudly: Q8_K_XL with ten host layers gave 14.6–16.8 tok/s, with five gave 20.6 tok/s, and everything-on-card IQ2_XXS reached 50.0 tok/s end-to-end. Changing −ω by anything re-samples the output distribution and leaves this ladder untouched. Your configuration is memory-bound before it is loop-bound, and the decode machinery is a constant.

What moves this number instead is the bench, not the feature: the context budget, the layer-on-host count (`--ctx`, `--kv q8`, host layers), the quant choice, and the kernel-level tuning already logged in the series. Speculative decoding is only a lever *if the drafter always engages*, and if it does not its acceptance rate must exceed 1 on every draft — otherwise it is a scheduling decision hiding in the flags.

## What the honest record still requires

That the third of the story is missing is the more interesting finding. First, DSpark must be shown to actually run on this profile: that its acceptance rate is > 1, or that the draft path is being skipped. Second, quality must be measured where LoopCD promises to move it. No benchmark in `bench/` compares LoopCD-Hidden at ω = 0.5 against ω = 0 — or no ω at all — at the same prompt, the same seed, and the same setup, scoring output quality rather than the counter. That experiment does not exist, and it is the one a guide that degrees, and only degrees, output likelihood ought to be asked for.

## Scope of this claim

What follows is a statement about homeostasis of the experiment and the absence of measurement, not an evaluation of DSpark or LoopCD as technologies, nor an account of what any particular change to ω did. A finding this momentary should not be allowed to overreach. The experiment it is still waiting for takes a minute to run: one prompt, one seed, one slot, ω = 0 vs 0.5, and a note complete.

I have no figures beyond those already in `bench/` on this box, and that is the point: the tok/s you are comparing is the wrong axis. The right axis is output quality, and until the box speaks quality there is only this finding: the 30-vs-30 agreement was the expected result. The mechanism behind the loop was neutral by construction, the metric the box is still holding onto was the wrong one, and every number that matters is one definable run away.
