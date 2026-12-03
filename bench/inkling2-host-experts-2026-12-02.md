# Inkling-2-Mini — host-resident experts, a file bigger than the card (2026-12-02)

`limbo -hf unsloth/Inkling-2-Mini-GGUF:UD-Q8_K_XL` used to stop with `the inkling2 device pass refused to load: InkGpu:
out of device memory for ffn_gate_up_exps`. The file is 21.29 GiB (18.3 GiB of it routed experts) and the card has 16:
`InkGpu` is all-resident by construction, every tensor is `cudaMalloc`ed and copied, so there was nothing to evict.
Now the layers whose experts do not fit keep them in the file's own mapping and compute them on the CPU
(`src/ink_host_moe.cpp`, planned in `InkGpu::St::plan_host_layers`). This note is every number behind that, with where it
came from.

Machine for every measurement: RTX 4060 Ti 16 GB (16,380 MiB, driver 615.71.09), CUDA 13.4.92, 16 logical CPUs, 31 GB RAM,
Linux 7.2.7. The desktop held 0.6 GB of the card. Model: `unsloth/Inkling-2-Mini-GGUF` `UD-Q8_K_XL`: experts of layers 0-19
NVFP4 (546 MiB a layer), layers 20-23 BF16 (1,944 MiB a layer), dense tensors ~3 GiB.

## What the planner does

The device pass needs, resident, the file's tensors plus F32 copies of every BF16/F16 tensor up to 4M elements (what the
prompt pass's `gemm_f32` reads: ~0.8 GiB the file's size hides; the first version of the plan missed it and starved the
state, 26 MiB free). It then needs the reserve, the sliding rings, a 448 MiB margin and K/V for the requested context.
When that does not fit, the first version of this feature (now `LIMBO_INK_PLACEMENT=layers`; the default is the per-expert
planner described at the end of this note) moved whole layers' routed experts to the host, the layers outside the loop with the most
expert bytes first (the loop's layers are read three times a token, so none qualifies), as few as it takes. The context
the plan assumes is the one requested; the server's default is 65,536.

| run | context | drafter | layers on the host | host bytes | free on the card after the weights |
|---|---:|---|---|---:|---:|
| `limbo_serve_gpu -hf ...UD-Q8_K_XL` (defaults) | 65,536 | DSpark k 3 | 2, 3, 4, 5, 18, 19, 20, 21, 22, 23 | 10.8 GiB | 3,628 MiB |
| the same, `--ctx 2048 --spec off` | 2,048 | off | 19, 20, 21, 22, 23 | 8.1 GiB | 883 MiB |

`LIMBO_INK_HOST_LAYERS=20,21` names the layers, `=none` turns the fallback off (the old refusal comes back), and
`LIMBO_INK_HOST_THREADS` sets the CPU workers (default: half the logical CPUs, at most 16).

## Correctness

| gate | result |
|---|---|
| `tests/ink_host_moe_test.cpp`: the host MoE against a double-precision fold, BF16 / F32 / F16 / mixed / NVFP4, strided x, the real shape (2304 x 1152) | within 2e-5 / 3e-5; 1 thread and 4 threads bit-identical; the AVX2 NVFP4 decoder bit-identical to `quants::dequant_row`; bad shapes, bad ids and unknown types refused |
| `tests/cuda_ink_host_test.cu`: the same model, the same 32 tokens, once all-resident and once with layers 20, 21, 22 on the host, through `step`, `step_rows`, `prefill_rows` and a window after a piece (IQ3_S file) | greedy token agrees at 32 of 32 (and at every window / piece end); max abs logit difference **9.7e-5** (`step`), **4.9e-5** (`step_rows`), **6.6e-4** (`prefill_rows`, the resident side rounds activations to int8 planes), **1.2e-4** (window after a piece) |
| the same test with the host SiTU's linear branch scaled by 1.02 (a deliberate mutation, reverted) | 4 of its gates go red (0.41, 0.069, 0.084, 0.103 against bars of 0.005 / 0.05): the gates would catch a wrong scale or constant |
| `tests/cuda_ink_step_test.cu` on the Q8_K_XL file itself (5 layers on the host), against the CPU `Ref` | every one of the 48 visit slots' `l_out` within 0.0008 at position 0 (bar 0.05); greedy token agrees at 32 of 32; max abs logit difference 0.0011 over the 32 positions; `step_rows` bit-identical to `step` at every piece end; a second run bit-identical |
| the whole Inkling set on the IQ3_S file, all-resident (`ink_host_moe_test`, `cuda_ink_attn / elem / flow / moe / step`) | all pass: the ring wrap at 1,023 / 1,031 / 1,099, 1,100-position `prefill_rows`, `verify` + `commit`, bit-identical reruns. The path of a file that fits is unchanged. |
| HTTP, IQ3_S: the same request through all-resident and through three host layers | byte-identical text |
| HTTP, Q8_K_XL: defaults (with DSpark), `--spec off`, and before / after the AVX2 NVFP4 decoder went in | the same text for the same request every time |
| HTTP, Q8_K_XL at `--ctx 2048`: a 2,006-token prompt (four prefill pieces over five host layers) | retrieves item 17's bin and shelf correctly (6 and 8) |

Not covered: `cuda_ink_step_test`'s later sections (the ring wrap, the 1,100-position prefill, verify) cannot run on the Q8
file, because that test opens a second `InkGpu` while the first holds the card; they pass on IQ3_S, and
`cuda_ink_host_test` covers `prefill_rows` and the batched window with host layers.

## Speed (warm, this machine)

| run | prompt | decode |
|---|---:|---:|
| Q8_K_XL, defaults: ctx 65,536, DSpark k 3, 10 layers on the host | (35-token prompt: not representative) | **16.8 tok/s** over 160 tokens |
| Q8_K_XL, `--spec off`, ctx 65,536 | 18.6 tok/s on a 35-token prompt | 14.6 tok/s |
| Q8_K_XL, `--ctx 2048 --spec off`, 5 layers on the host | **81.9 tok/s** over a 2,006-token prompt | **20.6 tok/s** |
| for scale: IQ2_XXS, everything on the card (`bench/inkling2-decode-tune-2026-11-24.md`) | 881 tok/s | 50.0 tok/s |

The first request after the server starts is cold: the experts are read from the file's mapping, so the page cache has to
fill (10.8 GiB at the default). Measured: 47.8 s for a 35-token prompt and a short answer, 1.0 tok/s prompt. A server that
has answered once is warm, and the page cache keeps the experts as long as the RAM does.

The decode number is bounded by what the hand-off costs. Every host layer is, per token, a stream synchronise, the
activation down, the CPU's expert products, and the result up; there is no CUDA graph over a pass with a host layer (a graph
cannot contain the CPU's work), so the whole pass runs as individual launches. Fewer host layers is faster, which is why
a smaller `--ctx` (or `--kv q8`, which halves the K/V bytes) is the first knob: 5 layers instead of 10 is 20.6 instead of
14.6-16.8 tok/s.

## A smaller card (simulated, 2026-12-02)

What happens at the floor. No 8 GB card was at hand, so a second process held device memory on the RTX 4060 Ti 16 GB until
`cudaMemGetInfo` showed what an 8 GB card would have free, and `limbo_serve_gpu` (build of `2cc9311`) loaded the GSQ-RCO
IQ3_S file (10.64 GiB) with `--ctx 256 --spec off --draft-model none`. The planner counts 10,972 MiB of weights (the tensors
plus the F32 copies of the small BF16 tensors) and 873 MiB for the reserve, the rings and a 256-token context.

| free before the load | result |
|---:|---|
| 7,331 MiB | refused at the plan: all 12 eligible layers on the host free 4,110 MiB, **568 MiB short** |
| 7,872 MiB | refused, 44 MiB short |
| 7,895 MiB | refused, 14 MiB short |
| 7,930 MiB | loads, 12 layers' experts (4.0 GiB) on the host, 681 MiB left after the weights; answered a chat request |
| 7,973 MiB | loads, 791 MiB left; answered |
| 8,062 MiB | loads, 872 MiB left; answered |

- The floor for this file is the dense weights plus the experts of the 12 looped layers plus the state: **about 7,900 MiB
  free at ctx 256** (the plan flips between 7,895 and 7,930). A file whose floor is above the card is refused with the
  shortfall in MiB, before anything is allocated. Every run that passed the plan also got through the state and the
  prompt-pass buffers (the smallest margin seen: 681 MiB free after the weights).
- Only layers outside the loop can go to the host, 12 of 24 here, so this file does not reach a card with less than
  about 7,900 MiB free however much RAM there is. Placing single experts instead of whole layers, including inside the
  loop, lowers that floor; it is built (next section), and that section's table is the new floor.
- Not shown: speed at the floor (every host layer is a hand-off, so expect the slow end of the table above), the answers'
  quality (only that a reply came back), an actual 8 GB card (its context and display take memory this simulation does
  not), and any GPU older than Ampere, which the kernels do not build for (`mk/cuda.mk`).

## What was open at this point

Three things were open when the whole-layer version above was written: a CUDA graph in segments between the hand-offs, a fused
NVFP4 dot on the host, and host kernels for the other weight types (the generic path decoded a row at a time through
`quants::dequant_row`, a few times slower than BF16). All three were taken up on 2026-12-03; what came of each, measured, is
the last section of this note ("Host kernels and segmented graphs").

## Placement by expert (2026-12-02, later the same day)

Whole layers were the coarse grain: moving a layer moved the experts picked most often, and the looped layers (6..17, each
visited three times a token) could never move, which is what made the floor above. `InkGpu` now plans per expert
(`src/ink_placement.cpp`; mechanism, constants and gates in `docs/inkling2.md`, "Placement by expert"): a layer that has
experts on the host keeps its resident ones in a compact stack, the card's kernels run unchanged on remapped ids (a host
expert's weight becomes exactly 0), the CPU computes only the host experts of each token, and which experts those are comes
from a routing profile the server keeps between runs (`$XDG_CACHE_HOME/limbo/<file>.<size>.ink-routing`).
`LIMBO_INK_PLACEMENT=layers` keeps the whole-layer plan, which is what the "old" rows below are. Same machine as above
(RTX 4060 Ti 16 GB, CUDA 13.4.92); the binary is the worktree build of branch `ink-expert-placement`.

### The floor, simulated

A second process held device memory (`ballast`, a throwaway `cudaMalloc` that sleeps) until `cudaMemGetInfo` showed what a
smaller card would have free; GSQ-RCO IQ3_S file, `--ctx 256 --spec off`, the planner's reserve 873 MiB.

| free before the load | whole-layer plan | per-expert plan |
|---:|---|---|
| 8,054 MiB | loads, 12 layers on the host, 4.0 GiB | loads: 11 whole + 2 split with no profile, 4.0 GiB; 13 split with one |
| 7,048 MiB | refused: all 12 eligible layers on the host free 4,110 MiB, 868 MiB short | loads and answers: 11 whole + 4 split, 5.0 GiB on the host |
| 6,063 MiB | not run (the refusal above only widens) | loads and answers: 11 whole + 8 split, 6.0 GiB |
| 5,049 MiB | not run | loads and answers: 11 whole + 12 split, 6.9 GiB |
| 4,049 MiB | not run | loads and answers: 12 whole + 12 split, 7.9 GiB |
| 3,048 MiB | not run | refused: everything movable (9,082 MiB) frees 26 MiB too little |
| 2,048 MiB | not run | refused: 1,026 MiB short |

The rows from 7,048 MiB down were planned with a profile left in the cache by the earlier test runs. Every run that answered
returned the same first 60 characters of reply to the same chat request ("say hi in five words") as the whole-layer
plan's run at 8,054 MiB. Speed at the floor is the slow end of the table: at 8,054 MiB free, three greedy requests of 64
tokens each, requests 2 and 3 (the first is cold):

| plan | decode |
|---|---:|
| whole-layer (12 layers on the host) | 2.8 tok/s (23.0 and 22.9 s for 64 tokens) |
| per-expert, no profile yet (by expert id) | 2.8 tok/s (23.2 s) |
| per-expert, profile learned by the run above | **3.4 tok/s** (18.6 s) |

The decode rates of the loads at the lower sizes (one cold 24-token request each, so rough) were 2.4 / 2.1 / 1.8 / 1.35 tok/s at
7,048 / 6,063 / 5,049 / 4,049 MiB free: the IQ3_S expert type has no specialised host kernel (the generic row-at-a-time path), so
this is the worst case for the host, not a figure for the Q8_K_XL file.

### Q8_K_XL on the 16 GB card

Defaults (ctx 65,536, DSpark k 3), the 40-token story prompt, 160 tokens, greedy; request 1 is cold, rows are requests 2-3.

| run | plan | decode | verify | drafts kept |
|---|---|---:|---:|---:|
| whole-layer | layers 1-5, 18-23 whole (11.3 GiB) | 9.1, 9.2 tok/s | 279, 261 ms | 74% |
| per-expert, first start (no profile), final constants | 5 whole (4 forced: BF16) + 7 split, +65.0 ms modelled | 9.3, 9.2 | 234, 232 | 79% |
| per-expert, profile learned on a code prompt, final constants | 4 whole + 8 split, +60.6 ms | 9.5, 9.4 | 301, 275 | 83% |
| per-expert, profile learned on this prompt, first constants | 4 whole + 12 split, +59.2 ms | 10.4, 10.4 | 223, 217 | 74% |
| per-expert, a profile pooled over several prompts, first constants (hand-off 200 us, no prior) | 4 whole + 12 split, +60.6 ms | 8.5, 8.5 | 384, 338 | 74% |

What this says, honestly. The per-expert plan is *not* a decode speed-up on a card the file already ran on: 9.2-9.5 against
9.1-9.2 is inside what the drafter's acceptance moves (74-83% for the same greedy request, because any change of arithmetic
shifts which drafts are accepted); the verify pass, the cleaner signal, is 13% shorter from a cold start, 20% shorter with a
same-prompt profile, and no shorter with another prompt's profile. The last row is why the constants are what they are: the
first constants (200 us a hand-off, no prior) trusted a profile pooled over earlier prompts, opened 17 layers (27 host visits
a token against 11 for the whole-layer plan) and decoded 7% slower. The hand-off was measured at 0.4-0.5 ms (resident IQ3_S
20 tok/s, one host layer 13-14, one host expert in each of 24 layers 11.5), set to 450 us, and the counts of a profile are
read with a prior of 8,000 routes a layer, so a few hundred tokens of one prompt are not believed about the next
(`inkplace::Params`; planning from one prompt's routing and paying under another's, modelled: 57.0 ms a token with no prior,
54.0-54.8 with it).

`--ctx 2048 --spec off`, a 1,904-token prompt (65 inventory lines, item 17 asked for), 64 tokens, single request:

`--ctx 2048 --spec off`, a 1,704-token prompt (58 inventory lines), one request of 343 tokens, run in the order whole-layer,
per-expert cold, per-expert with the profile that run left, whole-layer again, after a warm-up start so the page cache holds
the experts (the model spends all 343 tokens re-listing items, so this is a speed run, not an answer run):

| plan | experts on the host | prefill | decode |
|---|---|---:|---:|
| whole-layer (`LIMBO_INK_PLACEMENT=layers`), twice | layers 19-23, 8.1 GiB | 83.2, 84.9 tok/s | 8.2, 8.4 tok/s |
| per-expert, first start | 4 whole (BF16) + 2 split, 666 experts, 8.2 GiB, +48.8 ms modelled | 86.8 | 8.3 |
| per-expert, profile from the same prompt | 4 whole + 2 split, 665 experts, +46.6 ms | **90.8** | **8.6** |
| the release binary (`5f5b2da`), a 1,704-token prompt, two requests | layers 19-23 | 85.5, 86.4 | 8.3, 9.0 |

The prompt pass is 3-7% faster and decode is level: at this context only two layers are split, so there is little to
gain, and the plan's value here is that it frees the same bytes with fewer experts on the host. Answers: the 1,904-token
version of this prompt gave the identical reply ("Item 17 is in bin 36, shelf 7.") from the whole-layer and the first-start
per-expert plan, and a learned-profile plan took a different reasoning path (route flips, below) and ran out of its 2,048
tokens before concluding, so *that* case was not checked end to end; a short arithmetic question ("17 + 25", answer "42",
the same reasoning text) was identical between the whole-layer plan and the learned-profile plan.

**These figures do not reproduce the ones above.** The "Speed" section's 20.6 tok/s at `--ctx 2048` and 16.8 at the defaults
were measured earlier on 2026-12-02; in the evening the release binary gives 8.3-9.0 at `--ctx 2048` and this branch's
whole-layer plan 9.1-9.2 at the defaults, and the 81.9 tok/s prefill does reproduce (85-86). The CPU was 97% idle (governor `performance`), the host kernels
microbenchmark as they did (BF16 3.8 ms for 8 experts, NVFP4 0.3 ms an expert), and what had changed is the card: during the
evening runs it was 68% utilised by the desktop (Chrome's GPU process at ~70% SM, `mpv` decoding video). A host-layer pass
is many small launches with no CUDA graph, which share a GPU badly with another context; that is the probable cause and it
is not confirmed (the desktop was not stopped). Everything in this section is a same-day comparison under the same load, in an
interleaved order; the absolute tok/s are what this card did with a busy desktop, not what it does idle.

### Two bugs the measurements found

- **BF16 experts cannot stay on the card.** The device prompt path needs a grouped GEMM for the expert type, and BF16 has
  none (`gemm_supported`), so the Q8_K_XL file's layers 20-23 (BF16, 1,944 MiB each) must be wholly on the host. The first
  per-expert planner split one of them; the file loaded, every IQ3_S gate was green, and every prompt on the real file failed
  with `inkling2 device prefill failed`. `Layer::must_host` now encodes the rule (unit-tested in `ink_placement_test`).
- **The weights take more than their bytes.** Each tensor is a `cudaMalloc` of 2 MiB pages; on this file the load took ~240
  MiB more than the planner's sum. The whole-layer plan overshoots by up to a layer and hid it; the exact fit of the
  per-expert plan left 684 MiB free after the weights at `--ctx 2048` and the prompt pass ran out of memory. Counted now
  (`device_weight_bytes`), for the per-expert planner only.

### Correctness

| gate | result |
|---|---|
| `tests/ink_placement_test.cpp` | the planner: uniform traffic gives the old plan, skewed traffic is >5x cheaper, dead experts only, the BF16 forced layers, a short profile is not believed (>3x the trusting model's cost) and a long one is |
| `tests/ink_host_moe_test.cpp` | the `on_card` mask: masked-out pairs are neither read nor summed, against a double fold |
| `tests/cuda_ink_moe_test.cu` | the compact stack through `place_remap` equals the full stack with host weights zeroed, bit for bit, decode and rows; the route histogram; `add_into` (the kernels were mutation-checked and restored) |
| `tests/cuda_ink_place_test.cu` (IQ3_S file) | one model all-resident and with a quarter / three quarters / all of every layer's experts on the host, through `step`, `step_rows`, `prefill_rows` and a window after a piece: the greedy token agrees at every compared position; tight bounds where no route has flipped; the 32-token piece gated by what the same model moves under a one-notch rounding change (below); counts add up to what the pass routed |
| HTTP, Q8_K_XL, defaults and `--ctx 2048`, per-expert plan | every request completes; the 1,904-token prompt is answered |

Why a gate cannot be tighter: the router has many near-tied routes, so any arithmetic change flips a few. Measured with
per-run routing profiles on the IQ3_S file over 116 tokens: `LIMBO_INK_PLANES=1` (a coarser prompt-pass rounding, nothing on
the host) flips ~159 routes and moves a 32-token piece's last-row logits by 0.87; the host placements flip ~15 and move it by
0.13; the whole-layer path flips the same cells; three planes flip none (2.2e-3).

## Host kernels and segmented graphs (2026-12-03)

Same machine (RTX 4060 Ti 16 GB, CUDA 13.4.92, 32 GB RAM). Builds: **A** is the build installed on the box, `6e9ab26`
(per-expert placement, before this work); **B** is branch `ink-host-perf` on top of it. Server runs are interleaved A, B, A, B
in one session on 2026-12-03 with the same flags (`--ctx 4096 --spec off`), 64 greedy tokens per request, two requests per
start (the Q8_K_XL rows read the second, the first one pays for the page cache). **The GPU was not idle for any of them:** the display compositor, a browser
and a video player were using it (`nvidia-smi` read 100 % utilisation before every start, the browser's GPU process 99 % of the
SMs), so the absolute rates are those of a shared card, are not comparable with the rates above (other days, other load), and
only the A-against-B pairs mean anything. One request of the first A/B ran at 16 tok/s on A with the tiny-share placement, as
fast as the all-resident control (13.8-13.9 tok/s); it did not recur and I do not know why.

### Host decoders and the fused NVFP4 dot

`quants::dequant_row` had one plain loop per format. The grid and nibble formats now have AVX2 forms that produce exactly the
scalar bits (the scale expression of the scalar code is copied term for term, no FMA contraction is allowed to change it, the
kernels are compiled for `avx2` without `fma`); `quants::dequant_row_ref` keeps the scalar code as the reference the test
compares against. Single thread, a 2,304-element row, best of five passes (a throwaway harness, not in the tree, over 512
random rows per type; it counted 0 of 512 rows with a differing non-NaN value for every type):

| type | scalar ns/row | AVX2 ns/row | factor |
|---|---|---|---|
| IQ3_S | 9,746 | 598 | 16.3x |
| IQ3_XXS | 8,950 | 460 | 19.5x |
| IQ2_XXS / IQ2_XS / IQ2_S | 9,736 / 10,044 / 10,545 | 421 / 472 / 475 | 23.1x / 21.3x / 22.2x |
| IQ1_S | 1,918 | 529 | 3.6x |
| IQ4_NL / IQ4_XS | 1,154 / 1,161 | 238 / 228 | 4.8x / 5.1x |
| Q2_0 | 2,000 | 300 | 6.7x |
| Q2_K / Q3_K / Q4_K / Q5_K / Q6_K | 1,432 / 1,958 / 1,319 / 1,850 / 2,222 | 342 / 338 / 310 / 373 / 292 | 4.2x / 5.8x / 4.3x / 5.0x / 7.6x |
| Q8_0 | 991 | 223 | 4.5x |
| NVFP4 (decode alone) | 1,655 | 1,655 | 1.0x (not changed) |

NVFP4 is the Q8_K_XL file's expert type, and its decode was already vectorised. What changed is the dot: `HostMoe` decoded
a row to floats and then dotted it with each token's activation; the fused kernel dots the nibbles directly, with the same
two accumulators `dot_f32_avx2` uses, so the sum is the same bits. In a standalone copy of the kernel (`nvfp4fuse`, 40
repetitions): 393 against 204 ns per 2,304-element row (1.93x) and 194 against 103 ns per 1,152 (1.88x), bits identical.

Gates: `tests/quants_test.cpp` compares `dequant_row` with the scalar reference over 15 formats with finite scales, bit for bit,
and was mutation-checked (a deliberately wrong AVX2 form turned it red, 1 failed check; the unmutated binary passed);
`tests/ink_host_moe_test.cpp` runs the fused and the unfused NVFP4 dot (one token against two identical ones) and demands the
same bits (mutated: 4 failed checks; unmutated: passed). Corrupt files with a NaN or infinite scale may differ in the NaN's payload bits between the two forms; nothing
reads a NaN's payload.

End to end, A against B (default flags, no segmented graphs):

| scenario | prompt pass, 39 tokens | decode |
|---|---|---|
| IQ3_S file, half of every layer's experts on the host (`LIMBO_INK_HOST_EXPERTS=0.5`), 3 rounds, 6 requests per build | A 2.48-2.62 s (14.9-15.7 tok/s); B 0.71-0.77 s (50-55 tok/s): **3.4x** | A 2.7 tok/s; B 2.8-2.9 |
| IQ3_S file, 1 % on the host (a hand-off in every visit, almost no host work), 2 rounds | A 0.61-0.63 s; B 0.57-0.62 s | A 3.4-3.5; B 3.4-3.5 |
| Q8_K_XL (21 GB, the BF16 layers whole on the host, the NVFP4 ones split), 2 rounds, second request | A 1.21-1.23 s; B 1.18-1.19 s | A 6.2; B 6.2-6.3 |

So the decoders pay where the host does real work on many rows at once, the prompt pass; decode moves by a few percent on the
half-on-host placement and not at all on the others, because a token's 48 visits cost a hand-off each and a hand-off costs
about 6 ms on this shared card (the tiny-share case: 18.3 s for 64 tokens is 286 ms a token, 6 ms a visit; the resident control
is 72 ms a token), against a few tenths of a millisecond of host arithmetic. The first request after a start of Q8_K_XL is
slower for A in two of the pairs (13.6 s and 25.1 s of prefill against 1.3 s and 1.2 s): the page cache of the 21 GB file, which
the build that ran second found warm. That is the order of the runs, not the builds, and is not claimed.

### The CUDA graph in segments: built, tested; about 5 % faster on a lightly loaded card, half as fast in some runs, so off by default

The pass is captured as one graph more than it has hand-offs (49 where each of the 48 visit slots has one): the copies of the activation
down, an external event record (`cudaEventRecordWithFlags`, `cudaEventRecordExternal`), a segment break; the CPU waits on that
event, does its share, and launches the next segment. A capture that fails runs the pass launch by launch, never half of
each. `tests/cuda_ink_place_test.cu` checks that the graphs were really used (1 segment resident, 49 with a hand-off in every
visit, whole layers on the host included, 0 with `LIMBO_INK_GRAPH=0`) and that the logits through `step`, `step_rows`,
`prefill_rows` and a window after a piece are the same bits as launch by launch. They are.

They did not help on the heavily shared card. Interleaved, IQ3_S, 1 % of the experts on the host (24 split layers, 3 rounds, 2
requests each, 64 tokens; the same session and load as the tables above):

| | decode |
|---|---|
| A (installed) | 3.4-3.6 tok/s |
| B, launch by launch (the default) | 3.4-3.5 |
| B, segmented graphs | **1.8-1.9** |

Per hand-off the graph costs 11.3 ms against 5.9. A timed event before and one after each segment's launch (a throwaway, not
kept) read 11.0 ms between them on the GPU, equal to the CPU's wait of 10.9 ms: not launch overhead (the launch call returns in
17-23 us), not the host's work (a memset of the zero result: the share is tiny), but the segment itself running about twice as
long as the same kernels launched one by one. A segment is ~35 kernel nodes and ~14 memcpy nodes. I could not reproduce it
away from the server: a stand-alone harness with 49 distinct graph instances, 35 to 400 kernels per segment, tiny
device-to-device memcpy nodes or copy kernels, an external event node, pinned copies down and up, gave the same 4.9-7.2 ms a
visit for a graph as for launch by launch (the runs varied by that much between repeats, in both modes). **The cause is not known.**

**A lighter load, the same day (07:00, the shipped `main` binary `9dc222b`).** The card was less busy: `nvidia-smi` read 66 % before
each start (the browser's GPU process at 53 %, the compositor, the video player) instead of 100 % with the browser at 99 %.
Interleaved, IQ3_S, `--ctx 4096 --spec off`, 3 rounds, 2 requests each, 64 tokens:

| placement | launch by launch (default) | segmented (`LIMBO_INK_SEG_GRAPH=1`) |
|---|---|---|
| 1 % on the host (24 split layers) | 15.6-15.9 tok/s | 16.4, 16.5, 15.9, 15.9, 16.4, and 14.1 once |
| half of every layer's experts on the host | 12.4-12.7 | 13.1, 13.1, 13.1, 13.3, and **1.8, 1.8** in round 3 (both requests) |
| all resident (one graph either way; the load read 100 % here) | 13.9-14.7 | 13.8-14.2 |

So when it runs well the segmented graph is worth about 5 % of decode (a token is 63-64 ms launch by launch and 61-63 ms
segmented: about 2 ms, not the `~15-20 ms` this note gave for it before, which was off by an order of magnitude on this card), the
prompt pass is the same, and in one run of six the same half-as-fast collapse as in the first session came back, on a card whose
utilisation reading before the start was the same 66 % as the runs that went well. It is intermittent and tracks something about
what else is using the card that `nvidia-smi`'s utilisation figure does not show. It also shows how much of the first session's
absolute rates was the load: the same IQ3_S placements decode 15.9 and 12.5 tok/s at the lighter one, against 3.4 and 2.7 there.
Whether the segments win on a card nothing else uses is still unmeasured (this one was never idle, and I did not stop the user's
processes to make it so); a gain of a few percent with an occasional loss of half is not a default, so the segments stay in the
tree behind `LIMBO_INK_SEG_GRAPH=1` and a pass with experts on the host is launched one by one, as before. The test runs with the
opt-in on and has a check for the default.

### The rest of what was listed as not done

- **The same planner for `qwen4exp`.** Not an open item: `qwen4exp` already places per expert, by another mechanism (a slab per
  layer filled by decayed routing frequency, resident experts computed on the card, the rest on the CPU lane, with its own
  gates; `src/cuda/gpu_q4e.cu:318`, `docs/flash-next.md` 6.3-6.5). The inkling planner is a static choice per run from a
  routing profile; it does not replace that cache, and nothing was run to compare them.
- **A real 8 GB card.** Not measured and not measurable here: this box has one GPU, a 16 GB card. The simulation by holding
  memory remains the only evidence, and it does not take what a display and a context take on a real 8 GB card.
- **Mutation checks.** Nothing left unchecked in the gates: the kernels were mutation-checked, and so was the host share's add
  on the GPU path. Skipping the add for one-row decode, for 8-row `step_rows` and for prompt pieces (a temporary switch,
  removed) turned `cuda_ink_place_test` red on exactly the path it broke (6, 9 and 5 failed checks: the greedy token and the
  logit bars of `step`, `step_rows` and `prefill_rows` respectively); the same binary unmutated passed.
