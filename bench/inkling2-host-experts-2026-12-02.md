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
When that does not fit, it moves whole layers' routed experts to the host, the layers outside the loop with the most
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
  about 7,900 MiB free however much RAM there is. Placing single experts instead of whole layers (what `qwen4exp` does),
  including inside the loop, is what would lower the floor; it is not built.
- Not shown: speed at the floor (every host layer is a hand-off, so expect the slow end of the table above), the answers'
  quality (only that a reply came back), an actual 8 GB card (its context and display take memory this simulation does
  not), and any GPU older than Ampere, which the kernels do not build for (`mk/cuda.mk`).

## What is not done

- A CUDA graph in segments between the hand-offs (the pass minus the host layers, captured piecewise).
- A fused NVFP4 dot on the host (today a row is decoded to floats, then dotted with each token's activation; the BF16 layers
  take a direct AVX2 dot).
- Host layers inside the loop (they would be read three times a token).
- The generic path for the other weight types (IQ1_S / IQ2 / IQ3 / K-quants) decodes a row at a time through
  `quants::dequant_row`: correct and gated, a few times slower than BF16. Only the Q8_K_XL and IQ3_S files were run with it.
