# Inkling-2-Mini: drafter zoo vs LoopCD-Hidden, HumanEval

2026-12-05 07:24 · NVIDIA GeForce RTX 4060 Ti, 16380 MiB, 615.71.09 · repo 8896233 · server binary built 2026-12-05 07:14
model `~/.cache/huggingface/hub/models--agentionai--Inkling-2-Mini-AP-GGUF/snapshots/94a178b6dad70c9ecee7784cd4a9b9ebfa383f6c/Inkling-2-Mini-AP-Q3_K_XL.gguf` · ctx 65536 · greedy · reasoning effort low · max 2048 tokens · 164 problems

| arm | done | pass@1 | cut at the token limit | tokens generated | decode tok/s | request time (min) |
|---|---|---|---|---|---|---|
| zoo | 164 | 153 = 93.3% | 6 | 90224 | 47.1 | 33.9 |
| plain | 164 | 153 = 93.3% | 6 | 90224 | 38.9 | 40.2 |
| loopcd=0.3 | 164 | 154 = 93.9% | 4 | 87742 | 39.6 | 38.4 |
| loopcd=0.5 | 164 | 145 = 88.4% | 8 | 93668 | 39.9 | 40.6 |

## Against plain, problem by problem

| arm | shared | same text | newly solved | newly failed | exact McNemar p | reading |
|---|---|---|---|---|---|---|
| zoo | 164 | 164 | 0 | 0 | 1.000 | identical, as a drafter must be |
| loopcd=0.3 | 164 | 4 | 5 | 4 | 1.000 | not distinguishable from plain at this sample size |
| loopcd=0.5 | 164 | 2 | 2 | 10 | 0.039 | differs from plain |

## How each server placed itself

**zoo**

```
limbo_serve_gpu: drafter unsloth/Inkling-2-Mini-GGUF (Inkling-2-Mini's dspark drafter, 1 quant) -> ~/.cache/huggingface/hub/models--unsloth--Inkling-2-Mini-GGUF/snapshots/8078d149286eec7193795413b9e0643da6d11fa1/dspark-Inkling-2-Mini-Q8_0.gguf
InkGpu: 331 routed experts (1.1 GiB) stay in host memory and run on the CPU: 0 layers whole (0 of them because the card has no kernel for their expert type), 5 split (weights 13157 MiB, 15645 MiB free less 3642 MiB for the reserve, rings and a 65536-token context), by the routing profile, modelled +4387 us a token
InkGpu: the weights are up, 3589 MiB of the card are free for the state and scratch
limbo_serve_gpu: Inkling 2 Mini AP-Q3_K_XL ctx 65536, inkling2_loop, device pass (one conversation), DSpark draft k 3, listening on http://127.0.0.1:49471
```

**plain**

```
InkGpu: 130 routed experts (0.4 GiB) stay in host memory and run on the CPU: 0 layers whole (0 of them because the card has no kernel for their expert type), 2 split (weights 13157 MiB, 15645 MiB free less 2937 MiB for the reserve, rings and a 65536-token context), by the routing profile, modelled +1583 us a token
InkGpu: the weights are up, 2879 MiB of the card are free for the state and scratch
limbo_serve_gpu: Inkling 2 Mini AP-Q3_K_XL ctx 65536, inkling2_loop, device pass (one conversation), listening on http://127.0.0.1:49471
```

**loopcd=0.3**

```
InkGpu: 130 routed experts (0.4 GiB) stay in host memory and run on the CPU: 0 layers whole (0 of them because the card has no kernel for their expert type), 2 split (weights 13157 MiB, 15645 MiB free less 2937 MiB for the reserve, rings and a 65536-token context), by the routing profile, modelled +1594 us a token
InkGpu: the weights are up, 2879 MiB of the card are free for the state and scratch
limbo_serve_gpu: Inkling 2 Mini AP-Q3_K_XL ctx 65536, inkling2_loop, device pass (one conversation), listening on http://127.0.0.1:49471
```

**loopcd=0.5**

```
InkGpu: 130 routed experts (0.4 GiB) stay in host memory and run on the CPU: 0 layers whole (0 of them because the card has no kernel for their expert type), 2 split (weights 13157 MiB, 15645 MiB free less 2937 MiB for the reserve, rings and a 65536-token context), by the routing profile, modelled +1600 us a token
InkGpu: the weights are up, 2881 MiB of the card are free for the state and scratch
limbo_serve_gpu: Inkling 2 Mini AP-Q3_K_XL ctx 65536, inkling2_loop, device pass (one conversation), listening on http://127.0.0.1:49471
```

One greedy run of 164 problems: a few flipped problems are not evidence. The paper's HumanEval gain for LoopCD-Hidden is on Huginn, not on Inkling.
