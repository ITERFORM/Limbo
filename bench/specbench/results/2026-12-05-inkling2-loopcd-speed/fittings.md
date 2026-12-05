# specbench fittings — 2026-12-05

machine: NVIDIA GeForce RTX 4060 Ti, 16380 MiB, 615.71.09 · AMD Ryzen 7 3800X 8-Core Processor · 32802040 kB · Linux 7.2.7-zen1-1-zen
model: ~/.cache/huggingface/hub/models--agentionai--Inkling-2-Mini-AP-GGUF/snapshots/94a178b6dad70c9ecee7784cd4a9b9ebfa383f6c/Inkling-2-Mini-AP-Q3_K_XL.gguf · repo 8896233 · objective: eval_tps · 3 runs x 512 tokens

Correctness: every speculative config must match its plain twin's greedy text; stability: all runs of a config must agree. Failed rows leave the ranking and lead the report. One campaign is one sample: treat gaps inside the run spread as ties.

## profile code
**Excluded (failed the gates):**
- `baseline`: greedy text diverged from its plain twin

| rank | config | objective | depth | prefill tok/s | eval tok/s (min-max) | client | ttft | out | kv/planes/spec | correct | stable |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | `spec=off-loopcd-omega=0.5` | 38.40 | 2010 | 487.70 | 38.19-38.53 | 26.08 | 4.10 | 329 | auto/2/off | - | True |
| 2 | `spec=off-loopcd-omega=0.3` | 38.34 | 2010 | 492.28 | 38.29-38.40 | 26.92 | 4.08 | 363 | auto/2/off | - | True |
| 3 | `spec=off` | 38.29 | 2010 | 501.79 | 38.12-38.44 | 27.23 | 4.10 | 380 | auto/2/off | - | True |

**WINNER (code):** `spec=off-loopcd-omega=0.5` — 38.40 eval_tps
```bash
build/bin/tools/limbo_serve_gpu -m ~/.cache/huggingface/hub/models--agentionai--Inkling-2-Mini-AP-GGUF/snapshots/94a178b6dad70c9ecee7784cd4a9b9ebfa383f6c/Inkling-2-Mini-AP-Q3_K_XL.gguf --host 127.0.0.1 --port 49472 --ctx 65536 --slots 1 --min-free-gb 0.0 --vram-reserve-mib 768 --spec off --loopcd-omega 0.5
```

**Tape misses (the cache served nothing — every run re-prefilled the full prompt; a divergence that lost the tape, worth an engine look):**
- `baseline`: depth 2010, cached 0 of it, ttft_uncached 5.72s
- `spec=off`: depth 2010, cached 0 of it, ttft_uncached 4.06s
- `spec=off-loopcd-omega=0.3`: depth 2010, cached 0 of it, ttft_uncached 4.14s
- `spec=off-loopcd-omega=0.5`: depth 2010, cached 0 of it, ttft_uncached 4.18s

## profile prose
**Excluded (failed the gates):**
- `baseline`: greedy text diverged from its plain twin

| rank | config | objective | depth | prefill tok/s | eval tok/s (min-max) | client | ttft | out | kv/planes/spec | correct | stable |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | `spec=off` | 36.46 | 2055 | 445.36 | 36.41-36.50 | 23.86 | 4.50 | 307 | auto/2/off | - | True |
| 2 | `spec=off-loopcd-omega=0.3` | 36.36 | 2055 | 429.69 | 36.32-36.41 | 27.04 | 4.55 | 479 | auto/2/off | - | True |
| 3 | `spec=off-loopcd-omega=0.5` | 36.21 | 2055 | 453.35 | 36.11-36.35 | 24.69 | 4.67 | 357 | auto/2/off | - | True |

**WINNER (prose):** `spec=off` — 36.46 eval_tps
```bash
build/bin/tools/limbo_serve_gpu -m ~/.cache/huggingface/hub/models--agentionai--Inkling-2-Mini-AP-GGUF/snapshots/94a178b6dad70c9ecee7784cd4a9b9ebfa383f6c/Inkling-2-Mini-AP-Q3_K_XL.gguf --host 127.0.0.1 --port 49472 --ctx 65536 --slots 1 --min-free-gb 0.0 --vram-reserve-mib 768 --spec off
```

**Tape misses (the cache served nothing — every run re-prefilled the full prompt; a divergence that lost the tape, worth an engine look):**
- `baseline`: depth 2055, cached 0 of it, ttft_uncached 6.34s
- `spec=off`: depth 2055, cached 0 of it, ttft_uncached 4.67s
- `spec=off-loopcd-omega=0.3`: depth 2055, cached 0 of it, ttft_uncached 4.84s
- `spec=off-loopcd-omega=0.5`: depth 2055, cached 0 of it, ttft_uncached 4.59s

## profile tools
**Excluded (failed the gates):**
- `baseline`: greedy text diverged from its plain twin

| rank | config | objective | depth | prefill tok/s | eval tok/s (min-max) | client | ttft | out | kv/planes/spec | correct | stable |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | `spec=off-loopcd-omega=0.5` | 36.80 | 2017 | 433.95 | 36.73-36.87 | 26.24 | 4.43 | 399 | auto/2/off | - | True |
| 2 | `spec=off-loopcd-omega=0.3` | 36.68 | 2017 | 437.70 | 36.46-36.79 | 27.73 | 4.54 | 512 | auto/2/off | - | True |
| 3 | `spec=off` | 36.55 | 2017 | 435.77 | 36.42-36.65 | 24.86 | 4.47 | 347 | auto/2/off | - | True |

**WINNER (tools):** `spec=off-loopcd-omega=0.5` — 36.80 eval_tps
```bash
build/bin/tools/limbo_serve_gpu -m ~/.cache/huggingface/hub/models--agentionai--Inkling-2-Mini-AP-GGUF/snapshots/94a178b6dad70c9ecee7784cd4a9b9ebfa383f6c/Inkling-2-Mini-AP-Q3_K_XL.gguf --host 127.0.0.1 --port 49472 --ctx 65536 --slots 1 --min-free-gb 0.0 --vram-reserve-mib 768 --spec off --loopcd-omega 0.5
```

**Tape misses (the cache served nothing — every run re-prefilled the full prompt; a divergence that lost the tape, worth an engine look):**
- `baseline`: depth 2017, cached 0 of it, ttft_uncached 6.14s
- `spec=off`: depth 2017, cached 0 of it, ttft_uncached 4.69s
- `spec=off-loopcd-omega=0.3`: depth 2017, cached 0 of it, ttft_uncached 4.66s
- `spec=off-loopcd-omega=0.5`: depth 2017, cached 0 of it, ttft_uncached 4.70s

