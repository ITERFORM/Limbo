# Prompt attention: 4 warps a block or 2 (2026-12-02)

Pull request #1 (Pascal, Volta, Turing support) cut `attention_tc_kernel` from 4 warps a block to 2 so its Q staging
(33,792 B instead of 67,584 B) fits the 48 KB of dynamic shared memory a Pascal part has, for every architecture. This note
measures what that costs on an Ampere-class card and says what the tree does about it.

Machine: RTX 4060 Ti 16 GB (`sm_89`, 16,380 MiB), CUDA 13.4.92, driver 615.71.09. The desktop used the card while this ran
(`nvidia-smi` showed 66-68% utilisation from the browser and a video player), so the absolute times are those of a busy
card; every row below is from the same session, interleaved (three rounds of each configuration in turn), and the best of 40
timed calls after 5 warm-ups is reported.

Harness: `bench/attn_warps_ab.cu` (build line in its header). Shapes are the ones `tests/cuda_attn_test.cu` uses (16 query
heads, 2 KV heads, head dim 256), through `ops::attention_rows`. "original" is the kernel before the PR (4 warps, grid of 64
rows), "gated" is this tree's default (4 warps wherever the device opts in to 67,584 B of dynamic shared memory), "2 warps"
is `LIMBO_ATTN_WARPS=2`, which is what the PR's launch is, on any card.

| shape | original | gated (default) | 2 warps (the PR's launch) |
|---|---:|---:|---:|
| 2,048 rows from position 0, exact | 2.91 ms | 2.91 ms | 3.16 ms (+8%) |
| 2,048 rows from position 0, 1-plane | 2.08 ms | 2.08 ms | 2.07 ms |
| 512 rows from position 8,192, exact | 5.76 ms | 5.75 ms | 9.96 ms (+73%) |
| 512 rows from position 8,192, 1-plane | 3.75 ms | 3.75 ms | 3.84 ms (+2%) |
| 100 rows, 37 rows (ragged tails) | 0.037 ms | 0.037 ms | 0.039 ms |

The output hash of every shape (FNV over the output bytes) is identical in all three columns: each warp owns 16 query rows and
nothing crosses warps, so the launch geometry changes the time and not one bit. `tests/cuda_attn_test.cu` checks both
launches against its double-precision reference (it runs a second time in a second process with `LIMBO_ATTN_WARPS=2`).

What the tree does: `attn_warps()` in `src/cuda/ops_rows.cu` picks 4 warps where `cudaDevAttrMaxSharedMemoryPerBlockOptin`
allows 67,584 B (every `sm_80` and newer part, and Volta's 96 KB) and 2 where it does not (Pascal's 48 KB, Turing's 64 KB), once
a process. On this card the default is the original launch, bit for bit and as fast.

Not measured: any card below Ampere. The 2-warp launch was run here on an `sm_89` card only (to prove it equals the 4-warp
one), and the contributor's own runs were on one GTX 1080 with CUDA 12.4.
