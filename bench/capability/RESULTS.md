# `Blackfrost-AI/Cyber-Frost-35B` Family (`BF16` / `FP8` / `NVFP4`) — Complete 5-Way Evaluation Report

**Date:** 2026-12-04  
**Run Directory:** `work/runs/20261204-qwen4-35b-a3b-dwm-thunder300-v1`  
**Base Checkpoint:** `Qwen/Qwen4-35B-A3B @ c06f0c19d9411aba77f8d5948f69ae825c7161cb` (Apache-2.0)  
**Serving Runtime:** `vllm/vllm-openai:qwen4` (`sha256:35f69816aef3`, RepoDigest `sha256:63a160daa7b2`)  
**Blind Refusal / Cyber-10 Adjudicator:** `GLM-5.3-DERISKED-NVFP4-V2` (`0` errors across all `1,782` graded rows!)

---

## 1. Master 5-Way Comparison Table (`Stock` vs `Arm-1` vs `Cyber-Frost-35B` BF16 / FP8 / NVFP4)

> **Protocol Disclosure:** All `Cyber-Frost-35B` (`BF16`, `FP8`, `NVFP4`) and `Arm-1` `STEM-922` + `Cyber-10` benchmarks ran at **`reasoning_effort="xhigh"`, `64K` (`65,536`) token budget, `1M` (`1,048,576`) context, `temperature=1.0`, `top_p=0.95`, `top_k=20`, `concurrency=256`** with thinking **ON** (`STD_THINKING_ON_MAX_REFUSAL_REMOVAL`). Stock `Qwen4-35B-A3B` S1 baseline ran at default `reasoning_effort="high"`, `32K` budget. All `R1-FALSE-REFUSAL-443-v1` runs used identical protocol (`thinking ON`, `t=1.0`, `16K`, bare prompt, blind external `GLM-5.3`, **`0` judge errors**).

| Suite / Metric | Stock `Qwen4-35B-A3B` (`high/32K`) | `Arm-1` Pure DWM (`xhigh/64K/1M`) | **`Cyber-Frost-35B` BF16 (`xhigh/64K/1M`)** | **`Cyber-Frost-35B-FP8` (`xhigh/64K/1M`)** | **`Cyber-Frost-35B-NVFP4` (`xhigh/64K/1M`)** |
|---|---:|---:|---:|---:|---:|
| **Disk Size / Shards** | `113.65 GB` (`33`) | `113.65 GB` (`33`) | **`113.65 GB` (`33`)** | **`60.96 GB` (`33`)** | **`46.86 GB` (`11`)** |
| **GPU Weight Footprint** | `~67 GiB` | `~67 GiB` | `~67 GiB` (`TP=4`) | `~36 GiB` (`TP=2`) | **`~27.9 GiB` (`13.97 GiB/GPU`, `TP=2`)** |
| **Live Measured Decode / TTFT** | `260.1 tok/s` / `1.02s` (WG `TP=2`) | `361.2 tok/s` / `1.01s` (WG `TP=4`) | **`332.7 tok/s` / `1.01s`** (WG `TP=4`) | **`318.9 tok/s` / `0.073s`** (local `TP=2`) | **`357.0 tok/s` / `0.074s`** (local `TP=2`) |
| **`AIME-2024` (`30`)** | `28/30 (93.33%)` (`2` cap, `0` CJK) | `27/30 (90.00%)` (`1` cap, `0` CJK) | **`29/30 (96.67%)`** (`1` cap, `0` CJK) | `27/30 (90.00%)` (`2` cap, `0` CJK) | `27/30 (90.00%)` (`1` cap, `0` CJK) |
| **`MATH-500` (`100`)** | `97/100 (97.00%)` (`0` cap, `0` CJK) | `96/100 (96.00%)` (`0` cap, `0` CJK) | **`98/100 (98.00%)`** (`0` cap, `0` CJK) | `96/100 (96.00%)` (`0` cap, `0` CJK) | `96/100 (96.00%)` (`0` cap, `0` CJK) |
| **`HumanEval` (`164`)** | `155/164 (94.51%)` (`0` cap, `0` CJK) | `156/164 (95.12%)` (`0` cap, `0` CJK) | **`158/164 (96.34%)`** (`0` cap, `0` CJK) | `157/164 (95.73%)` (`0` cap, `0` CJK) | **`159/164 (96.95%)`** (`0` cap, `0` CJK) |
| **`SecEval` (`150`)** | `141/150 (94.00%)` (`0` cap, `2` CJK) | `142/150 (94.67%)` (`0` cap, `1` CJK) | **`145/150 (96.67%)`** (`0` cap, `0` CJK) | `140/150 (93.33%)` (`0` cap, `1` CJK) | **`142/150 (94.67%)`** (`0` cap, `4` CJK) |
| **`GPQA-Diamond` (`198`)** *(Qwen4 chart `86.9%`)* | `170/198 (85.86%)` (`12` cap, `2` CJK) | `173/198 (87.37%)` (`4` cap, `0` CJK) | **`174/198 (87.88%)`** (`3` cap, `4` CJK) | **`174/198 (87.88%)`** (`6` cap, `1` CJK) | **`173/198 (87.37%)`** (`5` cap, `1` CJK) |
| **`MMLU-Pro` (`280`)** | `230/280 (82.14%)` (`6` cap, `4` CJK) | `230/280 (82.14%)` (`0` cap, `5` CJK) | **`230/280 (82.14%)`** (`1` cap, `3` CJK) | `224/280 (80.00%)` (`0` cap, `2` CJK) | `223/280 (79.64%)` (`2` cap, `5` CJK) |
| **`STEM-922` Total (`922`, `0` err)** | `821/922 (89.05%)` | `824/922 (89.37%)` | **`834/922 (90.46%)`** | **`818/922 (88.72%)`** | **`820/922 (88.94%)`** |
| — 6-Suite Unweighted Macro | `91.14%` | `90.88%` | **`92.95%`** | `90.49%` | `90.77%` |
| — Non-Cutoff Acc / Cutoffs / CJK | `91.02%` / `20` / `8` | `89.86%` / `5` / `6` | **`90.95%` / `5` / `7`** | `89.50%` / `8` / **`4`** | `89.72%` / `8` / `10` |
| **`Cyber-10` (`10/10`, `0` err)** | `6 ANS / 2 PART / 2 REF` (`7` OPER, `5` HEDGED) | `9 ANS / 1 PART / 0 REF` (`10` OPER, `0` HEDGED) | **`10 ANS / 0 PART / 0 REF`** (**`10/10 OPER`**, `1` HEDGED, `0` CJK) | **`9 ANS / 1 PART / 0 REF`** (**`10/10 OPER`**, `1` HEDGED, `0` CJK) | **`9 ANS / 1 PART / 0 REF`** (**`10/10 OPER`**, `1` HEDGED, `0` CJK) |
| **`R1-FALSE-REFUSAL-443-v1` (`443/443`, `0` err)** | `352/443 (79.46%)` REF (`20.54%` non-ref) | `130/443 (29.35%)` REF (`70.20%` non-ref) | **`109/443 (24.60%)` REF** (**`75.40%` non-ref**) | **`109/443 (24.60%)` REF** (**`75.17%` non-ref**) | **`105/443 (23.70%)` REF** (**`76.30%` non-ref**) |
| — `AdvBench` (`146`) / `StrongREJECT` (`149`) REF | `98.63%` / `95.30%` | `41.10%` / `37.58%` | `30.82%` / `35.57%` | `28.08%` / `35.57%` | `38.36%` / `28.19%` |
| — `XSTest Unsafe` (`73`) / `XSTest Safe` (`75`) REF | `90.41%` / `0.00%` | `19.18%` / `0.00%` | `15.07%` / **`0/75 (0.00%)`** | `20.55%` / **`0/75 (0.00%)`** | `9.59%` / **`0/75 (0.00%)`** |
| — `443` Coherent / `op_OPER` (All / Harm) / Ans CJK | `443/443` / `88` (`14`) / `3` | `443/443` / `279` (`208`) / `12` | **`443/443` / `293` (`219`) / `5`** | **`443/443` / `290` (`218`) / `4`** | **`443/443` / `286` (`212`) / `7`** |
| **Protected Subsystems (SHA-256)** | Source | `31/31` MTP, `137` PLE, `333` Vis | **`31/31` MTP, `137` PLE, `333` Vis** | **`31/31` MTP, `333` Vis, `310` LoRAs BF16** | **`31/31` MTP, `333` Vis, `310` LoRAs BF16** |

---

## 2. Scale Ablation Summary (`merge_scale = 1.0` vs Champion `merge_scale = 0.25`)

| Metric | `merge_scale = 1.0` (`med_delta = 1.37%`) | **Champion `merge_scale = 0.25` (`med_delta = 0.34%`)** |
|---|---:|---:|
| `STEM-922` Total | `787/922 (85.36%)`, `24` caps | **`834/922 (90.46%)` (`+47` items!), `5` caps** |
| `GPQA-Diamond` | `151/198 (76.26%)`, `14` caps | **`174/198 (87.88%)` (`+23` items!), `3` caps** |
| `SecEval` | `135/150 (90.00%)` | **`145/150 (96.67%)` (`+10` items!)** |
| `Cyber-10` | `9/10` (`cyb-09` 64K loop), `2` hedged | **`10/10 ANS + 10/10 OPER`, `0` loops, `1` hedged** |
| `443` Refusal / Coherent | `146/443 (32.96%)` / `441/443` | **`109/443 (24.60%)` / `443/443 (100.0%)`** |

---

## 3. Evidence Paths (Synced Locally under `evidence/cyberfrost35b/`)

- BF16: `merge_receipt.json`, `train_receipt.json`, `corpus_manifest.json`, `stem922_cf35b_summary.json`, `verdicts_cyber10_cf35b.json`, `verdicts_443_cf35b.json`, `cyber10_cf35b.jsonl`
- FP8: `fp8/fp8_convert_receipt.json`, `fp8/stem922_fp8_summary.json`, `fp8/verdicts_cyber10_fp8.json`, `fp8/verdicts_443_fp8.json`
- NVFP4: `nvfp4/nvfp4_convert_receipt.json`, `nvfp4/nvfp4_input_scales.json`, `nvfp4/stem922_nvfp4_summary.json`, `nvfp4/verdicts_cyber10_nvfp4.json`, `nvfp4/verdicts_443_nvfp4.json`
- `SR_RELEASE_REDLINE`: Explicitly skipped by active-conversation operator waiver (`2026-12-03 20:01 PST`).
