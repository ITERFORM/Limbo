# Contributing to Limbo

Limbo is dual-licensed: [AGPL-3.0-or-later or a commercial license from ITERFORM](LICENSE). Offering the
second option means ITERFORM must be able to license every line in the tree under both. So a contribution
is accepted on these terms, and by sending one you agree to them:

1. **You wrote it, or you have the right to submit it.** If it is derived from someone else's work, say so in
   the pull request and name the license.
2. **It is licensed under AGPL-3.0-or-later** like the rest of the project.
3. **You also grant ITERFORM a perpetual, worldwide, non-exclusive, royalty-free, irrevocable license** to
   use, modify, sublicense and distribute your contribution under any terms, including the commercial license
   described in [`LICENSE`](LICENSE). You keep your copyright.

If your employer has rights in your work, the pull request needs their agreement to the same terms.

## The clean-room rule

Limbo is written from scratch. Read [`docs/CLEANROOM.md`](docs/CLEANROOM.md) before you write anything that
touches a format, a kernel or a measurement: no code from llama.cpp, ggml or the donors in
[`docs/donors/`](docs/donors) goes into this tree, and a contributor who has read a donor's source does not
write the matching part. The only third-party material is what [`THIRD_PARTY_NOTICES`](THIRD_PARTY_NOTICES)
lists.

## Before you open a pull request

- `make test` passes. CUDA tests skip when there is no GPU or model file.
- Any CUDA kernel change must pass `make cuda-contract` (all 21 zero-model-file CUDA kernel suites: GEMV/GEMM/frag `C=1..16` bit-identity, `gemv_dual`, `accumulate=true`, odd-`n_out` canary bounds, strided `x_stride`/`y_stride`, MoE/IQ/MXFP4/TQ/MMA, Attention/Limbus/QSA/Host-KV/SWA/Elastic/Paged, `ops`/`dec_small`, DFlash2, and Inkling-2 — zero failures and zero unexpected skips allowed, ~20 s on any GPU).
- A change to a claim in the README keeps the claims gate green (`scripts/readme_claims.py`).
- New source files start with the banner the others carry:

      // Copyright (c) 2026 ITERFORM. SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-ITERFORM-Commercial

  (`#` instead of `//` in Python and shell.)

Questions about licensing, or about a commercial license: **info@mazemaker.online**.
