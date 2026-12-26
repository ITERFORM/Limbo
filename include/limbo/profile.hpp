// Copyright (c) 2026 ITERFORM. SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-ITERFORM-Commercial
// limbo/profile.hpp — the settled-configuration profile: measure once, bake in, auto-load at boot.
//
// A profile is a flat key=value file in ~/.config/limbo/profiles/ (or $LIMBO_PROFILE_DIR). It is keyed by
// the model's architecture and geometry (arch + n_embd + n_vocab), the same key hf::zoo() uses for its
// drafter table, so a fine-tune of a model the zoo knows inherits the profile settled for its base. At
// boot the serve loads the one matching profile and applies it; an explicit --flag on the command line
// always wins over the profile (the flag was set, so the profile does not touch that field).
//
// The format is deliberately trivial — one `key = value` per line, `#` comments — because the serve has
// no JSON/TOML library (third_party holds only stb) and a profile must be readable and writable by hand
// and by bench/specbench alike.
//
//   [profile]
//   arch       = qwen4exp                      # required: general.architecture
//   n_embd     = 2048                          # optional: <arch>.embedding_length (0/absent: any)
//   n_vocab    = 248320                        # optional: tokenizer.ggml.tokens size (0/absent: any)
//   corpus     = /path/to/corpus.bin           # --suffix-corpus: the wide speculation tape
//   corpus_build = <command>                   # the build recipe for corpus (profile-only, no flag): when the corpus is missing at boot the serve forms it with this command ({model}/{corpus} are substituted); with no recipe the corpus is dropped and the wide tape stays off
//   wide_horizon = 127                         # --wide-horizon (8..127)
//   ctx        = max                           # --ctx: max (autofit to the card), auto, or N
//   kv         = auto                          # --kv: auto|f16|q8|q4|limbus ("seal4" is the deprecated alias for "limbus"; canonicalized on load)
//   spec       = auto                          # --spec: auto|mtp|ngram|dflash|dspark|off
//   ext_gate   = 1.015                         # --ext-gate
//   ext_max    = 4                             # --ext-max (0..4)
//   bypass_min = 7                             # --bypass-min (0..64)
//   ngram_n    = 0                             # --ngram-n
//   ngram_max  = 0                             # --ngram-max (0..7)
//   draft_quant = auto                         # --draft-quant: auto|native|q8|bf16
//   slots      = auto                          # --slots: auto or N
//   checkpoints = 8                            # --checkpoints
//   vram_reserve_mib = 256                     # --vram-reserve-mib
//   min_free_gb = 0                            # --min-free-gb: the GPU VRAM floor (0: weights + 1 GiB)
//   max_ctx    = 262144                        # --max-ctx: the context cap the operator may raise
//   prefill_planes = 2                         # --prefill-planes (1..3): batched-prefill activation planes
//   draft_model = none                         # --draft-model: pin the drafter, or "none" to disable the zoo's
//   draft_vocab = 0                            # --draft-vocab N
//   draft_k    = 0                             # --draft-k (0..7)
//   loopcd_omega = 0                           # --loopcd-omega (0..4, 0: off)
//   loopcd_ref_iter = 1                        # --loopcd-ref-iter (>= 1)
//   preserve_thinking = on                     # --preserve-thinking: on|off
//   checkpoint_gap = 0                         # --checkpoint-gap: tokens
//   mmproj     = /path/to/mmproj.gguf          # --mmproj: the vision projector
//   vision_max_tokens = 128                    # --vision-max-tokens
//   vision_threads = 0                         # --vision-threads (0: the machine's)
//   max_tokens = 0                             # --max-tokens: default max tokens per request (0: until context full)
//
// `ctx = max` is the autofit: the context the backend fitted to the card (the serve's --ctx max path).
#pragma once

#include <cstdint>
#include <set>
#include <string>
#include <string_view>

namespace limbo::serve {

struct MainOptions;

// The profile directory: $LIMBO_PROFILE_DIR when set, else ~/.config/limbo/profiles. Empty when neither
// resolves (no HOME), so the caller treats "no directory" as "no profiles".
std::string profile_dir();

// Loads the profile matching the model's architecture and geometry from the profile directory and applies
// it to `o`. `set_fields` names the MainOptions fields an explicit --flag already set; those are never
// overridden (the flag won). When a profile is applied, `applied` receives its file name and the list of
// fields it set (for the boot log). Returns true when a matching profile was found and applied.
//
// The match mirrors hf::zoo(): arch must be equal; n_embd and n_vocab match when the profile names them
// (non-zero), and are ignored when it does not. The first matching file (by name order) wins.
bool load_profile(std::string_view arch, int64_t n_embd, int64_t n_vocab, MainOptions& o,
                  const std::set<std::string>& set_fields, std::string* applied, std::string* err);

// Settles a default profile for a model no profile matched, so `limbo -hf <model>` configures itself
// instead of running on bare defaults. The profile is written to the profile directory (created when
// missing) under a name derived from the architecture and geometry, and is applied to `o` at once (the
// same fields load_profile would set). It carries only the safe, measured-free defaults: the context the
// stack fits, the K/V format the backend auto-picks, and the speculation the zoo's drafter implies. It
// deliberately carries NO corpus and NO corpus_build: the corpus input text is the operator's to choose,
// so a settled profile leaves the wide tape off until a recipe is settled beside it. Returns the written
// file's path, or empty when the profile directory cannot be resolved or written.
std::string settle_profile(std::string_view arch, int64_t n_embd, int64_t n_vocab, MainOptions& o,
                           const std::set<std::string>& set_fields, std::string* err);

}  // namespace limbo::serve