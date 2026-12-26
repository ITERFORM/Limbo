#!/usr/bin/env python3
# Copyright (c) 2026 ITERFORM. SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-ITERFORM-Commercial
"""Adaptive, capability-aware Limbo GPU autotuner.

Drop-in companion for bench/specbench/specbench.py.  It deliberately keeps the
specbench measurement API and artifacts, but replaces the old staged/Cartesian
search with a bounded adaptive search.

Default invocation (through specbench.py):
    python3 bench/specbench/specbench.py --model MODEL.gguf

The hard wall-clock ceiling is 15 minutes.  --budget-minutes may lower that
ceiling but can never raise it or disable it.

All presets share the same search dimensions.  Presets are seed configurations
and scheduling policies, not feature filters.  The controller measures the
seeds, learns which dimensions matter on this host/model, expands around the
current winner, tests selected interactions, and reserves time for final checks.

This file does not pretend a value is supported merely because it appears in
this search catalog.  The server's --help surface is queried, known current
Limbo options are added as compatibility candidates, and rejected/unsupported
values are recorded rather than repeatedly launched.
"""
from __future__ import annotations

import atexit
import hashlib
import heapq
import itertools
import json
import os
import random
import re
import shutil
import statistics
import subprocess
import time
from pathlib import Path
from typing import Iterable

DEFAULT_PROFILES = "tools,code,prose"
FILLER_EXT = {".c", ".cc", ".cpp", ".h", ".hpp", ".cu", ".cuh", ".py", ".md", ".txt", ".cmake", ".sh", ".json", ".jsonl", ".yaml", ".yml", ".toml"}

AUTOTUNE_VERSION = "2026-12-25-model-aware-hidden-search-v6"
ENV_UNSET = "__unset__"
DEFAULT_BUDGET_SECONDS = 15 * 60
MAX_FINAL_RESERVE_SECONDS = 180.0
CLEANUP_RESERVE_SECONDS = 60.0


def _model_id(args) -> str:
    return str(getattr(args, "model", "") or "").strip()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _model_slug(model: str) -> str:
    """Stable family slug from either a GGUF path or org/repo[:variant]."""
    value = model.rsplit("/", 1)[-1].split(":", 1)[0]
    value = re.sub(r"\.(gguf|safetensors|bin)$", "", value, flags=re.I)
    value = re.sub(r"[^a-zA-Z0-9]+", "-", value).strip("-").lower()
    # Remove quant/context/build suffixes while retaining the identifying family.
    value = re.sub(r"-(?:nvfp\d+|fp\d+|q\d+(?:_[a-z0-9]+)?|iq\d+[^-]*|[0-9]+k|\d+b|ple|instruct|chat|gguf).*$", "", value)
    return value or "model"


def _family_tokens(model: str) -> set[str]:
    slug = _model_slug(model)
    stop = {"the", "model", "gguf", "limbo", "corpus", "suffix", "dflash", "draft", "nvfp4", "q8", "q4", "bf16"}
    return {part for part in slug.split("-") if len(part) >= 3 and part not in stop}


def resolve_model_artifact(model: str) -> str | None:
    """Resolve a local GGUF for a path, HF repo reference, or Limbo model cache."""
    raw = os.path.expanduser(str(model).strip())
    path = Path(raw)
    variant = ""
    repo = raw
    if ":" in raw and "/" in raw:
        repo, _, variant = raw.partition(":")
    if path.is_file() and path.suffix.lower() == ".gguf":
        return str(path.resolve())

    family = _family_tokens(model)

    def choose(items: list[Path]) -> str | None:
        ranked = []
        for item in items:
            try:
                if not item.is_file() or item.suffix.lower() != ".gguf":
                    continue
                if variant and variant.lower() not in item.name.lower():
                    continue
                label = str(item).lower()
                overlap = sum(token in label for token in family)
                if family and overlap < min(2, len(family)):
                    continue
                ranked.append((overlap, item.stat().st_mtime, item))
            except OSError:
                continue
        if not ranked:
            return None
        return str(max(ranked, key=lambda row: (row[0], row[1]))[2].resolve())

    if path.is_dir():
        direct = list(path.glob("*.gguf"))
        selected = choose(direct)
        if selected:
            return selected
        try:
            selected = choose(list(path.glob("**/*.gguf"))[:2048])
            if selected:
                return selected
        except OSError:
            pass

    # The canonical HF hub layout is checked first because it carries the exact
    # repository identity, rather than relying on a filename-only guess.
    cache_roots = []
    for key in ("HUGGINGFACE_HUB_CACHE", "HF_HUB_CACHE"):
        if os.environ.get(key):
            cache_roots.append(Path(os.path.expanduser(os.environ[key])))
    if os.environ.get("HF_HOME"):
        cache_roots.append(Path(os.path.expanduser(os.environ["HF_HOME"])) / "hub")
    cache_roots.append(Path.home() / ".cache/huggingface/hub")
    if "/" in repo:
        cache_name = "models--" + repo.replace("/", "--")
        for root in cache_roots:
            snapshots = root / cache_name / "snapshots"
            if snapshots.is_dir():
                items = []
                try:
                    for snapshot in snapshots.iterdir():
                        if snapshot.is_dir():
                            items.extend(snapshot.glob("*.gguf"))
                except OSError:
                    pass
                selected = choose(items)
                if selected:
                    return selected

    # Limbo installations often materialize zoo artifacts outside the HF hub.
    # Search bounded model-cache roots, but require a model-family match.
    roots = [Path(os.path.expanduser(os.environ.get("LIMBO_MODEL_CACHE", "~/models"))),
             Path.home() / ".cache/limbo", *cache_roots]
    for root in roots:
        if not root.is_dir():
            continue
        items: list[Path] = []
        visited = 0
        try:
            for directory, dirs, names in os.walk(root):
                dirs[:] = [d for d in dirs if d not in {".git", "build", "node_modules", "__pycache__"}]
                for name in names:
                    visited += 1
                    if name.lower().endswith(".gguf"):
                        items.append(Path(directory) / name)
                    if visited >= 12000:
                        break
                if visited >= 12000:
                    break
        except OSError:
            continue
        selected = choose(items)
        if selected:
            return selected
    return None


def infer_architecture(model: str, model_path: str | None = None) -> str:
    """Prefer GGUF geometry; then inspect cached HF config; finally use explicit model identity."""
    config_roots = []
    if model_path:
        config_roots.extend([Path(model_path).parent, Path(model_path).parent.parent])
    if "/" in model:
        repo = model.partition(":")[0]
        cache = Path.home() / ".cache" / "huggingface" / "hub" / ("models--" + repo.replace("/", "--")) / "snapshots"
        if cache.is_dir():
            config_roots.extend(sorted(cache.iterdir(), key=lambda p: p.stat().st_mtime if p.exists() else 0, reverse=True))
    for root in config_roots:
        config = root / "config.json"
        try:
            data = json.loads(config.read_text())
            archs = data.get("architectures") or []
            values = " ".join([str(data.get("model_type", "")), *map(str, archs)]).lower()
            if "inkling2" in values or "inkling2_loop" in values:
                return "inkling2_loop"
            if "qwen4" in values or "qwen4exp" in values:
                return "qwen4exp"
            if values:
                return values.split()[0].replace("-", "_")
        except (OSError, ValueError, TypeError):
            pass
    identity = model.lower()
    if "inkling2" in identity or "inkling-2" in identity:
        return "inkling2_loop"
    if "qwen4" in identity or "cyber-frost" in identity:
        return "qwen4exp"
    return ""


def _find_suffix_builder(repo: Path) -> str | None:
    """Find the built tokenizer-aware corpus generator without scanning the whole checkout."""
    configured = os.environ.get("LIMBO_SUFFIX_BUILD", "").strip()
    candidates = [configured, shutil.which("limbo_suffix_build"),
                  str(repo / "build/bin/tools/limbo_suffix_build"),
                  str(repo / "build/bin/limbo_suffix_build"),
                  str(repo / "build/tools/limbo_suffix_build"),
                  str(repo / "tools/limbo_suffix_build")]
    for candidate in candidates:
        if candidate:
            path = Path(os.path.expanduser(candidate))
            if not path.is_absolute():
                local = repo / path
                if local.is_file():
                    path = local
            if path.is_file() and os.access(path, os.X_OK):
                return str(path.resolve())
    return None


def _build_suffix_builder(repo: Path, deadline: float) -> str | None:
    """Build the repository's own suffix corpus utility when the binary is absent."""
    if not (repo / "Makefile").is_file() and not (repo / "makefile").is_file():
        return None
    jobs = max(1, min(12, os.cpu_count() or 1))
    for target in ("build/bin/tools/limbo_suffix_build", "build/bin/limbo_suffix_build", "limbo_suffix_build"):
        remaining = deadline - time.monotonic() - CLEANUP_RESERVE_SECONDS
        if remaining <= 3:
            return None
        try:
            result = subprocess.run(["make", "-j", str(jobs), target], cwd=repo,
                                    capture_output=True, text=True,
                                    timeout=min(90.0, remaining), check=False)
        except (OSError, subprocess.SubprocessError):
            continue
        builder = _find_suffix_builder(repo)
        if builder:
            print(f"-- suffix corpus: built helper with make target {target}")
            return builder
        # A non-existent target is cheap to try; a failing compile is reported
        # by the final discovery error with the build log tail.
        if result.returncode == 0:
            continue
    return _find_suffix_builder(repo)


def _suffix_source_files(repo: Path, args, model_path: str | None) -> list[Path]:
    roots = []
    if getattr(args, "filler", ""):
        roots.append(Path(args.filler).expanduser())
    roots.extend([repo / "bench/prompts", repo / "bench/corpus", repo / "docs", repo / "include", repo / "src", repo / "tools"])
    if model_path:
        # Do not scan model weights. Only a sibling text corpus explicitly named by the model owner is eligible.
        sibling = Path(model_path).parent
        for pattern in ("*.txt", "*.md", "*.jsonl"):
            roots.extend(sibling.glob(pattern))
    blocked = {".git", "build", "results", ".venv", "venv", "node_modules", "__pycache__", ".btq_cache"}
    found, seen = [], set()
    for root in roots:
        if root.is_file() and root.suffix.lower() in FILLER_EXT:
            paths = [root]
        elif root.is_dir():
            paths = []
            scanned = 0
            for directory, dirs, names in os.walk(root):
                dirs[:] = [d for d in dirs if d not in blocked]
                for name in names:
                    path = Path(directory) / name
                    if path.suffix.lower() in FILLER_EXT:
                        paths.append(path)
                    scanned += 1
                    if scanned >= 5000 or len(paths) >= 300:
                        break
                if scanned >= 5000 or len(paths) >= 300:
                    break
        else:
            continue
        for path in paths:
            try:
                real = path.resolve()
                if real in seen or real.stat().st_size <= 0 or real.stat().st_size > 8 * 1024 * 1024:
                    continue
                seen.add(real)
                found.append(real)
            except OSError:
                pass
    return sorted(found)[:600]


def _corpus_matches(path: Path, model: str) -> bool:
    """Accept only a corpus whose manifest or stable filename identifies this model family."""
    try:
        if not path.is_file() or path.stat().st_size <= 0:
            return False
    except OSError:
        return False
    family = _family_tokens(model)
    if not family:
        return False
    manifests = [Path(str(path) + ".json"), path.with_suffix(path.suffix + ".meta.json"),
                 path.with_suffix(".json")]
    for manifest in manifests:
        try:
            meta = json.loads(manifest.read_text())
            recorded = str(meta.get("model_id") or meta.get("model") or "")
            if recorded:
                return recorded.lower() == model.lower() or _family_tokens(recorded) == family
        except (OSError, ValueError, TypeError):
            pass
    name = path.name.lower()
    matched = sum(1 for token in family if token in name)
    return matched >= min(2, len(family)) and ("corpus" in name or "suffix" in name)


def discover_suffix_corpus(model: str, repo: Path, args, deadline: float, create: bool = True) -> str:
    """Load a model-matched suffix tape or build one using limbo_suffix_build.

    Binary suffix tapes contain tokenizer IDs. A random corpus file is not a
    safe fallback: only a matching manifest/name is accepted. When no tape is
    present, source text is assembled and fed through Limbo's own tokenizer-aware
    builder; if the HF model is not cached, the builder's -hf mode is used.
    """
    explicit = str(getattr(args, "corpus", "") or "").strip()
    if explicit:
        candidate = Path(explicit).expanduser()
        if _corpus_matches(candidate, model):
            print(f"-- suffix corpus: explicit model-matched corpus {candidate}")
            return str(candidate.resolve())
        if candidate.exists():
            print(f"-- suffix corpus: ignoring explicit file without a matching model identity: {candidate}")

    roots = [Path.home() / "models", Path.home() / ".cache/limbo/suffix-corpora",
             repo / "models", Path(os.path.expanduser(os.environ.get("LIMBO_CORPUS_CACHE", "~/.cache/limbo/suffix-corpora")))]
    candidates: list[Path] = []
    for root in dict.fromkeys(roots):
        if not root.is_dir():
            continue
        visited = 0
        try:
            for directory, dirs, names in os.walk(root):
                dirs[:] = [name for name in dirs if name not in {".git", "build", "snapshots", "node_modules", "__pycache__"}]
                for name in names:
                    visited += 1
                    if "corpus" not in name.lower() and "suffix" not in name.lower():
                        continue
                    path = Path(directory) / name
                    if _corpus_matches(path, model):
                        candidates.append(path)
                if visited >= 16000:
                    break
        except OSError:
            continue
    if candidates:
        chosen = max(candidates, key=lambda item: item.stat().st_mtime)
        print(f"-- suffix corpus: found matching model corpus {chosen}")
        return str(chosen.resolve())

    if not create:
        predicted_dir = Path.home() / "models"
        if not predicted_dir.is_dir() or not os.access(predicted_dir, os.W_OK):
            predicted_dir = Path(os.path.expanduser(os.environ.get("LIMBO_CORPUS_CACHE", "~/.cache/limbo/suffix-corpora")))
        predicted = predicted_dir / f"{_model_slug(model)}-limbo-corpus.bin"
        args._autotune_corpus_pending = True
        print(f"-- suffix corpus: none matched; dry-run plans to build {predicted} with limbo_suffix_build")
        return str(predicted)

    args._autotune_corpus_pending = False
    builder = _find_suffix_builder(repo) or _build_suffix_builder(repo, deadline)
    if builder is None:
        raise RuntimeError("no matching suffix corpus and limbo_suffix_build is unavailable; build the tool or set LIMBO_SUFFIX_BUILD")

    model_path = resolve_model_artifact(model)
    source_files = _suffix_source_files(repo, args, model_path)
    if not source_files:
        raise RuntimeError("suffix corpus creation found no source text; set --filler to a directory of real workload text")

    family = _model_slug(model)
    cache_dir = Path.home() / "models"
    if not cache_dir.is_dir() or not os.access(cache_dir, os.W_OK):
        cache_dir = Path(os.path.expanduser(os.environ.get("LIMBO_CORPUS_CACHE", "~/.cache/limbo/suffix-corpora")))
    cache_dir.mkdir(parents=True, exist_ok=True)
    output = cache_dir / f"{family}-limbo-corpus.bin"
    temporary_output = output.with_name(f".{output.stem}.building{output.suffix}")
    source = cache_dir / f"{family}-limbo-corpus.source.txt"
    manifest = Path(str(output) + ".json")

    digest = hashlib.sha256()
    total = 0
    with source.open("w", encoding="utf-8", errors="replace") as dst:
        for path in source_files:
            if time.monotonic() >= deadline - CLEANUP_RESERVE_SECONDS:
                raise TimeoutError("autotune budget reserve reached while assembling suffix corpus source")
            try:
                text = path.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            if not text.strip():
                continue
            chunk = f"\n\n===== {path.name} =====\n{text[:262144]}"
            encoded = chunk.encode("utf-8", errors="replace")
            if total + len(encoded) > 32 * 1024 * 1024:
                break
            dst.write(chunk)
            digest.update(encoded)
            total += len(encoded)
    if total == 0:
        raise RuntimeError("suffix corpus source assembled empty")

    try:
        help_result = subprocess.run([builder, "--help"], capture_output=True, text=True, timeout=4.0)
        help_text = (help_result.stdout or "") + "\n" + (help_result.stderr or "")
    except (OSError, subprocess.SubprocessError) as error:
        raise RuntimeError(f"cannot query limbo_suffix_build help: {error}") from error
    options = set(re.findall(r"(?<![\w-])(?:--[a-zA-Z][a-zA-Z0-9-]*|-[a-zA-Z][a-zA-Z0-9]*)", help_text))

    if model_path:
        model_choices = ("--model", "-m", "--gguf", "--tokenizer-model")
        model_value = model_path
    else:
        # Prefer the builder's native HF resolver so tokenizer IDs always come
        # from the requested model, rather than an approximate local tokenizer.
        model_choices = ("-hf", "--hf")
        model_value = model
    model_flag = next((flag for flag in model_choices if flag in options), None)
    if model_flag is None:
        if model_path:
            detail = "builder help exposes no local GGUF/model selector"
        else:
            detail = "model is not cached as GGUF and builder help exposes no -hf/--hf selector"
        raise RuntimeError(f"cannot create a model-correct suffix tape: {detail}; set LIMBO_SUFFIX_BUILD to the matching builder")

    file_inputs = ("--input-file", "--input", "-i", "--source", "--source-file", "--text", "--corpus-source")
    dir_inputs = ("--input-dir", "--source-dir", "--input-directory")
    input_flag = next((flag for flag in file_inputs if flag in options), None)
    input_value = str(source)
    if input_flag is None:
        input_flag = next((flag for flag in dir_inputs if flag in options), None)
        if input_flag:
            input_dir = cache_dir / f"{family}-limbo-corpus-input"
            input_dir.mkdir(parents=True, exist_ok=True)
            (input_dir / "combined-source.txt").write_text(source.read_text(encoding="utf-8", errors="replace"), encoding="utf-8")
            input_value = str(input_dir)
    if input_flag is None:
        raise RuntimeError("limbo_suffix_build help exposes no recognized input-file/input-dir option; inspect its --help and set LIMBO_SUFFIX_BUILD to the correct build")

    output_choices = ("--output-file", "--output", "-o", "--out", "--corpus-file", "--corpus")
    output_flag = next((flag for flag in output_choices if flag in options), None)
    if output_flag is None:
        raise RuntimeError("limbo_suffix_build help exposes no recognized output-file option; refusing to guess its output layout")

    command = [builder, model_flag, model_value, input_flag, input_value,
               output_flag, str(temporary_output)]
    remaining = deadline - time.monotonic() - CLEANUP_RESERVE_SECONDS
    if remaining <= 1:
        raise TimeoutError("not enough time remains to build the suffix corpus inside the autotune budget")
    try:
        built = subprocess.run(command, cwd=repo, capture_output=True, text=True,
                               timeout=remaining, check=False)
    except subprocess.TimeoutExpired as error:
        temporary_output.unlink(missing_ok=True)
        raise TimeoutError("limbo_suffix_build exceeded the remaining autotune budget") from error
    if built.returncode != 0 or not temporary_output.is_file() or temporary_output.stat().st_size <= 0:
        temporary_output.unlink(missing_ok=True)
        detail = (built.stderr or built.stdout or help_text)[-1800:]
        raise RuntimeError(f"limbo_suffix_build failed (rc={built.returncode}); command={command!r}; {detail}")
    os.replace(temporary_output, output)
    manifest.write_text(json.dumps({"model_id": model, "model_path": model_path,
                                    "source_sha256": digest.hexdigest(), "source_bytes": total,
                                    "output_sha256": _sha256_file(output),
                                    "builder": builder, "command": command}, indent=2) + "\n")
    print(f"-- suffix corpus: built model-matched {output} ({output.stat().st_size:,} bytes from {total:,} source bytes)")
    return str(output.resolve())


# Precision preference is a tie-break/quality floor, never a replacement for
# matching each candidate against its own non-speculative numerical twin.
KV_RANK = {
    "f16": 4,
    "auto": 3,
    "q8": 3,
    "limbus": 2,  # experimental format: tested, but not presumed to meet the Q8 floor
    "q4": 1,
}

# Limbo GPU CLI surface, including advanced options which may not be printed by
# every build's compact usage banner. Runtime help discovery is merged into it.
KNOWN_GPU_FLAGS = {
    "--min-free-gb", "--kv", "--kv-resident", "--max-ctx", "--prefill-planes",
    "--spec", "--ngram-n", "--ngram-max", "--draft-model", "--draft-quant",
    "--draft-vocab", "--draft-k", "--loopcd-omega", "--loopcd-ref-iter",
    "--suffix-corpus", "--wide-horizon", "--ext-gate", "--ext-max", "--bypass-min",
    "--slots", "--checkpoints", "--checkpoint-gap", "--vram-reserve-mib",
    "--mmproj", "--vision-max-tokens", "--vision-threads", "--ctx", "--threads",
}

# Priority is only an evaluation-order prior. Every listed dimension remains
# eligible in every preset; measured effects supersede these priors.
DIMENSION_PRIORITY = {
    "--spec": 120,
    "--kv": 112,
    "--prefill-planes": 104,
    "--draft-quant": 100,
    "--draft-k": 96,
    "--draft-model": 92,
    "--kv-resident": 88,
    "--draft-vocab": 82,
    "--ngram-max": 78,
    "--ngram-n": 76,
    "--wide-horizon": 72,
    "--ext-gate": 70,
    "--ext-max": 68,
    "--bypass-min": 66,
    "--loopcd-omega": 64,
    "--loopcd-ref-iter": 60,
    "--ctx": 58,
    "--max-ctx": 38,
    "--vram-reserve-mib": 34,
    "--slots": 28,
    "--checkpoints": 24,
    "--checkpoint-gap": 18,
    "env:LIMBO_Q4E_WORKERS": 108,
    "env:LIMBO_Q4E_SPIN_US": 82,
    "env:LIMBO_Q4E_PLANES": 80,
    "env:LIMBO_Q4E_CACHE_GB": 78,
    "env:LIMBO_Q4E_HEADROOM_MB": 72,
    "env:LIMBO_INK_DRAFT_CONF": 100,
    "env:LIMBO_INK_HOST_EXPERTS": 92,
    "env:LIMBO_INK_PLANES": 82,
    "env:LIMBO_INK_GRAPH": 76,
    "env:LIMBO_MTP_K": 96,
    "env:LIMBO_SPEC_MIN_P": 86,
    "env:LIMBO_EMBD_VRAM": 72,
    "env:LIMBO_Q4E_PLE_CACHE_MB": 74,
    "env:LIMBO_Q4E_RESERVE_OS": 62,
    "env:LIMBO_Q4E_SLICE_A": 58,
    "env:LIMBO_Q4E_SLICE_B": 58,
    "env:LIMBO_Q4E_HEADROOM_MB": 70,
    "env:LIMBO_Q4E_RAM_GB": 54,
    "env:LIMBO_INK_SEG_GRAPH": 68,
    "env:LIMBO_INK_ATTN": 74,
    "env:LIMBO_INK_BIAS_GEMV": 52,
    "env:LIMBO_INK_HOST_LAYERS": 60,
    "env:LIMBO_INK_PLACEMENT": 62,
    "env:LIMBO_INK_PLAN_HANDOFF_US": 48,
    "env:LIMBO_INK_PLAN_PRIOR": 42,
    "env:LIMBO_INK_PLAN_HOST_GBPS": 42,
}

# All four presets share build_knobs(). These are different starting points,
# not separate/crippled feature matrices. Unsupported combinations naturally
# fail validation or are normalized away by model/backend dependencies.
PRESETS = {
    "lowtier": {
        "--kv": "auto", "--spec": "off", "--prefill-planes": "2",
    },
    "medium": {
        "--kv": "auto", "--spec": "auto", "--prefill-planes": "2",
        "--draft-quant": "q8", "--draft-k": "3",
    },
    "highend": {
        "--kv": "f16", "--spec": "auto", "--prefill-planes": "2",
        "--draft-quant": "bf16",
    },
    "maximum": {
        "--kv": "f16", "--spec": "auto", "--prefill-planes": "3",
        "--draft-quant": "native", "--draft-k": "6",
    },
}


def anchors_for_arch(arch: str, draft_model: str = "", corpus: str = "", ctx: int | None = None,
                     threads: int | None = None) -> dict[str, dict]:
    """Preset anchors are resource envelopes; seed the high-performance anchors from real local assets."""
    anchors = {name: dict(cfg) for name, cfg in PRESETS.items()}
    if ctx:
        for cfg in anchors.values():
            cfg["--ctx"] = str(ctx)
    if arch == "qwen4exp":
        for name in ("medium", "highend", "maximum"):
            anchors[name]["--spec"] = "dflash"
    elif arch == "inkling2_loop":
        anchors["lowtier"] = {"--kv": "q8", "--spec": "off"}
        anchors["medium"] = {"--kv": "q8", "--spec": "dspark", "--draft-k": "4"}
        anchors["highend"] = {"--kv": "q8", "--spec": "dspark", "--draft-k": "6"}
        anchors["maximum"] = {"--kv": "q8", "--spec": "dspark", "--draft-k": "7"}
    if draft_model and arch != "inkling2_loop":
        # Concrete DFlash anchor when a model-family-matched local checkpoint
        # was discovered. This mirrors a real working invocation, not a random grid corner.
        for name, k in (("medium", "3"), ("maximum", "6")):
            # Highend intentionally leaves --draft-k at the backend's own
            # adaptive default, matching the operator's real launch shape.
            # The global neighbourhood still tests every explicit k value.
            quant = anchors[name].get("--draft-quant", "bf16")
            anchors[name].update({"--spec": "dflash", "--draft-model": draft_model,
                                  "--draft-quant": quant, "--draft-k": k})
        anchors["highend"].update({"--spec": "dflash", "--draft-model": draft_model,
                                   "--draft-quant": "bf16"})
    if corpus and arch != "inkling2_loop":
        for name in ("medium", "highend", "maximum"):
            mode = anchors[name].get("--spec", "auto")
            if mode in ("auto", "ngram", "dflash"):
                anchors[name]["--suffix-corpus"] = corpus
                anchors[name]["--wide-horizon"] = "127"
    if threads:
        # The value is retained in the launch command even on builds where GPU
        # --threads is currently ignored; it is not misrepresented as a tuned axis.
        for cfg in anchors.values():
            cfg["--threads"] = str(threads)
    return anchors


def ckey(cfg: dict) -> str:
    return json.dumps(cfg, sort_keys=True, separators=(",", ":"))


def label(cfg: dict) -> str:
    if not cfg:
        return "server-default"
    return " ".join(f"{k.removeprefix('env:').lstrip('-')}={v}" for k, v in sorted(cfg.items()))


def sh(*cmd: str, timeout: float = 8.0) -> str:
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return r.stdout.strip() if r.returncode == 0 else ""
    except (OSError, subprocess.SubprocessError):
        return ""


def read(path) -> str:
    try:
        return Path(path).read_text().strip()
    except OSError:
        return ""


def cpulist(text: str) -> set[int]:
    out: set[int] = set()
    for part in filter(None, text.split(",")):
        a, _, b = part.partition("-")
        try:
            out.update(range(int(a), int(b or a) + 1))
        except ValueError:
            continue
    return out


def cpu_sets() -> tuple[dict[str, set[int]], int]:
    try:
        allowed = os.sched_getaffinity(0)
    except (AttributeError, OSError):
        allowed = set(range(os.cpu_count() or 1))
    first: dict[str, int] = {}
    l3: dict[str, set[int]] = {}
    for cpu in sorted(allowed):
        root = f"/sys/devices/system/cpu/cpu{cpu}"
        siblings = read(f"{root}/topology/thread_siblings_list") or str(cpu)
        first.setdefault(siblings, cpu)
        shared = read(f"{root}/cache/index3/shared_cpu_list")
        if shared:
            l3.setdefault(shared, set()).add(cpu)
    physical = set(first.values())
    sets: dict[str, set[int]] = {"all": set(allowed), "phys": physical}
    pcores = read("/sys/devices/cpu_core/cpus")
    if pcores:
        sets["pcores"] = cpulist(pcores) & physical
    if len(l3) > 1:
        for index, cpus in enumerate(sorted(l3.values(), key=min)):
            sets[f"l3-{index}"] = cpus & physical
    nodes = sorted(Path("/sys/devices/system/node").glob("node[0-9]*"))
    if len(nodes) > 1:
        for node in nodes:
            sets[node.name] = cpulist(read(node / "cpulist")) & physical
    unique: dict[str, set[int]] = {}
    for name, cpus in sets.items():
        if cpus and cpus not in unique.values():
            unique[name] = cpus
    return unique, len(physical)


def probe_host() -> dict:
    fields = ("index,name,driver_version,memory.total,memory.free,power.limit,power.max_limit,"
              "pcie.link.width.current,pcie.link.width.max,persistence_mode")
    out = sh("nvidia-smi", f"--query-gpu={fields}", "--format=csv,noheader,nounits")
    names = fields.split(",")
    gpus = [dict(zip(names, (v.strip() for v in line.split(","))))
            for line in out.splitlines() if line.strip()]
    sets, physical = cpu_sets()
    warnings = []
    for gpu in gpus:
        if gpu.get("pcie.link.width.current") != gpu.get("pcie.link.width.max"):
            warnings.append(
                f"GPU {gpu.get('index')}: PCIe x{gpu.get('pcie.link.width.current')} of "
                f"x{gpu.get('pcie.link.width.max')}"
            )
    apps = sh("nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader")
    if apps:
        warnings.append("other GPU processes detected: " + "; ".join(apps.splitlines()))
    hw_profile = None
    try:
        import hw_autofit
        hw_profile = hw_autofit.HardwareProfile.detect(0)
    except Exception:
        pass
    return {"gpus": gpus, "cpusets": sets, "phys": physical, "warnings": warnings, "hw_profile": hw_profile}


class HostTune:
    """Small reversible host changes. GPU power is never raised unless explicitly requested."""

    def __init__(self, host: dict, power_max: bool):
        self.host, self.power_max = host, power_max
        self.undo: list[tuple[list[str], str | None]] = []
        atexit.register(self.restore)

    @staticmethod
    def _run(argv: list[str], data: str | None = None) -> bool:
        try:
            return subprocess.run(argv, input=data, capture_output=True, text=True,
                                   timeout=2).returncode == 0
        except (OSError, subprocess.SubprocessError):
            return False

    def apply(self) -> None:
        wanted = []
        for gpu in self.host["gpus"]:
            index = gpu.get("index", "0")
            smi = ["nvidia-smi", "-i", index]
            if gpu.get("persistence_mode", "").lower() == "disabled":
                wanted.append((smi + ["-pm", "1"], None, smi + ["-pm", "0"], None))
            try:
                current, maximum = float(gpu["power.limit"]), float(gpu["power.max_limit"])
            except (KeyError, ValueError, TypeError):
                continue
            if current < maximum and self.power_max:
                wanted.append((smi + ["-pl", str(maximum)], None, smi + ["-pl", str(current)], None))
            elif current < maximum:
                print(f"-- host: GPU {index} power limit {current:.0f}/{maximum:.0f} W left unchanged")
        for governor in Path("/sys/devices/system/cpu/cpufreq").glob("policy*/scaling_governor"):
            old = read(governor)
            available = read(governor.parent / "scaling_available_governors")
            if old and old != "performance" and "performance" in available.split():
                wanted.append((["tee", str(governor)], "performance", ["tee", str(governor)], old))
        if not wanted:
            return
        prefix = [] if os.geteuid() == 0 else ["sudo", "-n"]
        if prefix and not self._run(prefix + ["true"]):
            print("-- host: host tuning unavailable without passwordless sudo; continuing unchanged")
            return
        for apply, data, undo, undo_data in wanted:
            if self._run(prefix + apply, data):
                self.undo.append((prefix + undo, undo_data))

    def restore(self) -> None:
        while self.undo:
            argv, data = self.undo.pop()
            if not self._run(argv, data):
                print(f"-- host: WARNING could not restore {' '.join(argv)}")


def discover_flags(server: str) -> set[str]:
    try:
        result = subprocess.run([server, "--help"], capture_output=True, text=True, timeout=15)
        text = result.stdout + "\n" + result.stderr
    except (OSError, subprocess.SubprocessError):
        text = ""
    return set(re.findall(r"(?<![\w-])--[a-z][a-z0-9-]*", text)) | KNOWN_GPU_FLAGS


def _cached_drafter_paths(args) -> list[str]:
    """Find explicit/local/HF-cache DFlash or DSpark artifacts, ranked by model-family match."""
    candidates: list[str] = []
    explicit = getattr(args, "draft_model", "") or ""
    candidates.extend(x.strip() for x in explicit.split(",") if x.strip())
    preferred = getattr(args, "_autotune_default_draft", "") or ""
    if preferred:
        candidates.insert(0, preferred)
    roots = [Path.home() / "models", Path.home() / ".cache" / "huggingface" / "hub"]
    family = _family_tokens(_model_id(args))
    for root in roots:
        if not root.is_dir():
            continue
        try:
            for path in root.iterdir():
                low = path.name.lower()
                if not any(n in low for n in ("dflash", "dspark", "draft")):
                    continue
                if path.is_dir():
                    if path.name.startswith("models--"):
                        snapshots = path / "snapshots"
                        if snapshots.is_dir():
                            for snap in sorted(snapshots.iterdir(), key=lambda x: x.stat().st_mtime, reverse=True):
                                candidates.extend(str(x) for x in snap.glob("*.gguf"))
                                if (snap / "config.json").exists() or list(snap.glob("*.safetensors")):
                                    candidates.append(str(snap))
                    else:
                        if (path / "config.json").exists() or list(path.glob("*.safetensors")):
                            candidates.append(str(path))
                        candidates.extend(str(x) for x in path.glob("*.gguf"))
                elif path.suffix.lower() in (".gguf", ".safetensors"):
                    candidates.append(str(path))
        except OSError:
            continue
    scored = []
    seen = set()
    for candidate in candidates:
        candidate = os.path.abspath(os.path.expanduser(candidate))
        p = Path(candidate)
        if candidate in seen or not p.exists():
            continue
        seen.add(candidate)
        name = p.name.lower()
        parent = p.parent.name.lower()
        text = f"{name} {parent}"
        overlap = sum(1 for token in family if token in text)
        # Explicit paths retain priority, then prefer drafter artifacts naming the base family.
        explicit_match = any(os.path.abspath(os.path.expanduser(x)) == candidate for x in explicit.split(",") if x.strip())
        score = 1000 if explicit_match else overlap * 10
        scored.append((score, p.stat().st_mtime if p.exists() else 0, candidate))
    scored.sort(reverse=True)
    return [candidate for _, _, candidate in scored[:16]]


def _kv_resident_values(args) -> list[str]:
    try:
        ctx = int(getattr(args, "ctx", 65536) or 65536)
    except (TypeError, ValueError):
        ctx = 65536
    ctx = max(256, ctx)
    # Scale the search frontier using live free VRAM. The backend interprets
    # this as resident token positions; 0 preserves its all-resident default.
    # This is deliberately coarse because exact bytes/position depend on the
    # target model's GQA geometry and allocator overhead.
    host_gpus = getattr(args, "_autotune_gpus", [])
    try:
        total_mib = min(float(g["memory.total"]) for g in host_gpus)
        free_mib = min(float(g["memory.free"]) for g in host_gpus)
        free_scale = max(0.125, min(1.0, free_mib / max(1.0, total_mib * 0.25)))
    except (ValueError, KeyError, TypeError):
        free_scale = 0.5
    frontier = max(256, min(ctx, int(ctx * free_scale)))
    raw = [0, 256, 1024, 4096, frontier // 8, frontier // 4,
           frontier // 2, frontier * 3 // 4, frontier, ctx]
    return [str(v) for v in sorted({max(0, min(ctx, v)) for v in raw})]


def _q4e_cache_gb_values(host: dict) -> list[str]:
    """Keep forced Q4E expert-cache budgets within a conservative share of free VRAM."""
    try:
        free_mib = min(float(g["memory.free"]) for g in host.get("gpus", []))
    except (ValueError, KeyError, TypeError):
        free_mib = 4096.0
    ceiling = max(0.5, min(8.0, free_mib / 1024.0 * 0.5))
    values = {0.0, 0.5, 1.0, 1.5, 2.0, 3.0, ceiling}
    return [str(v).rstrip("0").rstrip(".") if "." in str(v) else str(v)
            for v in sorted(value for value in values if value <= ceiling)]


def _q4e_ram_gb_values() -> list[str]:
    """Cap pinned host-tier candidates to half of currently available system RAM."""
    available_gb = 8.0
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                available_gb = float(line.split()[1]) / (1024.0 * 1024.0)
                break
    except (OSError, ValueError, IndexError):
        pass
    ceiling = max(1.0, available_gb * 0.5)
    values = {min(v, ceiling) for v in (2.0, 4.0, 8.0, 12.0, 16.0) if v <= ceiling}
    values.add(ceiling)
    return [str(v).rstrip("0").rstrip(".") if "." in str(v) else str(v)
            for v in sorted(values)]


def _vocab_values(geometry: tuple[str, int, int] | None) -> list[str]:
    # Include the 248,320-token Qwen-family drafter vocabulary even when a
    # remote -hf model has not yet been cached as a local GGUF.
    values = {0, 65536, 131072, 196608, 248320}
    if geometry:
        vocab = int(geometry[2] or 0)
        if vocab > 0:
            values.add(vocab)
    return [str(v) for v in sorted(values)]


def _requested_context(args) -> tuple[int, int]:
    try:
        requested = int(getattr(args, "ctx", 65536))
    except (TypeError, ValueError):
        requested = 65536
    try:
        ceiling = int(getattr(args, "max_ctx", 262144))
    except (TypeError, ValueError):
        ceiling = 262144
    requested = max(4096, requested)
    ceiling = max(requested, ceiling, 4096)
    return requested, ceiling


def _ctx_values(args) -> list[str]:
    """Explore upward from the operator's requested context, never silently below it."""
    requested, ceiling = _requested_context(args)
    ladder = {requested, 65536, 98304, 131072, 142000, 163840, 196608, 229376, 262144, ceiling}
    return [str(value) for value in sorted(value for value in ladder if requested <= value <= ceiling)]


def _max_ctx_values(args) -> list[str]:
    requested, ceiling = _requested_context(args)
    ladder = {requested, 131072, 163840, 196608, 229376, 262144, ceiling}
    return [str(value) for value in sorted(value for value in ladder if requested <= value <= ceiling)]


def build_knobs(args, host: dict, flags: set[str], sb, geometry=None) -> list[dict]:
    """Build the same complete search space for every preset; conditions express compatibility only."""
    knobs: list[dict] = []

    pruned_knobs: set[str] = set()
    hw_profile = host.get("hw_profile")
    if hw_profile is not None:
        try:
            import hw_autofit
            plan = hw_autofit.build_autofit_plan(
                hw_profile,
                model=_model_id(args),
                arch=arch,
                target_ctx=int(getattr(args, "max_ctx", 65536) or 65536),
                min_kv=getattr(args, "min_kv", "q4") or "q4",
            )
            pruned_knobs.update(plan.pruned_knobs)
        except Exception:
            pass

    def add(key: str, values: Iterable, when: dict | None = None, force: bool = False):
        if key not in flags and not key.startswith("env:") and key not in ("gpu", "cpus"):
            return
        if not force and key in pruned_knobs:
            return
        vals = [str(v) for v in values]
        if not vals:
            return
        knobs[:] = [row for row in knobs if row["key"] != key]
        knobs.append({"key": key, "values": list(dict.fromkeys(vals)), "when": when or {}})

    if geometry is None:
        try:
            geometry = sb.gguf_geometry(getattr(args, "model", ""))
        except Exception:
            geometry = ("", 0, 0)
    arch = geometry[0] if geometry else ""

    # Context is a first-class search dimension. Candidates start at the
    # operator's requested floor and move upward; no preset silently reduces
    # an explicitly requested context. Full candidate-depth requests are
    # reserved for the final proof so screening scores remain comparable.
    add("--ctx", _ctx_values(args))
    add("--max-ctx", _max_ctx_values(args))
    add("--vram-reserve-mib", sorted({int(getattr(args, "vram_reserve_mib", 256)),
                                      256, 384, 512, 768, 1024, 1536, 2048}))
    add("--slots", [getattr(args, "slots", 1), "auto", 1, 2, 4, 8])
    add("--checkpoints", [getattr(args, "checkpoints", 8), 0, 1, 2, 4, 8, 16])
    add("--checkpoint-gap", [0, 32, 64, 128, 256, 512, 1024])

    if len(host.get("gpus", [])) > 1:
        add("gpu", [g.get("index", i) for i, g in enumerate(host["gpus"])])
    if len(host.get("cpusets", {})) > 1:
        add("cpus", host["cpusets"].keys())
    if arch == "inkling2_loop":
        # InkBackend has its own path: --kv is a Q8-vs-F16 selector, it does
        # not consume prefill-planes/quant/vocab, and DSpark uses the shared
        # draft-k field (clamped to 7 in the implementation).
        add("--kv", ["auto", "q8"])
        spec_modes = ["off", "auto", "dspark"]
        drafter_modes = {"--spec": ["auto", "dspark"]}
        draft_k_values = [2, 3, 4, 5, 6, 7]
    else:
        # Qwen4Exp's attention backend explicitly rejects Q4 K/V; its formats
        # are F16/Q8 (plus any newer locally implemented formats such as limbus).
        kv_values = ["auto", "f16", "q8", "limbus"] if arch == "qwen4exp" else ["auto", "f16", "q8", "q4", "limbus"]
        add("--kv", kv_values)
        add("--prefill-planes", [1, 2, 3])
        if arch == "qwen4exp":
            spec_modes = ["off", "auto", "mtp", "ngram", "dflash"]
            drafter_modes = {"--spec": ["dflash"]}
        else:
            spec_modes = ["off", "auto", "mtp", "ngram", "dflash", "dspark"]
            drafter_modes = {"--spec": ["auto", "dflash", "dspark"]}
        draft_k_values = [2, 3, 4, 5, 6, 8]
    add("--spec", spec_modes)

    # Every applicable drafter dimension is global across presets.
    if arch != "inkling2_loop":
        add("--draft-quant", ["native", "bf16", "q8"], drafter_modes)
        add("--draft-vocab", _vocab_values(geometry), drafter_modes)
    add("--draft-k", draft_k_values, drafter_modes)
    # `none` disables the zoo drafter; absence of the flag keeps the zoo's
    # automatic model/quant selection as a separate baseline candidate.
    explicit_drafts = [x.strip() for x in (getattr(args, "draft_model", "") or "").split(",") if x.strip()]
    cached_drafts = _cached_drafter_paths(args)
    family = _family_tokens(_model_id(args))
    explicit_paths = {os.path.abspath(os.path.expanduser(value)) for value in explicit_drafts}
    cached_drafts = [path for path in cached_drafts
                     if os.path.abspath(os.path.expanduser(path)) in explicit_paths
                     or sum(token in (Path(path).name + " " + Path(path).parent.name).lower()
                            for token in family) >= min(2, len(family))]
    if arch == "qwen4exp":
        cached_drafts = [path for path in cached_drafts if "dflash" in path.lower()]
    elif arch == "inkling2_loop":
        cached_drafts = [path for path in cached_drafts if "dspark" in path.lower()]
    draft_paths = list(dict.fromkeys(explicit_drafts + cached_drafts + ["none"]))
    add("--draft-model", draft_paths, drafter_modes)

    # N-gram is available in both explicit N-gram and auto mode on the generic
    # and Qwen4Exp GPU paths. Inkling2 uses its own DSpark/LoopCD route.
    ngram_modes = {"--spec": ["auto", "ngram"]}
    if arch != "inkling2_loop":
        add("--ngram-n", [2, 3, 4, 5, 6, 8, 12, 16, 24, 32, 48, 64], ngram_modes)
        add("--ngram-max", [1, 2, 3, 4, 5, 6, 7], ngram_modes)
    if arch == "qwen4exp":
        # The current backend implements resident-position spill only for the
        # Qwen4Exp Q8 KV pool. _neighbours couples this axis to --kv q8.
        args._autotune_gpus = host.get("gpus", [])
        add("--kv-resident", _kv_resident_values(args), {"--kv": ["q8"]})

        # Q4E's CPU expert lane and sparse-token embedding cache expose these
        # environment controls. They are genuine execution knobs, not CLI
        # aliases. Their output is still checked against each matching plain
        # numerical twin. Avoid the PF_MB override: it changes an allocator
        # safety estimate, not the execution strategy.
        logical = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
        requested_threads = int(getattr(args, "threads", 0) or 0)
        workers = {0, 1, 2, 4, 6, 8, max(1, host.get("phys", 1) - 2),
                   max(1, host.get("phys", 1)), max(1, logical)}
        if requested_threads > 0:
            workers.add(min(requested_threads, max(1, logical)))
        add("env:LIMBO_Q4E_PLE_CACHE_MB", [0, 128, 256, 512, 1024, 2048])
        add("env:LIMBO_Q4E_WORKERS", sorted(workers))
        add("env:LIMBO_Q4E_RESERVE_OS", [ENV_UNSET, "1"])
        add("env:LIMBO_Q4E_SPIN_US", [0, 500, 1000, 2000, 3000, 5000, 8000])
        add("env:LIMBO_Q4E_PLANES", [1, 2, 3])
        add("env:LIMBO_Q4E_SLICE_A", [16, 32, 64])
        add("env:LIMBO_Q4E_SLICE_B", [16, 32, 64])
        add("env:LIMBO_Q4E_HEADROOM_MB", [256, 384, 512, 768, 1024, 1536, 2048])
        add("env:LIMBO_Q4E_CACHE_GB", [ENV_UNSET, *_q4e_cache_gb_values(host)])
        # A capped host tier is useful on unified/limited-RAM systems; leave
        # the automatic unlimited policy in the candidate set as the anchor.
        add("env:LIMBO_Q4E_RAM_GB", [ENV_UNSET, *_q4e_ram_gb_values()])

    elif arch == "inkling2_loop":
        # Inkling2 has a separate GPU path; these hidden controls tune its own
        # draft confidence, prefill/graph/attention kernels and host placement.
        add("env:LIMBO_INK_DRAFT_CONF", [0.3, 0.5, 0.7, 0.85], {"--spec": ["auto", "dspark"]})
        add("env:LIMBO_INK_PLANES", [1, 2, 3])
        add("env:LIMBO_INK_GRAPH", ["0", "1"])
        add("env:LIMBO_INK_SEG_GRAPH", [ENV_UNSET, "1"])
        add("env:LIMBO_INK_ATTN", [ENV_UNSET, "rows"])
        add("env:LIMBO_INK_BIAS_GEMV", [ENV_UNSET, "1"])
        add("env:LIMBO_INK_HOST_EXPERTS", [ENV_UNSET, "0.1", "0.25", "0.5", "0.75", "1.0"])
        add("env:LIMBO_INK_HOST_LAYERS", [ENV_UNSET, "none"])
        add("env:LIMBO_INK_PLACEMENT", [ENV_UNSET, "layers"])
        # Host-placement policy parameters are modelled constants. Search a
        # bounded range around their documented defaults, not arbitrary values.
        add("env:LIMBO_INK_PLAN_HANDOFF_US", [300, 400, 450, 500, 600])
        add("env:LIMBO_INK_PLAN_PRIOR", [0, 2000, 8000, 16000, 32000])
        add("env:LIMBO_INK_PLAN_HOST_GBPS", [8, 12, 15, 20, 25])

    if arch != "inkling2_loop":
        # Shared GPU-backend controls: embedding residency is read by Gpu for
        # all model families; MTP window and probability controls are consumed
        # by the generic GPU speculation policy, not only Qwen4Exp.
        add("env:LIMBO_EMBD_VRAM", ["0", "1"])
        add("env:LIMBO_MTP_K", [2, 3, 4, 5, 6, 7, 8], {"--spec": ["auto", "mtp"]})
        add("env:LIMBO_SPEC_MIN_P", [0, 0.25, 0.5, 0.75, 0.9, 1.0], {"--spec": ["auto", "mtp"]})

    corpus = os.path.abspath(os.path.expanduser(args.corpus)) if getattr(args, "corpus", "") else ""
    corpus_available = bool(corpus) and (Path(corpus).is_file() or getattr(args, "_autotune_corpus_pending", False))
    if corpus_available and arch != "inkling2_loop":
        # specbench.command_for injects --suffix-corpus into every compatible
        # managed launch. The wide/tail controls are meaningful only on the
        # suffix-backed auto/ngram cycles, not on pure MTP/DFlash/DSpark.
        # DFlash can share the suffix N-gram source when LIMBO_DFLASH_NGRAM=1
        # is set for the managed process.  Auto may resolve to that same path.
        suffix_modes = {"--spec": ["auto", "ngram", "dflash"]}
        add("--wide-horizon", [8, 12, 16, 24, 32, 48, 64, 96, 127], suffix_modes)
        add("--ext-gate", [-1, 0.75, 0.9, 1.0, 1.015, 1.03, 1.05, 1.1], suffix_modes)
        add("--ext-max", [0, 1, 2, 3, 4], suffix_modes)
        add("--bypass-min", [0, 1, 2, 4, 7, 8, 16, 32, 64], suffix_modes)
        add("env:LIMBO_DFLASH_NGRAM", [ENV_UNSET, "1"], {"--spec": ["dflash"]})
    elif getattr(args, "corpus", ""):
        print(f"-- WARNING: suffix corpus not found; corpus-dependent search disabled: {args.corpus}")

    # LoopCD is an architecture-specific alternative, not a simultaneous draft
    # source.  It is enabled only on the architecture that implements it.
    if arch == "inkling2_loop":
        add("--loopcd-omega", [0, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0],
            {"--spec": ["off"]})
        add("--loopcd-ref-iter", [1, 2, 3, 4], {"--spec": ["off"]})

    # Environment controls are genuinely host-level and are safe to compare.
    add("env:OMP_WAIT_POLICY", ["active", "passive"])

    for extra in getattr(args, "knob", None) or []:
        key, sep, values = extra.partition("=")
        if not sep:
            raise SystemExit(f"bad --knob (need name=v1,v2): {extra!r}")
        if not key.startswith(("env:", "-")) and key not in ("gpu", "cpus"):
            key = "--" + key
        add(key, [x for x in values.split(",") if x], force=True)
    return knobs


class Tuner:
    """Adaptive best-first coordinate search with correctness and time-budget gates."""

    def __init__(self, knobs, measure, turn, min_kv, spec_keys, budget=None, log=print,
                 clock=time.monotonic, deadline=None, presets=None, arch=""):
        self.knobs = knobs
        self.measure = measure
        self.turn = turn
        self.min_kv = min_kv
        self.spec_keys = set(spec_keys)
        self.arch = arch
        self.presets = {name: dict(cfg) for name, cfg in (presets or PRESETS).items()}
        # Every candidate is judged against one high-fidelity numerical
        # reference, not merely against its own possibly lower-precision
        # --spec off twin. This prevents a faster Q8/low-precision path from
        # becoming a "correct" winner when it differs from the F16 anchor.
        reference = dict(self.presets.get("highend", {}))
        reference = {key: value for key, value in reference.items() if key not in self.spec_keys}
        reference["--spec"] = "off"
        self.reference_cfg = reference
        self.budget = budget
        self.log = log
        self.clock = clock
        self.t0 = clock()
        self.deadline = deadline if deadline is not None else (self.t0 + budget if budget else None)
        self.explore_deadline = None
        self.cut = False
        self.base: dict[str, dict] = {}
        self.seen: dict[str, dict] = {}
        self.rejected: dict[str, tuple[dict, str]] = {}
        self.effect: dict[str, float] = {}
        self.dead: set[tuple[str, str]] = set()
        self.verified: set[str] = set()
        self.bad_modes: set[str] = set()
        self.margin = 0.025
        self.boot_costs: list[float] = []
        self.best_cfg: dict = {}
        self.best_score: float = 0.0
        self.preset_scores: dict[str, dict] = {}
        self.proof_depth: int = 0

    def seconds(self, profile: dict) -> float:
        input_tokens, output_tokens = self.turn
        prefill = max(1e-6, float(profile.get("prefill", 0) or 0))
        decode = max(1e-6, float(profile.get("eval", 0) or 0))
        return (input_tokens / prefill if input_tokens else 0.0) + (output_tokens / decode if output_tokens else 0.0)

    def remaining(self) -> float:
        return float("inf") if self.deadline is None else max(0.0, self.deadline - self.clock())

    def exploration_remaining(self) -> float:
        end = self.explore_deadline if self.explore_deadline is not None else self.deadline
        return float("inf") if end is None else max(0.0, end - self.clock())

    def expired(self, exploration: bool = True) -> bool:
        left = self.exploration_remaining() if exploration else self.remaining()
        if left <= 0:
            self.cut = True
            return True
        return False

    def normalise(self, cfg: dict) -> dict:
        cfg = dict(cfg)
        # The context cap is a hard compatibility invariant: never launch a
        # requested context above the backend's --max-ctx geometry ceiling.
        try:
            candidate_ctx = int(cfg.get("--ctx", 0) or 0)
            candidate_cap = int(cfg.get("--max-ctx", 0) or 0)
            if candidate_ctx > 0 and candidate_cap > 0 and candidate_cap < candidate_ctx:
                cfg["--max-ctx"] = str(candidate_ctx)
        except (TypeError, ValueError):
            pass
        mode = cfg.get("--spec", "auto")
        # Reject architecture/backend combinations before spending a process boot.
        if self.arch == "qwen4exp" and mode == "dspark":
            return {"__unsupported__": "qwen4exp-dspark"}
        if self.arch == "inkling2_loop" and mode not in ("off", "auto", "dspark"):
            return {"__unsupported__": f"inkling2-{mode}"}
        # Qwen4Exp's zoo drafter changes implicit/explicit auto into DFlash.
        # `--draft-model none` is the deliberate MTP + n-gram alternative.
        if self.arch == "qwen4exp" and mode == "auto" and cfg.get("--draft-model") != "none":
            cfg["--spec"] = mode = "dflash"
        # A no-drafter auto run has no draft-K/quant/vocabulary parameters.
        if cfg.get("--draft-model") == "none":
            for key in ("--draft-quant", "--draft-vocab", "--draft-k"):
                cfg.pop(key, None)
        # Inert settings are removed, rather than producing duplicate boots.
        for knob in self.knobs:
            key = knob["key"]
            if key not in cfg:
                continue
            conditions = knob.get("when") or {}
            if any(str(cfg.get(dep, "auto")) not in {str(value) for value in allowed}
                   for dep, allowed in conditions.items()):
                cfg.pop(key, None)
        if self.arch == "inkling2_loop" and (
            cfg.get("env:LIMBO_INK_PLACEMENT") == "layers"
            or cfg.get("env:LIMBO_INK_HOST_LAYERS") == "none"
        ):
            # Whole-layer placement or an explicit all-resident plan supersedes
            # the expert-fraction planner.
            cfg.pop("env:LIMBO_INK_HOST_EXPERTS", None)

        # LoopCD guidance is mutually exclusive with speculation/drafter modes.
        try:
            omega = float(cfg.get("--loopcd-omega", "0") or 0)
        except ValueError:
            omega = 0.0
        if omega > 0:
            cfg["--spec"] = "off"
            for key in ("--draft-model", "--draft-quant", "--draft-vocab", "--draft-k",
                        "--ngram-n", "--ngram-max", "--suffix-corpus", "--wide-horizon",
                        "--ext-gate", "--ext-max", "--bypass-min",
                        "env:LIMBO_INK_DRAFT_CONF"):
                cfg.pop(key, None)
        elif "--loopcd-ref-iter" in cfg:
            cfg.pop("--loopcd-ref-iter", None)
        return cfg

    def set_base(self, tier: dict) -> dict | None:
        """Measure the high-fidelity reference used by every candidate at this tier."""
        cfg = dict(self.reference_cfg)
        if self.expired(exploration=False):
            return None
        result = self.measure(cfg, tier, 0)
        if not result.get("ok") or not result.get("stable"):
            why = result.get("why") or "high-fidelity reference is unstable"
            self.rejected[ckey(cfg)] = (cfg, f"high-fidelity reference failed: {why}")
            self.log(f"!! high-fidelity reference failed for {tier['name']}: {why}")
            return None
        self.base[tier["name"]] = {
            name: self.seconds(profile) for name, profile in result["profiles"].items()
        }
        return cfg

    def score(self, cfg: dict, tier: dict, rep: int = 0) -> float | None:
        if self.expired(exploration=(tier["name"] == "screen")):
            return None
        result = self.measure(cfg, tier, rep)
        why = result.get("why") if not result.get("ok") else (
            None if result.get("stable") else "unstable: cold/cached or repeated output differs"
        )
        if why:
            why_text = str(why)
            self.rejected[ckey(cfg)] = (dict(cfg), why_text)
            lowered = why_text.lower()
            # A refusal belongs to a specific option only when the server's
            # diagnostic identifies that option. Never blacklist every value
            # in a failed combination: that would poison unrelated dimensions.
            # Parser/validation failures often exit with rc=2 rather than the
            # backend's rc=3 refusal. Learn the specific invalid value so it is
            # not retried across every other dimension.
            if "draft-k" in lowered and ("0..7" in lowered or "takes" in lowered):
                if "--draft-k" in cfg:
                    self.dead.add(("--draft-k", str(cfg["--draft-k"])))
            elif (cfg.get("--draft-k") == "8" and "usage:" in lowered
                  and "--draft-k" in lowered):
                # The current serve parser reports range failures by printing
                # its usage banner and exiting 2, without a specific message.
                self.dead.add(("--draft-k", "8"))
            if "--kv" in lowered and "limbus" in lowered and any(
                marker in lowered for marker in ("invalid", "unknown", "takes", "unsupported")
            ):
                self.dead.add(("--kv", str(cfg.get("--kv", "limbus"))))
            if "--spec" in lowered and any(
                marker in lowered for marker in ("unknown", "unsupported", "takes")
            ) and "--spec" in cfg:
                self.dead.add(("--spec", str(cfg["--spec"])))
            return None
        base = self.base.get(tier["name"])
        if not base:
            return None
        ratios = []
        for name, profile in result["profiles"].items():
            if name in base:
                current = self.seconds(profile)
                if current > 0:
                    ratios.append(base[name] / current)
        if not ratios:
            return None
        value = statistics.geometric_mean(ratios)
        entry = self.seen.setdefault(tier["name"], {}).setdefault(
            ckey(cfg), {"cfg": dict(cfg), "scores": {}, "profiles": {}, "presets": []}
        )
        entry["scores"][str(rep)] = value
        entry["profiles"] = result["profiles"]
        if result.get("seconds"):
            self.boot_costs.append(float(result["seconds"]))
        return value

    def _reference_for(self, cfg: dict) -> dict:
        """Use the F16 reference at the candidate's context/capacity, not a smaller pool."""
        reference = dict(self.reference_cfg)
        # Context and admission/capacity settings do not lower numerical
        # precision. Mirror them so the plain reference can test the same
        # prompt depth and pool geometry as a larger-context candidate.
        for key in ("--ctx", "--max-ctx", "--threads", "--slots", "--checkpoints",
                    "--checkpoint-gap", "--vram-reserve-mib", "--min-free-gb"):
            if key in cfg:
                reference[key] = cfg[key]
        if "gpu" in cfg:
            reference["gpu"] = cfg["gpu"]
        if "cpus" in cfg:
            reference["cpus"] = cfg["cpus"]
        return reference

    def verify(self, cfg: dict, tier: dict, reserve_after: float = 0.0) -> bool:
        """Require stable text identical to the same-tier high-fidelity reference."""
        operation_cost = self._estimated_eval_cost()
        phase_reserve = CLEANUP_RESERVE_SECONDS
        if tier.get("name") == "screen" and self.explore_deadline is not None and self.deadline is not None:
            phase_reserve += max(0.0, self.deadline - self.explore_deadline)
        self._set_measure_reserve(operation_cost + reserve_after + phase_reserve)
        candidate = self.measure(cfg, tier, 0)
        reference_cfg = self._reference_for(cfg)
        self._set_measure_reserve(reserve_after + phase_reserve)
        reference = self.measure(reference_cfg, tier, 0)
        self._set_measure_reserve(phase_reserve)
        if not candidate.get("ok") or not candidate.get("stable"):
            self.rejected[ckey(cfg)] = (dict(cfg), f"fails {tier['name']} stability/correctness run")
            return False
        if not reference.get("ok") or not reference.get("stable"):
            self.rejected[ckey(cfg)] = (dict(cfg), f"unverifiable: high-fidelity reference failed at {tier['name']}")
            return False
        candidate_profiles = candidate.get("profiles", {})
        reference_profiles = reference.get("profiles", {})
        if set(candidate_profiles) != set(reference_profiles):
            self.rejected[ckey(cfg)] = (dict(cfg), "unverifiable: candidate/reference profile sets differ")
            return False
        for name in candidate_profiles:
            if candidate_profiles[name].get("hashes") != reference_profiles[name].get("hashes"):
                self.rejected[ckey(cfg)] = (
                    dict(cfg), f"WRONG OUTPUT: differs from the high-fidelity reference ({name})"
                )
                # Only blacklist an entire mode when the mode itself was the
                # sole speculative change. A bad draft quant or parameter is
                # a rejected candidate, not proof that every DFlash/N-gram
                # configuration is wrong.
                spec_subknobs = [key for key in cfg if key in self.spec_keys and key != "--spec"]
                plain_candidate = {key: value for key, value in cfg.items() if key not in self.spec_keys}
                plain_candidate["--spec"] = "off"
                if (cfg.get("--spec") not in (None, "off") and not spec_subknobs
                        and ckey(plain_candidate) == ckey(reference_cfg)):
                    self.bad_modes.add(str(cfg["--spec"]))
                return False
        self.verified.add(ckey(cfg))
        if tier.get("name") == "proof":
            observed = [int(profile.get("depth") or 0)
                        for profile in candidate_profiles.values() if profile.get("depth")]
            reference_observed = [int(profile.get("depth") or 0)
                                  for profile in reference_profiles.values() if profile.get("depth")]
            reached = [value for value in observed + reference_observed if value > 0]
            if reached:
                self.proof_depth = min(reached)
        return True

    def allowed(self, cfg: dict) -> bool:
        floor = KV_RANK.get(self.min_kv, 3)
        return KV_RANK.get(cfg.get("--kv", "auto"), KV_RANK["auto"]) >= floor

    def _margin_wins(self, candidate_score: float, best_score: float) -> bool:
        return candidate_score > best_score * (1.0 + self.margin)

    def consider(self, cfg: dict, best_score: float, tier: dict) -> float | None:
        first = self.score(cfg, tier, 0)
        if first is None or not self.allowed(cfg) or not self._margin_wins(first, best_score):
            return None
        # A candidate earns a repeat only after clearing the measured noise margin.
        if self.exploration_remaining() < self._estimated_eval_cost() * 1.5:
            return None
        second = self.score(cfg, tier, 1)
        if second is None:
            return None
        mean = (first + second) / 2.0
        if not self._margin_wins(mean, best_score):
            return None
        if not self.verify(cfg, tier):
            return None
        self.log(f"   >> best {mean:.3f}x  {label(cfg)}")
        return mean

    def _estimated_eval_cost(self) -> float:
        if not self.boot_costs:
            return 45.0
        return max(8.0, statistics.median(self.boot_costs) * 1.15)

    def _set_measure_reserve(self, seconds: float) -> None:
        # BoundedBench exposes a mutable reserve so finalist measurements cannot
        # consume the time needed to verify the finalist's plain twin and proof.
        owner = getattr(self.measure, "__self__", None)
        if owner is not None and hasattr(owner, "cleanup_reserve"):
            owner.cleanup_reserve = max(2.0, float(seconds))

    def _candidate_priority(self, knob: dict, cfg: dict) -> float:
        key = knob["key"]
        base = float(DIMENSION_PRIORITY.get(key, 40))
        effect = self.effect.get(key, 0.0)
        # Earlier measured effects make a dimension more valuable. Dividing by
        # estimated cost keeps a slow axis from consuming the campaign.
        return (base * (1.0 + min(2.0, effect * 5.0))) / self._estimated_eval_cost()

    def _neighbours(self, cfg: dict) -> list[tuple[float, dict, str]]:
        out = []
        for knob in self.knobs:
            key = knob["key"]
            for value in knob["values"]:
                if (key, str(value)) in self.dead:
                    continue
                changes = {key: str(value)}
                if key == "--kv-resident":
                    # This backend knob is meaningful only on the Q8 spill path.
                    changes["--kv"] = "q8"
                elif key == "--loopcd-omega" and float(value) > 0:
                    changes["--spec"] = "off"
                elif key == "--loopcd-ref-iter":
                    # A non-default reference iteration only has an effect when
                    # LoopCD is active; use a moderate starting omega unless the
                    # current candidate already supplies one.
                    changes["--spec"] = "off"
                    changes.setdefault("--loopcd-omega", cfg.get("--loopcd-omega", "0.3"))
                candidate = self.normalise(cfg | changes)
                if candidate.get("--spec") in ("dflash", "dspark") and candidate.get("--draft-model") == "none":
                    continue
                if candidate == cfg or ckey(candidate) in self.rejected:
                    continue
                entry = self.seen.get("screen", {}).get(ckey(candidate))
                if entry is not None:
                    continue
                priority = self._candidate_priority(knob, cfg)
                out.append((priority, candidate, key))
        out.sort(key=lambda item: item[0], reverse=True)
        return out

    def _measure_anchor(self, name: str, raw: dict, screen: dict, current_best: tuple[dict, float]):
        cfg = self.normalise(raw)
        if "__unsupported__" in cfg or self.expired() or cfg.get("--spec") in self.bad_modes:
            return current_best
        best_cfg, best_score = current_best
        score = self.score(cfg, screen, 0)
        if score is None:
            return current_best
        self.preset_scores[name] = {"cfg": cfg, "score": score}
        entry = self.seen.get("screen", {}).get(ckey(cfg))
        if entry is not None:
            entry.setdefault("presets", []).append(name)
        if self.allowed(cfg) and score > best_score:
            if score > best_score * (1.0 + self.margin) and self.verify(cfg, screen):
                best_cfg, best_score = cfg, score
                self.log(f"   >> preset {name} becomes leader {score:.3f}x  {label(cfg)}")
        return best_cfg, best_score

    def _adaptive_depth(self, requested: int, remaining: float, profiles: int,
                        boot_s: float, prefill_tps: float, eval_tps: float, out_tokens: int) -> int:
        """Choose prompt depth from measured throughput and remaining proof time."""
        if remaining <= 0:
            return 0
        budget_for_one = max(0.0, remaining / max(1, profiles))
        non_prompt = max(boot_s, 3.0) + out_tokens / max(eval_tps, 1.0)
        prompt_seconds = max(0.0, budget_for_one - non_prompt)
        affordable = int(prompt_seconds * max(prefill_tps, 1.0))
        # A minimum meaningful depth is retained when possible; no fake claim of
        # full-context validation is made when the budget cannot afford it.
        return max(0, min(requested, affordable))

    def search(self, screen: dict, final: dict, proof: dict, finalists: int = 3,
               rounds: int = 2, seed: int = 1) -> dict | None:
        self.t0 = self.clock()
        if self.deadline is None and self.budget:
            self.deadline = self.t0 + self.budget
        total = self.budget if self.budget else DEFAULT_BUDGET_SECONDS
        reserve = min(MAX_FINAL_RESERVE_SECONDS, max(10.0, total * 0.20))
        self.explore_deadline = (self.deadline - reserve) if self.deadline is not None else None
        self._set_measure_reserve(reserve + CLEANUP_RESERVE_SECONDS)
        self.log(f"== adaptive autotune: hard ceiling {total / 60:.1f} min; final/proof reserve {reserve:.0f}s")

        start = self.set_base(screen)
        if start is None:
            self.log("!! no usable reference configuration")
            return None
        first = self.score(start, screen, 0)
        second = self.score(start, screen, 1)
        if first is None or second is None:
            return None
        noise = abs(first - second) / max(1e-9, (first + second) / 2.0)
        self.margin = max(0.015, min(0.08, 2.0 * noise))
        self.log(f"   baseline noise margin {self.margin:.2%}")
        best_cfg, best_score = start, (first + second) / 2.0
        self.best_cfg, self.best_score = best_cfg, best_score
        if not self.verify(start, screen):
            self.log("   default is not self-consistent; anchoring search to --spec off")
            start = {"--spec": "off"}
            best_cfg = start
            best_score = self.score(start, screen, 0) or 0.0
            if not self.verify(start, screen):
                self.log("!! the non-speculative reference is also unstable; cannot certify a winner")
                return None

        # The four presets are all evaluated as anchors.  They share the exact
        # same global dimensions; each is merely a different initial operating
        # point, so e.g. draft-k and KV residency are not highend-only features.
        self.log("== preset anchors: lowtier / medium / highend / maximum (shared search space)")
        anchor_cfgs: list[dict] = []
        for name, raw_cfg in self.presets.items():
            if self.expired():
                break
            cfg = self.normalise(raw_cfg)
            if "__unsupported__" in cfg:
                continue
            if cfg not in anchor_cfgs:
                anchor_cfgs.append(cfg)
            best_cfg, best_score = self._measure_anchor(name, raw_cfg, screen, (best_cfg, best_score))

        self.log("== adaptive expansion: mutate preset anchors and the current winner across every compatible dimension")
        attempted: set[str] = {ckey(best_cfg)}
        queue: list[tuple[float, int, dict, str]] = []
        serial = 0

        def enqueue_around(cfg: dict):
            nonlocal serial
            for priority, candidate, key in self._neighbours(cfg):
                ident = ckey(candidate)
                if ident in attempted:
                    continue
                attempted.add(ident)
                serial += 1
                heapq.heappush(queue, (-priority, serial, candidate, key))

        for anchor in anchor_cfgs:
            enqueue_around(anchor)
        enqueue_around(best_cfg)
        while queue and not self.expired():
            if self.exploration_remaining() < self._estimated_eval_cost() + CLEANUP_RESERVE_SECONDS:
                self.cut = True
                break
            _neg_priority, _serial, candidate, changed_key = heapq.heappop(queue)
            if candidate.get("--spec") in self.bad_modes:
                continue
            if any((key, str(value)) in self.dead for key, value in candidate.items()):
                continue
            old_score = best_score
            # Quick screen each candidate once; reserve repeats/correctness for apparent improvements.
            score = self.score(candidate, screen, 0)
            if score is None:
                why = self.rejected.get(ckey(candidate), (candidate, ""))[1]
                if "refused" in why.lower():
                    for key, value in candidate.items():
                        if key == changed_key:
                            self.dead.add((key, str(value)))
                continue
            # A newly reached speculative mode unlocks its conditional knobs
            # even when the mode itself is not faster than the current leader.
            if changed_key == "--spec" or score >= best_score * 0.90:
                enqueue_around(candidate)
            self.effect[changed_key] = max(
                self.effect.get(changed_key, 0.0), abs(score - old_score) / max(old_score, 1e-9)
            )
            if self.allowed(candidate) and self._margin_wins(score, best_score):
                if self.exploration_remaining() >= self._estimated_eval_cost() * 2.5:
                    repeat = self.score(candidate, screen, 1)
                    if repeat is not None:
                        mean = (score + repeat) / 2.0
                        if self._margin_wins(mean, best_score) and self.verify(candidate, screen):
                            best_cfg, best_score = candidate, mean
                            self.best_cfg, self.best_score = best_cfg, best_score
                            self.log(f"   >> adaptive winner {best_score:.3f}x  {label(best_cfg)}")
                            enqueue_around(best_cfg)
            # Keep candidate queue adaptive: as new evidence arrives, priorities
            # are based on observed per-dimension effects and measured boot cost.

        # Interactions: only combine the dimensions that actually moved this host.
        if not self.expired() and self.exploration_remaining() > self._estimated_eval_cost() * 2.5:
            influential = sorted(self.effect.items(), key=lambda item: item[1], reverse=True)[:4]
            self.log("== interaction probes: " + (", ".join(k for k, _ in influential) or "none"))
            by_key = {row["key"]: row for row in self.knobs}
            for (key_a, _), (key_b, _) in itertools.combinations(influential, 2):
                if self.expired():
                    break
                ka, kb = by_key.get(key_a), by_key.get(key_b)
                if not ka or not kb:
                    continue
                vals_a = ka["values"][:3]
                vals_b = kb["values"][:3]
                for va, vb in itertools.product(vals_a, vals_b):
                    changes = {key_a: str(va), key_b: str(vb)}
                    if "--kv-resident" in changes:
                        changes["--kv"] = "q8"
                    candidate = self.normalise(best_cfg | changes)
                    ident = ckey(candidate)
                    if candidate == best_cfg or ident in attempted:
                        continue
                    attempted.add(ident)
                    if self.exploration_remaining() < self._estimated_eval_cost() + CLEANUP_RESERVE_SECONDS:
                        self.cut = True
                        break
                    score = self.score(candidate, screen, 0)
                    if score is None or not self.allowed(candidate) or not self._margin_wins(score, best_score):
                        continue
                    repeat = self.score(candidate, screen, 1)
                    if repeat is None:
                        continue
                    mean = (score + repeat) / 2.0
                    if self._margin_wins(mean, best_score) and self.verify(candidate, screen):
                        best_cfg, best_score = candidate, mean
                        self.best_cfg, self.best_score = best_cfg, best_score
                        self.log(f"   >> interaction winner {best_score:.3f}x  {label(best_cfg)}")

        # Full-depth work is dimensioned from actual boot/prefill/decode costs
        # and the time left. Never spend the proof reserve on more screening.
        self.log("== finalists: adaptive depth, interleaved measurements, correctness proof")
        left = self.remaining()
        if left <= 5:
            return best_cfg if ckey(best_cfg) in self.verified else None

        ranked = sorted(
            (entry for entry in self.seen.get("screen", {}).values()
             if self.allowed(entry["cfg"]) and ckey(entry["cfg"]) not in self.rejected
             and entry["cfg"].get("--spec") not in self.bad_modes),
            key=lambda entry: statistics.mean(entry["scores"].values()), reverse=True,
        )
        finalists_cfg: list[dict] = []
        for entry in ranked:
            cfg = entry["cfg"]
            if len(finalists_cfg) >= finalists:
                break
            if self.verify(cfg, screen):
                finalists_cfg.append(cfg)
        if best_cfg not in finalists_cfg and self.verify(best_cfg, screen):
            finalists_cfg.insert(0, best_cfg)
        # At minimum compare the current winner with the unmodified reference.
        reference = start
        if reference not in finalists_cfg:
            finalists_cfg.append(reference)
        finalists_cfg = list(dict((ckey(c), c) for c in finalists_cfg).values())

        # Estimate a useful prompt depth. Preserve caller's intended maximum,
        # but shrink it if a full set of profiles would exceed the deadline.
        requested_final = int(final.get("depth", screen.get("depth", 8192)))
        requested_proof = int(proof.get("depth", requested_final))
        profiles_count = max(1, int(final.get("tasks") or 1))
        boot_est = self._estimated_eval_cost()
        sample_profiles = next(iter(self.seen.get("screen", {}).values()), {}).get("profiles", {})
        if sample_profiles:
            first_profile = next(iter(sample_profiles.values()))
            prefill_tps = float(first_profile.get("prefill", 1) or 1)
            eval_tps = float(first_profile.get("eval", 1) or 1)
        else:
            prefill_tps, eval_tps = 500.0, 30.0
        # Keep enough time for a winner/twin at final depth plus a shorter full
        # context proof when possible. Candidate count shrinks automatically.
        per_pair_budget = max(0.0, (self.remaining() - 15.0) / max(2, len(finalists_cfg) + 1))
        final_depth = self._adaptive_depth(
            requested_final, per_pair_budget, profiles_count, boot_est,
            prefill_tps, eval_tps, int(final.get("out", 128)),
        )
        final_depth = max(min(requested_final, int(screen.get("depth", 8192))), final_depth)
        final = dict(final, depth=final_depth, tasks=final.get("tasks", 1), runs=1)
        proof = dict(proof, tasks=1, runs=1)
        self.log(f"   remaining {self.remaining():.0f}s; final depth {final_depth:,}; "
                 f"{len(finalists_cfg)} finalist(s); full-context proof depth will be budget-fitted")

        # Reference full-depth score establishes the final comparison denominator.
        screen_eval_cost = self._estimated_eval_cost()
        proof_reserve = min(150.0, max(25.0, screen_eval_cost * 2.0))
        self._set_measure_reserve(proof_reserve + CLEANUP_RESERVE_SECONDS)
        if self.remaining() > screen_eval_cost + proof_reserve + CLEANUP_RESERVE_SECONDS:
            ref_result = self.measure(reference, final, 0)
            if ref_result.get("ok"):
                self.base[final["name"]] = {
                    name: self.seconds(profile) for name, profile in ref_result["profiles"].items()
                }
                # Preserve one final-depth twin plus two short proof evaluations
                # while screening full-depth finalists.
                final_twin_cost = max(screen_eval_cost, float(ref_result.get("seconds", screen_eval_cost)))
                finalist_proof_reserve = final_twin_cost + 2.0 * screen_eval_cost
                self._set_measure_reserve(finalist_proof_reserve + CLEANUP_RESERVE_SECONDS)
            else:
                self.rejected[ckey(reference)] = (reference, "final reference failed: " + ref_result.get("why", "unknown"))
                self._set_measure_reserve(CLEANUP_RESERVE_SECONDS)
                return None
        else:
            self._set_measure_reserve(CLEANUP_RESERVE_SECONDS)
            return best_cfg if ckey(best_cfg) in self.verified else None

        # Measure finalists in shuffled/interleaved order to reduce thermal drift.
        # The reserve remains active until the last finalist's full-depth score is in.
        rng = random.Random(seed)
        final_scores: dict[str, list[float]] = {}
        pool = finalists_cfg[:]
        rng.shuffle(pool)
        for cfg in pool:
            if self.remaining() <= CLEANUP_RESERVE_SECONDS:
                self.cut = True
                break
            value = self.score(cfg, final, 0)
            if value is not None:
                final_scores[ckey(cfg)] = [value]

        # The proof pair is explicit and bounded by the remaining wall clock.
        candidates_for_proof = [cfg for cfg in finalists_cfg if ckey(cfg) in final_scores]
        lead = max((statistics.median(final_scores[ckey(cfg)]) for cfg in candidates_for_proof), default=0.0)
        def precision_tiebreak(cfg):
            score = statistics.median(final_scores[ckey(cfg)])
            tied = score >= lead * (1.0 - self.margin)
            kv = KV_RANK.get(cfg.get("--kv", "auto"), KV_RANK["auto"]) if tied else 0
            draft = {"bf16": 4, "native": 3, "auto": 2, "q8": 1}.get(cfg.get("--draft-quant", "auto"), 0) if tied else 0
            return (tied, kv, draft, score)
        winner_order = sorted(candidates_for_proof, key=precision_tiebreak, reverse=True)

        # Use the *remaining* budget to push the final correctness comparison
        # as far into the requested context as this host can afford. Two proof
        # boots are required (candidate + matching --spec off twin), plus a
        # possible final-depth twin and bounded teardown.
        sample = next(iter(ref_result.get("profiles", {}).values()), {})
        proof_prefill = float(sample.get("prefill", prefill_tps) or prefill_tps)
        proof_eval = float(sample.get("eval", eval_tps) or eval_tps)
        proof_out = int(proof.get("out", 128))
        proof_fixed = (2.0 * (boot_est + proof_out / max(proof_eval, 1.0))
                       + final_twin_cost + CLEANUP_RESERVE_SECONDS)
        affordable_prompt_seconds = max(0.0, (self.remaining() - proof_fixed) / 2.0)
        affordable_proof_depth = int(affordable_prompt_seconds * max(proof_prefill, 1.0))
        proof_depth = min(requested_proof, affordable_proof_depth)
        self.proof_depth = proof_depth
        proof = dict(proof, depth=proof_depth, tasks=1, runs=1)
        self.log(f"   proof context: {proof_depth:,}/{requested_proof:,} tokens affordable; "
                 f"{self.remaining():.0f}s remain")
        if proof_depth < int(screen.get("depth", 8192)):
            # Every shortlisted candidate has already passed the screening
            # output gate. Do not start a proof pair which cannot fit.
            self.log("   !! insufficient time for an additional context proof; retaining only a screen-verified result")
            for cfg in winner_order:
                if ckey(cfg) in self.verified:
                    self.best_cfg = cfg
                    self.best_score = statistics.median(final_scores[ckey(cfg)])
                    return cfg
            return None

        proof_pair_cost = 2.0 * (boot_est + proof_depth / max(proof_prefill, 1.0)
                                 + proof_out / max(proof_eval, 1.0))
        self._set_measure_reserve(CLEANUP_RESERVE_SECONDS)
        for cfg in winner_order:
            # First re-check at finalist depth, retaining enough budget for
            # both the full-context candidate and its plain reference.
            if self.remaining() <= final_twin_cost + proof_pair_cost + CLEANUP_RESERVE_SECONDS:
                break
            if self.verify(cfg, final, reserve_after=proof_pair_cost) and self.verify(cfg, proof):
                self.best_cfg = cfg
                self.best_score = statistics.median(final_scores[ckey(cfg)])
                return cfg
        # Never publish an unproved speculative winner. A verified non-spec
        # reference is a safe fallback, but still disclose its depth.
        if reference in winner_order and ckey(reference) in self.verified:
            self.best_cfg = reference
            return reference
        return None


def command_overrides(args, cfg: dict) -> dict:
    """CLI overrides plus a DFlash suffix corpus when its N-gram companion is enabled."""
    overrides = {key: value for key, value in cfg.items() if key.startswith("--")}
    if args.corpus and cfg.get("--spec") == "dflash":
        # The specbench patch injects the corpus for auto/ngram. DFlash needs
        # an explicit override because it is enabled alongside its tape source.
        overrides["--suffix-corpus"] = args.corpus
    return overrides


def request_depth_for_candidate(candidate_ctx: int, tier: dict) -> int:
    """Return a comparable prompt depth, capped by both the tier budget and context."""
    headroom = int(tier.get("out", 128)) + 1024
    context_limit = max(1024, int(candidate_ctx) - headroom)
    requested = int(tier.get("depth", context_limit))
    if tier.get("name") == "proof":
        # The proof tier is dynamically reduced by the scheduler when the
        # remaining wall-clock budget cannot afford the entire context.
        requested = min(requested, context_limit)
    return max(1024, min(requested, context_limit))


class Bench:
    """Managed Limbo evaluator; metrics and completion parsing come from specbench.py."""

    def __init__(self, sb, args, host: dict, tasks: dict, outdir: Path):
        self.sb, self.args, self.host, self.tasks, self.outdir = sb, args, host, tasks, outdir
        self.bodies: dict[tuple[str, int], str] = {}
        self.count, self.began = 0, time.monotonic()
        self.boot_s: float | None = None
        self.slow: tuple[float, int] | None = None
        self.store = outdir / "evals.jsonl"
        self.cache: dict[str, dict] = {}

        def stat(path):
            if not path:
                return None
            try:
                p = Path(path)
                st = p.stat()
                return [st.st_size, st.st_mtime_ns]
            except OSError:
                return None

        self.stamp = [
            AUTOTUNE_VERSION, args.model, stat(getattr(args, "model_path", "") or args.model),
            stat(args.server), args.ctx, getattr(args, "max_ctx", 262144),
            getattr(args, "threads", None), getattr(args, "temperature", None),
            getattr(args, "bench_temperature", 0.0), args.corpus, stat(args.corpus),
            stat(str(args.corpus) + ".json" if args.corpus else ""),
            args.slots, args.vram_reserve_mib, args.min_free_gb, args.power_max,
            args.no_host_tune, args.filler,
            [(g.get("name"), g.get("driver_version")) for g in host.get("gpus", [])],
            {name: hashlib.sha256(text.encode()).hexdigest() for name, text in tasks.items()},
        ]
        if args.fresh:
            self.store.unlink(missing_ok=True)
        for line in read(self.store).splitlines():
            try:
                row = json.loads(line)
                self.cache[row["key"]] = row["result"]
            except (ValueError, KeyError, TypeError):
                continue
        self.idle = self.temperature()

    @staticmethod
    def temperature() -> int | None:
        values = sh("nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits").split()
        return max(map(int, values)) if values and all(value.isdigit() for value in values) else None

    def cool_down(self) -> None:
        began = time.monotonic()
        while self.idle is not None and time.monotonic() - began < 30:
            current = self.temperature()
            if current is None or current <= max(self.idle + 15, 60):
                return
            time.sleep(3)

    def body(self, name: str, depth: int) -> str:
        """Original source-context builder; BoundedBench installs a bounded scanner for timed runs."""
        key = (name, depth)
        if key in self.bodies:
            return self.bodies[key]
        root = Path(self.args.filler) if self.args.filler else self.sb.REPO
        files = sorted(
            p for p in root.rglob("*")
            if p.suffix in FILLER_EXT and p.is_file()
            and not {".git", "build", "results"} & set(p.relative_to(root).parts)
        )
        random.Random(name).shuffle(files)
        task = self.tasks[name]
        sample = "".join(p.read_text(errors="replace")[:4000] for p in files[:8])
        count = self.sb.token_count(self.args.model, sample) if sample else None
        room = max(0, int(depth * (len(sample) / count if count else 3.0)) - len(task))
        parts, size = [], 0
        for path in files:
            if size >= room:
                break
            piece = f"\n\n===== {path.relative_to(root)} =====\n{path.read_text(errors='replace')}"
            parts.append(piece)
            size += len(piece)
        context = "".join(parts)[:room]
        text = f"Reference material:{context}\n\n---\n\n{task}"
        for _ in range(4):
            got = self.sb.token_count(self.args.model, text)
            if not got or got <= depth or not context:
                break
            context = context[:int(len(context) * depth / got * 0.98)]
            text = f"Reference material:{context}\n\n---\n\n{task}"
        if size < room * 0.8:
            print(f"-- warning: only {size} chars of filler under {root}; {name} is shallower than {depth} tokens")
        self.bodies[key] = text
        return text

    def measure(self, cfg: dict, tier: dict, rep: int) -> dict:
        key = hashlib.sha256(ckey([self.stamp, cfg, tier, rep]).encode()).hexdigest()
        if key in self.cache:
            return self.cache[key]
        self.count += 1
        began = time.monotonic()
        result = self.boot_and_run(cfg, tier)
        result["seconds"] = round(time.monotonic() - began, 2)
        self.cache[key] = result
        if result.get("ok") or str(result.get("why", "")).startswith("refused"):
            row = {"key": key, "cfg": cfg, "tier": tier["name"], "rep": rep, "result": result}
            with self.store.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(row, separators=(",", ":")) + "\n")
        speed = " ".join(
            f"{name}:{profile['eval']:.1f}/{profile['prefill']:.0f}"
            for name, profile in result.get("profiles", {}).items()
        )
        print(
            f"#{self.count} [{(time.monotonic() - self.began) / 60:.1f} min] "
            f"{tier['name']} {label(cfg)} -> {speed if result.get('ok') else result.get('why')} "
            f"({result['seconds']:.1f}s)", flush=True,
        )
        return result

    def boot_and_run(self, cfg: dict, tier: dict) -> dict:
        sb, args = self.sb, self.args
        base = f"http://127.0.0.1:{args.port}"
        env = sb.probe_env()
        for key, value in cfg.items():
            if key.startswith("env:") and value != ENV_UNSET:
                env[key[4:]] = str(value)
            elif key.startswith("env:") and value == ENV_UNSET:
                env.pop(key[4:], None)
        # Limbo's DFlash2 backend can also select the suffix N-gram source.
        # Default it on whenever a tape is available, unless this candidate
        # explicitly tests the absent/unset state.
        dflash_ngram = cfg.get("env:LIMBO_DFLASH_NGRAM")
        if args.corpus and cfg.get("--spec", "auto") in ("auto", "dflash"):
            if dflash_ngram == ENV_UNSET:
                env.pop("LIMBO_DFLASH_NGRAM", None)
            elif dflash_ngram is not None:
                env["LIMBO_DFLASH_NGRAM"] = str(dflash_ngram)
            else:
                env.setdefault("LIMBO_DFLASH_NGRAM", "1")
        if "gpu" in cfg:
            env.update(CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=str(cfg["gpu"]))
        cpus = self.host.get("cpusets", {}).get(cfg.get("cpus"))
        tokens = sb.command_for(args, command_overrides(args, cfg))
        self.cool_down()
        sb.kill_stale_on_port(args.port)
        logfile = self.outdir / "server.log"
        log_offset = logfile.stat().st_size if logfile.exists() else 0
        proc = None
        try:
            preexec = (lambda: os.sched_setaffinity(0, cpus)) if cpus else None
            proc = sb.start_server(tokens, logfile, env=env, preexec=preexec)
            sb._PROC["proc"] = proc
            boot_limit = (max(args.boot_timeout, 300.0) if self.boot_s is None
                          else max(90.0, 3.0 * self.boot_s + 30.0))
            request_limit = (args.request_timeout if self.slow is None else min(
                args.request_timeout,
                max(180.0, 6.0 * self.slow[0] * max(1.0, tier["depth"] / max(1, self.slow[1]))),
            ))
            booting = time.monotonic()
            if not sb.wait_ready(base, proc, boot_limit):
                tail = sb.log_tail(logfile, log_offset, 500)
                if proc.poll() == 3:
                    why = f"refused: {tail}"
                elif proc.poll() is None:
                    why = "no-health"
                else:
                    why = f"died rc={proc.returncode}: {tail}"
                return {"ok": False, "why": why}
            self.boot_s = max(self.boot_s or 0.0, time.monotonic() - booting)
            profiles, stable = {}, True
            task_names = list(self.tasks)
            for name in task_names[:tier.get("tasks")]:
                try:
                    candidate_ctx = int(cfg.get("--ctx", args.ctx))
                except (TypeError, ValueError):
                    candidate_ctx = int(args.ctx)
                # Screening/final scores must compare identical input sizes.
                # The reserved proof is different: it fills this candidate's
                # actual context (minus generation headroom), testing the pool
                # boundary rather than merely passing --ctx at startup.
                request_depth = request_depth_for_candidate(candidate_ctx, tier)
                prompt = self.body(name, request_depth)

                def ask(session_id: int):
                    result = sb.completion(
                        base, f"[session {session_id}]\n{prompt}", tier["out"],
                        getattr(args, "bench_temperature", 0.0), request_limit, proc=proc, logfile=logfile,
                        log_off=log_offset, api_key=args.api_key,
                    )
                    if self.slow is None or result["wall"] > self.slow[0]:
                        self.slow = (result["wall"], int(request_depth))
                    return result

                cold = [ask(index) for index in range(tier["runs"])]
                stable = stable and bool(cold) and ask(0)["text"] == cold[0]["text"]
                prefill = [row["prompt_tps"] for row in cold if row.get("prompt_tps")]
                decode = [row["eval_tps"] for row in cold if row.get("eval_tps")]
                if not prefill or not decode:
                    return {"ok": False, "why": "no timings in the response"}
                profiles[name] = {
                    "prefill": statistics.median(prefill),
                    "eval": statistics.median(decode),
                    "depth": cold[0].get("prompt_tokens"),
                    "hashes": [hashlib.sha256(row["text"].encode()).hexdigest()[:16] for row in cold],
                }
            return {"ok": True, "why": "", "stable": stable, "profiles": profiles}
        except Exception as error:
            return {"ok": False, "why": f"error: {error}"[:300]}
        finally:
            if proc is not None:
                sb.stop_server(proc)


class BoundedBench:
    """Apply per-operation deadlines to specbench's otherwise unbounded managed lifecycle."""

    def __init__(self, sb, bench, deadline: float, cleanup_reserve: float = CLEANUP_RESERVE_SECONDS):
        self.sb, self.bench, self.deadline = sb, bench, deadline
        self.cleanup_reserve = cleanup_reserve
        self.original_wait_ready = sb.wait_ready
        self.original_stop = sb.stop_server
        self.original_completion = sb.completion
        self.original_token_count = sb.token_count
        self.original_cool_down = getattr(bench, "cool_down", None)
        self.original_body = bench.body
        self.installed = False

    def remaining(self) -> float:
        return max(0.0, self.deadline - time.monotonic())

    def install(self) -> None:
        if self.installed:
            return

        def bounded_wait_ready(base, proc, timeout):
            allowed = self.remaining() - self.cleanup_reserve
            if allowed <= 1:
                return False
            return self.original_wait_ready(base, proc, min(float(timeout), allowed))

        def bounded_stop(proc, grace=10.0):
            # Never delegate to specbench's unbounded final wait after SIGKILL.
            # limbo_serve_gpu is launched directly (not through a shell), so
            # terminating this process is sufficient for the managed probe.
            if proc is None or proc.poll() is not None:
                return
            try:
                proc.terminate()
                proc.wait(timeout=min(max(float(grace), 0.1), 1.5))
                return
            except subprocess.TimeoutExpired:
                pass
            except (OSError, ProcessLookupError):
                return
            try:
                proc.kill()
                proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                print(f"-- WARNING: server pid {proc.pid} did not reap within bounded shutdown")
            except (OSError, ProcessLookupError):
                pass

        # The tokenizer helper has a 300s subprocess timeout.  During a strict
        # 15-minute campaign we use the measured API token count instead and a
        # conservative context-text estimate; this avoids an unbounded token
        # helper becoming the longest operation in the tuner.
        def bounded_completion(base, prompt, max_tokens, temperature, timeout, *args, **kwargs):
            allowed = self.remaining() - self.cleanup_reserve
            if allowed <= 1:
                raise TimeoutError("autotune hard deadline reached before completion")
            return self.original_completion(
                base, prompt, max_tokens, temperature, min(float(timeout), allowed), *args, **kwargs
            )

        self.sb.wait_ready = bounded_wait_ready
        self.sb.stop_server = bounded_stop
        self.sb.completion = bounded_completion
        if self.original_cool_down is not None:
            self.bench.cool_down = lambda: None

        def bounded_body(name: str, depth: int) -> str:
            key = (name, depth)
            if key in self.bench.bodies:
                return self.bench.bodies[key]
            root = Path(self.bench.args.filler) if self.bench.args.filler else self.sb.REPO
            blocked = {".git", "build", "results", ".btq_cache", ".venv", "venv",
                       "node_modules", "__pycache__", "target", "dist", ".mypy_cache",
                       ".pytest_cache", "site-packages"}
            files = []
            scanned = 0
            try:
                for directory, dirs, names in os.walk(root):
                    dirs[:] = [child for child in dirs if child not in blocked]
                    for filename in names:
                        scanned += 1
                        path = Path(directory) / filename
                        if path.suffix.lower() in FILLER_EXT and path.is_file():
                            files.append(path)
                        if len(files) >= 256 or scanned >= 12000:
                            break
                    if len(files) >= 256 or scanned >= 12000:
                        break
            except OSError:
                files = []
            files.sort(key=lambda path: str(path))
            random.Random(name).shuffle(files)
            task = self.bench.tasks[name]
            # Build generously, then use tok_dump with a short deadline when it
            # exists. That makes full-context probes genuinely fit instead of
            # trusting a chars/token guess; the fallback intentionally errs low.
            target_chars = max(0, int(depth * 3.4) - len(task) - 128)
            parts, used = [], 0
            for path in files:
                if used >= target_chars:
                    break
                try:
                    with path.open("r", errors="replace") as handle:
                        chunk = handle.read(min(32768, target_chars - used))
                except OSError:
                    continue
                if not chunk:
                    continue
                part = f"\n\n===== {path.relative_to(root)} =====\n{chunk}"
                parts.append(part)
                used += len(part)
            context = "".join(parts)

            def assemble(value: str) -> str:
                return f"Reference material:{value}\n\n---\n\n{task}"

            body = assemble(context)
            tok_dump = Path(self.sb.REPO) / "build" / "bin" / "tools" / "tok_dump"

            def exact_count(text: str) -> int | None:
                available = self.remaining() - self.cleanup_reserve
                if not tok_dump.is_file() or available <= 1.0:
                    return None
                try:
                    result = subprocess.run(
                        [str(tok_dump), "-m", getattr(self.bench.args, "model_path", "") or self.bench.args.model, "--stdin"],
                        input=text, capture_output=True, text=True,
                        timeout=min(5.0, max(0.5, available)),
                    )
                    if result.returncode != 0 or not result.stdout.strip():
                        return None
                    payload = json.loads(result.stdout.strip().splitlines()[-1])
                    return len(payload) if isinstance(payload, list) else None
                except (OSError, ValueError, subprocess.SubprocessError):
                    return None

            actual = exact_count(body)
            if actual is not None:
                for _ in range(3):
                    if actual <= depth or not context:
                        break
                    context = context[:max(0, int(len(context) * depth / actual * 0.97))]
                    body = assemble(context)
                    next_count = exact_count(body)
                    if next_count is None:
                        actual = None
                        break
                    actual = next_count
                if actual is not None and actual < int(depth * 0.80):
                    print(f"-- warning: {name} prompt reached {actual:,}/{depth:,} tokens; filler corpus is too small")
            else:
                # Conservative no-tokenizer fallback; the server's own prompt
                # usage is recorded and any over-context request is rejected.
                context = context[:max(0, int(depth * 2.0) - len(task) - 128)]
                body = assemble(context)
                print(f"-- warning: tok_dump unavailable/too slow; using conservative prompt sizing for {name}")
            self.bench.bodies[key] = body
            return body

        self.bench.body = bounded_body
        self.installed = True

    def measure(self, cfg: dict, tier: dict, rep: int) -> dict:
        remaining = self.remaining() - self.cleanup_reserve
        if remaining <= 2:
            return {"ok": False, "why": "hard budget deadline reached", "stable": False, "profiles": {}}
        old_boot = self.bench.args.boot_timeout
        old_request = self.bench.args.request_timeout
        self.bench.args.boot_timeout = min(float(old_boot), max(2.0, remaining))
        self.bench.args.request_timeout = min(float(old_request), max(2.0, remaining))
        try:
            return self.bench.measure(cfg, tier, rep)
        finally:
            self.bench.args.boot_timeout = old_boot
            self.bench.args.request_timeout = old_request

    def restore(self) -> None:
        if not self.installed:
            return
        self.sb.wait_ready = self.original_wait_ready
        self.sb.stop_server = self.original_stop
        self.sb.completion = self.original_completion
        self.sb.token_count = self.original_token_count
        if self.original_cool_down is not None:
            self.bench.cool_down = self.original_cool_down
        self.bench.body = self.original_body
        self.installed = False


def launch_script(sb, args, host: dict, cfg: dict) -> str:
    tokens = sb.command_for(args, command_overrides(args, cfg))
    try:
        drop = next(i for i, token in enumerate(tokens) if token == "--host")
        del tokens[drop:drop + 4]
    except (StopIteration, IndexError):
        pass
    env = [f"unset {key[4:]}" for key, value in cfg.items()
           if key.startswith("env:") and value == ENV_UNSET]
    env += [f"export {key[4:]}={json.dumps(str(value))}" for key, value in cfg.items()
            if key.startswith("env:") and value != ENV_UNSET]
    dflash_ngram = cfg.get("env:LIMBO_DFLASH_NGRAM")
    if args.corpus and cfg.get("--spec", "auto") in ("auto", "dflash") and dflash_ngram is None:
        env.append('export LIMBO_DFLASH_NGRAM="1"')
    if "gpu" in cfg:
        env += ["export CUDA_DEVICE_ORDER=PCI_BUS_ID", f"export CUDA_VISIBLE_DEVICES={json.dumps(str(cfg['gpu']))}"]
    cpus = host.get("cpusets", {}).get(cfg.get("cpus"))
    pin = f"taskset -c {','.join(map(str, sorted(cpus)))} " if cpus else ""
    return "\n".join(["#!/bin/sh", f"# Limbo autotune winner {time.strftime('%Y-%m-%d %H:%M:%S')}",
                      *env, f"exec {pin}{sb.shown(tokens)} \"$@\"", ""])


def write_report(outdir: Path, tuner: Tuner, winner, args, host, script: str) -> str:
    final_rows = tuner.seen.get("final", {})
    screen_rows = tuner.seen.get("screen", {})
    requested_budget = float(getattr(args, "budget_minutes", 15.0) or 15.0)
    hard_budget = min(DEFAULT_BUDGET_SECONDS, max(15, int(requested_budget * 60)))
    lines = [f"# Limbo autotune — {Path(args.model).name}", "",
             f"Model reference: {args.model}",
             f"Resolved local model: {getattr(args, 'model_path', None) or 'not cached as GGUF'}",
             f"Suffix corpus: {getattr(args, 'corpus', '') or 'not applicable/available'}",
             f"Hard budget: {hard_budget}s",
             f"Turn objective: {tuner.turn[0]} new-input + {tuner.turn[1]} output tokens",
             f"KV quality floor: {tuner.min_kv}; high-fidelity reference: `{label(tuner.reference_cfg)}`",
             f"Measured noise margin: {tuner.margin:.2%}",
             f"Observed candidate/reference proof depth: {tuner.proof_depth:,} tokens",
             f"Search dimensions: {len(tuner.knobs)}; presets: {', '.join(PRESETS)}", ""]
    for gpu in host.get("gpus", []):
        lines.append(f"- GPU {gpu.get('index')}: {gpu.get('name')} · {gpu.get('memory.total')} MiB · {gpu.get('power.limit')} W")
    for warning in host.get("warnings", []):
        lines.append(f"- WARNING: {warning}")
    if tuner.cut:
        lines += ["", "The adaptive search stopped launching new evaluations to preserve the hard deadline."]
    lines += ["", "## Preset anchors", "| preset | score vs server reference | configuration |", "|---|---:|---|"]
    for name in PRESETS:
        item = tuner.preset_scores.get(name)
        if item:
            lines.append(f"| {name} | {item['score']:.3f}x | `{label(item['cfg'])}` |")
        else:
            lines.append(f"| {name} | not reached | — |")
    if winner is None:
        lines += ["", "## Winner", "**No configuration passed the final proof gates.**"]
    else:
        lines += ["", "## Winner", f"`{label(winner)}`", "", "```sh", script.rstrip(), "```", ""]
    lines += ["", "## Full-depth finalists", "| configuration | median speedup | min-max | decode tok/s | prefill tok/s |", "|---|---:|---:|---:|---:|"]
    for entry in sorted(final_rows.values(), key=lambda item: statistics.median(item["scores"].values()), reverse=True):
        scores = list(entry["scores"].values())
        profiles = list(entry.get("profiles", {}).values())
        decode = statistics.mean(p.get("eval", 0) for p in profiles) if profiles else 0
        prefill = statistics.mean(p.get("prefill", 0) for p in profiles) if profiles else 0
        rejected = tuner.rejected.get(ckey(entry["cfg"]))
        suffix = f" ({rejected[1]})" if rejected else ""
        lines.append(f"| `{label(entry['cfg'])}`{suffix} | {statistics.median(scores):.3f}x | "
                     f"{min(scores):.3f}-{max(scores):.3f} | {decode:.1f} | {prefill:.0f} |")
    lines += ["", "## Screened candidates (global dimensions; every preset uses this space)",
              "| configuration | score | disposition |", "|---|---:|---|"]
    for entry in sorted(screen_rows.values(), key=lambda item: statistics.mean(item["scores"].values()), reverse=True):
        score = statistics.mean(entry["scores"].values())
        reason = tuner.rejected.get(ckey(entry["cfg"]))
        disposition = reason[1] if reason else ("verified" if ckey(entry["cfg"]) in tuner.verified else "screened")
        lines.append(f"| `{label(entry['cfg'])}` | {score:.3f}x | {disposition[:120]} |")
    lines += ["", "## Largest measured dimension effects"]
    if tuner.effect:
        lines.extend(f"- {key}: {value:.1%}" for key, value in sorted(tuner.effect.items(), key=lambda item: -item[1]))
    else:
        lines.append("- No dimension effect was measured before the budget ended.")
    lines += ["", "## Rejected / unsupported"]
    if tuner.rejected:
        lines.extend(f"- `{label(cfg)}`: {reason[:180]}" for cfg, reason in tuner.rejected.values())
    else:
        lines.append("- None recorded.")
    text = "\n".join(lines) + "\n"
    (outdir / "report.md").write_text(text)
    return text


def _adaptive_tiers(sb, args):
    # Screen is intentionally cheap. Final and proof are requested at greater
    # depth, then Tuner shrinks them from measured cost and remaining deadline.
    try:
        ctx = int(args.ctx)
    except (TypeError, ValueError):
        ctx = 65536
    ctx = max(1024, ctx)
    try:
        proof_ctx = max(ctx, int(getattr(args, "max_ctx", 262144)))
    except (TypeError, ValueError):
        proof_ctx = ctx
    full = max(1024, proof_ctx - int(args.max_tokens) - 1024)
    screen_depth = min(8192, full)
    final_depth = min(32768, full)
    proof_depth = full
    try:
        profile_count = max(1, len(sb.load_profiles(args.profile)))
    except Exception:
        profile_count = 1
    def tier(name, depth, out, tasks):
        return {"name": name, "depth": int(args.prompt_tokens or depth), "runs": 1,
                "out": out, "tasks": tasks}
    # --prompt-tokens is an explicit maximum, not a command to make every stage
    # identical. Screening uses one representative profile; finalists use the
    # selected profile set, and the proof uses one full-depth representative.
    screen = tier("screen", min(screen_depth, int(args.prompt_tokens) if args.prompt_tokens else screen_depth), 128, 1)
    final = tier("final", min(final_depth, int(args.prompt_tokens) if args.prompt_tokens else final_depth), 192, profile_count)
    proof = tier("proof", min(proof_depth, int(args.prompt_tokens) if args.prompt_tokens else proof_depth), 128, 1)
    return screen, final, proof


def run(sb, args) -> int:
    run_started = time.monotonic()
    requested = float(getattr(args, "budget_minutes", 15.0) or 15.0)
    budget = min(DEFAULT_BUDGET_SECONDS, max(15.0, requested * 60.0))
    deadline = run_started + budget
    args.model = os.path.expanduser(str(args.model).strip())
    args.model_path = resolve_model_artifact(args.model)
    if args.model_path:
        args.model_path = os.path.abspath(args.model_path)
    if not Path(args.server).is_file():
        raise SystemExit(f"no server binary at {args.server} (--server)")

    host = probe_host()
    flags = discover_flags(args.server)
    try:
        geometry = sb.gguf_geometry(args.model_path) if args.model_path else ("", 0, 0)
    except Exception:
        geometry = ("", 0, 0)
    if not geometry[0]:
        geometry = (infer_architecture(args.model, args.model_path), 0, 0)
    args._autotune_arch = geometry[0]
    # Establish output directory before corpus auto-generation so generated
    # metadata/source can be audited with the campaign.
    outdir = Path(args.out) if args.out else sb.HERE / "results" / f"tune-{_model_slug(args.model)}"
    outdir.mkdir(parents=True, exist_ok=True)
    if geometry[0] == "inkling2_loop":
        args.corpus = ""  # this backend has no suffix-corpus consumer
    else:
        try:
            args.corpus = discover_suffix_corpus(args.model, Path(sb.REPO), args, deadline,
                                                 create=not bool(getattr(args, "dry_run", False)))
        except (RuntimeError, TimeoutError) as error:
            raise SystemExit(f"-- suffix corpus preparation failed: {error}") from error
    # Prefer the discovered model-family drafter as the practical starting point.
    discovered = _cached_drafter_paths(args)
    family = _family_tokens(args.model)
    explicit_draft = [value.strip() for value in (getattr(args, "draft_model", "") or "").split(",") if value.strip()]
    if explicit_draft:
        args._autotune_default_draft = os.path.abspath(os.path.expanduser(explicit_draft[0]))
        print(f"-- explicit drafter: {args._autotune_default_draft}")
    else:
        matching = [path for path in discovered
                    if sum(token in (Path(path).name + " " + Path(path).parent.name).lower()
                           for token in family) >= min(2, len(family))]
        args._autotune_default_draft = matching[0] if matching else ""
        if matching:
            print(f"-- model-matched drafter: {matching[0]}")
        elif discovered:
            print("-- no model-family-matched local drafter; keeping Limbo's model-zoo default instead of borrowing another model's checkpoint")
    knobs = build_knobs(args, host, flags, sb, geometry=geometry)
    screen, final, proof = _adaptive_tiers(sb, args)
    try:
        input_tokens, _, output_tokens = args.turn.partition(":")
        turn = (int(input_tokens), int(output_tokens))
    except (TypeError, ValueError):
        raise SystemExit(f"bad --turn {args.turn!r}; expected NEW_INPUT:OUTPUT")

    # A user-supplied 0 used to mean unbounded; this autotuner never runs unbounded.

    print(f"-- Limbo adaptive autotune: hard cap {budget / 60:.1f} min")
    print(f"-- GPU(s): {len(host['gpus'])}; physical CPU cores: {host['phys']}; CPU sets: {', '.join(host['cpusets'])}")
    for warning in host["warnings"]:
        print(f"-- WARNING: {warning}")
    print("-- presets: lowtier, medium, highend, maximum (same global candidate space)")
    preset_anchors = anchors_for_arch(geometry[0], getattr(args, "_autotune_default_draft", ""),
                                      args.corpus, int(args.ctx), int(getattr(args, "threads", 0) or 0))
    for preset_name, preset_cfg in preset_anchors.items():
        print(f"   {preset_name:<10} {label(preset_cfg)}")
    for knob in knobs:
        print(f"   {knob['key']:<22} {', '.join(knob['values'])}")
    print(f"-- model: {args.model} {('(local ' + args.model_path + ')') if args.model_path else '(HF/cache reference)'}")
    print(f"-- architecture: {geometry[0] or 'not identified'}")
    print(f"-- suffix corpus: {args.corpus or 'not available'}")
    print(f"-- screen/final/proof requested depths: {screen['depth']}/{final['depth']}/{proof['depth']}")
    if args.dry_run:
        print("-- dry run: no server process launched")
        return 0

    bench = Bench(sb, args, host, sb.load_profiles(args.profile), outdir)
    bounded = BoundedBench(sb, bench, deadline)
    bounded.install()
    # Explicitly disable the old 30-second temperature wait. The scheduler
    # interleaves final measurements; it does not burn budget on serial cooling.
    tuner = Tuner(knobs, bounded.measure, turn, args.min_kv, sb.SPEC_FLAGS,
                  budget=budget, deadline=deadline,
                  presets=preset_anchors,
                  arch=geometry[0])
    host_tune = HostTune(host, args.power_max)
    winner = None
    interrupted = False
    try:
        if not args.no_host_tune:
            host_tune.apply()
        winner = tuner.search(screen, final, proof)
    except KeyboardInterrupt:
        interrupted = True
        sb.stop_server(sb._PROC.get("proc"), grace=2.0)
        print("\n-- interrupted: server stopped; completed evals remain in evals.jsonl")
    finally:
        sb.stop_server(sb._PROC.get("proc"), grace=2.0)
        bounded.restore()
        host_tune.restore()

    script = launch_script(sb, args, host, winner) if winner is not None else ""
    report = write_report(outdir, tuner, winner, args, host, script)
    print("\n" + report)
    if winner is None:
        print("-- no fully proved winner; refusing to publish an unverified speculative configuration")
        return 130 if interrupted else 1

    winner_path = outdir / "winner.sh"
    winner_path.write_text(script)
    winner_path.chmod(0o755)
    print(f"-- launch winner: {winner_path}")

    arch, n_embd, n_vocab = geometry
    if not (arch and n_embd and n_vocab):
        print("-- no settled profile: model geometry unavailable")
        return 0
    args.objective = args.objective or "turn-time"
    args.machine = sb.machine_fingerprint()
    profile_flags = {key: value for key, value in winner.items() if key.startswith("--")}
    profile_mode = profile_flags.get("--spec", "auto")
    if arch == "qwen4exp" and profile_mode == "auto":
        profile_mode = "dflash"  # the zoo drafter makes Qwen4Exp auto resolve to DFlash
    elif arch == "inkling2_loop" and profile_mode == "auto":
        profile_mode = "dspark"
    if args.corpus and profile_mode in ("auto", "ngram", "dflash"):
        profile_flags.setdefault("--suffix-corpus", args.corpus)
    path = sb.emit_profile({"label": label(winner), "overrides": profile_flags}, args,
                           outdir, arch, n_embd, n_vocab)
    unsupported_profile = [key for key in winner if key not in sb.PROFILE_KEYS and not key.startswith("env:")]
    if unsupported_profile:
        print("-- profile omits non-profile settings: " + ", ".join(unsupported_profile) + "; winner.sh retains them")
    if path and args.corpus and profile_mode == "dflash":
        print("-- WARNING: the installed profile cannot encode LIMBO_DFLASH_NGRAM=1; winner.sh is required for the exact DFlash+suffix configuration")
    if path and args.install_profile:
        destination = sb.profile_dir()
        destination.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, destination / path.name)
        print(f"-- profile installed: {destination / path.name}")
    elif path:
        print(f"-- profile written: {path}")
    return 130 if interrupted else 0


def self_test(sb) -> int:
    """Synthetic landscape tests for adaptive exploration, compatibility and hard limits."""
    failures = 0
    def check(condition, message):
        nonlocal failures
        print(("ok   " if condition else "FAIL ") + message)
        failures += 0 if condition else 1

    knobs = [
        {"key": "--kv", "values": ["f16", "q8", "q4", "limbus"], "when": {}},
        {"key": "--spec", "values": ["off", "auto", "ngram", "dflash"], "when": {}},
        {"key": "--draft-quant", "values": ["native", "bf16", "q8"], "when": {"--spec": ["auto", "dflash"]}},
        {"key": "--draft-k", "values": ["2", "4", "8"], "when": {"--spec": ["auto", "dflash"]}},
        {"key": "--wide-horizon", "values": ["8", "16", "64", "127"], "when": {"--spec": ["auto", "ngram"]}},
        {"key": "--loopcd-omega", "values": ["0", "0.3"], "when": {"--spec": ["off"]}},
    ]
    clock = [0.0]
    cache = {}
    def measure(cfg, tier, rep):
        key = (ckey(cfg), tier["name"], rep)
        if key in cache:
            return cache[key]
        clock[0] += 5.0
        mode = cfg.get("--spec", "auto")
        if mode == "dflash" and cfg.get("--draft-k") == "8":
            result = {"ok": False, "why": "refused: --draft-k takes 0..7", "stable": False,
                      "profiles": {}, "seconds": 5}
        else:
            decode = 50.0
            decode *= {"f16": 1.0, "q8": 1.18, "q4": 1.35, "limbus": 1.22}.get(cfg.get("--kv"), 1.0)
            if mode in ("auto", "ngram"):
                decode *= 1.20
            if cfg.get("--draft-quant") == "bf16":
                decode *= 1.10
            if cfg.get("--draft-k") == "4":
                decode *= 1.13
            if cfg.get("--wide-horizon") == "64":
                decode *= 1.07
            text = ("same-output" if cfg.get("--kv", "f16") == "f16" and mode != "broken"
                    else "requantized-output" if cfg.get("--kv", "f16") != "f16"
                    else "wrong-output")
            result = {"ok": True, "why": "", "stable": True, "seconds": 5,
                      "profiles": {"p": {"eval": decode, "prefill": 1000.0, "hashes": [text]}}}
        cache[key] = result
        return result
    tiers = ({"name": "screen", "depth": 1024, "tasks": 1, "out": 32, "runs": 1},
             {"name": "final", "depth": 2048, "tasks": 1, "out": 32, "runs": 1},
             {"name": "proof", "depth": 2048, "tasks": 1, "out": 32, "runs": 1})
    test_presets = {
        "lowtier": {"--spec": "off", "--kv": "auto"},
        "medium": {"--spec": "auto", "--kv": "q8", "--draft-quant": "bf16", "--draft-k": "4"},
        "highend": {"--spec": "auto", "--kv": "f16", "--draft-quant": "bf16", "--draft-k": "4"},
        "maximum": {"--spec": "dflash", "--kv": "limbus", "--draft-quant": "bf16", "--draft-k": "8"},
    }
    tuner = Tuner(knobs, measure, (1024, 128), "q8", sb.SPEC_FLAGS,
                  budget=600.0, log=lambda *_: None, clock=lambda: clock[0], presets=test_presets)
    winner = tuner.search(*tiers, finalists=3)
    check(winner is not None, "adaptive search returns a proved winner")
    check(winner is not None and winner.get("--draft-quant") == "bf16", "draft quantization is explored globally")
    check(winner is not None and winner.get("--draft-k") == "4", "draft-k neighbourhood is explored")
    check(any("refused" in reason for _cfg, reason in tuner.rejected.values()), "unsupported candidate is recorded")
    check(("--draft-k", "8") in tuner.dead, "a parser-rejected draft-k value is retired globally")
    check(("--kv", "f16") not in tuner.dead and ("--spec", "dflash") not in tuner.dead,
          "one refused combination does not poison unrelated dimension values")
    check("lowtier" in tuner.preset_scores and "medium" in tuner.preset_scores,
          "presets are evaluated as anchors against the shared knob space")
    check(tuner.deadline is not None and tuner.remaining() >= 0, "scheduler maintains a monotonic hard deadline")
    check(not tuner.verify({"--kv": "q8", "--spec": "off"}, tiers[0]),
          "lower-precision KV that changes greedy output is rejected against the F16 reference")
    check(any("high-fidelity reference" in reason for _cfg, reason in tuner.rejected.values()),
          "quality gate records divergence from the shared high-fidelity reference")
    expanded_ctx_cfg = {"--kv": "f16", "--spec": "off", "--ctx": "262144", "--max-ctx": "262144"}
    check(tuner.verify(expanded_ctx_cfg, tiers[0])
          and tuner._reference_for(expanded_ctx_cfg).get("--ctx") == "262144"
          and ckey(tuner._reference_for(expanded_ctx_cfg)) in {key[0] for key in cache},
          "context proofs compare against an F16 off reference sized to the same candidate context")

    class A:
        draft_model = ""
        corpus = "/nonexistent"
        model = ""
        ctx = 65536
        threads = 14
        knob = None
    host = {"gpus": [], "cpusets": {"all": {0}}, "phys": 1}
    class QwenSB:
        SPEC_FLAGS = sb.SPEC_FLAGS
        @staticmethod
        def gguf_geometry(model): return ("qwen4exp", 20480, 248320)
    built = build_knobs(A(), host, KNOWN_GPU_FLAGS, QwenSB)
    lookup = {item["key"]: item["values"] for item in built}
    check(lookup.get("--draft-quant") == ["native", "bf16", "q8"], "global default draft-quant values are native/bf16/q8")
    check(lookup.get("--draft-k") == ["2", "3", "4", "5", "6", "8"], "global default draft-k includes 8")
    check("limbus" in lookup.get("--kv", []), "KV search includes limbus")
    check("--ctx" in lookup and "142000" in lookup["--ctx"], "context depth is a global search dimension and includes the requested 142K anchor")
    class ContextArgs:
        ctx = 142000
        max_ctx = 262144
    ctx_values = [int(value) for value in _ctx_values(ContextArgs())]
    max_ctx_values = [int(value) for value in _max_ctx_values(ContextArgs())]
    check(min(ctx_values) == 142000 and max(ctx_values) == 262144,
          "context exploration never silently drops below the requested 142K floor")
    check(min(max_ctx_values) >= 142000 and max(max_ctx_values) == 262144,
          "max-context candidates remain compatible with the requested context")
    check(request_depth_for_candidate(142000, {"name": "proof", "depth": 50000, "out": 128}) == 50000,
          "context proof honors its adaptive time-budget depth instead of forcing the entire context")
    check({"--max-ctx", "--vram-reserve-mib", "--slots", "--checkpoints", "--checkpoint-gap"} <= set(lookup),
          "pool capacity, reserve, slots and checkpoint controls share the global search space")
    check("248320" in lookup.get("--draft-vocab", []), "Qwen-family full draft vocabulary candidate is present without local GGUF metadata")
    check("q4" not in lookup.get("--kv", []), "Qwen4Exp excludes its backend-rejected Q4 attention pool")
    check("--kv-resident" in lookup, "Qwen4Exp Q8 residency gets adaptive candidates")
    q4e_env = {item["key"]: item["values"] for item in built if item["key"].startswith("env:")}
    logical_cpus = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
    check(str(min(14, max(1, logical_cpus))) in q4e_env.get("env:LIMBO_Q4E_WORKERS", []),
          "Qwen4Exp hidden worker candidates include the requested 14-thread launch when allowed")
    check({"env:LIMBO_Q4E_WORKERS", "env:LIMBO_Q4E_SPIN_US", "env:LIMBO_Q4E_PLANES",
           "env:LIMBO_Q4E_CACHE_GB", "env:LIMBO_Q4E_RAM_GB", "env:LIMBO_Q4E_HEADROOM_MB",
           "env:LIMBO_Q4E_PLE_CACHE_MB", "env:LIMBO_Q4E_SLICE_A", "env:LIMBO_Q4E_SLICE_B"} <= set(q4e_env),
          "Qwen4Exp hidden CPU-lane and residency controls are searched by default")
    check({"env:LIMBO_EMBD_VRAM", "env:LIMBO_MTP_K", "env:LIMBO_SPEC_MIN_P"} <= set(q4e_env),
          "shared GPU embedding and MTP gate controls are searched on Qwen4Exp")
    check(anchors_for_arch("qwen4exp")["highend"]["--spec"] == "dflash",
          "Qwen4Exp presets use the zoo drafter's compatible DFlash mode")
    qwen_tuner = Tuner([], lambda *_: {}, (1, 1), "q8", sb.SPEC_FLAGS,
                       budget=10.0, log=lambda *_: None, clock=lambda: 0.0, arch="qwen4exp")
    check(qwen_tuner.normalise({"--spec": "auto"}).get("--spec") == "dflash",
          "Qwen4Exp auto with the zoo drafter is normalized to its actual DFlash path")
    capped = qwen_tuner.normalise({"--ctx": "262144", "--max-ctx": "142000"})
    check(capped.get("--max-ctx") == "262144",
          "candidate context automatically raises its max-context ceiling instead of launching a contradictory pair")
    no_drafter = qwen_tuner.normalise({"--spec": "auto", "--draft-model": "none",
                                       "--draft-quant": "q8", "--draft-k": "4"})
    check(no_drafter.get("--spec") == "auto" and "--draft-k" not in no_drafter,
          "Qwen4Exp explicit no-drafter auto remains MTP/N-gram and drops inert drafter knobs")
    check(anchors_for_arch("inkling2_loop")["highend"]["--spec"] == "dspark",
          "Inkling presets use the supported DSpark mode")
    check("--wide-horizon" not in lookup, "corpus-dependent flags are omitted without a corpus")
    check("dspark" not in lookup.get("--spec", []), "Qwen4Exp does not waste boots on its unsupported DSpark path")
    class GenericSB:
        SPEC_FLAGS = sb.SPEC_FLAGS
        @staticmethod
        def gguf_geometry(model): return ("qwen35moe", 20480, 248320)
    generic_built = build_knobs(A(), host, KNOWN_GPU_FLAGS, GenericSB)
    generic_env = {item["key"]: item["values"] for item in generic_built if item["key"].startswith("env:")}
    check({"env:LIMBO_EMBD_VRAM", "env:LIMBO_MTP_K", "env:LIMBO_SPEC_MIN_P"} <= set(generic_env),
          "shared GPU embedding and MTP gate controls are searched on non-Qwen4 GPU models")
    qwen_tuner.knobs = built
    qwen_neighbours = [candidate for _, candidate, _ in qwen_tuner._neighbours({"--kv": "q8", "--spec": "dflash"})]
    check(not any(candidate.get("--spec") == "dspark" for candidate in qwen_neighbours),
          "Qwen4Exp does not enqueue its backend-rejected DSpark path")

    corpus_path = Path(f"/tmp/limbo-autotune-selftest-{os.getpid()}.corpus")
    try:
        corpus_path.write_text("limbo suffix self-test\n", encoding="utf-8")
        class C(A):
            corpus = str(corpus_path)
        with_corpus = build_knobs(C(), host, KNOWN_GPU_FLAGS, sb)
        corpus_keys = {item["key"] for item in with_corpus}
        check({"--wide-horizon", "--ext-gate", "--ext-max", "--bypass-min"} <= corpus_keys,
              "a supplied suffix corpus activates the complete tail-extension search")
        wide = next(item for item in with_corpus if item["key"] == "--wide-horizon")
        check("127" in wide["values"], "suffix horizon search includes the maximum supported 127-token horizon")
        matched = corpus_path.with_name("cyber-frost-limbo-corpus.bin")
        matched.write_bytes(b"valid-test-corpus")
        check(_corpus_matches(matched, "ITERFORM/Cyber-Frost-35B-NVFP4-Q8-PLE:NVFP4"),
              "model-family corpus discovery matches cyber-frost corpus naming")
        check(not _corpus_matches(matched, "ITERFORM/Unrelated-Model-14B"),
              "model-family corpus discovery rejects unrelated corpora")
        matched.unlink(missing_ok=True)
    finally:
        corpus_path.unlink(missing_ok=True)

    qwen_anchors = anchors_for_arch("qwen4exp", " ~/models/dflash2-cyber-frost",
                                     " ~/models/cyber-frost-limbo-corpus.bin", 142000, 14)
    check(qwen_anchors["medium"].get("--draft-quant") == "q8"
          and qwen_anchors["highend"].get("--draft-quant") == "bf16"
          and qwen_anchors["maximum"].get("--draft-quant") == "native"
          and qwen_anchors["maximum"].get("--kv") == "f16",
          "maximum anchor raises speculation depth without abandoning F16 KV/native draft fidelity")
    sample_anchors = anchors_for_arch("qwen4exp", " ~/models/dflash2-cyber-frost",
                                      " ~/models/cyber-frost-limbo-corpus.bin", 142000, 14)
    sample = sample_anchors["highend"]
    check(sample.get("--spec") == "dflash" and sample.get("--draft-quant") == "bf16"
          and sample.get("--draft-model", "").endswith("dflash2-cyber-frost"),
          "highend anchor starts from the discovered model-matched BF16 DFlash checkpoint")
    check(sample.get("--kv") == "f16" and sample.get("--ctx") == "142000"
          and sample.get("--threads") == "14" and sample.get("--wide-horizon") == "127",
          "highend anchor preserves the requested F16/142K/14-thread/127-horizon configuration")

    # Exercise the no-corpus path end-to-end with a fake builder that accepts
    # the real model's HF identifier. This proves the tuner creates a binary
    # tape through the builder instead of inventing a .bin file itself.
    import tempfile
    import textwrap
    temp_root = Path(tempfile.mkdtemp(prefix="limbo-suffix-builder-selftest-"))
    previous_home = os.environ.get("HOME")
    previous_builder = os.environ.get("LIMBO_SUFFIX_BUILD")
    try:
        os.environ["HOME"] = str(temp_root / "home")
        (Path.home() / "models").mkdir(parents=True, exist_ok=True)
        fake_repo = temp_root / "repo"
        (fake_repo / "docs").mkdir(parents=True, exist_ok=True)
        (fake_repo / "docs" / "workload.md").write_text("A realistic model workload corpus.\n", encoding="utf-8")
        fake_builder = temp_root / "limbo_suffix_build"
        fake_builder.write_text(textwrap.dedent("""\
            #!/usr/bin/env python3
            import pathlib, sys
            if "--help" in sys.argv:
                print("usage: limbo_suffix_build -hf MODEL --input-file FILE --output-file FILE")
                raise SystemExit(0)
            args = sys.argv[1:]
            output = pathlib.Path(args[args.index("--output-file") + 1])
            output.write_bytes(b"MODEL_TOKENIZED_SUFFIX_TAPE\\x00selftest")
        """), encoding="utf-8")
        fake_builder.chmod(0o755)
        os.environ["LIMBO_SUFFIX_BUILD"] = str(fake_builder)
        class BuildArgs:
            corpus = ""
            filler = ""
        build_deadline = time.monotonic() + 90.0
        generated = Path(discover_suffix_corpus("ITERFORM/Cyber-Frost-35B-NVFP4-Q8-PLE:NVFP4",
                                                fake_repo, BuildArgs(), build_deadline, create=True))
        check(generated.is_file() and generated.stat().st_size > 0,
              "missing suffix corpus is built by limbo_suffix_build using the model's HF tokenizer")
        check(_corpus_matches(generated, "ITERFORM/Cyber-Frost-35B-NVFP4-Q8-PLE:NVFP4"),
              "generated corpus receives a model identity manifest and is rediscovered")
    except Exception as error:
        check(False, f"suffix auto-build path: {type(error).__name__}: {error}")
    finally:
        if previous_home is None:
            os.environ.pop("HOME", None)
        else:
            os.environ["HOME"] = previous_home
        if previous_builder is None:
            os.environ.pop("LIMBO_SUFFIX_BUILD", None)
        else:
            os.environ["LIMBO_SUFFIX_BUILD"] = previous_builder
        shutil.rmtree(temp_root, ignore_errors=True)

    class InkSB:
        SPEC_FLAGS = sb.SPEC_FLAGS
        @staticmethod
        def gguf_geometry(model): return ("inkling2_loop", 4096, 248320)
    ink = build_knobs(A(), host, KNOWN_GPU_FLAGS, InkSB)
    ink_lookup = {item["key"]: item["values"] for item in ink}
    check(ink_lookup.get("--spec") == ["off", "auto", "dspark"],
          "Inkling2 searches only its actual off/DSpark backend modes")
    check("--loopcd-omega" in ink_lookup and "--loopcd-ref-iter" in ink_lookup,
          "Inkling2 exposes both supported LoopCD controls")
    check(not ({"--prefill-planes", "--draft-quant", "--draft-vocab", "--kv-resident"} & set(ink_lookup)),
          "Inkling2 does not tune flags its backend does not consume")
    ink_env = {item["key"]: item["values"] for item in ink if item["key"].startswith("env:")}
    check({"env:LIMBO_INK_DRAFT_CONF", "env:LIMBO_INK_PLANES", "env:LIMBO_INK_GRAPH",
           "env:LIMBO_INK_HOST_EXPERTS", "env:LIMBO_INK_HOST_LAYERS", "env:LIMBO_INK_ATTN",
           "env:LIMBO_INK_BIAS_GEMV", "env:LIMBO_INK_SEG_GRAPH",
           "env:LIMBO_INK_PLAN_HANDOFF_US", "env:LIMBO_INK_PLAN_PRIOR",
           "env:LIMBO_INK_PLAN_HOST_GBPS"} <= set(ink_env),
          "Inkling2 hidden draft, graph, attention and host-placement controls are searched by default")
    check("8" not in ink_lookup.get("--draft-k", []),
          "Inkling2 does not test draft-k=8 because its backend clamps draft-k to 7")
    ink_tuner = Tuner(ink, lambda *_: {}, (1, 1), "q8", sb.SPEC_FLAGS,
                      budget=10.0, log=lambda *_: None, clock=lambda: 0.0,
                      presets=anchors_for_arch("inkling2_loop"), arch="inkling2_loop")
    placement_norm = ink_tuner.normalise({"--spec": "off", "env:LIMBO_INK_HOST_LAYERS": "none",
                                          "env:LIMBO_INK_HOST_EXPERTS": "0.5"})
    check("env:LIMBO_INK_HOST_EXPERTS" not in placement_norm,
          "Inkling all-resident placement does not combine with the expert-fraction override")
    omega_candidates = [cfg for _priority, cfg, key in ink_tuner._neighbours({"--kv": "q8", "--spec": "off"})
                        if key == "--loopcd-omega" and cfg.get("--loopcd-omega") == "0.3"]
    ref_candidates = [cfg for _priority, cfg, key in ink_tuner._neighbours(
        {"--kv": "q8", "--spec": "off", "--loopcd-omega": "0.3"})
        if key == "--loopcd-ref-iter" and cfg.get("--loopcd-ref-iter") == "2"]
    check(bool(omega_candidates) and omega_candidates[0].get("--spec") == "off",
          "Inkling2 LoopCD omega candidates explicitly activate the mutually exclusive plain mode")
    check(bool(ref_candidates) and ref_candidates[0].get("--loopcd-omega") == "0.3",
          "Inkling2 ref-iteration candidates are tested with LoopCD actually enabled")
    check(("--draft-model", "none") not in ink_tuner.dead,
          "a refused drafter combination does not globally blacklist the valid no-drafter value")
    print(f"autotune self-test: {'FAIL' if failures else 'all green'}")
    return 1 if failures else 0
