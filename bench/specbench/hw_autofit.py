#!/usr/bin/env python3
# Copyright (c) 2026 ITERFORM. SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-ITERFORM-Commercial
"""hw_autofit.py — instant hardware probe and fidelity-first autofit planner for Limbo.

Probes the actual GPU/CPU/RAM/PCIe underneath in milliseconds and computes:
  1. The highest-fidelity configuration that fits without OOMing (f16 -> q8 -> q4, planes 3 -> 2).
  2. Safe, explicit LIMBO_* env vars for the detected architecture (GTX 10 to RTX 50, incl. GTX 16 no-TC).
  3. Incompatible/pointless knobs to prune so autotune/specbench never wastes time sweeping junk.

Usage:
    python3 bench/specbench/hw_autofit.py [--model MODEL.gguf] [--arch qwen4exp] [--ctx 65536]
    python3 bench/specbench/hw_autofit.py --model MODEL.gguf --cmd
    python3 bench/specbench/hw_autofit.py --model MODEL.gguf --json
    python3 bench/specbench/hw_autofit.py --self-test
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

GIB = 1024 * 1024 * 1024
MIB = 1024 * 1024


def is_turing_no_tc_name(name: str) -> bool:
    low = (name or "").lower()
    return "gtx 16" in low or "tu116" in low or "tu117" in low


def _max_smem_for_sm(major: int, minor: int) -> int:
    sm = major * 10 + minor
    if sm >= 100 and sm < 120:
        return 232448  # DC Blackwell (sm_100) ~227 KiB
    if sm in (80, 90):
        return 166912  # A100/H100 ~163 KiB
    if sm >= 86:
        return 101376  # Consumer Ampere / Ada / Blackwell (sm_86, sm_89, sm_120) 99 KiB
    if sm == 75:
        return 65536   # Turing 64 KiB
    if sm == 70:
        return 98304   # Volta 96 KiB
    return 49152       # Pascal and older 48 KiB


@dataclasses.dataclass(frozen=True)
class HardwareProfile:
    gpu_name: str
    major: int
    minor: int
    vram_total_mib: int
    vram_free_mib: int
    ram_total_mib: int
    ram_avail_mib: int
    cpu_logical: int
    cpu_physical: int
    pcie_gen: int
    pcie_width: int
    has_avx2: bool
    has_tensor_cores: bool
    has_fp16_tc: bool
    has_bf16_tc: bool
    has_cp_async: bool
    has_l2_persist: bool
    ptx_mma_is_safe: bool
    max_smem_optin: int
    driver_version: str = ""

    @property
    def sm(self) -> int:
        return self.major * 10 + self.minor

    @property
    def has_gpu(self) -> bool:
        return self.major > 0 and self.vram_total_mib > 0

    @classmethod
    def from_raw(
        cls,
        *,
        gpu_name: str = "",
        major: int = 0,
        minor: int = 0,
        vram_total_mib: int = 0,
        vram_free_mib: int = 0,
        ram_total_mib: int = 0,
        ram_avail_mib: int = 0,
        cpu_logical: int = 1,
        cpu_physical: int = 1,
        pcie_gen: int = 0,
        pcie_width: int = 0,
        has_avx2: bool = False,
        driver_version: str = "",
    ) -> "HardwareProfile":
        sm = major * 10 + minor
        if major >= 8:
            has_tc = True
        elif major == 7 and minor == 0:
            has_tc = True
        elif major == 7 and minor == 5:
            has_tc = not is_turing_no_tc_name(gpu_name)
        else:
            has_tc = False
        return cls(
            gpu_name=gpu_name or "CPU only",
            major=major,
            minor=minor,
            vram_total_mib=max(0, vram_total_mib),
            vram_free_mib=max(0, vram_free_mib),
            ram_total_mib=max(0, ram_total_mib),
            ram_avail_mib=max(0, ram_avail_mib),
            cpu_logical=max(1, cpu_logical),
            cpu_physical=max(1, cpu_physical),
            pcie_gen=max(0, pcie_gen),
            pcie_width=max(0, pcie_width),
            has_avx2=has_avx2,
            has_tensor_cores=has_tc,
            has_fp16_tc=has_tc and major >= 7,
            has_bf16_tc=has_tc and major >= 8,
            has_cp_async=major >= 8,
            has_l2_persist=major >= 8,
            ptx_mma_is_safe=(has_tc or sm < 75),
            max_smem_optin=_max_smem_for_sm(major, minor) if major > 0 else 0,
            driver_version=driver_version,
        )

    @classmethod
    def detect(cls, gpu_index: int = 0) -> "HardwareProfile":
        ram_total_mib = ram_avail_mib = 0
        try:
            for line in Path("/proc/meminfo").read_text().splitlines():
                if line.startswith("MemTotal:"):
                    ram_total_mib = int(line.split()[1]) // 1024
                elif line.startswith("MemAvailable:"):
                    ram_avail_mib = int(line.split()[1]) // 1024
        except OSError:
            pass

        has_avx2 = False
        try:
            flags = Path("/proc/cpuinfo").read_text()
            has_avx2 = " avx2 " in f" {flags} "
        except OSError:
            pass

        try:
            logical = len(os.sched_getaffinity(0))
        except (AttributeError, OSError):
            logical = os.cpu_count() or 1
        physical = max(1, logical // 2)
        try:
            sibs = set()
            for cpu in range(logical):
                p = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list")
                if p.is_file():
                    sibs.add(p.read_text().strip())
            if sibs:
                physical = len(sibs)
        except OSError:
            pass

        gpu_name = driver = ""
        major = minor = vram_total = vram_free = pcie_gen = pcie_width = 0
        try:
            out = subprocess.run(
                [
                    "nvidia-smi",
                    f"--id={gpu_index}",
                    "--query-gpu=name,compute_cap,memory.total,memory.free,pcie.link.gen.current,pcie.link.width.current,driver_version",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=3,
                check=False,
            )
            if out.returncode == 0 and out.stdout.strip():
                parts = [p.strip() for p in out.stdout.strip().splitlines()[0].split(",")]
                if len(parts) >= 7:
                    gpu_name = parts[0]
                    cc = parts[1].split(".")
                    major = int(cc[0]) if cc[0].isdigit() else 0
                    minor = int(cc[1]) if len(cc) > 1 and cc[1].isdigit() else 0
                    vram_total = int(float(parts[2])) if parts[2] not in ("", "N/A") else 0
                    vram_free = int(float(parts[3])) if parts[3] not in ("", "N/A") else 0
                    pcie_gen = int(parts[4]) if parts[4].isdigit() else 0
                    pcie_width = int(parts[5]) if parts[5].isdigit() else 0
                    driver = parts[6]
        except (OSError, subprocess.SubprocessError, ValueError):
            pass

        return cls.from_raw(
            gpu_name=gpu_name,
            major=major,
            minor=minor,
            vram_total_mib=vram_total,
            vram_free_mib=vram_free,
            ram_total_mib=ram_total_mib,
            ram_avail_mib=ram_avail_mib,
            cpu_logical=logical,
            cpu_physical=physical,
            pcie_gen=pcie_gen,
            pcie_width=pcie_width,
            has_avx2=has_avx2,
            driver_version=driver,
        )


@dataclasses.dataclass
class AutofitPlan:
    hw: HardwareProfile
    arch: str
    model_gib: float
    kv: str
    prefill_planes: int
    ctx: int
    slots: int
    spec: str
    draft_quant: str
    vram_reserve_mib: int
    env: dict[str, str]
    pruned_knobs: list[str]
    reasons: list[str]
    checkpoints: int = 8
    threads: int = 6
    kv_resident: int = 0
    wide_horizon: int = 127
    ext_gate: float = 1.015
    ext_max: int = 4
    bypass_min: int = 7

    def to_flags(self, model: str = "") -> list[str]:
        flags: list[str] = []
        if model:
            flags += ["-m" if Path(model).is_file() else "-hf", model]
        flags += ["--ctx", str(self.ctx), "--kv", self.kv]
        if self.kv_resident > 0:
            flags += ["--kv-resident", str(self.kv_resident)]
        if self.arch != "inkling2_loop":
            flags += ["--prefill-planes", str(self.prefill_planes)]
        flags += ["--slots", str(self.slots), "--checkpoints", str(self.checkpoints), "--threads", str(self.threads), "--spec", self.spec]
        if self.spec in ("auto", "dflash", "dspark") and self.arch != "inkling2_loop":
            flags += ["--draft-quant", self.draft_quant]
        flags += ["--vram-reserve-mib", str(self.vram_reserve_mib)]
        return flags

    def command_line(self, server: str = "limbo", model: str = "") -> str:
        env_prefix = " ".join(f"{k}={shlex.quote(str(v))}" for k, v in sorted(self.env.items()))
        cmd = " ".join(shlex.quote(x) for x in [server, *self.to_flags(model)])
        return f"{env_prefix} {cmd}".strip() if env_prefix else cmd

    def to_profile_text(self, *, n_embd: int = 0, n_vocab: int = 0, corpus: str = "") -> str:
        safe_arch = "".join(c for c in (self.arch or "unknown") if c.isalnum() or c in "_-.").lstrip(".") or "unknown"
        lines = [
            f"# auto-settled by hw_autofit.py for {self.hw.gpu_name} (sm_{self.hw.sm}, {self.hw.vram_total_mib} MiB VRAM)",
            "# explicit --flags and shell env vars always override this file; delete or overwrite to re-autofit",
            f"arch             = {safe_arch}",
        ]
        if n_embd > 0:
            lines.append(f"n_embd           = {n_embd}")
        if n_vocab > 0:
            lines.append(f"n_vocab          = {n_vocab}")
        lines += [
            f"ctx              = {self.ctx}",
            f"kv               = {self.kv}",
            f"prefill_planes   = {self.prefill_planes}",
            f"spec             = {self.spec}",
            f"draft_quant      = {self.draft_quant}",
            f"slots            = {self.slots}",
            f"checkpoints      = {self.checkpoints}",
            f"threads          = {self.threads}",
            f"vram_reserve_mib = {self.vram_reserve_mib}",
            f"wide_horizon     = {self.wide_horizon}",
            f"ext_gate         = {self.ext_gate}",
            f"ext_max          = {self.ext_max}",
            f"bypass_min       = {self.bypass_min}",
        ]
        if self.kv_resident > 0:
            lines.append(f"kv_resident      = {self.kv_resident}")
        if corpus:
            lines.append(f"corpus           = {corpus}")
        for k, v in sorted(self.env.items()):
            lines.append(f"env.{k} = {v}")
        return "\n".join(lines) + "\n"

    def install_profile(self, *, n_embd: int = 0, n_vocab: int = 0, corpus: str = "") -> str:
        base = os.environ.get("LIMBO_PROFILE_DIR", "").strip()
        if not base:
            home = os.environ.get("HOME", "").strip()
            if not home:
                raise RuntimeError("no profile directory (set HOME or LIMBO_PROFILE_DIR)")
            base = str(Path(home) / ".config" / "limbo" / "profiles")
        out_dir = Path(base)
        out_dir.mkdir(parents=True, exist_ok=True)
        safe_arch = "".join(c for c in (self.arch or "unknown") if c.isalnum() or c in "_-.").lstrip(".") or "unknown"
        name = f"{safe_arch}-{n_embd}-{n_vocab}.conf" if (n_embd > 0 and n_vocab > 0) else f"{safe_arch}.conf"
        dst = out_dir / name
        tmp = out_dir / f"{name}.tmp.{os.getpid()}"
        tmp.write_text(self.to_profile_text(n_embd=n_embd, n_vocab=n_vocab, corpus=corpus), encoding="utf-8")
        os.replace(tmp, dst)
        return str(dst)

    def to_dict(self) -> dict:
        return {
            "hardware": dataclasses.asdict(self.hw),
            "arch": self.arch,
            "model_gib": round(self.model_gib, 2),
            "kv": self.kv,
            "prefill_planes": self.prefill_planes,
            "ctx": self.ctx,
            "slots": self.slots,
            "spec": self.spec,
            "draft_quant": self.draft_quant,
            "vram_reserve_mib": self.vram_reserve_mib,
            "env": dict(self.env),
            "pruned_knobs": list(self.pruned_knobs),
            "reasons": list(self.reasons),
        }


def _infer_model_gib(model: str, explicit_gib: float = 0.0) -> float:
    if explicit_gib > 0:
        return explicit_gib
    if model:
        p = Path(os.path.expanduser(model))
        if p.is_file():
            return p.stat().st_size / float(GIB)
    return 0.0


def _kv_mib_per_1k_ctx(arch: str, fmt: str) -> float:
    # Conservative upper-bound KV cost per 1,024 positions for typical 27B-35B models.
    base_f16 = 64.0 if arch in ("qwen4exp", "qwen35moe") else 96.0
    if arch == "inkling2_loop":
        base_f16 = 192.0
    mult = {"f16": 1.0, "q8": 0.52, "limbus": 0.31, "q4": 0.28}.get(fmt, 1.0)
    return base_f16 * mult


def build_autofit_plan(
    hw: HardwareProfile,
    *,
    model: str = "",
    arch: str = "",
    model_gib: float = 0.0,
    target_ctx: int = 65536,
    min_kv: str = "q4",
) -> AutofitPlan:
    size_gib = _infer_model_gib(model, model_gib)
    reasons: list[str] = []
    env: dict[str, str] = {}
    pruned: list[str] = []

    if not hw.has_gpu:
        return AutofitPlan(
            hw=hw, arch=arch, model_gib=size_gib, kv="f16", prefill_planes=3,
            ctx=min(target_ctx, 4096), slots=1, spec="off", draft_quant="native",
            vram_reserve_mib=0, env={}, pruned_knobs=["all-cuda"],
            reasons=["no CUDA GPU detected; CPU reference with exact f16 KV"],
        )

    # 1. Architecture-specific kernel guards & knob pruning
    if not hw.has_cp_async:
        env["LIMBO_GEMV_STAGED"] = "0"
        pruned += ["env:LIMBO_L2_CARVE_MIB", "env:LIMBO_Q4E_BF16_SPLIT"]
        reasons.append(f"sm_{hw.sm} lacks cp.async/L2-persist/BF16-TC: direct GEMV, L2 carve and BF16 split pruned")
    if not hw.has_fp16_tc or hw.sm < 75:
        env["LIMBO_ATTN_TC"] = "0"
        pruned += ["env:LIMBO_ATTN_TC", "env:LIMBO_Q4E_F32_FP16TC"]
        if hw.sm == 75 and not hw.has_tensor_cores:
            reasons.append("GTX 16 / TU116/TU117 (sm_75 no-TC): Tensor Core paths disabled")
        elif hw.sm < 75:
            reasons.append(f"sm_{hw.sm} pre-Turing: scalar decode attention, no FP16 TC")
    if hw.major >= 8:
        pruned += ["env:LIMBO_Q4E_F32_FP16TC"]
        reasons.append(f"sm_{hw.sm} Ampere+: exact gemm_f32 default preserved; lossy FP16-WMMA F32 pruned")

    if hw.max_smem_optin <= 49152:
        env["LIMBO_ATTN_WARPS"] = "2"
        pruned += ["env:LIMBO_ATTN_WARPS"]
        reasons.append("48 KiB block smem ceiling: attention locked to 2 warps")
    elif hw.max_smem_optin <= 65536:
        env["LIMBO_ATTN_WARPS"] = "2"
        reasons.append("64 KiB block smem ceiling (Turing): attention set to 2 warps")

    # 2. VRAM budget & highest-fidelity KV/context/slots selection
    reserve = 512 if hw.vram_total_mib >= 12000 else 256
    avail_mib = max(256, (hw.vram_free_mib or hw.vram_total_mib) - reserve)
    tiered_moe = arch in ("qwen4exp", "inkling2_loop") and (size_gib * 1024.0 > avail_mib * 0.85)
    model_vram_mib = (min(size_gib * 1024.0, avail_mib * 0.55) if tiered_moe else size_gib * 1024.0) if size_gib > 0 else 0.0
    kv_budget_mib = max(128.0, avail_mib - model_vram_mib - 384.0)

    kv_order = ["f16", "q8"] if min_kv == "q8" else (["f16"] if min_kv == "f16" else ["f16", "q8", "q4"])
    if arch == "qwen4exp":
        kv_order = ["limbus", "q8", "f16"] if target_ctx >= 131072 else ["f16", "q8", "limbus"]
    elif arch == "inkling2_loop":
        kv_order = [k for k in kv_order if k != "q4"]

    chosen_kv = kv_order[-1]
    chosen_ctx = min(target_ctx, 4096 if hw.vram_total_mib <= 4096 else target_ctx)
    for fmt in kv_order:
        need = _kv_mib_per_1k_ctx(arch, fmt) * (target_ctx / 1024.0)
        if need <= kv_budget_mib:
            chosen_kv = fmt
            chosen_ctx = target_ctx
            break
    else:
        per_1k = _kv_mib_per_1k_ctx(arch, chosen_kv)
        fit_ctx = int((kv_budget_mib / max(1.0, per_1k)) * 1024)
        chosen_ctx = max(1024, min(target_ctx, (fit_ctx // 1024) * 1024 or 1024))
        reasons.append(f"KV budget ~{kv_budget_mib:.0f} MiB: clamped ctx to {chosen_ctx} with kv={chosen_kv}")

    # 3. Fidelity-first prefill planes, draft quant, slots, speculation
    if hw.major >= 8 and avail_mib >= 8000:
        prefill_planes = 3
    elif hw.vram_total_mib <= 4096:
        prefill_planes = 2
    else:
        prefill_planes = 2

    # Constrained tier (<=16 GiB VRAM or <=32 GiB host RAM at 256K): cap at 4 slots; >16 GiB VRAM & >32 GiB RAM: 8 slots.
    constrained_256k = (hw.vram_total_mib <= 16896 or hw.ram_total_mib <= 33792)
    if hw.vram_total_mib <= 6144:
        slots = 1
        draft_quant = "q8"
        env["LIMBO_EMBD_VRAM"] = "0"
        spec = "off" if hw.vram_total_mib <= 3072 else "auto"
        pruned += ["--slots"]
        reasons.append(f"low VRAM ({hw.vram_total_mib} MiB): slots=1, embd in host RAM")
    elif not constrained_256k:
        slots = 8
        draft_quant = "native" if hw.major >= 8 else "bf16"
        spec = "auto"
    elif hw.vram_total_mib >= 12000:
        slots = 4
        draft_quant = "bf16" if arch == "qwen4exp" else ("native" if hw.major >= 8 else "bf16")
        spec = "auto"
    else:
        slots = 1 if tiered_moe else 2
        draft_quant = "q8"
        spec = "auto"

    if tiered_moe and hw.cpu_physical > 1:
        env["LIMBO_Q4E_WORKERS" if arch == "qwen4exp" else "LIMBO_INK_HOST_THREADS"] = str(max(1, hw.cpu_physical - 1))
        if arch == "qwen4exp" and hw.ram_total_mib >= 24576:
            env["LIMBO_Q4E_HUGEPAGE"] = "1"
        elif arch == "qwen4exp":
            pruned.append("env:LIMBO_Q4E_HUGEPAGE")
        reasons.append(f"tiered MoE ({size_gib:.1f} GiB model on {hw.vram_total_mib} MiB GPU): host lane sized to {max(1, hw.cpu_physical - 1)} cores")

    if not hw.has_avx2:
        env["LIMBO_LANE_GENERIC"] = "1"
        reasons.append("CPU lacks AVX2: portable scalar lane enabled")

    threads = max(4, hw.cpu_logical - 2) if hw.cpu_logical >= 8 else max(1, hw.cpu_logical)
    checkpoints = max(8, 2 * slots)
    kv_resident = 16384 if (arch == "qwen4exp" and tiered_moe and chosen_kv == "q8" and chosen_ctx >= 32768) else 0
    if kv_resident > 0:
        reasons.append(f"tiered Q4E Q8 KV: kv_resident={kv_resident} keeps hot KV in VRAM and spills cold pages to RAM for more resident experts")

    return AutofitPlan(
        hw=hw,
        arch=arch,
        model_gib=size_gib,
        kv=chosen_kv,
        prefill_planes=prefill_planes,
        ctx=chosen_ctx,
        slots=slots,
        spec=spec,
        draft_quant=draft_quant,
        vram_reserve_mib=reserve,
        env=env,
        pruned_knobs=sorted(set(pruned)),
        reasons=reasons,
        checkpoints=checkpoints,
        threads=threads,
        kv_resident=kv_resident,
    )


def _self_test() -> int:
    cases = [
        ("Kepler 2GB", dict(gpu_name="GTX 680", major=3, minor=5, vram_total_mib=2048, vram_free_mib=1800, ram_total_mib=8192, cpu_physical=4, has_avx2=False), "qwen35", 1.5),
        ("GTX 1080", dict(gpu_name="NVIDIA GeForce GTX 1080", major=6, minor=1, vram_total_mib=8192, vram_free_mib=7600, ram_total_mib=16384, cpu_physical=6, has_avx2=True), "qwen4exp", 19.8),
        ("GTX 1660S", dict(gpu_name="NVIDIA GeForce GTX 1660 SUPER", major=7, minor=5, vram_total_mib=6144, vram_free_mib=5600, ram_total_mib=16384, cpu_physical=6, has_avx2=True), "qwen35moe", 8.7),
        ("RTX 2070M", dict(gpu_name="NVIDIA GeForce RTX 2070 Mobile", major=7, minor=5, vram_total_mib=8192, vram_free_mib=7500, ram_total_mib=32768, cpu_physical=8, has_avx2=True), "qwen4exp", 19.8),
        ("RTX 4060 Ti", dict(gpu_name="NVIDIA GeForce RTX 4060 Ti", major=8, minor=9, vram_total_mib=16384, vram_free_mib=15400, ram_total_mib=31744, cpu_physical=8, has_avx2=True), "qwen4exp", 40.9),
        ("RTX 5090", dict(gpu_name="NVIDIA GeForce RTX 5090", major=12, minor=0, vram_total_mib=32768, vram_free_mib=31500, ram_total_mib=65536, cpu_physical=16, has_avx2=True), "qwen4exp", 40.9),
    ]
    for label, kw, arch, gib in cases:
        hw = HardwareProfile.from_raw(**kw)
        plan = build_autofit_plan(hw, arch=arch, model_gib=gib, target_ctx=65536)
        assert plan.kv in ("f16", "q8", "q4"), label
        assert plan.ctx >= 1024, label
        if label == "GTX 1660S":
            assert not hw.has_tensor_cores and not hw.ptx_mma_is_safe
            assert plan.env.get("LIMBO_ATTN_TC") == "0"
            assert "env:LIMBO_ATTN_TC" in plan.pruned_knobs
        if label == "Kepler 2GB":
            assert plan.spec == "off" and plan.slots == 1
            assert plan.env.get("LIMBO_LANE_GENERIC") == "1"
        if label in ("RTX 4060 Ti", "RTX 5090"):
            assert plan.prefill_planes == 3
            assert "env:LIMBO_Q4E_F32_FP16TC" in plan.pruned_knobs
        if label == "RTX 2070M":
            assert hw.has_fp16_tc and not hw.has_bf16_tc
            assert "env:LIMBO_L2_CARVE_MIB" in plan.pruned_knobs
        if label == "RTX 5090":
            assert hw.sm == 120 and hw.has_l2_persist and plan.kv == "f16"
        print(f"ok   {label:12s} sm_{hw.sm:<3d} kv={plan.kv} planes={plan.prefill_planes} ctx={plan.ctx} slots={plan.slots} spec={plan.spec}")
    print("hw_autofit self-test: all passed")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Instant hardware probe and fidelity-first autofit planner for Limbo.")
    ap.add_argument("--model", default="", help="Local GGUF path or HF org/repo[:QUANT]")
    ap.add_argument("--arch", default="", help="Architecture hint (qwen4exp, qwen35moe, qwen35, inkling2_loop)")
    ap.add_argument("--model-gib", type=float, default=0.0, help="Override model size in GiB")
    ap.add_argument("--ctx", type=int, default=65536, help="Target context length")
    ap.add_argument("--min-kv", default="q4", choices=["f16", "q8", "q4"], help="Lowest allowed KV precision")
    ap.add_argument("--gpu", type=int, default=0, help="GPU index to probe")
    ap.add_argument("--server", default="limbo", help="Server binary for --cmd output")
    ap.add_argument("--n-embd", type=int, default=0, help="Model embedding width for --install-profile")
    ap.add_argument("--n-vocab", type=int, default=0, help="Model vocabulary size for --install-profile")
    ap.add_argument("--corpus", default="", help="Suffix corpus path to record in --install-profile")
    ap.add_argument("--install-profile", action="store_true", help="Write settled profile to LIMBO_PROFILE_DIR / ~/.config/limbo/profiles")
    ap.add_argument("--json", action="store_true", help="Emit JSON plan")
    ap.add_argument("--cmd", action="store_true", help="Emit launch command only")
    ap.add_argument("--self-test", action="store_true", help="Run synthetic multi-arch self-test")
    args = ap.parse_args()

    if args.self_test:
        return _self_test()

    hw = HardwareProfile.detect(args.gpu)
    plan = build_autofit_plan(hw, model=args.model, arch=args.arch, model_gib=args.model_gib,
                              target_ctx=args.ctx, min_kv=args.min_kv)
    if args.install_profile:
        path = plan.install_profile(n_embd=args.n_embd, n_vocab=args.n_vocab, corpus=args.corpus)
        if not args.json and not args.cmd:
            print(f"PROFILE: {path}")
    if args.json:
        print(json.dumps(plan.to_dict(), indent=2))
    elif args.cmd:
        print(plan.command_line(args.server, args.model))
    else:
        print(f"HW   : {hw.gpu_name} (sm_{hw.sm}, {hw.vram_free_mib}/{hw.vram_total_mib} MiB free, smem {hw.max_smem_optin // 1024} KiB, RAM {hw.ram_avail_mib}/{hw.ram_total_mib} MiB, {hw.cpu_physical}c/{hw.cpu_logical}t, AVX2={hw.has_avx2})")
        print(f"CAPS : TC={hw.has_tensor_cores} FP16_TC={hw.has_fp16_tc} BF16_TC={hw.has_bf16_tc} cp.async={hw.has_cp_async} L2_persist={hw.has_l2_persist} ptx_mma_safe={hw.ptx_mma_is_safe}")
        print(f"PLAN : kv={plan.kv} planes={plan.prefill_planes} ctx={plan.ctx} slots={plan.slots} spec={plan.spec} draft_quant={plan.draft_quant} reserve={plan.vram_reserve_mib} MiB")
        print(f"CMD  : {plan.command_line(args.server, args.model)}")
        if plan.pruned_knobs:
            print(f"PRUNE: {', '.join(plan.pruned_knobs)}")
        for r in plan.reasons:
            print(f"WHY  : {r}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
