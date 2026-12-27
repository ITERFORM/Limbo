# Copyright (c) 2026 ITERFORM. SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-ITERFORM-Commercial
# mk/cuda.mk — the CUDA side of Limbo: src/cuda/*.cu -> liblimbo_cuda.a, tests/cuda_*_test.cu, tools/*.cu.
#
# nvcc and the GPU architectures are found, not assumed. `make cuda-info` says what was found and what will be built;
# `make cuda-flags` prints the compiler line.
#
#   NVCC           the compiler. Default: $CUDA_HOME/bin/nvcc, $CUDA_PATH/bin/nvcc, nvcc on PATH, then CUDA_PREFIXES.
#                  It must be CUDA 12 or newer (the engine is C++20). No nvcc, no CUDA targets: the CPU build, tests
#                  and tools are unaffected, and `make cuda` says why it cannot run.
#   CUDA_PREFIXES  where a toolkit may live besides those: /usr/local/cuda, /opt/cuda, then every /usr/local/cuda-X.Y,
#                  the newest first.
#   CUDA_ARCH      what to build for, as compute capabilities without the dot ("86 89"; "sm_86" and "8.6" work too):
#                    (unset)  the GPUs nvidia-smi reports; with none visible (a CI box, a container) the usual set
#                    native   the GPUs nvidia-smi reports; off when none is visible
#                    all      the usual set (CUDA_ARCH_DEFAULT), whatever GPU is here
#   CUDA_ARCH_MIN  61: the oldest architecture the kernels build for. cp.async, ldmatrix and mma.m16n8k16 need sm_80 (Ampere); below
#                  that the kernels use Turing's own forms on sm_75 and the stand-ins of src/cuda/sm61_ptx.cuh below it, and copy
#                  synchronously (docs/pre-ampere.md). CUDA 13 builds sm_75 and
#                  newer only, so sm_61 and sm_70 need a CUDA 12 toolkit.
#   NVCCFLAGS      replaces every flag below, the architectures with them.
#
# Each architecture gets SASS, and the newest gets PTX as well, so a GPU newer than any built for still runs the engine
# (the driver compiles the PTX the first time). A GPU this nvcc is too old to know (a Blackwell with CUDA 12.4) is that
# case: the PTX is built for the newest architecture below it, and the build says so.
#
# Everything here lives under $(BUILD), so parallel agents with their own BUILD never collide. Host code is held to the
# same -Wall -Wextra -Werror as the C++ side. `make test` builds the CUDA tests and runs them with the rest; a test that
# cannot get a GPU (or enough free VRAM beside the desktop) says SKIP and exits 0. `make tools` builds gpu_forward.

CUDA_ARCH_MIN     ?= 61
CUDA_ARCH_DEFAULT ?= 80 86 89 90 100 120

_comma := ,

# ---- the toolkit ---------------------------------------------------------------------------------------------------
ifeq ($(origin CUDA_PREFIXES),undefined)
CUDA_PREFIXES := /usr/local/cuda /opt/cuda $(shell ls -d /usr/local/cuda-*/ 2>/dev/null | sort -V -r | sed 's|/$$||')
endif

ifeq ($(origin NVCC),undefined)
NVCC := $(firstword \
    $(wildcard $(if $(CUDA_HOME),$(CUDA_HOME)/bin/nvcc) $(if $(CUDA_PATH),$(CUDA_PATH)/bin/nvcc)) \
    $(shell command -v nvcc 2>/dev/null) \
    $(wildcard $(addsuffix /bin/nvcc,$(CUDA_PREFIXES))))
endif

_user_flags := $(origin NVCCFLAGS)
_cuda_off :=
_note_old :=
_note_drop :=
_note_newer :=
_nvcc_found := $(if $(NVCC),$(shell command -v $(NVCC) 2>/dev/null))

ifneq ($(_nvcc_found),)
NVCC_VERSION := $(shell $(NVCC) --version 2>/dev/null | sed -n 's/.*release \([0-9][0-9]*\.[0-9][0-9]*\).*/\1/p' | head -n 1)
NVCC_MAJOR   := $(firstword $(subst ., ,$(NVCC_VERSION)))
NVCC_MINOR   := $(word 2,$(subst ., ,$(NVCC_VERSION)))
# The architectures this nvcc can build SASS for, ascending: "75 80 86 ...".
NVCC_SM      := $(shell $(NVCC) --list-gpu-code 2>/dev/null | sed -n 's/^sm_\([0-9][0-9]*\)$$/\1/p' | sort -n | tr '\n' ' ')
# The compute capability of every GPU nvidia-smi reports, "8.9" -> 89, once each, ascending.
GPU_CC       := $(shell nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | tr -d ' \r' | sed -n 's/^\([0-9][0-9]*\)\.\([0-9][0-9]*\)$$/\1\2/p' | sort -un | tr '\n' ' ')

# ---- which architectures ---------------------------------------------------------------------------------------------
# The usual set is what this nvcc knows of CUDA_ARCH_DEFAULT: no GPU asked for the rest, so none is reported missing.
_arch_usual := $(filter $(NVCC_SM),$(CUDA_ARCH_DEFAULT))
ifeq ($(CUDA_ARCH),)
  ifneq ($(strip $(GPU_CC)),)
    _arch_req  := $(GPU_CC)
    _arch_from := the GPUs nvidia-smi reports
  else
    _arch_req  := $(_arch_usual)
    _arch_from := the usual set, since no GPU is visible here
  endif
else ifeq ($(CUDA_ARCH),native)
  _arch_req  := $(GPU_CC)
  _arch_from := the GPUs nvidia-smi reports
else ifeq ($(CUDA_ARCH),all)
  _arch_req  := $(_arch_usual)
  _arch_from := the usual set
else
  _arch_req  := $(patsubst compute_%,%,$(patsubst sm_%,%,$(subst .,,$(CUDA_ARCH))))
  _arch_from := CUDA_ARCH
endif

_arch_bad   := $(foreach a,$(_arch_req),$(if $(shell echo '$(a)' | grep -E '^[0-9]+$$'),,$(a)))
_arch_old   := $(foreach a,$(filter-out $(_arch_bad),$(_arch_req)),$(shell [ $(a) -lt $(CUDA_ARCH_MIN) ] && echo $(a)))
_arch_ok    := $(filter-out $(_arch_bad) $(_arch_old),$(_arch_req))
_arch_sm_min := $(firstword $(NVCC_SM))
_arch_sm_max := $(lastword $(NVCC_SM))
_arch_sass   := $(filter $(NVCC_SM),$(_arch_ok))
_arch_missing := $(filter-out $(NVCC_SM),$(_arch_ok))
# Split missing architectures: older than this nvcc supports (e.g. sm_61/sm_70 on CUDA 13) vs newer than it knows (e.g. sm_120 on CUDA 12.4).
_arch_dropped := $(if $(_arch_sm_min),$(foreach a,$(_arch_missing),$(shell [ $(a) -lt $(_arch_sm_min) ] && echo $(a))))
_arch_newer   := $(if $(_arch_sm_max),$(foreach a,$(_arch_missing),$(shell [ $(a) -gt $(_arch_sm_max) ] && echo $(a))))
_arch_fall    := $(foreach a,$(_arch_newer),$(lastword $(shell for s in $(NVCC_SM); do [ $$s -le $(a) ] && echo $$s; done)))
_arch_ptx     := $(if $(strip $(_arch_sass) $(_arch_fall)),$(shell printf '%s\n' $(_arch_sass) $(_arch_fall) | sort -n | tail -n 1))

CUDA_GENCODE := $(foreach a,$(_arch_sass),-gencode arch=compute_$(a)$(_comma)code=sm_$(a)) \
                $(if $(_arch_ptx),-gencode arch=compute_$(_arch_ptx)$(_comma)code=compute_$(_arch_ptx))

# ---- what cannot be built, and what is worth saying ------------------------------------------------------------------
ifeq ($(_user_flags),undefined)
  # These strings are echoed inside double quotes: no backtick, no dollar, no double quote in them.
  ifeq ($(NVCC_VERSION),)
    _cuda_off := cannot read the release from the output of '$(NVCC) --version'
  else ifneq ($(shell [ $(NVCC_MAJOR) -ge 12 ] && echo y),y)
    _cuda_off := nvcc $(NVCC_VERSION) is older than 12.0 and the engine is C++20 ($(NVCC))
  else ifeq ($(strip $(NVCC_SM)),)
    _cuda_off := '$(NVCC) --list-gpu-code' lists no architecture
  else ifneq ($(strip $(_arch_bad)),)
    _cuda_off := CUDA_ARCH names $(strip $(_arch_bad)), which is not a compute capability (86, sm_89 and 8.9 are)
  else ifeq ($(strip $(_arch_req)),)
    _cuda_off := $(if $(filter native,$(CUDA_ARCH)),CUDA_ARCH=native$(_comma) and nvidia-smi reports no GPU,none of $(CUDA_ARCH_DEFAULT) is an architecture this nvcc builds for)
  else ifeq ($(strip $(_arch_ok)),)
    _cuda_off := $(addprefix sm_,$(_arch_req)) ($(_arch_from)) is below sm_$(CUDA_ARCH_MIN), the oldest the kernels build for
  else ifeq ($(strip $(_arch_sass) $(_arch_fall)),)
    _cuda_off := $(addprefix sm_,$(_arch_dropped)) ($(_arch_from)) was dropped by nvcc $(NVCC_VERSION) (oldest supported: sm_$(_arch_sm_min); use CUDA 12.x for Pascal/Volta)
  endif
  ifeq ($(_cuda_off),)
    _note_old   := $(if $(strip $(_arch_old)),ignoring $(addprefix sm_,$(_arch_old)): below sm_$(CUDA_ARCH_MIN)$(_comma) the oldest the kernels build for)
    _note_drop  := $(if $(strip $(_arch_dropped)),ignoring $(addprefix sm_,$(_arch_dropped)): dropped by nvcc $(NVCC_VERSION) (oldest supported: sm_$(_arch_sm_min); use CUDA 12.x for Pascal/Volta))
    _note_newer := $(if $(strip $(_arch_newer)),$(addprefix sm_,$(_arch_newer)) is newer than nvcc $(NVCC_VERSION) knows: PTX for compute_$(_arch_ptx)$(_comma) which the driver compiles for it at first use)
  endif
endif
else
_cuda_off := no nvcc: not in CUDA_HOME, CUDA_PATH or on PATH$(if $(strip $(CUDA_PREFIXES)),$(_comma) or under $(strip $(CUDA_PREFIXES))); install CUDA 12 or newer$(_comma) or run make NVCC=/path/to/nvcc
endif

# The silent-skip trap: when CUDA is off, the .cu sources are dropped from TEST_BINS / TOOL_BINS and liblimbo_cuda.a is
# never built, so `make` / `make test` exit 0 having rebuilt only the host archive -- a .cu edit never lands and nothing
# says so. Say it loudly here, once, whenever there is something to lose. (The explicit `cuda` / `serve-gpu` / `install`
# targets already fail with the reason; this covers the implicit drop.)
ifneq ($(_cuda_off),)
ifneq ($(wildcard src/cuda/*.cu),)
$(warning limbo cuda is OFF ($(_cuda_off)) but src/cuda/*.cu exists: kernel, CUDA-test and CUDA-tool changes will NOT be built by this make. Run with CUDA_HOME=/path/to/cuda, put nvcc on PATH, or `make NVCC=/path/to/nvcc`.)
endif
endif

CUDA_LINEINFO ?= 0
_nvcc_lineinfo := $(if $(filter 1,$(CUDA_LINEINFO)),-lineinfo,)
_nvcc_split    := $(if $(shell [ "$(NVCC_MAJOR)" -ge 13 ] 2>/dev/null || ([ "$(NVCC_MAJOR)" -eq 12 ] && [ "$(NVCC_MINOR)" -ge 1 ]) 2>/dev/null && echo y),--split-compile 4,)
_xcomp_native  := $(if $(filter 1,$(NATIVE)),$(_comma)-march=native$(_comma)-mtune=native,)
NVCCFLAGS ?= -std=c++20 -O3 -Xptxas -O3 --extra-device-vectorization --threads 0 $(_nvcc_split) $(CUDA_GENCODE) $(_nvcc_lineinfo) --Werror all-warnings -Xcompiler -O3$(_xcomp_native),-Wall,-Wextra,-Werror

# ---- the report --------------------------------------------------------------------------------------------------------
.PHONY: cuda-info cuda-flags
cuda-info:
ifneq ($(_nvcc_found),)
	@echo "limbo cuda: nvcc $(NVCC_VERSION) at $(NVCC)"
	@echo "limbo cuda: GPUs $(if $(strip $(GPU_CC)),$(addprefix sm_,$(GPU_CC)) (nvidia-smi),none visible (no nvidia-smi, or no GPU))"
endif
ifneq ($(_cuda_off),)
	@echo "limbo cuda: off — $(_cuda_off)"
else ifneq ($(_user_flags),undefined)
	@echo "limbo cuda: NVCCFLAGS is set, so its flags are used as given and no architecture is chosen"
else
	@echo "limbo cuda: building for $(addprefix sm_,$(_arch_sass))$(if $(_arch_ptx), + PTX compute_$(_arch_ptx)) ($(_arch_from))"
ifneq ($(strip $(_note_old)),)
	@echo "limbo cuda: note — $(_note_old)"
endif
ifneq ($(strip $(_note_drop)),)
	@echo "limbo cuda: note — $(_note_drop)"
endif
ifneq ($(strip $(_note_newer)),)
	@echo "limbo cuda: note — $(_note_newer)"
endif
endif

cuda-flags:
	@echo '$(NVCC) $(NVCCFLAGS)'

# What CUDA cannot do, said when it is asked for: the targets exist and fail with the reason, so `make cuda` never answers
# "no rule to make target".
ifneq ($(_cuda_off),)
.PHONY: cuda serve-gpu install
cuda serve-gpu install:
	@echo "limbo cuda: off — $(_cuda_off)" >&2; false
else

# Notes are worth a line wherever the build runs, but not every time `make clean` or `make cuda-info` does.
ifneq ($(filter-out clean cuda-info cuda-flags,$(or $(MAKECMDGOALS),all)),)
$(if $(strip $(_note_old)),$(info limbo cuda: note — $(_note_old)))
$(if $(strip $(_note_drop)),$(info limbo cuda: note — $(_note_drop)))
$(if $(strip $(_note_newer)),$(info limbo cuda: note — $(_note_newer)))
endif

CUDA_SRCS := $(wildcard src/cuda/*.cu)
# Host-side CUDA companions (driver/runtime API calls, no kernel syntax) live beside the kernels;
# they were silently never built until now. nvcc compiles them as C++ with the same flags.
CUDA_HOST_SRCS := $(wildcard src/cuda/*.cpp)
CUDA_OBJS := $(patsubst src/cuda/%.cu,$(OBJ)/cuda/%.o,$(CUDA_SRCS)) \
             $(patsubst src/cuda/%.cpp,$(OBJ)/cuda/%.o,$(CUDA_HOST_SRCS))
CUDA_DEPS := $(CUDA_OBJS:.o=.d)
CUDA_LIB  := $(BUILD)/liblimbo_cuda.a

CUDA_TEST_SRCS := $(wildcard tests/cuda_*_test.cu)
CUDA_TEST_BINS := $(patsubst tests/%.cu,$(BIN)/tests/%,$(CUDA_TEST_SRCS))

TEST_BINS += $(CUDA_TEST_BINS)
# Every tools/*.cu is a CUDA tool (an explicit rule elsewhere, e.g. mk/serve_gpu.mk, wins over the pattern).
CUDA_TOOL_SRCS := $(wildcard tools/*.cu)
CUDA_TOOL_BINS := $(patsubst tools/%.cu,$(BIN)/tools/%,$(CUDA_TOOL_SRCS))
TOOL_BINS += $(filter-out $(BIN)/tools/limbo_serve_gpu $(BIN)/tools/limbo_kld,$(CUDA_TOOL_BINS))

.PHONY: cuda cuda-contract
cuda: $(CUDA_LIB) $(CUDA_TEST_BINS) $(CUDA_TOOL_BINS)

# Mandatory all-CUDA-kernels correctness & parity gate (zero model files required; ~20 s on GPU).
CUDA_CONTRACT_BINS := \
	$(BIN)/tests/cuda_kernel_contract_test \
	$(BIN)/tests/cuda_gemv_synth_test \
	$(BIN)/tests/cuda_iq_expert_correctness_test \
	$(BIN)/tests/cuda_mxfp4_test \
	$(BIN)/tests/cuda_tq_parity_test \
	$(BIN)/tests/cuda_mma_test \
	$(BIN)/tests/cuda_attn_test \
	$(BIN)/tests/cuda_decode_attn_test \
	$(BIN)/tests/cuda_limbus_test \
	$(BIN)/tests/cuda_qsa_correctness_test \
	$(BIN)/tests/cuda_host_kv_correctness_test \
	$(BIN)/tests/cuda_swa_ring_test \
	$(BIN)/tests/cuda_elastic_kv_test \
	$(BIN)/tests/cuda_paged_test \
	$(BIN)/tests/cuda_q4e_pf_correctness_test \
	$(BIN)/tests/cuda_batch_opt_test \
	$(BIN)/tests/cuda_dflash_test \
	$(BIN)/tests/cuda_ink_attn_test \
	$(BIN)/tests/cuda_ink_elem_test \
	$(BIN)/tests/cuda_ink_flow_test \
	$(BIN)/tests/cuda_ink_moe_test

cuda-contract: $(CUDA_CONTRACT_BINS)
	BUILD=$(BUILD) bash scripts/cuda_contract_gate.sh

# The flags are part of what an object is: change the architecture (or the compiler) and the objects are rebuilt, not
# silently kept for the old one. The stamp is rewritten only when the line differs, so its date means "last changed".
CUDA_STAMP := $(BUILD)/cuda.flags
.PHONY: cuda-stamp-check
$(CUDA_STAMP): cuda-stamp-check
	@mkdir -p $(dir $@)
	@echo '$(NVCC) $(NVCCFLAGS)' | cmp -s - $@ || echo '$(NVCC) $(NVCCFLAGS)' > $@

$(OBJ)/cuda/%.o: src/cuda/%.cu $(CUDA_STAMP)
	@mkdir -p $(dir $@)
	$(NVCC) $(NVCCFLAGS) $(CPPFLAGS) -MD -MF $(@:.o=.d) -MT $@ -c $< -o $@

$(OBJ)/cuda/%.o: src/cuda/%.cpp $(CUDA_STAMP)
	@mkdir -p $(dir $@)
	$(NVCC) -std=c++20 -O3 -Xcompiler -O3$(_xcomp_native),-Wall,-Wextra,-Werror $(CPPFLAGS) -MD -MF $(@:.o=.d) -MT $@ -x c++ -c $< -o $@

-include $(CUDA_DEPS)

$(CUDA_LIB): $(CUDA_OBJS)
	@mkdir -p $(dir $@)
	$(AR) rcs $@ $^

# -lcuda: driver API symbols (VMM etc.) pulled in by host-side companions in the archive.
$(BIN)/tests/cuda_%_test: tests/cuda_%_test.cu $(CUDA_LIB) $(LIB) $(wildcard include/limbo/cuda/*.hpp)
	@mkdir -p $(dir $@)
	$(NVCC) $(NVCCFLAGS) $(CPPFLAGS) $< $(CUDA_LIB) $(LIB) -lcuda -o $@

$(BIN)/tools/%: tools/%.cu $(CUDA_LIB) $(LIB) $(wildcard include/limbo/cuda/*.hpp)
	@mkdir -p $(dir $@)
	$(NVCC) $(NVCCFLAGS) $(CPPFLAGS) $< $(CUDA_LIB) $(LIB) -lcuda -o $@

endif
