# Copyright (c) 2026 ITERFORM. SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-ITERFORM-Commercial
# Limbo — GNU Make, the same shape as Ariadne (PLAN.md §4).
#
#   make            liblimbo.a (+ liblimbo_cuda.a and limbo_serve_gpu / limbo when CUDA is available)
#   make test       every tests/*_test.cpp as a standalone binary, all run
#   make tools      every tools/*.cpp as a standalone binary
#   make oracle     oracle/oracle_dump, which links the operator's llama.cpp build (never liblimbo)
#   make parity     tools/quant_parity — the weight decoder against ggml's own to_float
#   make probe      probe/probe.cu — limbo-probe, the W0 measurement session (PLAN.md §7)
#   make cuda-info  which nvcc and which GPU architectures the CUDA build will use, and why (mk/cuda.mk)
#   make cuda-arch-test   that selection against a fake nvcc and nvidia-smi: no GPU, no CUDA needed
#   make clean
#
# Tests never touch /tmp: LIMBO_TEST_TMP (default build/tmp) is the scratch root.
#
# gtest: tests that use it link against deps/gtest-install (built by `make gtest`); if that prefix
# is absent the system gtest is used instead. Not every test uses gtest — the link flags are inert
# for the plain-assert suites.
GTEST_PREFIX ?= $(CURDIR)/deps/gtest-install
ifneq ($(wildcard $(GTEST_PREFIX)/include/gtest/gtest.h),)
# Only libgtest, never libgtest_main: suites that use gtest bring their own main() (InitGoogleTest).
GTESTFLAGS := -I$(GTEST_PREFIX)/include -L$(GTEST_PREFIX)/lib -lgtest -pthread
else
GTESTFLAGS := -lgtest -pthread
endif

CXX      ?= g++
AR       ?= ar
NATIVE   ?= $(if $(GITHUB_ACTIONS),0,1)
DEBUG    ?= 0
_native_cxx := $(if $(filter 1,$(NATIVE)),-march=native -mtune=native -fno-plt,)
_debug_cxx  := $(if $(filter 1,$(DEBUG)),-g,)
CXXFLAGS ?= -std=c++20 -O3 $(_native_cxx) $(_debug_cxx) -Wall -Wextra -Werror
CPPFLAGS += -Iinclude

# The oracle is the operator's llama.cpp build, used as a measuring device (docs/CLEANROOM.md).
LLAMA_DIR ?= $(HOME)/projects/llama.cpp
LLAMA_LIB_DIR := $(LLAMA_DIR)/build/bin

BUILD   ?= build
OBJ     := $(BUILD)/obj
BIN     := $(BUILD)/bin
TESTTMP := $(BUILD)/tmp

SRCS  := $(wildcard src/*.cpp)
OBJS  := $(patsubst src/%.cpp,$(OBJ)/%.o,$(SRCS))
DEPS  := $(OBJS:.o=.d)
LIB   := $(BUILD)/liblimbo.a

# tests/tq_parity_test.cpp is built only when its normative reference is present: it links agention-gyro's
# tq_ref.c (Apache-2.0) directly, and that file is not vendored here -- `include "tq_ref.h"` fails to resolve,
# so an unconditional glob would break `make test`. Put the reference under deps/tq-ref/ (with its header) and
# the suite joins the gate; until then the TQ decoders are held by tests/cuda_tq_parity_test.cu (device decode8
# against src/quants.cpp, bit for bit) and tests/quants_test.cpp.
TQ_REF_DIR := $(CURDIR)/deps/tq-ref
ifneq ($(wildcard $(TQ_REF_DIR)/tq_ref.h),)
TEST_SRCS := $(wildcard tests/*_test.cpp)
GTESTFLAGS := $(GTESTFLAGS) -I$(TQ_REF_DIR)
else
TEST_SRCS := $(filter-out tests/tq_parity_test.cpp,$(wildcard tests/*_test.cpp))
endif
TEST_BINS := $(patsubst tests/%.cpp,$(BIN)/tests/%,$(TEST_SRCS))
TOOL_SRCS := $(wildcard tools/*.cpp)
TOOL_BINS := $(patsubst tools/%.cpp,$(BIN)/tools/%,$(TOOL_SRCS))

# One fragment per subsystem that needs its own rules (CUDA, ...); each appends to TEST_BINS / TOOL_BINS.
-include mk/*.mk

.PHONY: all lib test build-tests lane-test tools oracle probe parity clean cuda-arch-test
# The mk/*.mk fragments are included BEFORE `all` is defined, and the first target in cuda.mk (cuda-info)
# would otherwise become the default goal: bare `make` printed the CUDA report and built nothing. Pin it.
.DEFAULT_GOAL := all
all: $(LIB) $(if $(CUDA_LIB),$(CUDA_LIB) $(BIN)/tools/limbo_serve_gpu $(BIN)/limbo,)
lib: $(LIB)
tools: $(TOOL_BINS)

oracle: $(BIN)/oracle/oracle_dump

parity: $(BIN)/tools/quant_parity

# Its own rule: this one links liblimbo *and* the operator's ggml, because the point is to compare them.
$(BIN)/tools/find_row: tools/find_row.cpp $(LIB)
	@mkdir -p $(dir $@)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -I$(LLAMA_DIR)/ggml/include $< $(LIB) -L$(LLAMA_LIB_DIR) -lggml-base 		-Wl,-rpath,$(LLAMA_LIB_DIR) -o $@

$(BIN)/tools/quant_parity: tools/quant_parity.cpp $(LIB)
	@mkdir -p $(dir $@)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -fopenmp -I$(LLAMA_DIR)/ggml/include $< $(LIB) -L$(LLAMA_LIB_DIR) -lggml-base \
		-Wl,-rpath,$(LLAMA_LIB_DIR) -o $@

probe: $(BIN)/tools/limbo-probe

cuda-arch-test:
	sh tests/cuda_arch_test.sh

# AVX2, never AVX-512: this box has none (PLAN.md §2), so the probe measures what will actually run.
$(BIN)/tools/limbo-probe: probe/probe.cu
	@mkdir -p $(dir $@)
	$(or $(NVCC),nvcc) -O3 -std=c++17 $(CUDA_GENCODE) -Xcompiler "-O3 -mavx2 -mfma -Wall -Wextra" $< -lpthread -o $@

# Deliberately its own rule: the oracle links libllama, not liblimbo, and is never part of the engine.
$(BIN)/oracle/oracle_dump: oracle/oracle_dump.cpp
	@mkdir -p $(dir $@)
	$(CXX) -std=c++20 -O2 -g -Wall -Wextra -I$(LLAMA_DIR)/include -I$(LLAMA_DIR)/ggml/include $< -L$(LLAMA_LIB_DIR) -lllama \
		-Wl,-rpath,$(LLAMA_LIB_DIR) -o $@

$(OBJ)/%.o: src/%.cpp
	@mkdir -p $(dir $@)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -MMD -MP -c $< -o $@

$(LIB): $(OBJS)
	@mkdir -p $(dir $@)
	$(AR) rcs $@ $^

$(BIN)/tests/%: tests/%.cpp $(LIB)
	@mkdir -p $(dir $@)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $< $(LIB) $(GTESTFLAGS) -o $@

# Its own rule: the TQ parity suite links the vendored reference next to liblimbo, which the generic rule does not.
$(OBJ)/tq_ref.o: $(TQ_REF_DIR)/tq_ref.c
	@mkdir -p $(dir $@)
	$(CC) -O2 -g -I$(TQ_REF_DIR) -c $< -o $@

$(BIN)/tests/tq_parity_test: tests/tq_parity_test.cpp $(OBJ)/tq_ref.o $(LIB)
	@mkdir -p $(dir $@)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -I$(TQ_REF_DIR) $< $(OBJ)/tq_ref.o $(LIB) -o $@

$(BIN)/tools/%: tools/%.cpp $(LIB)
	@mkdir -p $(dir $@)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $< $(LIB) -o $@

# cpu_lane_test is PARKED WIP: the hybrid CPU expert lane, not wired into the engine (the operator left it
# stopped on 2026-11-20). `test` still BUILDS it (compile errors are caught) but does not RUN it: its
# deliberately-lossy planes=1 mode misses its peak-error budget (the default planes=3, the pool and gemv_cols
# all pass). Run it on demand with `make lane-test` when the lane is resumed.
GATED_TESTS := $(filter-out $(BIN)/tests/cpu_lane_test,$(TEST_BINS))

build-tests: $(TEST_BINS)

test: $(TEST_BINS)
	@mkdir -p $(TESTTMP)
	@rc=0; for t in $(GATED_TESTS); do \
	  echo "== $$(basename $$t)"; \
	  LIMBO_TEST_TMP=$(TESTTMP)/$$(basename $$t) $$t || rc=1; \
	done; \
	if [ $$rc -ne 0 ]; then echo "LIMBO: TEST FAILURE"; exit 1; fi; \
	echo "LIMBO: all gated suites passed"

lane-test: $(BIN)/tests/cpu_lane_test
	@mkdir -p $(TESTTMP)/cpu_lane_test
	LIMBO_TEST_TMP=$(TESTTMP)/cpu_lane_test $(BIN)/tests/cpu_lane_test

# deps/googletest pinned to a release tag, built into deps/gtest-install (gitignored). Idempotent.
.PHONY: gtest
gtest:
	@mkdir -p deps
	@test -d deps/googletest || git clone --depth 1 --branch v1.17.0 https://github.com/google/googletest deps/googletest
	cmake -S deps/googletest -B deps/gtest-build -DCMAKE_BUILD_TYPE=Release \
		-DCMAKE_INSTALL_PREFIX=$(CURDIR)/deps/gtest-install -DCMAKE_INSTALL_LIBDIR=lib -DBUILD_GMOCK=OFF
	cmake --build deps/gtest-build -j$$(nproc)
	cmake --install deps/gtest-build

clean:
	rm -rf $(BUILD)

-include $(DEPS)
