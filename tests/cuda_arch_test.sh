#!/bin/sh
# Copyright (c) 2026 ITERFORM. SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-ITERFORM-Commercial
# tests/cuda_arch_test.sh — mk/cuda.mk finds nvcc and picks the GPU architectures, against a fake nvcc and a fake nvidia-smi.
#
# No GPU, no CUDA, nothing compiled: the Makefile's decisions are read from `make cuda-info` and `make cuda-flags`, so the
# cases a real machine cannot produce on demand (a GPU newer than nvcc, an Ampere-less box, CUDA 11) are run like the rest.
# Run it with `make cuda-arch-test`.
set -u
SRC=$(cd "$(dirname "$0")/.." && pwd)
mkdir -p "${LIMBO_TEST_TMP:-build/tmp}"
T=$(mktemp -d "${LIMBO_TEST_TMP:-build/tmp}/cuda-arch.XXXXXX") || exit 2
T=$(cd "$T" && pwd)
trap 'rm -rf "$T"' EXIT
fail=0
ok()    { printf 'ok   %s\n' "$*"; }
bad()   { printf 'FAIL %s\n' "$*"; fail=1; }
has()   { eval "printf '%s' \"\${$1}\"" | grep -q -F -e "$2"; }   # has VARNAME TEXT: the value never passes through eval's quoting
check() { if eval "$1"; then ok "$2"; else bad "$2   ($1)"; fi; }

# The environment of whoever runs this must not leak into it.
unset CUDA_HOME CUDA_PATH NVCC NVCCFLAGS CUDA_ARCH CUDA_ARCH_MIN CUDA_ARCH_DEFAULT CUDA_PREFIXES

ALL_SM="61 70 75 80 86 87 88 89 90 100 110 103 120 121 107"
mknvcc() {   # DIR RELEASE [SM...]: a compiler that only says what it is
    mkdir -p "$1"
    sm=${3:-$ALL_SM}
    cat > "$1/nvcc" <<EOF
#!/bin/sh
case "\$1" in
  --version) printf 'nvcc: NVIDIA (R) Cuda compiler driver\nCuda compilation tools, release $2, V$2.92\nBuild fake\n' ;;
  --list-gpu-code) for s in $sm; do echo sm_\$s; done ;;
esac
exit 0
EOF
    chmod +x "$1/nvcc"
}
mknvcc "$T/n134" 13.4
mknvcc "$T/n134_real" 13.4 "75 80 86 89 90 100 120"  # CUDA 13 dropped sm_61/sm_70
mknvcc "$T/n124" 12.4 "75 80 86 89 90"       # no Blackwell yet
mknvcc "$T/n120" 12.0
mknvcc "$T/n118" 11.8
mkdir -p "$T/smi" "$T/none" "$T/tools"
# The tools make and the fragment use, and nothing else: a distribution's /usr/bin may hold a real nvcc.
for t in make sed sort tr head tail ls grep printf echo cmp mkdir cat touch date stat false true; do
    p=$(command -v "$t")
    case $p in /*) ;; *) p=$(for d in /usr/bin /bin; do [ -x "$d/$t" ] && { echo "$d/$t"; break; }; done) ;; esac   # a builtin names no file
    [ -n "$p" ] && ln -s "$p" "$T/tools/$t"
done
cat > "$T/smi/nvidia-smi" <<'EOF'
#!/bin/sh
[ -n "$FAKE_SMI" ] || exit 9
printf '%s\n' "$FAKE_SMI"
EOF
chmod +x "$T/smi/nvidia-smi"

NV=n134; SMI=""
# mk ARGS: make with the fake nvcc (dir $NV) and the fake GPUs ($SMI) first on PATH. CUDA_PREFIXES is emptied so the
# real /opt/cuda or /usr/local/cuda of whoever runs this is never found.
mk() { ( PATH="$T/$NV:$T/smi:$T/tools"; export PATH; FAKE_SMI="$SMI"; export FAKE_SMI
         exec make -s --no-print-directory -C "$SRC" BUILD="$T/build" CUDA_PREFIXES= "$@" ) 2>&1; }
info()  { mk cuda-info "$@"; }
flags() { mk cuda-flags "$@"; }

echo "== one GPU: what it needs, and PTX so a newer one still runs"
NV=n134; SMI="8.9"
f=$(flags); i=$(info)
check "has f 'arch=compute_89,code=sm_89' && has f 'arch=compute_89,code=compute_89'" "8.9: SASS and PTX for sm_89"
check "! has f 'sm_80' && ! has f 'sm_86' && ! has f 'sm_75'" "8.9: nothing else is built"
check "has i 'nvcc 13.4 at ' && has i 'GPUs sm_89' && has i 'building for sm_89 + PTX compute_89'" "8.9: cuda-info says what was found"
check "has f '-std=c++20' && has f '-Wall,-Wextra,-Werror'" "8.9: the rest of the flags are unchanged"

echo "== several GPUs"
SMI=$(printf '8.6\n8.9'); f=$(flags)
check "has f 'code=sm_86' && has f 'code=sm_89' && has f 'code=compute_89' && ! has f 'code=compute_86'" "8.6 and 8.9: SASS for both, PTX for the newest only"
SMI=$(printf '9.0\n8.0\n12.0'); f=$(flags)
check "has f 'code=sm_80' && has f 'code=sm_90' && has f 'code=sm_120' && has f 'code=compute_120'" "8.0, 9.0 and 12.0: all three"

echo "== a GPU this nvcc is too old to know"
NV=n124; SMI="12.0"; f=$(flags); i=$(info)
check "! has f 'code=sm_120' && has f 'code=compute_90'" "12.0 under nvcc 12.4: no sm_120, PTX from sm_90"
check "has i 'sm_120 is newer than nvcc 12.4' && has i 'PTX for compute_90'" "12.0 under nvcc 12.4: the build says so"

echo "== a GPU below the kernels' floor (sm_61)"
NV=n134; SMI="5.2"; i=$(info); out=$(mk cuda); rc=$?
check "has i 'limbo cuda: off' && has i 'sm_52' && has i 'below sm_61'" "5.2 alone: off, and why"
check "[ $rc -ne 0 ] && has out 'below sm_61'" "5.2 alone: make cuda fails with the reason, not 'no rule'"
SMI=$(printf '5.2\n8.9'); f=$(flags); i=$(info)
check "has f 'code=sm_89' && ! has f 'sm_52'" "5.2 beside 8.9: only 8.9 is built"
check "has i 'ignoring sm_52'" "5.2 beside 8.9: the ignored GPU is named"
SMI="6.1"; f=$(flags); i=$(info)
check "has f 'code=sm_61' && has f 'code=compute_61'" "6.1 (Pascal): SASS and PTX for sm_61"
NV=n134_real; SMI="6.1"; i=$(info); out=$(mk cuda); rc=$?
check "has i 'limbo cuda: off' && has i 'dropped by nvcc 13.4' && ! has i 'newer than'" "6.1 under CUDA 13 (no sm_61): off as dropped, not newer"
check "[ $rc -ne 0 ] && has out 'dropped by nvcc 13.4'" "6.1 under CUDA 13: make cuda fails with CUDA 12.x hint"
SMI=$(printf '6.1\n8.9'); f=$(flags); i=$(info)
check "has f 'code=sm_89' && has f 'code=compute_89' && ! has f 'sm_61'" "6.1 beside 8.9 under CUDA 13: builds 8.9 only"
check "has i 'ignoring sm_61' && has i 'dropped by nvcc 13.4'" "6.1 beside 8.9 under CUDA 13: explains sm_61 was dropped"
NV=n134; SMI="7.5"; f=$(flags); i=$(info)
check "has f 'code=sm_75' && has f 'code=compute_75'" "7.5 (Turing): SASS and PTX for sm_75"

echo "== no GPU visible (a CI box, a container)"
SMI=""; f=$(flags); i=$(info)
check "has f 'code=sm_80' && has f 'code=sm_86' && has f 'code=sm_89' && has f 'code=sm_90' && has f 'code=sm_100' && has f 'code=sm_120'" "no GPU: the usual set"
check "has f 'code=compute_120' && ! has f 'code=sm_75'" "no GPU: PTX for the newest of it, nothing below the floor"
check "has i 'none visible' && has i 'the usual set, since no GPU is visible here'" "no GPU: cuda-info says it"
NV=n124; f=$(flags); i=$(info)
check "has f 'code=sm_90' && ! has f 'sm_100' && ! has f 'sm_120' && has f 'code=compute_90'" "no GPU under nvcc 12.4: the usual set that it knows"
check "! has i 'note'" "no GPU under nvcc 12.4: and no note about what nobody asked for"

echo "== CUDA_ARCH"
NV=n134; SMI="7.5"
f=$(flags CUDA_ARCH=86); i=$(info CUDA_ARCH=86)
check "has f 'code=sm_86' && has f 'code=compute_86' && ! has f 'sm_89'" "CUDA_ARCH=86: exactly that, whatever GPU is here"
check "has i '(CUDA_ARCH)'" "CUDA_ARCH=86: cuda-info names the source"
f=$(flags CUDA_ARCH='sm_90 8.9')
check "has f 'code=sm_89' && has f 'code=sm_90' && has f 'code=compute_90'" "CUDA_ARCH='sm_90 8.9': sm_ and dotted forms are read"
i=$(info CUDA_ARCH=52)
check "has i 'limbo cuda: off' && has i 'sm_52' && has i 'below sm_61'" "CUDA_ARCH=52: below the floor"
i=$(info CUDA_ARCH=abc)
check "has i 'limbo cuda: off' && has i 'abc' && has i 'not a compute capability'" "CUDA_ARCH=abc: refused, and named"
SMI=""; i=$(info CUDA_ARCH=native)
check "has i 'limbo cuda: off' && has i 'CUDA_ARCH=native' && has i 'no GPU'" "CUDA_ARCH=native with no GPU: off"
SMI="8.6"; f=$(flags CUDA_ARCH=native)
check "has f 'code=sm_86' && ! has f 'sm_89'" "CUDA_ARCH=native: the GPU that is there"
SMI="7.5"; f=$(flags CUDA_ARCH=all)
check "has f 'code=sm_80' && has f 'code=sm_120' && ! has f 'sm_75'" "CUDA_ARCH=all: the usual set, whatever is here"
f=$(flags CUDA_ARCH_MIN=75 CUDA_ARCH=75)
check "has f 'code=sm_75'" "CUDA_ARCH_MIN=75: the floor is a knob, for whoever ports the kernels"

echo "== the compiler's own release"
NV=n118; SMI="8.9"; i=$(info); out=$(mk cuda); rc=$?
check "has i 'limbo cuda: off' && has i 'older than 12.0' && has i 'C++20'" "nvcc 11.8: off, and why"
check "[ $rc -ne 0 ] && has out 'older than 12.0'" "nvcc 11.8: make cuda says so"
NV=n120; f=$(flags)
check "has f 'code=sm_89'" "nvcc 12.0 is the oldest that builds"

echo "== NVCCFLAGS replaces all of it"
NV=n134; SMI="7.5"; f=$(flags NVCCFLAGS='-O1 -arch=sm_61'); i=$(info NVCCFLAGS='-O1 -arch=sm_61')
check "has f ' -O1 -arch=sm_61' && ! has f 'gencode'" "NVCCFLAGS: exactly the flags given"
check "! has i 'limbo cuda: off' && has i 'NVCCFLAGS is set'" "NVCCFLAGS: the architecture checks are the caller's now, and cuda-info says so"

echo "== finding nvcc"
mknvcc "$T/home/bin" 12.8
mknvcc "$T/prefix/bin" 12.6
mknvcc "$T/explicit" 12.2
NV=n134; SMI="8.9"
i=$(mk cuda-info CUDA_HOME="$T/home")
check "has i 'nvcc 12.8 at $T/home/bin/nvcc'" "CUDA_HOME beats PATH"
i=$(mk cuda-info)
check "has i 'nvcc 13.4 at $T/n134/nvcc'" "nvcc on PATH is used"
NV=none
i=$(mk cuda-info CUDA_PREFIXES="$T/prefix")
check "has i 'nvcc 12.6 at $T/prefix/bin/nvcc'" "CUDA_PREFIXES is searched when PATH has none"
i=$(mk cuda-info CUDA_PREFIXES="$T/prefix" NVCC="$T/explicit/nvcc")
check "has i 'nvcc 12.2 at $T/explicit/nvcc'" "NVCC=... beats everything"
i=$(mk cuda-info); out=$(mk cuda); rc=$?
check "has i 'limbo cuda: off' && has i 'no nvcc' && has i 'CUDA_HOME'" "no nvcc anywhere: off, and where it looked"
check "[ $rc -ne 0 ] && has out 'no nvcc'" "no nvcc anywhere: make cuda says so"

echo "== a changed architecture rebuilds"
NV=n134; SMI="8.9"
mk "$T/build/cuda.flags" > /dev/null
a=$(cat "$T/build/cuda.flags")
touch -d '2001-01-01 00:00:00' "$T/build/cuda.flags"
mk "$T/build/cuda.flags" > /dev/null
check "[ \"\$(stat -c %Y '$T/build/cuda.flags')\" = \"$(date -d '2001-01-01 00:00:00' +%s)\" ]" "same flags: the stamp is left alone"
mk "$T/build/cuda.flags" CUDA_ARCH=86 > /dev/null
b=$(cat "$T/build/cuda.flags")
check "[ \"\$b\" != \"\$a\" ] && has b 'sm_86'" "new architecture: the stamp changes"
check "[ \"\$(stat -c %Y '$T/build/cuda.flags')\" != \"$(date -d '2001-01-01 00:00:00' +%s)\" ]" "new architecture: and is newer, so every object is rebuilt"

echo "== the rules use it"
o=$(mk -n "$T/build/obj/cuda/gemm.o")
check "has o '-gencode arch=compute_89,code=sm_89' && has o '-c src/cuda/gemm.cu'" "an object is compiled with the chosen architecture"
p=$(mk -n probe)
check "has p '-gencode arch=compute_89,code=sm_89' && ! has p '-arch=sm_89'" "the probe uses it too"

[ $fail -eq 0 ] && echo "cuda arch test: all passed" || echo "cuda arch test: FAILED"
exit $fail
