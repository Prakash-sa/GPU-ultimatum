#!/usr/bin/env bash
# Compile the Hopper examples in docs/h100/src with the real nvcc for sm_90a (the
# architecture-specific target that has WGMMA, setmaxnreg and the TMA instructions).
# Needs no GPU:
#
#   docker run --rm -v "$PWD":/w -w /w nvidia/cuda:12.6.3-devel-ubuntu24.04 bash tests/cuda/nvcc_check_h100.sh
#
# Builds full executables (so host code and kernels both link), fails on any error or warning,
# and prints register and spill counts. Running them needs an H100.
set -uo pipefail

status=0
for f in docs/h100/src/*.cu; do
    log=$(nvcc -std=c++17 -O3 -arch=sm_90a -Werror all-warnings -Xcompiler -Wall,-Werror \
               -Xptxas -v,-warn-spills "$f" -o /tmp/h100_check 2>&1)
    rc=$?
    regs=$(echo "$log" | grep -o 'Used [0-9]* registers' | grep -o '[0-9]*' | sort -n | uniq | tr '\n' ',' | sed 's/,$//')
    spills=$(echo "$log" | grep -o '[0-9]* bytes spill stores' | sort -u | tr '\n' ' ')
    if [[ $rc -eq 0 ]]; then
        printf 'ok    %-40s registers: %-12s spills: %s\n' "$f" "${regs:-?}" "${spills:-none}"
    else
        printf 'FAIL  %s\n%s\n' "$f" "$log"
        status=1
    fi
done
exit $status
