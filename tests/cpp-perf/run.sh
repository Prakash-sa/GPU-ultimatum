#!/usr/bin/env bash
# Correctness of the high-performance C++ programs.
#   docker run --rm -v "$PWD":/w -w /w cuda-cpu-test bash tests/cpp-perf/run.sh
# Each program runs its --check mode twice:
#   1. -O1 with sanitizers (ThreadSanitizer for 06_threads, Address+UB for the rest)
#   2. -O3 -march=native, the build the benchmarks use, so the optimized code is checked too
# Both builds treat warnings as errors.
set -uo pipefail
out=$(mktemp -d)
status=0
flags="-std=c++20 -Wall -Wextra -Werror -pthread -fopenmp"
for f in docs/cpp-perf/src/0[1-8]_*.cpp; do
    name=$(basename "$f" .cpp)
    if [[ $name == 06_threads ]]; then san="-fsanitize=thread"; else san="-fsanitize=address,undefined"; fi
    for build in "san:-O1 $san" "opt:-O3 -march=native"; do
        tag=${build%%:*}; opts=${build#*:}
        if g++ $flags $opts "$f" -o "$out/$name.$tag" 2> "$out/$name.$tag.log" &&
           "$out/$name.$tag" --check > "$out/$name.$tag.out" 2>&1; then
            printf 'ok    %-4s %-36s %s\n' "$tag" "$f" "$(tail -1 "$out/$name.$tag.out")"
        else
            printf 'FAIL  %-4s %s\n' "$tag" "$f"; cat "$out/$name.$tag.log" "$out/$name.$tag.out" 2>/dev/null | head -30; status=1
        fi
    done
done
exit $status
