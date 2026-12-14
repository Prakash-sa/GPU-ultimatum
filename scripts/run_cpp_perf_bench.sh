#!/usr/bin/env bash
# Run the high-performance C++ benchmarks and save their JSON lines for the figures.
#   docker run --rm -v "$PWD":/w -w /w cuda-cpu-test bash scripts/run_cpp_perf_bench.sh
# Results are machine-specific. docs/cpp-perf/results/machine.txt records where they came from.
set -euo pipefail
src=docs/cpp-perf/src
res=docs/cpp-perf/results
out=$(mktemp -d)
mkdir -p "$res"
{
    echo "uname: $(uname -sm)"
    echo "cpus: $(nproc)"
    echo "compiler: $(g++ --version | head -1)"
    echo "flags: -std=c++20 -O3 -march=native -fopenmp -pthread"
} > "$res/machine.txt"
for f in "$src"/0[1-8]_*.cpp; do
    name=$(basename "$f" .cpp)
    g++ -std=c++20 -O3 -march=native -fopenmp -pthread "$f" -o "$out/$name"
    echo "== $name"
    "$out/$name" | tee "$res/$name.jsonl"
done
