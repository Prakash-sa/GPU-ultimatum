# High-performance C++

The [C++ course](../cpp/index.md) teaches the language. This one teaches how to make C++
fast on a CPU. Each part has one measured experiment: a slow version, a fast version, and
the reason for the gap. They are the same ideas a GPU kernel needs (layout, vectors,
branches, threads, tiling), on hardware you can try on a laptop.

![The performance loop](../assets/excalidraw/cpp-perf-loop.png)

*Editable source: [cpp-perf-loop.excalidraw](https://github.com/Prakash-sa/GPU-ultimatum/blob/main/docs/assets/excalidraw/cpp-perf-loop.excalidraw) (open at excalidraw.com).*

## The course

| Part | Experiment | Measured gap |
|---|---|---|
| [1. Measure first](01-measure.md) | an unused result; the first write to new memory | 0 ns (deleted); 15× |
| [2. Caches and layout](02-caches.md) | latency vs working set; row vs column order; AoS vs SoA | 1.2 → 160 ns; 4.9×; 4.7× |
| [3. SIMD](03-simd.md) | saxpy with the vectorizer off/on; a float sum four ways | 4.6×; 15× |
| [4. Allocation and copies](04-allocation.md) | copy vs move; arena; `reserve`; scratch buffers | 36×; 1.2–1.4× |
| [5. Branches](05-branches.md) | random vs sorted data; branchless; vectorized | 6.7× → no gap |
| [6. Threads](06-threads.md) | false sharing; compute- vs memory-bound scaling | 18× at 4 threads; ~3× vs ~1× |
| [7. What abstractions cost](07-abstractions.md) | virtual vs `variant` vs plain arrays; `std::function` vs template | 5.2×; 8.8× |
| [8. Case study: matmul](08-matmul.md) | naive → loop order → register blocks → k tiles → threads | 83× at n = 1024 |
| [Cheat sheet](cheatsheet.md) | flags, tools, and the checklist | |

## How the numbers were measured

All of them come from one run of [`scripts/run_cpp_perf_bench.sh`](https://github.com/Prakash-sa/GPU-ultimatum/blob/main/scripts/run_cpp_perf_bench.sh)
saved in [`docs/cpp-perf/results/`](https://github.com/Prakash-sa/GPU-ultimatum/tree/main/docs/cpp-perf/results).
The charts are drawn from those files.

- **Machine:** Apple M2, 4 vCPUs in Docker (arm64 Linux), GCC 14, `-O3 -march=native`.
- **Timing:** each case runs once to warm up, then the fastest of several runs is kept.
  On a VM, other work can only make a run slower, so the minimum is the most repeatable number.
- **Expect different numbers on your machine.** Between repeated runs here, most results
  moved by 10–20 %. A few moved more (the 4-thread points on page 6), and the pages say so.
  The *ratios* and the *shape* of each chart are the lesson. On an x86 server the cache
  sizes, vector width (AVX-512 is 16 floats, NEON is 4) and memory bandwidth all differ.

## Run it

```bash
# correctness: every program asserts its fast versions match the slow one
docker run --rm -v "$PWD":/w -w /w cuda-cpu-test bash tests/cpp-perf/run.sh
# benchmarks (about 4 minutes), then redraw the charts
docker run --rm -v "$PWD":/w -w /w cuda-cpu-test bash scripts/run_cpp_perf_bench.sh
.venv/bin/python scripts/make_cpp_perf_figures.py
```

The test script builds each program twice, with warnings as errors: once with sanitizers
(AddressSanitizer + UBSan, or ThreadSanitizer for part 6), and once with the `-O3` flags the
benchmarks use. Both builds must pass the program's `--check` mode. The sources are in
[`docs/cpp-perf/src/`](https://github.com/Prakash-sa/GPU-ultimatum/tree/main/docs/cpp-perf/src);
[`bench.h`](https://github.com/Prakash-sa/GPU-ultimatum/blob/main/docs/cpp-perf/src/bench.h) is the 50-line timing harness they share.
