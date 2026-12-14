# High-performance C++ cheat sheet

## The order of attack

1. **Measure** with `-O2`/`-O3`, warm-up, best-of-N, and the result kept ([page 1](01-measure.md)).
2. **Find the hot loop** (`perf record`, Instruments, VTune), and what limits it (`perf stat`).
3. **Algorithm and data layout first**: they give 10–100×. Micro-tuning gives 1.1–2×.
4. **Vectorize the hot loop**, then **thread it**, then re-check memory bandwidth.
5. **Re-measure after every change, and keep a correctness check in the benchmark.**

## Measured on this course's machine

| Pattern | Slow → fast | Page |
|---|---|---|
| column → row traversal | 4.5 → 0.92 ns/elem | [2](02-caches.md) |
| AoS → SoA (8 of 32 bytes used) | 1.12 → 0.24 ns/particle | [2](02-caches.md) |
| float sum, 1 accumulator → 16 vector lanes | 0.89 → 0.057 ns/elem | [3](03-simd.md) |
| copy → move a 1 KB string | 765 → 21 ns | [4](04-allocation.md) |
| unpredictable branch → branchless | 3.05 → 0.34 ns/elem | [5](05-branches.md) |
| packed → padded atomic counters, 4 threads | 45 → 2.4 ns/increment | [6](06-threads.md) |
| `std::function` → template callback | 0.88 → 0.10 ns/elem | [7](07-abstractions.md) |
| naive → blocked + threaded matmul (n = 1024) | 1.7 → 142 GFLOP/s | [8](08-matmul.md) |

## Compiler flags

| Flag | Effect | Caution |
|---|---|---|
| `-O2` | the standard optimized build | |
| `-O3` | more inlining, unrolling, vectorization | sometimes larger and not faster: measure |
| `-march=native` | use every instruction this CPU has (AVX2, AVX-512, SVE) | the binary may not run on older CPUs; pick an explicit `-march=x86-64-v3` for distribution |
| `-flto` | optimize across translation units | longer link times |
| `-fprofile-generate` / `-fprofile-use` | profile-guided optimization | needs a representative workload |
| `-fopenmp` / `-fopenmp-simd` | OpenMP threads / only the `simd` pragmas | |
| `-ffast-math` | reassociate floats, assume no NaN/Inf | can break NaN checks and compensated sums; prefer per-loop `omp simd reduction` |
| `-fopt-info-vec-missed` (GCC), `-Rpass-missed=loop-vectorize` (Clang) | report loops that did not vectorize, and why | |
| `-fsanitize=address,undefined` / `thread` | find memory errors and races | debug builds only; 2–10× slower |
| `-g` | debug symbols, for profilers | costs nothing at run time; keep it in release builds |

## Tools

| Question | Tool |
|---|---|
| Which function is hot? | `perf record -g` + `perf report`, Intel VTune, AMD uProf, Instruments (macOS) |
| Is it memory, branches or compute? | `perf stat -e cycles,instructions,cache-misses,branch-misses`; IPC = instructions / cycles |
| Did it vectorize? What assembly came out? | `-fopt-info-vec`, [Compiler Explorer](https://godbolt.org), `perf annotate` |
| Cache behaviour in detail | `valgrind --tool=cachegrind`, `perf mem` |
| Repeatable micro-benchmarks | Google Benchmark, nanobench, or `bench.h` from this course |
| Whole-program timing | `hyperfine` |
| Races and memory errors | ThreadSanitizer, AddressSanitizer |

## Code checklist

- **Data:** contiguous containers; SoA for hot fields; no pointer chasing in hot loops; small structs, ordered largest field first.
- **Loops:** walk memory in storage order; tile when the working set exceeds L1/L2; hoist invariant work and allocations out.
- **SIMD:** independent iterations; `__restrict`; several accumulators for reductions; no calls the compiler can't inline.
- **Branches:** selects or masks for unpredictable conditions; sort or partition; leave predictable branches alone.
- **Memory management:** `reserve`; move, don't copy; `string_view`/`span` parameters; arenas for many small objects.
- **Threads:** contiguous chunk per thread; local accumulators; pad shared per-thread data to 128 bytes; know if you are bandwidth-bound.
- **Abstractions:** templates and lambdas in hot paths; virtual calls and `std::function` at coarse grain.
