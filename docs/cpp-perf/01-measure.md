# 1. Measure first

Full program: [01_measure.cpp](https://github.com/Prakash-sa/GPU-ultimatum/blob/main/docs/cpp-perf/src/01_measure.cpp) · harness: [bench.h](https://github.com/Prakash-sa/GPU-ultimatum/blob/main/docs/cpp-perf/src/bench.h)

Before any optimization, make sure the stopwatch is honest. These two traps catch almost
everyone the first time.

![Dead code and first touch](../assets/img/cpp-perf/measure-traps.png)

## Trap 1: the compiler deletes work nobody uses

```cpp
bench::best_ns([&] { sum(v); });               // 0 ns: at -O2 the call has no effect, so it is removed
bench::best_ns([&] { bench::keep(sum(v)); });  // 0.91 ns per element: the real cost
```

`keep` is one line of inline assembly that claims to read the value, so the compiler must
compute it. It is what Google Benchmark's `DoNotOptimize` does:

```cpp
template <class T> void keep(T const& v) { asm volatile("" : : "r,m"(v) : "memory"); }
void clobber() { asm volatile("" : : : "memory"); }   // "all memory may have changed"
```

A result that looks impossibly fast was probably deleted. Check it against the hardware:
0.9 ns per float is about 3 clock cycles, which is believable; 0 ns is not.

## Trap 2: the first touch of new memory pays for page faults

`new float[n]` only reserves addresses. The first write to each page traps into the
kernel, which finds a physical page and zeroes it. Here the first pass over 64 MB was
**15× slower** than the second pass over the same memory.

- Warm up: run the code once before timing. `bench.h` always does.
- In real code, allocate once and reuse. This matters most for buffers that are
  allocated, filled and freed on every request.
- With several threads, the thread that first touches a page decides which NUMA node it
  lives on ("first touch" placement). Initialize data on the threads that will use it.

## Rules for a benchmark you can trust

| Do | Why |
|---|---|
| Build with the flags you ship (`-O2`/`-O3`, `-march`) | `-O0` timings say nothing about optimized code |
| Warm up, then take the minimum (or median) of several runs | removes page faults, cold caches, and noise from other processes |
| Make the work depend on input and keep the output | otherwise the compiler can precompute or delete it |
| Check the answer in the same program | a fast wrong answer is the most common "speed-up" |
| Express results per element, per byte or per flop | lets you compare with the hardware: ns per element, GB/s, GFLOP/s |
| Change one thing at a time | otherwise you don't know which change helped |

## Then find out *where* the time goes

```bash
perf stat -e cycles,instructions,branch-misses,cache-misses ./prog   # counters for the whole run
perf record -g ./prog && perf report                                  # which functions are hot
g++ -O3 -fopt-info-vec-missed file.cpp                                # which loops did not vectorize, and why
```

`perf` needs a Linux host with hardware counters; it was not run for these pages. Docker
on a Mac does not expose them; use Instruments on macOS. [Compiler Explorer](https://godbolt.org)
shows the assembly for any snippet, which answers "did it vectorize?" in seconds.

**On the GPU:** the same two traps. Kernel launches are asynchronous, so time with CUDA
events after a synchronize, and warm up before timing. See [profiling](../notes/06-profiling.md).
