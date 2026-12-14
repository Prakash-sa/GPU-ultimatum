# 6. Threads

Full program: [06_threads.cpp](https://github.com/Prakash-sa/GPU-ultimatum/blob/main/docs/cpp-perf/src/06_threads.cpp)

Threads multiply the compute you can use, not the memory bandwidth. They also add a cost
that is invisible in the source code: cores fighting over the same cache line.

![Thread results](../assets/img/cpp-perf/threads.png)

## False sharing

Each thread increments only its own counter, so there is no data race. But caches work in
whole lines (64 bytes on x86; Apple's cores report 128). If two counters share a line, every
increment pulls the line away from the other core.

```cpp
struct Packed { std::atomic<long> v{0}; };              // 8 bytes: neighbours share a line
struct alignas(64) Pad64 { std::atomic<long> v{0}; };   // one counter per 64 bytes

std::vector<Slot> slots(threads);
// thread t:  for (i < iters) slots[t].v.fetch_add(1, std::memory_order_relaxed);
```

| Threads | Packed (ns per increment) | Padded to 64 B | Padded to 128 B |
|---|---|---|---|
| 1 | 2.1 | 2.0 | 2.0 |
| 2 | 9.7 | 2.2 | 2.2 |
| 4 | 45 | 2.4 | 2.6 |

With 4 threads the packed counters were about **18×** slower per increment, and adding threads made
the total *slower*. The packed 4-thread number moved a lot between runs (10 to 51 ns),
depending on where the VM placed the threads. Padding to 64 bytes was enough on this
machine; 128 costs nothing extra, so pad to 128 when the code may run on Apple or other Arm chips.
C++17's `std::hardware_destructive_interference_size` gives the compiler's guess.

The usual fix doesn't need padding at all: accumulate in a local variable and write the
shared slot once at the end. Every parallel loop on this page does that.

## Compute-bound vs memory-bound scaling

```cpp
// memory-bound: a[i] = b[i] + s * c[i]  on 3 x 128 MB arrays  (12 bytes per 2 flops)
// compute-bound: ~50 flops per element, nothing read from memory
parallel_for(threads, n, [=](int t, size_t lo, size_t hi) { /* contiguous chunk per thread */ });
```

- **Compute-bound:** 2.0× on 2 threads, 2.8× on 3, and 3.0× on 4 in this run (3.8× in
  earlier runs; with 4 vCPUs the fourth thread competes with the OS and Docker).
- **Memory-bound:** about 1×. One core already moved **61 GB/s**. The best with more threads
  was 68 GB/s. Adding threads to a loop that is already limited by memory bandwidth does
  nothing; making it read fewer bytes does.

Work out which one you have before adding threads: compare the bytes moved per second with
the machine's memory bandwidth.

## Checklist

- Give each thread a contiguous chunk, and a local accumulator; combine once at the end.
- Keep data written by different threads at least a cache line apart.
- Use `std::memory_order_relaxed` for counters that need atomicity but not ordering.
- Create threads once (a pool, OpenMP, TBB) rather than per task: creating a thread costs
  tens of microseconds.
- Amdahl's law: if 10 % of the run is serial, no number of threads gives more than 10×.
- On multi-socket servers, place data where it is used (first touch, `numactl`). See
  [NUMA on HPC nodes](../hpc/01-linux-for-hpc.md#numa).

**On the GPU:** the same two lessons at a larger scale. Shared-memory *bank conflicts* are
the GPU's version of false sharing, and most kernels are memory-bound, which is why the
[roofline](../notes/03-performance.md) matters more than core counts.
