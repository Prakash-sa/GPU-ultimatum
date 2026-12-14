# 8. Case study: matrix multiply

Full program: [08_matmul.cpp](https://github.com/Prakash-sa/GPU-ultimatum/blob/main/docs/cpp-perf/src/08_matmul.cpp)

Every version below does the same `2n³` floating-point operations on the same data. Only
*where the data is when it is used* changes (memory, cache, registers), and then the work is
spread over cores. It is the same ladder a GPU matmul kernel climbs.

![Matmul GFLOP/s](../assets/img/cpp-perf/matmul.png)

| Version | Change | n = 1024 (GFLOP/s) | n = 2048 |
|---|---|---|---|
| 1. naive `ijk` | textbook loops | 1.7 | skipped (~10 s per call) |
| 2. loop order `ikj` | inner loop walks rows of B and C | 30 | 20 |
| 3. register block | a 4 × 32 block of C stays in registers | 44 | 16 |
| 4. + k tiles | k in chunks of 256, so B's strip stays in L1 | 48 | 43 |
| 5. + threads | OpenMP over row blocks, 4 vCPUs | 142 | 103 |

## 1 → 2: fix the access pattern (18×)

```cpp
for (i) for (j) { float s = 0; for (k) s += A[i*n + k] * B[k*n + j]; C[i*n + j] = s; }  // B down a column
for (i) for (k) { float a = A[i*n + k]; for (j) C[i*n + j] += a * B[k*n + j]; }       // B, C along rows
```

The naive inner loop strides through B by a whole row (4 KB) per step and is one long chain
of dependent adds. Swapping the loops makes the inner loop contiguous and independent, so it
vectorizes ([pages 2](02-caches.md) and [3](03-simd.md) in one change).

## 2 → 3: keep the output in registers

Version 2 still loads and stores `C[i][j]` once for every `k`: `2n³` memory operations
on C alone. Register blocking accumulates a small block of C in registers over the whole k loop:

![Register blocking](../assets/excalidraw/cpp-matmul-blocking.png)

*Editable source: [cpp-matmul-blocking.excalidraw](https://github.com/Prakash-sa/GPU-ultimatum/blob/main/docs/assets/excalidraw/cpp-matmul-blocking.excalidraw).*

```cpp
float acc[4][32];                                  // 128 floats: kept in vector registers
for (int k = k0; k < k_end; ++k)
    for (int r = 0; r < 4; ++r) {
        float a = A[(i0 + r) * n + k];             // reused 32 times
        for (int c = 0; c < 32; ++c) acc[r][c] += a * B[k * n + j0 + c];   // each B row reused 4 times
    }
```

Plain loops with fixed sizes are enough: GCC unrolls the `r` and `c` loops and keeps `acc`
in registers. No intrinsics are needed.

## 3 → 4: block for the cache when n is large

At n = 2048, version 3 got *slower* than version 2. The B strip it walks (2048 rows × 128 bytes =
256 KB) no longer fits in the 128 KB L1, so each k step misses. Cutting k into chunks of 256
shrinks the strip to 32 KB, which fits, and recovers 2.7×. At n ≤ 1024 the tiles change little.

## 4 → 5: then add threads (2.9×)

```cpp
#pragma omp parallel for schedule(static)
for (int i0 = 0; i0 < im; i0 += 4)  /* ... */      // each thread owns whole rows of C: no races, no sharing
```

Threads come last, on purpose. Version 2 with threads scales worse: it streams C through
memory, and [page 6](06-threads.md) showed that memory bandwidth does not grow with threads.
In development runs, version 2 on 4 threads reached about 65 GFLOP/s, half of version 5.

## Correctness

Every version is checked against a `double` reference for n = 1, 37, 100, 129 and 300.
These sizes are not multiples of the block sizes, so the leftover rows and columns are tested.
The inputs are small integers, so every float result is exact and the check is `==`.

## Where this stops

A tuned BLAS (OpenBLAS, BLIS, Apple Accelerate, Intel MKL) adds more: it *packs* A and B tiles
into contiguous buffers, uses hand-written assembly micro-kernels, and blocks for L2 and L3 too.
None of those were measured here. In production, call the library; write a kernel like this
when the operation is not a plain GEMM, or to understand what the library does.

**On the GPU:** the same three levels with different names. Each thread keeps its block of C in
registers, the block's tiles of A and B go in shared memory (the k tile), and thousands of
threads replace the four cores. Compare the [CUDA matmul lesson](../cuda-course/02-matmul.md).
