# 3. SIMD: one instruction, several numbers

Full program: [03_simd.cpp](https://github.com/Prakash-sa/GPU-ultimatum/blob/main/docs/cpp-perf/src/03_simd.cpp)

A vector register holds several floats: 4 with Arm NEON and SSE, 8 with AVX2, 16 with
AVX-512. One vector instruction works on all of them. The compiler vectorizes loops for you
when it can prove that doing so gives the same answer.

![SIMD results](../assets/img/cpp-perf/simd.png)

## When the compiler vectorizes on its own

```cpp
void saxpy(float a, const float* __restrict x, float* __restrict y, size_t n) {
    for (size_t i = 0; i < n; ++i) y[i] = a * x[i] + y[i];   // independent iterations: vectorizes
}
```

With the vectorizer turned off for comparison (`__attribute__((optimize("no-tree-vectorize")))`),
the same loop was **4.6×** slower. That matches 4 floats per NEON instruction.

`__restrict` promises that `x` and `y` do not overlap. Without it GCC still vectorizes
this loop, but adds a run-time overlap check and a scalar fallback. Ask the compiler what it did:

```text
$ g++ -O3 -march=native -fopt-info-vec-optimized -fopt-info-vec-missed -c 03_simd.cpp
03_simd.cpp: optimized: loop vectorized using 16 byte vectors     <- saxpy
03_simd.cpp: missed: couldn't vectorize loop                       <- sum_naive below
```

## When it won't: a float sum

```cpp
float s = 0;
for (size_t i = 0; i < n; ++i) s += x[i];   // 0.89 ns per element
```

Vectorizing would add the numbers in a different order. Float addition is not associative
(`(a + b) + c` can differ from `a + (b + c)` in the last bit), so the compiler must keep the
order you wrote. Every add then waits for the previous one: one add per ~3 cycles. Four
ways to allow reordering:

| Version | How | ns/elem |
|---|---|---|
| as written | one chain of dependent adds | 0.89 |
| `#pragma omp simd reduction(+:s)` | permission to reorder this loop only (`-fopenmp-simd`) | 0.22 |
| 8 accumulators | `s[k] += x[i + k]`: 8 independent chains, combined at the end | 0.11 |
| vector extensions | 4 vector accumulators × 4 lanes = 16 sums in flight | 0.057 |
| `-ffast-math` | the whole file may reorder (and assume no NaN/Inf): use with care | not measured |

The vector-extension version is portable explicit SIMD: the same source compiles to NEON
on Arm and SSE/AVX on x86.

```cpp
typedef float v4f __attribute__((vector_size(16)));   // GCC and Clang
v4f a = {}, b = a, c = a, d = a;
for (; i + 16 <= n; i += 16) {
    v4f p, q, r, t;
    __builtin_memcpy(&p, x + i, 16);  /* ... q, r, t ... */
    a += p; b += q; c += r; d += t;                      // 4 independent vector adds
}
```

Each version rounds differently, so the program checks them against a `double` sum with a
tolerance, not for exact equality.

## What stops vectorization

- **Possible aliasing.** Two pointers might overlap. Use `__restrict`, or copy to locals.
- **Order-dependent reductions** in floating point, as above.
- **Calls the compiler can't inline**, or that may have side effects (I/O, `std::function`: [page 7](07-abstractions.md)).
- **Branches it cannot turn into selects**, and loop exits in the middle (`break`).
- **Non-contiguous access:** strided or indirect (`x[idx[i]]`) loads need gathers, which are slow or missing.
- **AoS data:** the fields you need are spread out. SoA fixes it ([page 2](02-caches.md)).

**On the GPU:** a warp is 32 lanes running the same instruction: SIMD with a friendlier
programming model. The multiple-accumulator trick is the same one used in
[reduction kernels](../cuda-course/03-reduction.md).
