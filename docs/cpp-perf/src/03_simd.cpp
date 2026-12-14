// 3. SIMD: one instruction, several floats.
//   (a) saxpy with the auto-vectorizer off vs on
//   (b) a float sum: why the compiler will not vectorize it, and four ways to fix that
#include <cassert>
#include <cmath>
#include <vector>

#include "bench.h"

// ---------------------------------------------------------------- (a) saxpy
__attribute__((optimize("no-tree-vectorize")))
void saxpy_scalar(float a, const float* x, float* y, size_t n) {
    for (size_t i = 0; i < n; ++i) y[i] = a * x[i] + y[i];
}

// __restrict promises x and y do not overlap, so no run-time overlap check is needed.
void saxpy_simd(float a, const float* __restrict x, float* __restrict y, size_t n) {
    for (size_t i = 0; i < n; ++i) y[i] = a * x[i] + y[i];
}

// ---------------------------------------------------------------- (b) reduction
// One accumulator: each add waits for the previous one (a chain of n dependent adds).
// Float addition is not associative, so the compiler may not reorder it into lanes.
float sum_naive(const float* x, size_t n) {
    float s = 0;
    for (size_t i = 0; i < n; ++i) s += x[i];
    return s;
}

// Fix 1: several independent accumulators, so several adds are in flight at once.
float sum_8acc(const float* x, size_t n) {
    float s[8] = {};
    size_t i = 0;
    for (; i + 8 <= n; i += 8)
        for (int k = 0; k < 8; ++k) s[k] += x[i + k];
    for (; i < n; ++i) s[0] += x[i];
    return ((s[0] + s[1]) + (s[2] + s[3])) + ((s[4] + s[5]) + (s[6] + s[7]));
}

// Fix 2: tell the compiler reordering is fine for this loop only (needs -fopenmp-simd or -fopenmp).
float sum_omp_simd(const float* x, size_t n) {
    float s = 0;
#pragma omp simd reduction(+ : s)
    for (size_t i = 0; i < n; ++i) s += x[i];
    return s;
}

// Fix 3: write the vector code yourself with GCC/Clang vector extensions. Same source on
// x86 (SSE/AVX) and Arm (NEON); `+` on a v4f is one vector add.
typedef float v4f __attribute__((vector_size(16)));

float sum_vec_ext(const float* x, size_t n) {
    v4f a = {0, 0, 0, 0}, b = a, c = a, d = a;  // 4 vectors x 4 lanes = 16 sums in flight
    size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        v4f p, q, r, t;
        __builtin_memcpy(&p, x + i, 16);  // unaligned-safe load
        __builtin_memcpy(&q, x + i + 4, 16);
        __builtin_memcpy(&r, x + i + 8, 16);
        __builtin_memcpy(&t, x + i + 12, 16);
        a += p; b += q; c += r; d += t;
    }
    v4f v = (a + b) + (c + d);
    float s = (v[0] + v[1]) + (v[2] + v[3]);
    for (; i < n; ++i) s += x[i];
    return s;
}

// (Fix 4 is a compiler flag, -ffast-math or -fassociative-math, which applies to the whole file.)

int main(int argc, char** argv) {
    const bool check = bench::check_only(argc, argv);

    {   // correctness
        size_t n = 1003;  // not a multiple of 16: exercises the tails
        std::vector<float> x(n), y1(n), y2(n);
        double ref = 0;
        for (size_t i = 0; i < n; ++i) { x[i] = 0.001f * float(i % 97); y1[i] = y2[i] = 1.0f; ref += x[i]; }
        saxpy_scalar(2.0f, x.data(), y1.data(), n);
        saxpy_simd(2.0f, x.data(), y2.data(), n);
        for (size_t i = 0; i < n; ++i) assert(y1[i] == y2[i]);
        for (float s : {sum_naive(x.data(), n), sum_8acc(x.data(), n), sum_omp_simd(x.data(), n),
                        sum_vec_ext(x.data(), n)})
            assert(std::fabs(s - ref) < 1e-3 * ref);  // same sum, different rounding
    }
    if (check) { std::puts("03_simd: ok"); return 0; }

    {   // (a) 4096 floats each: x and y together are 32 KB, so they stay in L1
        size_t n = 4096;
        std::vector<float> x(n, 1.0f), y(n, 0.0f);
        double ts = bench::best_ns([&] { for (int r = 0; r < 1000; ++r) { saxpy_scalar(1e-6f, x.data(), y.data(), n); bench::clobber(); } });
        double tv = bench::best_ns([&] { for (int r = 0; r < 1000; ++r) { saxpy_simd(1e-6f, x.data(), y.data(), n); bench::clobber(); } });
        bench::row("saxpy", "scalar", double(n), ts / (1000.0 * n), "ns/elem");
        bench::row("saxpy", "auto-vectorized", double(n), tv / (1000.0 * n), "ns/elem");
    }
    {   // (b) 16 K floats = 64 KB, in L1/L2: arithmetic, not memory, sets the speed
        size_t n = 16384;
        std::vector<float> x(n, 1.0f);
        auto run = [&](const char* name, float (*f)(const float*, size_t)) {
            double t = bench::best_ns([&] { for (int r = 0; r < 200; ++r) { bench::keep(f(x.data(), n)); bench::clobber(); } });
            bench::row("reduction", name, double(n), t / (200.0 * n), "ns/elem");
        };
        run("1 accumulator", sum_naive);
        run("8 accumulators", sum_8acc);
        run("omp simd", sum_omp_simd);
        run("vector extension", sum_vec_ext);
    }
}
