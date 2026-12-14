// 8. Case study: C = A * B for square float matrices, five versions.
// Every version does the same 2 n^3 flops. Versions 2-4 change only where the data lives
// (memory, cache, registers); version 5 adds threads. A GPU matmul kernel climbs the same ladder
// with shared memory tiles and per-thread register tiles.
#include <algorithm>
#include <cassert>
#include <cmath>
#include <vector>

#include "bench.h"

// Row-major n x n. __restrict promises the three matrices do not overlap.
using cf = const float* __restrict;
using f = float* __restrict;

// 1. Textbook i-j-k: the inner loop walks B down a column, n*4 bytes per step.
void mm_naive(cf A, cf B, f C, int n) {
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j) {
            float s = 0;
            for (int k = 0; k < n; ++k) s += A[i * n + k] * B[k * n + j];
            C[i * n + j] = s;
        }
}

// 2. Swap the loops to i-k-j: the inner loop walks B and C along rows (contiguous) and
// every iteration is independent, so it vectorizes. But each c[j] is loaded and stored
// once per k: n^3 loads and stores of C.
void mm_ikj(cf A, cf B, f C, int n) {
    std::fill(C, C + n * n, 0.0f);
    for (int i = 0; i < n; ++i)
        for (int k = 0; k < n; ++k) {
            float a = A[i * n + k];
            for (int j = 0; j < n; ++j) C[i * n + j] += a * B[k * n + j];
        }
}

// 3-5. Register blocking: keep an R x CC block of C in registers for a whole run of k,
// so C is touched once per block instead of once per k. 4 x 32 floats = 32 NEON (or 16 AVX)
// registers' worth of accumulators. tk splits k into chunks so the strip of B being read
// stays in cache when n is large. `threads` spreads row blocks across cores.
constexpr int R = 4, CC = 32;

void mm_blocked(cf A, cf B, f C, int n, int tk, bool threads) {
    std::fill(C, C + n * n, 0.0f);
    const int im = n / R * R, jm = n / CC * CC;  // the part covered by full blocks
#pragma omp parallel for schedule(static) if (threads)
    for (int i0 = 0; i0 < im; i0 += R)
        for (int k0 = 0; k0 < n; k0 += tk)
            for (int j0 = 0; j0 < jm; j0 += CC) {
                float acc[R][CC];  // the compiler keeps this in vector registers
                for (int r = 0; r < R; ++r)
                    for (int c = 0; c < CC; ++c) acc[r][c] = C[(i0 + r) * n + j0 + c];
                for (int k = k0; k < std::min(k0 + tk, n); ++k)
                    for (int r = 0; r < R; ++r) {
                        float a = A[(i0 + r) * n + k];
                        for (int c = 0; c < CC; ++c) acc[r][c] += a * B[k * n + j0 + c];
                    }
                for (int r = 0; r < R; ++r)
                    for (int c = 0; c < CC; ++c) C[(i0 + r) * n + j0 + c] = acc[r][c];
            }
    // Leftover rows and columns (n not a multiple of the block), done the simple ikj way.
    for (int i = 0; i < n; ++i)
        for (int k = 0; k < n; ++k)
            for (int j = (i < im ? jm : 0); j < n; ++j) C[i * n + j] += A[i * n + k] * B[k * n + j];
}

void mm_regblock(cf A, cf B, f C, int n) { mm_blocked(A, B, C, n, n, false); }
void mm_regblock_ktile(cf A, cf B, f C, int n) { mm_blocked(A, B, C, n, 256, false); }
void mm_regblock_ktile_threads(cf A, cf B, f C, int n) { mm_blocked(A, B, C, n, 256, true); }

void reference(const std::vector<float>& A, const std::vector<float>& B, std::vector<double>& C, int n) {
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j) {
            double s = 0;
            for (int k = 0; k < n; ++k) s += double(A[i * n + k]) * B[k * n + j];
            C[i * n + j] = s;
        }
}

int main(int argc, char** argv) {
    const bool check = bench::check_only(argc, argv);

    using Fn = void (*)(cf, cf, f, int);
    struct Version { const char* name; Fn fn; };
    const Version versions[] = {
        {"1 naive ijk", mm_naive},
        {"2 loop order ikj", mm_ikj},
        {"3 register block", mm_regblock},
        {"4 + k tiles", mm_regblock_ktile},
        {"5 + threads", mm_regblock_ktile_threads},
    };

    for (int n : {1, 37, 100, 129, 300}) {  // sizes that are not multiples of the blocks
        std::vector<float> A(n * n), B(n * n), C(n * n);
        for (int i = 0; i < n * n; ++i) { A[i] = float((i * 7) % 11) - 5; B[i] = float((i * 3) % 13) - 6; }
        std::vector<double> ref(n * n);
        reference(A, B, ref, n);
        for (auto& v : versions) {
            std::fill(C.begin(), C.end(), -1.0f);
            v.fn(A.data(), B.data(), C.data(), n);
            for (int i = 0; i < n * n; ++i) assert(C[i] == ref[i]);  // small integers: exact in float
        }
    }
    if (check) { std::puts("08_matmul: ok"); return 0; }

    for (int n : {256, 512, 1024, 2048}) {
        std::vector<float> A(n * n, 1.0f), B(n * n, 1.0f), C(n * n);
        double flops = 2.0 * n * n * double(n);
        for (auto& v : versions) {
            if (n == 2048 && v.fn == mm_naive) continue;  // ~10 s per call
            double t = bench::best_ns([&] { v.fn(A.data(), B.data(), C.data(), n); bench::clobber(); }, 3);
            bench::row("matmul", v.name, n, flops / t, "GFLOP/s");  // flops per ns = GFLOP/s
        }
    }
}
