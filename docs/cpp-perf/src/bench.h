// Tiny benchmark harness shared by the high-performance C++ programs.
//
// Every program has two modes:
//   ./prog --check   small sizes, asserts every variant gives the right answer (run under sanitizers)
//   ./prog           full sizes, prints one JSON line per measurement
#pragma once
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>

namespace bench {

// Tell the compiler `v` is used, so the work that produced it cannot be deleted.
template <class T>
inline void keep(T const& v) { asm volatile("" : : "r,m"(v) : "memory"); }

// Tell the compiler all memory may have been read or written.
inline void clobber() { asm volatile("" : : : "memory"); }

// Wall time (ns) of one call to f: one warm-up call, then the fastest of `reps` timed calls.
// The minimum, not the mean: other processes (a VM, a laptop) only ever make a run slower.
template <class F>
double best_ns(F&& f, int reps = 9) {
    f();
    double best = 1e300;
    for (int r = 0; r < reps; ++r) {
        auto a = std::chrono::steady_clock::now();
        f();
        auto b = std::chrono::steady_clock::now();
        best = std::min(best, std::chrono::duration<double, std::nano>(b - a).count());
    }
    return best;
}

inline bool check_only(int argc, char** argv) { return argc > 1 && std::strcmp(argv[1], "--check") == 0; }

// One measurement as a JSON line: which benchmark, which variant, the x value, the result.
inline void row(const char* bench, const char* variant, double x, double value, const char* unit) {
    std::printf("{\"bench\":\"%s\",\"variant\":\"%s\",\"x\":%.10g,\"value\":%.5g,\"unit\":\"%s\"}\n",
                bench, variant, x, value, unit);
    std::fflush(stdout);
}

}  // namespace bench
