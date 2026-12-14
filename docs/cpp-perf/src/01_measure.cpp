// 1. Measuring: two traps every benchmark falls into.
//   (a) the compiler deletes work whose result is never used
//   (b) the first pass over fresh memory pays for page faults
#include <cassert>
#include <memory>
#include <numeric>
#include <vector>

#include "bench.h"

double sum(const std::vector<float>& v) {
    double s = 0;
    for (float x : v) s += x;
    return s;
}

int main(int argc, char** argv) {
    const bool check = bench::check_only(argc, argv);
    const size_t n = check ? 1000 : size_t(1) << 24;  // 16 M floats = 64 MB

    std::vector<float> v(n);
    std::iota(v.begin(), v.end(), 0.0f);
    double expect = 0;
    for (size_t i = 0; i < n; ++i) expect += float(i);
    assert(sum(v) == expect);
    if (check) { std::puts("01_measure: ok"); return 0; }

    // (a) Result unused: at -O2 the whole loop is dead code and disappears.
    double dead = bench::best_ns([&] { sum(v); });
    // Result kept: the loop must run.
    double kept = bench::best_ns([&] { bench::keep(sum(v)); });
    bench::row("dead_code", "result unused", 0, dead / n, "ns/elem");
    bench::row("dead_code", "result kept", 0, kept / n, "ns/elem");

    // (b) First touch: new float[n] only reserves address space. The first write to each
    // 4 KB / 16 KB page traps into the kernel, which maps a zeroed page.
    for (int trial = 0; trial < 3; ++trial) {
        std::unique_ptr<float[]> p(new float[n]);
        auto fill = [&] { std::fill(p.get(), p.get() + n, 1.0f); bench::clobber(); };
        auto t0 = std::chrono::steady_clock::now();
        fill();
        auto t1 = std::chrono::steady_clock::now();
        fill();
        auto t2 = std::chrono::steady_clock::now();
        bench::row("first_touch", "first pass", trial,
                   std::chrono::duration<double, std::nano>(t1 - t0).count() / n, "ns/elem");
        bench::row("first_touch", "second pass", trial,
                   std::chrono::duration<double, std::nano>(t2 - t1).count() / n, "ns/elem");
    }
}
