// 5. Branches: the predictor guesses, and a wrong guess costs a pipeline flush.
// Sum the bytes >= 128 in random data, unsorted (unpredictable) vs sorted (predictable),
// with a real branch, written branch-free, and as the compiler would vectorize it.
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <random>
#include <vector>

#include "bench.h"

// Vectorizing and if-conversion turned off so the branch stays a branch.
__attribute__((optimize("no-tree-vectorize", "no-if-conversion", "no-if-conversion2")))
long sum_branchy(const uint8_t* d, size_t n) {
    long s = 0;
    for (size_t i = 0; i < n; ++i)
        if (d[i] >= 128) s += d[i];
    return s;
}

// No branch to mispredict: build a mask (0 or all ones) and AND with it.
__attribute__((optimize("no-tree-vectorize")))
long sum_branchless(const uint8_t* d, size_t n) {
    long s = 0;
    for (size_t i = 0; i < n; ++i) {
        long keep = -long(d[i] >= 128);  // 0 or -1 (all bits set)
        s += keep & d[i];
    }
    return s;
}

// Plain code at -O3: the compiler turns the if into a vector compare + select.
long sum_auto(const uint8_t* d, size_t n) {
    long s = 0;
    for (size_t i = 0; i < n; ++i)
        if (d[i] >= 128) s += d[i];
    return s;
}

int main(int argc, char** argv) {
    const bool check = bench::check_only(argc, argv);
    const size_t n = check ? 10000 : size_t(1) << 20;

    std::mt19937 rng(1);
    std::uniform_int_distribution<int> byte(0, 255);
    std::vector<uint8_t> data(n);
    for (auto& b : data) b = uint8_t(byte(rng));
    std::vector<uint8_t> sorted = data;
    std::sort(sorted.begin(), sorted.end());

    long ref = 0;
    for (uint8_t b : data) ref += b >= 128 ? b : 0;
    for (auto* d : {&data, &sorted})
        assert(sum_branchy(d->data(), n) == ref && sum_branchless(d->data(), n) == ref &&
               sum_auto(d->data(), n) == ref);
    if (check) { std::puts("05_branches: ok"); return 0; }

    auto run = [&](const char* variant, double x, long (*f)(const uint8_t*, size_t), const std::vector<uint8_t>& d) {
        double t = bench::best_ns([&] { for (int r = 0; r < 10; ++r) { bench::keep(f(d.data(), n)); bench::clobber(); } });
        bench::row("branches", variant, x, t / (10.0 * n), "ns/elem");
    };
    run("branch", 0, sum_branchy, data);
    run("branch", 1, sum_branchy, sorted);
    run("branchless", 0, sum_branchless, data);
    run("branchless", 1, sum_branchless, sorted);
    run("vectorized", 0, sum_auto, data);
    run("vectorized", 1, sum_auto, sorted);
}
