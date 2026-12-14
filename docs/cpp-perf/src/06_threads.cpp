// 6. Threads.
//   (a) false sharing: per-thread counters packed together vs padded to a cache line
//   (b) scaling: a memory-bound loop vs a compute-bound loop on 1..T threads
#include <atomic>
#include <cassert>
#include <cmath>
#include <thread>
#include <vector>

#include "bench.h"

// ---------------------------------------------------------------- (a) false sharing
struct Packed { std::atomic<long> v{0}; };                 // 8 bytes: 8-16 counters per line
struct alignas(64) Pad64 { std::atomic<long> v{0}; };      // one per 64-byte line (x86)
struct alignas(128) Pad128 { std::atomic<long> v{0}; };    // one per 128-byte line (Apple M)

template <class Slot>
void count(int threads, long iters) {
    std::vector<Slot> slots(threads);
    {
        std::vector<std::jthread> pool;
        for (int t = 0; t < threads; ++t)
            pool.emplace_back([&, t] {
                for (long i = 0; i < iters; ++i) slots[t].v.fetch_add(1, std::memory_order_relaxed);
            });
    }  // jthreads join here
    for (auto& s : slots) assert(s.v.load() == iters);
}

// ---------------------------------------------------------------- (b) scaling
// Split [0, n) into `threads` contiguous chunks and run chunk(lo, hi) on each.
template <class F>
void parallel_for(int threads, size_t n, F chunk) {
    std::vector<std::jthread> pool;
    for (int t = 0; t < threads; ++t)
        pool.emplace_back([=] { chunk(t, n * t / threads, n * (t + 1) / threads); });
}

// Memory-bound: 12 bytes moved per 2 flops. Vectorized, so DRAM bandwidth is the limit.
void triad(int threads, float* a, const float* b, const float* c, float s, size_t n) {
    parallel_for(threads, n, [=](int, size_t lo, size_t hi) {
        for (size_t i = lo; i < hi; ++i) a[i] = b[i] + s * c[i];
    });
}

// Compute-bound: about 50 flops per element and no memory traffic.
double heavy_sum(int threads, size_t n) {
    std::vector<double> partial(threads);  // each thread writes its own slot once, at the end
    parallel_for(threads, n, [&](int t, size_t lo, size_t hi) {
        double s = 0;
        for (size_t i = lo; i < hi; ++i) {
            double x = double(i & 1023) * 1e-3, y = 0;
            for (int k = 0; k < 16; ++k) y = y * x + std::sqrt(x + k);
            s += y;
        }
        partial[t] = s;
    });
    double s = 0;
    for (double p : partial) s += p;
    return s;
}

int main(int argc, char** argv) {
    const bool check = bench::check_only(argc, argv);
    const int max_t = int(std::thread::hardware_concurrency());

    count<Packed>(4, 1000);
    count<Pad64>(4, 1000);
    count<Pad128>(4, 1000);
    {
        std::vector<float> a(10001), b(10001, 1.0f), c(10001, 2.0f);
        triad(4, a.data(), b.data(), c.data(), 0.5f, a.size());
        for (float x : a) assert(x == 2.0f);
        double h1 = heavy_sum(1, 10000), h4 = heavy_sum(4, 10000);
        assert(std::abs(h1 - h4) <= 1e-9 * std::abs(h1));
    }
    if (check) { std::puts("06_threads: ok"); return 0; }

    static_assert(sizeof(Pad64) == 64 && sizeof(Pad128) == 128);
    const long iters = 20000000;
    for (int t = 1; t <= max_t; ++t) {
        bench::row("false_sharing", "packed", t, bench::best_ns([&] { count<Packed>(t, iters); }, 3) / iters, "ns/increment");
        bench::row("false_sharing", "pad 64 B", t, bench::best_ns([&] { count<Pad64>(t, iters); }, 3) / iters, "ns/increment");
        bench::row("false_sharing", "pad 128 B", t, bench::best_ns([&] { count<Pad128>(t, iters); }, 3) / iters, "ns/increment");
    }

    const size_t n = size_t(1) << 25;  // 3 arrays x 32 M floats = 384 MB: streams from DRAM
    std::vector<float> a(n), b(n, 1.0f), c(n, 2.0f);
    const size_t m = size_t(1) << 22;
    // Three rounds over 1..T threads, keeping the best time per thread count, so one
    // unlucky moment (the VM, the OS) does not land on a single point.
    std::vector<double> tm(max_t + 1, 1e300), tc(max_t + 1, 1e300);
    for (int round = 0; round < 3; ++round)
        for (int t = 1; t <= max_t; ++t) {
            tm[t] = std::min(tm[t], bench::best_ns([&] { triad(t, a.data(), b.data(), c.data(), 0.5f, n); bench::clobber(); }, 5));
            tc[t] = std::min(tc[t], bench::best_ns([&] { bench::keep(heavy_sum(t, m)); }, 5));
        }
    for (int t = 1; t <= max_t; ++t) {
        bench::row("scaling", "memory-bound triad", t, tm[1] / tm[t], "speedup");
        bench::row("scaling", "compute-bound", t, tc[1] / tc[t], "speedup");
        bench::row("bandwidth", "triad", t, 12.0 * n / tm[t], "GB/s");  // bytes per ns = GB/s
    }
}
