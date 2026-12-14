// 4. Allocation and copies.
//   (a) push_back with and without reserve
//   (b) a scratch buffer allocated on every call vs reused
//   (c) one heap node per element vs an arena (std::pmr)
//   (d) copying vs moving strings into a container
#include <cassert>
#include <list>
#include <memory_resource>
#include <numeric>
#include <string>
#include <vector>

#include "bench.h"

// ---------------------------------------------------------------- (a)
std::vector<int> fill_grow(size_t n) {
    std::vector<int> v;  // capacity grows 1, 2, 4, 8 ...: about log2(n) reallocations and copies
    for (size_t i = 0; i < n; ++i) v.push_back(int(i));
    return v;
}

std::vector<int> fill_reserved(size_t n) {
    std::vector<int> v;
    v.reserve(n);  // one allocation
    for (size_t i = 0; i < n; ++i) v.push_back(int(i));
    return v;
}

// ---------------------------------------------------------------- (b)
// A small function called in a hot loop that needs 256 floats of scratch space.
float smooth_alloc(const float* in) {
    std::vector<float> tmp(256);  // malloc + free on every call
    for (int i = 0; i < 256; ++i) tmp[i] = 0.5f * in[i];
    return std::accumulate(tmp.begin(), tmp.end(), 0.0f);
}

float smooth_reuse(const float* in, std::vector<float>& tmp) {  // caller owns the buffer
    tmp.resize(256);
    for (int i = 0; i < 256; ++i) tmp[i] = 0.5f * in[i];
    return std::accumulate(tmp.begin(), tmp.end(), 0.0f);
}

// ---------------------------------------------------------------- (c)
long list_heap(size_t n) {
    std::list<int> l;  // n separate new/delete calls, nodes scattered in memory
    for (size_t i = 0; i < n; ++i) l.push_back(int(i));
    return std::accumulate(l.begin(), l.end(), 0L);
}

long list_arena(size_t n, std::pmr::memory_resource* upstream) {
    std::pmr::monotonic_buffer_resource arena(upstream);  // hands out memory by bumping a pointer
    std::pmr::list<int> l(&arena);                        // nodes are packed together
    for (size_t i = 0; i < n; ++i) l.push_back(int(i));
    return std::accumulate(l.begin(), l.end(), 0L);
}  // arena frees everything at once; individual deallocations are no-ops

// ---------------------------------------------------------------- (d)
void push_copies(std::vector<std::string>& out, std::vector<std::string>& src) {
    for (auto& s : src) out.push_back(s);  // allocate + copy 1 KB each
}

void push_moves(std::vector<std::string>& out, std::vector<std::string>& src) {
    for (auto& s : src) out.push_back(std::move(s));  // steal the pointer; src is left empty
}

int main(int argc, char** argv) {
    const bool check = bench::check_only(argc, argv);
    const size_t n = check ? 1000 : 1000000;

    assert(fill_grow(n) == fill_reserved(n));
    std::vector<float> in(256, 2.0f), tmp;
    assert(smooth_alloc(in.data()) == 256.0f && smooth_reuse(in.data(), tmp) == 256.0f);
    long expect = long(n) * long(n - 1) / 2;
    assert(list_heap(n) == expect && list_arena(n, std::pmr::get_default_resource()) == expect);
    {
        std::vector<std::string> a(10, std::string(1024, 'x')), b = a, out1, out2;
        push_copies(out1, a);
        push_moves(out2, b);
        assert(out1 == out2 && a[0].size() == 1024 && b[0].empty());
    }
    if (check) { std::puts("04_allocation: ok"); return 0; }

    double g = bench::best_ns([&] { bench::keep(fill_grow(n).data()); });
    double r = bench::best_ns([&] { bench::keep(fill_reserved(n).data()); });
    bench::row("reserve", "push_back, no reserve", double(n), g / n, "ns/elem");
    bench::row("reserve", "reserve first", double(n), r / n, "ns/elem");

    const int calls = 100000;
    double a = bench::best_ns([&] { for (int i = 0; i < calls; ++i) bench::keep(smooth_alloc(in.data())); });
    double b = bench::best_ns([&] { for (int i = 0; i < calls; ++i) bench::keep(smooth_reuse(in.data(), tmp)); });
    bench::row("scratch", "allocate per call", 256, a / calls, "ns/call");
    bench::row("scratch", "reuse buffer", 256, b / calls, "ns/call");

    double h = bench::best_ns([&] { bench::keep(list_heap(n)); });
    double ar = bench::best_ns([&] { bench::keep(list_arena(n, std::pmr::new_delete_resource())); });
    bench::row("arena", "new per node", double(n), h / n, "ns/elem");
    bench::row("arena", "monotonic arena", double(n), ar / n, "ns/elem");

    const size_t m = 100000;  // 100 K strings of 1 KB = 100 MB
    double tc = 0, tm = 0;
    for (int rep = 0; rep < 3; ++rep) {
        std::vector<std::string> src(m, std::string(1024, 'x')), out;
        out.reserve(m);
        auto t0 = std::chrono::steady_clock::now();
        push_copies(out, src);
        auto t1 = std::chrono::steady_clock::now();
        std::vector<std::string> out2;
        out2.reserve(m);
        auto t2 = std::chrono::steady_clock::now();
        push_moves(out2, src);
        auto t3 = std::chrono::steady_clock::now();
        tc += std::chrono::duration<double, std::nano>(t1 - t0).count();
        tm += std::chrono::duration<double, std::nano>(t3 - t2).count();
        bench::keep(out.data()); bench::keep(out2.data());
    }
    bench::row("move", "copy 1 KB string", 1024, tc / (3.0 * m), "ns/elem");
    bench::row("move", "move 1 KB string", 1024, tm / (3.0 * m), "ns/elem");
}
