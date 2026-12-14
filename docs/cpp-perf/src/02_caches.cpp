// 2. Caches and data layout.
//   (a) latency of a dependent load as the working set grows (pointer chasing)
//   (b) row-order vs column-order traversal of a row-major matrix
//   (c) array of structs (AoS) vs struct of arrays (SoA)
#include <cassert>
#include <cstdint>
#include <numeric>
#include <random>
#include <vector>

#include "bench.h"

// ---------------------------------------------------------------- (a) pointer chase
// next[i] holds the index to visit after i. Sattolo's shuffle makes one cycle through every
// element in random order, so the prefetcher cannot guess the next address.
std::vector<uint32_t> random_cycle(size_t n, std::mt19937& rng) {
    std::vector<uint32_t> next(n);
    std::iota(next.begin(), next.end(), 0u);
    for (size_t i = n - 1; i > 0; --i) {
        std::uniform_int_distribution<size_t> pick(0, i - 1);
        std::swap(next[i], next[pick(rng)]);
    }
    return next;
}

uint32_t chase(const std::vector<uint32_t>& next, size_t steps) {
    uint32_t i = 0;
    for (size_t s = 0; s < steps; ++s) i = next[i];  // each load needs the previous one
    return i;
}

// ---------------------------------------------------------------- (b) traversal order
float sum_rows(const std::vector<float>& m, size_t n) {  // walks memory in order
    float s = 0;
    for (size_t r = 0; r < n; ++r)
        for (size_t c = 0; c < n; ++c) s += m[r * n + c];
    return s;
}

float sum_cols(const std::vector<float>& m, size_t n) {  // jumps n*4 bytes per step
    float s = 0;
    for (size_t c = 0; c < n; ++c)
        for (size_t r = 0; r < n; ++r) s += m[r * n + c];
    return s;
}

// ---------------------------------------------------------------- (c) AoS vs SoA
struct Particle { float x, y, z, vx, vy, vz, mass, charge; };  // 32 bytes

void step_aos(std::vector<Particle>& p, float dt) {
    for (auto& q : p) q.x += q.vx * dt;  // uses 8 of every 32 bytes loaded
}

struct Particles { std::vector<float> x, y, z, vx, vy, vz, mass, charge; };

void step_soa(Particles& p, float dt) {
    const size_t n = p.x.size();
    float* x = p.x.data();
    const float* vx = p.vx.data();
    for (size_t i = 0; i < n; ++i) x[i] += vx[i] * dt;  // every byte loaded is used
}

int main(int argc, char** argv) {
    const bool check = bench::check_only(argc, argv);
    std::mt19937 rng(42);

    // (a)
    {
        auto next = random_cycle(1000, rng);
        std::vector<bool> seen(1000);
        uint32_t i = 0;
        for (int s = 0; s < 1000; ++s) { assert(!seen[i]); seen[i] = true; i = next[i]; }
        assert(i == 0);  // one cycle through all 1000
    }
    // (b)
    {
        size_t n = 64;
        std::vector<float> m(n * n, 1.0f);
        assert(sum_rows(m, n) == float(n * n) && sum_cols(m, n) == float(n * n));
    }
    // (c)
    {
        size_t n = 100;
        std::vector<Particle> a(n);
        Particles s;
        for (auto* v : {&s.x, &s.y, &s.z, &s.vx, &s.vy, &s.vz, &s.mass, &s.charge}) v->resize(n);
        for (size_t i = 0; i < n; ++i) { a[i].x = s.x[i] = float(i); a[i].vx = s.vx[i] = 2.0f; }
        step_aos(a, 0.5f);
        step_soa(s, 0.5f);
        for (size_t i = 0; i < n; ++i) assert(a[i].x == s.x[i] && s.x[i] == float(i) + 1.0f);
    }
    if (check) { std::puts("02_caches: ok"); return 0; }

    // (a) 4 KB .. 256 MB working sets
    for (size_t bytes = 4096; bytes <= (size_t(256) << 20); bytes *= 2) {
        auto next = random_cycle(bytes / sizeof(uint32_t), rng);
        const size_t steps = size_t(1) << 22;
        double ns = bench::best_ns([&] { bench::keep(chase(next, steps)); }, 3);
        bench::row("latency", "dependent load", double(bytes), ns / steps, "ns/load");
    }
    // (b) 4096 x 4096 floats = 64 MB
    {
        size_t n = 4096;
        std::vector<float> m(n * n, 1.0f);
        double r = bench::best_ns([&] { bench::keep(sum_rows(m, n)); }, 3);
        double c = bench::best_ns([&] { bench::keep(sum_cols(m, n)); }, 3);
        bench::row("traversal", "row order", double(n), r / double(n * n), "ns/elem");
        bench::row("traversal", "column order", double(n), c / double(n * n), "ns/elem");
    }
    // (c) 4 M particles: AoS is 128 MB, SoA touches 2 x 16 MB
    {
        size_t n = size_t(1) << 22;
        std::vector<Particle> a(n, Particle{1, 0, 0, 1, 0, 0, 1, 0});
        Particles s;
        for (auto* v : {&s.x, &s.y, &s.z, &s.vx, &s.vy, &s.vz, &s.mass, &s.charge}) v->assign(n, 1.0f);
        double ta = bench::best_ns([&] { step_aos(a, 1e-3f); bench::clobber(); });
        double ts = bench::best_ns([&] { step_soa(s, 1e-3f); bench::clobber(); });
        bench::row("layout", "AoS", double(n), ta / double(n), "ns/particle");
        bench::row("layout", "SoA", double(n), ts / double(n), "ns/particle");
    }
}
