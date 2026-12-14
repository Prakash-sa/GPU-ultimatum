# 2. Caches and data layout

Full program: [02_caches.cpp](https://github.com/Prakash-sa/GPU-ultimatum/blob/main/docs/cpp-perf/src/02_caches.cpp)

A load from L1 takes about 1 ns; a load from DRAM takes over 100. Most of high-performance
C++ is arranging data so that the next thing you need is already in a nearby cache.

![Latency vs working set](../assets/img/cpp-perf/latency-ladder.png)

## The memory ladder

Each step of the loop reads `next[i]` to find the next index, in a random single cycle, so
nothing can be prefetched and each load waits for the previous one:

```cpp
for (size_t s = 0; s < steps; ++s) i = next[i];   // pure latency: one load at a time
```

| Working set | Where it fits | ns per load |
|---|---|---|
| up to 128 KB | L1 (an M2 performance core has 128 KB) | 1.2 |
| 256 KB to 8 MB | L2 | 3.6 to 7.9 |
| 16 MB | the edge of L2 (the result here varied from 20 to 80 ns between runs) | — |
| 64 MB and up | DRAM | 140 to 160 |

Hardware prefetchers hide much of this for *sequential* access. They cannot help with
pointer chasing: linked lists, trees, hash tables with chaining, `vector<unique_ptr<T>>`.

![Traversal order and layout](../assets/img/cpp-perf/layout.png)

## Walk memory in the order it is stored

A C++ 2-D array is row-major: `m[r * n + c]`. The two loops below do the same additions:

```cpp
for (r) for (c) s += m[r * n + c];   // next element is 4 bytes away: 16 per cache line
for (c) for (r) s += m[r * n + c];   // next element is 16 KB away: one line per element
```

Column order was **4.9×** slower. Row order is not even limited by memory here: 0.9 ns per
element is the latency of one float add, because each add waits for the previous one.
[Page 3](03-simd.md) removes that limit too.

## Store what the hot loop reads together

```cpp
struct Particle { float x, y, z, vx, vy, vz, mass, charge; };   // AoS: 32 bytes each
for (auto& q : p) q.x += q.vx * dt;                              // uses 8 of every 32 bytes loaded

struct Particles { std::vector<float> x, y, z, vx, vy, vz, mass, charge; };   // SoA
for (size_t i = 0; i < n; ++i) x[i] += vx[i] * dt;               // every byte loaded is used
```

The struct-of-arrays version was **4.7×** faster: it moves a quarter of the bytes, and
contiguous floats vectorize. Use SoA when hot loops touch a few fields of many objects;
keep AoS when code usually needs a whole object at once.

## Checklist

- Prefer `std::vector<T>` (contiguous) over `std::list`, `std::map` and
  `vector<unique_ptr<T>>` in hot paths. `std::unordered_map` chases a pointer per
  lookup; open-addressing tables (`absl::flat_hash_map`, `boost::unordered_flat_map`) do not.
- Keep the working set of the inner loop small enough for L1/L2. Block (tile) loops when it
  is not: [page 8](08-matmul.md).
- Order struct fields from largest to smallest to avoid padding. Move rarely used fields out
  of hot structs ("hot/cold splitting").

**On the GPU:** the same rule becomes *coalescing*: neighbouring threads should read
neighbouring addresses. SoA wins on the GPU for the same reason. See the
[memory hierarchy](../notes/02-memory-hierarchy.md).
