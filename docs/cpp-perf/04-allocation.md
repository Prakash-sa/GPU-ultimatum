# 4. Allocation and copies

Full program: [04_allocation.cpp](https://github.com/Prakash-sa/GPU-ultimatum/blob/main/docs/cpp-perf/src/04_allocation.cpp)

`malloc`/`new` and deep copies are not free, but modern allocators are fast. The
measurements show where they matter and where they don't.

![Allocation results](../assets/img/cpp-perf/allocation.png)

## Copying vs moving: 36×

```cpp
for (auto& s : src) out.push_back(s);              // allocate 1 KB + memcpy, per string
for (auto& s : src) out.push_back(std::move(s));   // copy 3 pointers; src is left empty
```

A move steals the heap buffer instead of duplicating it. The win grows with object size.

- Return local objects by value; the compiler elides the copy or moves.
- Take *sink* parameters (ones you will store) by value and `std::move` them into place.
  Take read-only parameters by `const&`, or `std::string_view` / `std::span`.
- Mark move constructors `noexcept`. Otherwise `std::vector` copies elements, not moves
  them, when it grows.

## The cases that gained only 1.2–1.4×

| Case | Slow | Fast | Gain | Why so small |
|---|---|---|---|---|
| 1 M-node `std::list`: one `new` per node vs `std::pmr::monotonic_buffer_resource` | 16.2 | 11.8 ns/elem | 1.4× | glibc's allocator is quick for same-size blocks |
| `push_back` 1 M ints vs `reserve(n)` first | 0.54 | 0.41 ns/elem | 1.3× | doubling makes only ~20 reallocations |
| 256-float scratch vector per call vs a reused buffer | 270 | 226 ns/call | 1.2× | the 256 dependent adds cost more than the malloc |

From the scratch-buffer case: one malloc plus free of 1 KB costs about 45 ns here. It matters when
the work per call is comparable: small objects, short functions, millions of calls. It doesn't
matter in a function that does microseconds of work.

```cpp
std::pmr::monotonic_buffer_resource arena;          // bump-pointer allocation
std::pmr::list<int> l(&arena);                      // nodes packed together
// ... use l ...
// the arena frees everything at once when it goes out of scope
```

Arenas also help when many threads allocate at once (the allocator's locks and caches
become the bottleneck), and they keep related objects close in memory.

## Checklist

- `reserve` when you know the size. It is cheap and also prevents iterator invalidation.
- Hoist allocations out of hot loops; pass scratch buffers in, or keep them as members.
- Use `std::string_view` / `std::span` instead of building temporary strings and vectors.
- Prefer `emplace_back(args...)` to constructing a temporary and copying it.
- For many small objects with the same lifetime, use an arena (`std::pmr`, or a hand-written pool).
- Measure with your real allocator: jemalloc, tcmalloc and mimalloc behave differently from glibc.

**On the GPU:** `cudaMalloc` is far more expensive (it can synchronize the device). Allocate
once and reuse, which is why PyTorch has a caching allocator. See [streams](../notes/04-streams.md).
