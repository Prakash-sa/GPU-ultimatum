# 7. What abstractions cost

Full program: [07_abstractions.cpp](https://github.com/Prakash-sa/GPU-ultimatum/blob/main/docs/cpp-perf/src/07_abstractions.cpp)

"Zero-cost abstraction" means the compiler can see through it. When it can't, because the
call is indirect or the object is behind a pointer, you pay for the call *and* lose the
optimizations that inlining would have enabled.

![Abstraction results](../assets/img/cpp-perf/abstractions.png)

## Three ways to store mixed shapes

```cpp
std::vector<std::unique_ptr<Shape>> v;     // virtual: 4.64 ns per shape
for (auto& p : v) t += p->area();          // load object pointer, load vtable, indirect call

std::vector<std::variant<C, S>> v;         // variant: 3.29 ns
for (auto& x : v) t += std::visit([](auto& s) { return area(s); }, x);   // a switch on the tag

std::vector<C> cs;  std::vector<S> ss;     // one array per type: 0.90 ns
for (auto& c : cs) t += area(c);           // no dispatch: inlined
```

The shapes are in random order, so the virtual and variant versions also suffer branch
mispredictions on the type. The virtual version also reads a separate heap object per shape.
Grouping by type removes both. (0.9 ns is the latency of the `double` add chain: the same
limit as on [page 3](03-simd.md).)

## A callback as `std::function` vs a template parameter

```cpp
void map_function(const vector<float>& x, vector<float>& out, const std::function<float(float)>& f);
template <class F> void map_template(const vector<float>& x, vector<float>& out, F f);
// both: for (i) out[i] = f(x[i]);
```

The template version was **8.8×** faster. The call itself costs only a few cycles; the real
loss is that an opaque call stops vectorization. With `F` known, the lambda is inlined and
the loop becomes NEON code.

## Rules of thumb

- Virtual functions are fine at coarse grain: one call per request, per file, per kernel
  launch. Avoid them per element in a hot loop.
- For a closed set of types, `std::variant` keeps objects inline (no heap) and is faster.
  Sorting or splitting by type is faster still.
- Pass callables to hot code as template parameters (or `auto` parameters). Keep
  `std::function` for storing callbacks, not for calling them in loops.
- `constexpr` tables and `if constexpr` move work to compile time ([C++ part 8](../cpp/08-special.md)).
- Compiler flags that let the compiler see across files: `-flto` (link-time optimization);
  `-fprofile-generate`, then `-fprofile-use` (profile-guided optimization, which lays out
  code by real branch frequencies). These were not measured here.

**On the GPU:** virtual functions are legal in device code but slow and rarely used. CUDA
libraries (CUB, CUTLASS) are built from templates, so every functor is inlined into the
kernel. See [polymorphism in the C++ course](../cpp/06-polymorphism.md).
