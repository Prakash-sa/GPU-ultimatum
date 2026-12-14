// 7. What abstractions cost.
//   (a) the same "area of a shape" loop four ways: virtual, std::variant, sorted by type, templates
//   (b) a callback passed as std::function vs as a template parameter (a map: out[i] = f(x[i]))
#include <cassert>
#include <cmath>
#include <functional>
#include <memory>
#include <random>
#include <variant>
#include <vector>

#include "bench.h"

// ---------------------------------------------------------------- (a) virtual
struct Shape {
    virtual ~Shape() = default;
    virtual float area() const = 0;
};
struct Circle : Shape { float r; explicit Circle(float r) : r(r) {} float area() const override { return 3.14159f * r * r; } };
struct Square : Shape { float s; explicit Square(float s) : s(s) {} float area() const override { return s * s; } };

double total_virtual(const std::vector<std::unique_ptr<Shape>>& v) {
    double t = 0;
    for (auto& p : v) t += p->area();  // load vtable, indirect call, object on its own heap block
    return t;
}

// ---------------------------------------------------------------- (a) variant
struct C { float r; };
struct S { float s; };
using AnyShape = std::variant<C, S>;  // stored inline in the vector, no heap, no vtable

float area(const C& c) { return 3.14159f * c.r * c.r; }
float area(const S& s) { return s.s * s.s; }

double total_variant(const std::vector<AnyShape>& v) {
    double t = 0;
    for (auto& x : v) t += std::visit([](auto& s) { return area(s); }, x);  // a switch on the tag
    return t;
}

// ---------------------------------------------------------------- (a) one array per type
double total_split(const std::vector<C>& cs, const std::vector<S>& ss) {
    double t = 0;
    for (auto& c : cs) t += area(c);  // no dispatch at all; inlined and vectorizable
    for (auto& s : ss) t += area(s);
    return t;
}

// ---------------------------------------------------------------- (b) callbacks
// out[i] = f(x[i]). Through std::function every element is an opaque indirect call.
void map_function(const std::vector<float>& x, std::vector<float>& out, const std::function<float(float)>& f) {
    for (size_t i = 0; i < x.size(); ++i) out[i] = f(x[i]);
}

// As a template parameter f's body is known, gets inlined, and the loop vectorizes.
template <class F>
void map_template(const std::vector<float>& x, std::vector<float>& out, F f) {
    for (size_t i = 0; i < x.size(); ++i) out[i] = f(x[i]);
}

int main(int argc, char** argv) {
    const bool check = bench::check_only(argc, argv);
    const size_t n = check ? 1000 : 1000000;

    std::mt19937 rng(7);
    std::bernoulli_distribution coin(0.5);
    std::vector<std::unique_ptr<Shape>> vv;
    std::vector<AnyShape> va;
    std::vector<C> cs;
    std::vector<S> ss;
    for (size_t i = 0; i < n; ++i) {
        float k = 0.5f + float(i % 4);  // small values: every partial sum is exact in float
        if (coin(rng)) { vv.push_back(std::make_unique<Circle>(k)); va.push_back(C{k}); cs.push_back(C{k}); }
        else { vv.push_back(std::make_unique<Square>(k)); va.push_back(S{k}); ss.push_back(S{k}); }
    }
    double tv = total_virtual(vv), ta = total_variant(va), tsplit = total_split(cs, ss);
    assert(tv == ta);                                             // same order, same sum
    assert(std::abs(tsplit - tv) <= 1e-9 * tv);  // other order of adds: rounding differs slightly

    std::vector<float> xs(n, 0.5f);
    auto f = [](float x) { return 2.0f * x + 1.0f; };
    std::vector<float> o1(n), o2(n);
    map_function(xs, o1, f);
    map_template(xs, o2, f);
    assert(o1 == o2);
    if (check) { std::puts("07_abstractions: ok"); return 0; }

    auto per = [&](double ns) { return ns / double(n); };
    bench::row("dispatch", "virtual (heap objects)", double(n), per(bench::best_ns([&] { bench::keep(total_virtual(vv)); })), "ns/elem");
    bench::row("dispatch", "std::variant", double(n), per(bench::best_ns([&] { bench::keep(total_variant(va)); })), "ns/elem");
    bench::row("dispatch", "one array per type", double(n), per(bench::best_ns([&] { bench::keep(total_split(cs, ss)); })), "ns/elem");
    bench::row("callback", "std::function", double(n), per(bench::best_ns([&] { map_function(xs, o1, f); bench::clobber(); })), "ns/elem");
    bench::row("callback", "template parameter", double(n), per(bench::best_ns([&] { map_template(xs, o2, f); bench::clobber(); })), "ns/elem");
}
