"""Figures for the high-performance C++ course.

Run from the repo root, after scripts/run_cpp_perf_bench.sh has written the results:

    .venv/bin/python scripts/make_cpp_perf_figures.py

Every chart reads docs/cpp-perf/results/*.jsonl, so the pictures always show the last
measured run. Charts go to docs/assets/img/cpp-perf/; the two Excalidraw diagrams go to
docs/assets/excalidraw/ (.excalidraw to edit, .png for the site).
"""
import json
from collections import defaultdict
from pathlib import Path

from excalidraw import Diagram
from make_figures import AMBER, BLUE, GRAY, GRAY_L, INK, OUT, PURPLE, RED, TEAL, plt

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "docs" / "cpp-perf" / "results"
DIR = OUT / "cpp-perf"
DIR.mkdir(parents=True, exist_ok=True)
EXC = ROOT / "docs" / "assets" / "excalidraw"
MACHINE = "Apple M2, 4 vCPUs in Docker (arm64 Linux), GCC 14 -O3 -march=native"


def load():
    data = defaultdict(list)
    for f in sorted(RES.glob("*.jsonl")):
        for line in f.read_text().splitlines():
            r = json.loads(line)
            data[r["bench"]].append(r)
    return data


D = load()


def get(bench, variant, x=None):
    for r in D[bench]:
        if r["variant"] == variant and (x is None or r["x"] == x):
            return r["value"]
    raise KeyError((bench, variant, x))


def save(fig, name):
    fig.text(0.99, 0.005, "measured: " + MACHINE, ha="right", va="bottom", fontsize=7.5, color=GRAY)
    fig.savefig(DIR / name, dpi=110, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote cpp-perf/" + name)


def bars(ax, labels, values, colors, unit, title, fmt="{:.2f}", log=False, notes=None):
    y = range(len(labels))
    ax.barh(list(y), values, color=colors, height=0.6)
    ax.set_yticks(list(y), labels)
    ax.invert_yaxis()
    if log:
        ax.set_xscale("log")
    top = max(values)
    for i, v in enumerate(values):
        text = notes[i] if notes and notes[i] else fmt.format(v) + " " + unit
        ax.text(v * (1.08 if log else 1) + (0 if log else top * 0.02), i, text, va="center", fontsize=9.5,
                color=RED if notes and notes[i] else INK)
    ax.set_xlim(right=top * (6 if log else 1.45))
    ax.set_title(title, fontsize=11.5, loc="left", weight="bold")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(axis="x", labelsize=8.5)


def ratio(a, b):
    return f"{a / b:.1f}x"


# ---------------------------------------------------------------- 1. measuring

def measure():
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 3.0))
    unused, kept = get("dead_code", "result unused"), get("dead_code", "result kept")
    bars(a, ["result unused", "result kept\n(bench::keep)"], [max(unused, 1e-4), kept], [RED, TEAL], "ns/elem",
         "Trap 1: the compiler deletes unused work", notes=["0 ns: the loop was deleted, not fast", None])
    first = [r["value"] for r in D["first_touch"] if r["variant"] == "first pass"]
    second = [r["value"] for r in D["first_touch"] if r["variant"] == "second pass"]
    f, s = min(first), min(second)
    bars(b, ["first write to\nnew memory", "second write,\nsame memory"], [f, s], [RED, TEAL], "ns/elem",
         f"Trap 2: page faults on first touch ({ratio(f, s)})")
    fig.tight_layout()
    save(fig, "measure-traps.png")


# ---------------------------------------------------------------- 2. caches

def latency():
    rows = D["latency"]
    xs = [r["x"] for r in rows]
    ys = [r["value"] for r in rows]
    fig, ax = plt.subplots(figsize=(11, 4.4))
    ax.plot(xs, ys, "-o", color=BLUE, lw=2, ms=5)
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ticks = [4 << 10, 64 << 10, 1 << 20, 16 << 20, 256 << 20]
    ax.set_xticks(ticks, ["4 KB", "64 KB", "1 MB", "16 MB", "256 MB"])
    ax.set_yticks([1, 3, 10, 30, 100], ["1", "3", "10", "30", "100"])
    ax.set_xlabel("working set (bytes touched in random order)")
    ax.set_ylabel("ns per dependent load")
    ax.set_title("The memory ladder: same load instruction, ~100x apart", fontsize=12.5, loc="left", weight="bold")
    def band(lo, hi, label, color):
        ax.axvspan(lo, hi, color=color, alpha=0.10)
        ax.text((lo * hi) ** 0.5, 220, label, ha="center", fontsize=9.5, color=color, weight="bold")
    band(4 << 10, 128 << 10, "L1 (P-core 128 KB)", TEAL)
    band(128 << 10, 12 << 20, "L2 (shared, 16 MB)", BLUE)
    band(12 << 20, 40 << 20, "SLC", PURPLE)
    band(40 << 20, 256 << 20, "DRAM", RED)
    ax.set_ylim(0.8, 400)
    l1 = get("latency", "dependent load", 16384)
    dram = rows[-1]["value"]
    ax.annotate(f"{l1:.1f} ns", (16384, l1), (16384, l1 * 2.5), fontsize=9.5, arrowprops=dict(arrowstyle="-", color=GRAY))
    ax.annotate(f"{dram:.0f} ns", (256 << 20, dram), (100 << 20, dram / 3), fontsize=9.5, arrowprops=dict(arrowstyle="-", color=GRAY))
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    save(fig, "latency-ladder.png")


def layout():
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 3.0))
    r, c = get("traversal", "row order"), get("traversal", "column order")
    bars(a, ["row order\n(walks memory)", "column order\n(jumps 16 KB)"], [r, c], [TEAL, RED], "ns/elem",
         f"4096 x 4096 floats: traversal order ({ratio(c, r)})")
    ao, so = get("layout", "AoS"), get("layout", "SoA")
    bars(b, ["array of structs\n(uses 8 of 32 B)", "struct of arrays\n(uses every byte)"], [ao, so], [RED, TEAL],
         "ns", f"x += vx*dt over 4 M particles ({ratio(ao, so)})")
    fig.tight_layout()
    save(fig, "layout.png")


# ---------------------------------------------------------------- 3. SIMD

def simd():
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 3.4), gridspec_kw={"width_ratios": [1, 1.2]})
    s, v = get("saxpy", "scalar"), get("saxpy", "auto-vectorized")
    bars(a, ["scalar\n(vectorizer off)", "auto-vectorized"], [s, v], [GRAY, TEAL], "ns/elem",
         f"saxpy, data in L1 ({ratio(s, v)})")
    names = ["1 accumulator", "omp simd", "8 accumulators", "vector extension"]
    vals = [get("reduction", n) for n in names]
    bars(b, ["1 accumulator\n(as written)", "#pragma omp simd", "8 accumulators", "vector extension\n(16 sums in flight)"],
         vals, [RED, BLUE, BLUE, TEAL], "ns/elem", f"float sum of 16 K values ({ratio(vals[0], vals[-1])})")
    fig.tight_layout()
    save(fig, "simd.png")


# ---------------------------------------------------------------- 4. allocation

def allocation():
    fig, axes = plt.subplots(2, 2, figsize=(12, 5.2))
    cases = [
        ("move", "copy 1 KB string", "move 1 KB string", "copy", "std::move", "ns/elem", "push 1 KB strings", "{:.0f}"),
        ("arena", "new per node", "monotonic arena", "new per node", "pmr arena", "ns/elem", "build + sum a 1 M-node list", "{:.1f}"),
        ("reserve", "push_back, no reserve", "reserve first", "grow as you go", "reserve(n)", "ns/elem", "push_back 1 M ints", "{:.2f}"),
        ("scratch", "allocate per call", "reuse buffer", "vector per call", "reused buffer", "ns/call", "256-float scratch, 100 K calls", "{:.0f}"),
    ]
    for ax, (bench, v1, v2, l1, l2, unit, title, fmt) in zip(axes.flat, cases):
        x1, x2 = get(bench, v1), get(bench, v2)
        bars(ax, [l1, l2], [x1, x2], [RED, TEAL], unit, f"{title} ({ratio(x1, x2)})", fmt=fmt)
    fig.suptitle("Allocation and copies: big wins only where the allocation is the work", x=0.01, ha="left",
                 fontsize=12.5, weight="bold")
    fig.tight_layout()
    save(fig, "allocation.png")


# ---------------------------------------------------------------- 5. branches

def branches():
    fig, ax = plt.subplots(figsize=(11, 3.6))
    variants = [("branch", "if (x >= 128) s += x;"), ("branchless", "s += mask & x;"), ("vectorized", "compiler at -O3")]
    w = 0.38
    for i, (v, label) in enumerate(variants):
        u, s = get("branches", v, 0), get("branches", v, 1)
        ax.bar(i - w / 2, u, w, color=RED if v == "branch" else TEAL)
        ax.bar(i + w / 2, s, w, color=GRAY)
        ax.text(i - w / 2, u + 0.05, f"{u:.2f}", ha="center", fontsize=9.5)
        ax.text(i + w / 2, s + 0.05, f"{s:.2f}", ha="center", fontsize=9.5)
    ax.set_xticks(range(3), [f"{v}\n{label}" for v, label in variants], fontsize=9.5)
    ax.set_ylabel("ns per element")
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=RED), plt.Rectangle((0, 0), 1, 1, color=GRAY)],
              labels=["random data (unpredictable)", "same data, sorted (predictable)"], frameon=False, fontsize=9.5)
    u, s = get("branches", "branch", 0), get("branches", "branch", 1)
    ax.set_title(f"Sum the bytes >= 128: a mispredicted branch costs {ratio(u, s)}; no branch, no cost",
                 fontsize=12, loc="left", weight="bold")
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    fig.tight_layout()
    save(fig, "branches.png")


# ---------------------------------------------------------------- 6. threads

def threads():
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 3.9))
    for v, c, m in [("packed", RED, "o"), ("pad 64 B", TEAL, "s"), ("pad 128 B", BLUE, "^")]:
        pts = [(r["x"], r["value"]) for r in D["false_sharing"] if r["variant"] == v]
        a.plot(*zip(*pts), marker=m, color=c, lw=2, label={"packed": "counters packed together"}.get(v, f"each counter {v}"))
    a.set_xlabel("threads")
    a.set_ylabel("ns per atomic increment")
    a.set_xticks([1, 2, 3, 4])
    a.legend(frameon=False, fontsize=9)
    a.set_title("False sharing: own counters, shared cache line", fontsize=11.5, loc="left", weight="bold")
    for v, c, m in [("compute-bound", TEAL, "o"), ("memory-bound triad", RED, "s")]:
        pts = [(r["x"], r["value"]) for r in D["scaling"] if r["variant"] == v]
        b.plot(*zip(*pts), marker=m, color=c, lw=2, label=v)
    b.plot([1, 4], [1, 4], "--", color=GRAY, lw=1, label="perfect scaling")
    bw = max(r["value"] for r in D["bandwidth"])
    b.text(2.4, 1.25, f"one core already pulls ~{get('bandwidth', 'triad', 1):.0f} GB/s;\nthe best with more threads is {bw:.0f} GB/s",
           fontsize=9, color=RED)
    b.set_xlabel("threads")
    b.set_ylabel("speedup over 1 thread")
    b.set_xticks([1, 2, 3, 4])
    b.legend(frameon=False, fontsize=9, loc="upper left")
    b.set_title("More threads help only if memory is not the limit", fontsize=11.5, loc="left", weight="bold")
    for ax in (a, b):
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    fig.tight_layout()
    save(fig, "threads.png")


# ---------------------------------------------------------------- 7. abstractions

def abstractions():
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 3.2), gridspec_kw={"width_ratios": [1.25, 1]})
    names = ["virtual (heap objects)", "std::variant", "one array per type"]
    vals = [get("dispatch", n) for n in names]
    bars(a, ["virtual call,\nheap object each", "std::variant\n+ std::visit", "one array per type,\nno dispatch"],
         vals, [RED, AMBER, TEAL], "ns", f"area of 1 M mixed shapes ({ratio(vals[0], vals[-1])})")
    f, t = get("callback", "std::function"), get("callback", "template parameter")
    bars(b, ["std::function", "template parameter"], [f, t], [RED, TEAL], "ns/elem",
         f"out[i] = f(x[i]) ({ratio(f, t)})")
    fig.tight_layout()
    save(fig, "abstractions.png")


# ---------------------------------------------------------------- 8. matmul

def matmul():
    fig, ax = plt.subplots(figsize=(12, 4.6))
    versions = ["1 naive ijk", "2 loop order ikj", "3 register block", "4 + k tiles", "5 + threads"]
    sizes = [256, 512, 1024, 2048]
    colors = [GRAY, BLUE, AMBER, PURPLE, TEAL]
    w = 0.16
    for vi, v in enumerate(versions):
        for si, n in enumerate(sizes):
            try:
                g = get("matmul", v, n)
            except KeyError:
                ax.text(si + (vi - 2) * w, 1.1, "skipped", rotation=90, ha="center", fontsize=7.5, color=GRAY)
                continue
            ax.bar(si + (vi - 2) * w, g, w, color=colors[vi], label=v if si == 0 else None)
            ax.text(si + (vi - 2) * w, g * 1.06, f"{g:.0f}", ha="center", fontsize=8)
    ax.set_yscale("log")
    ax.set_xticks(range(len(sizes)), [f"n = {n}" for n in sizes])
    ax.set_ylabel("GFLOP/s (log scale)")
    ax.legend(frameon=False, fontsize=9, ncol=5, loc="upper center", bbox_to_anchor=(0.5, 1.02))
    ax.set_ylim(1, 600)
    lo, hi = get("matmul", "1 naive ijk", 1024), get("matmul", "5 + threads", 1024)
    ax.set_title(f"C = A x B in float: same 2n\u00b3 flops, {hi / lo:.0f}x apart at n = 1024", fontsize=12.5,
                 loc="left", weight="bold", pad=24)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    fig.tight_layout()
    save(fig, "matmul.png")


# ---------------------------------------------------------------- Excalidraw diagrams

def perf_loop():
    d = Diagram("cpp-perf-loop", 1300, 640, title="The performance loop: measure, find the limit, fix that one thing")
    m = d.box(40, 120, 230, 110, "1. measure\nbest of N, -O3,\nkeep() results", "blue", size=17)
    p = d.box(350, 120, 230, 110, "2. profile\nperf / -fopt-info\nwhere is the time?", "violet", size=17)
    q = d.diamond(660, 95, 260, 160, "what limits\nthe hot loop?", "yellow", size=17)
    fix = d.box(1010, 120, 250, 110, "3. fix that limit,\nkeep the answer\n(assert vs reference)", "green", size=17)
    d.arrow(m, p)
    d.arrow(p, q)
    d.arrow(q, fix)
    d.arrow(fix, m, label="4. re-measure", via=[(1135, 290), (155, 290)])
    limits = [
        ("memory latency\nrandom access", "layout: SoA,\ncontiguous, page 2", "red"),
        ("memory bandwidth\nstreaming", "touch fewer bytes,\nblock for cache, p. 2, 8", "orange"),
        ("one op at a time\nadd chains", "SIMD, more\naccumulators, p. 3", "blue"),
        ("malloc / copies", "reserve, move,\narenas, page 4", "gray"),
        ("mispredicted\nbranches", "sort, branchless,\nvectorize, page 5", "violet"),
        ("one core used", "threads, no false\nsharing, page 6", "green"),
    ]
    for i, (sym, fx, col) in enumerate(limits):
        x = 40 + i * 205
        top = d.box(x, 350, 185, 75, sym, col, size=14)
        bot = d.box(x, 470, 185, 85, fx, "white", size=14)
        d.arrow(top, bot)
    d.text(40, 580, "Fix only what the measurement points at. A 10x win on 2% of the run time is a 2% win.", size=16)
    d.save(EXC)


def matmul_blocking():
    d = Diagram("cpp-matmul-blocking", 1300, 660, title="Register blocking: a 4 x 32 block of C stays in registers for a whole run of k")
    d.frame(30, 90, 380, 400, "A (n x n)", "gray")
    arow = d.box(60, 200, 320, 60, "4 rows of A\none float per row per k", "blue", size=15)
    d.frame(460, 90, 380, 400, "B (n x n)", "gray")
    strip = d.box(640, 130, 120, 330, "strip of\n32 columns\n\nrow k:\n32 floats\n= 8 NEON\nvectors", "yellow", size=15)
    d.frame(890, 90, 380, 400, "C (n x n)", "gray")
    acc = d.box(1060, 200, 180, 60, "4 x 32 block\nin registers", "green", size=15)
    d.arrow(arow, acc, label="A[r][k]: reused 32x", via=[(220, 60), (1150, 60)])
    d.arrow(strip, acc, label="B[k][:]: reused 4x")
    d.text(905, 290, "for k in tile:\n  for r in 0..3:\n    acc[r][:] += A[r][k] * B[k][:]", size=14)
    d.text(905, 380, "loaded once, stored once:\nno C traffic inside the k loop", size=14, color="#2f9e44")
    d.text(40, 515, "Step 2 (ikj) loads and stores each C element once per k: 2 n^3 memory operations on C.\n"
                    "Step 3 keeps a block of C in registers: each A value is reused 32 times, each B row 4 times.\n"
                    "Step 4 cuts k into tiles of 256 so the B strip (256 x 32 floats = 32 KB) stays in L1 at large n.\n"
                    "GPU version: the block lives in each thread's registers, and the tiles of A and B in shared memory.",
           size=15)
    d.save(EXC)


if __name__ == "__main__":
    measure()
    latency()
    layout()
    simd()
    allocation()
    branches()
    threads()
    abstractions()
    matmul()
    perf_loop()
    matmul_blocking()
