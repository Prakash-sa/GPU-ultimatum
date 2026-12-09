"""Stream-K and its alternatives as schedules you can count and run.

A GEMM C[M, N] = A[M, K] @ B[K, N] is cut into output tiles of BM x BN.
Each tile needs `ipt = ceil(K / BK)` MAC-loop iterations (one per k-tile).
Total work is `tiles * ipt` iterations. A schedule says which SM runs which
(tile, k_begin, k_end) pieces. Four schedules:

* data-parallel: one tile per CTA, CTAs run in waves of `sms`.
* split-K(s):   each tile is cut into s k-chunks; more, smaller CTAs.
* Stream-K:     `sms` persistent CTAs; the flat (tile, k) iteration space is
                cut into `sms` equal contiguous ranges, ignoring tile edges.
* hybrid:       data-parallel for whole waves, Stream-K for the remainder plus
                one full wave ("two-tile" Stream-K, Osama et al. 2023).

Model assumptions: one CTA per SM at a time, every iteration costs 1, fixup
(reducing partial tiles) costs 0 here: it is counted, not timed.

`execute()` runs any schedule on small integer matrices, writing partial
tiles to a workspace and letting the piece that ends at k = ipt (the tile's
"owner") reduce them, then checks the result against a plain matmul.

Run:  python docs/h100/src/stream_k.py
"""

from __future__ import annotations

import random
from dataclasses import dataclass


def cdiv(a: int, b: int) -> int:
    return -(-a // b)


@dataclass(frozen=True)
class Work:
    tile: int
    k_begin: int  # in k-tile iterations, inclusive
    k_end: int    # exclusive

    @property
    def iters(self) -> int:
        return self.k_end - self.k_begin


@dataclass
class Problem:
    M: int
    N: int
    K: int
    BM: int = 128
    BN: int = 128
    BK: int = 64

    @property
    def tiles_m(self) -> int:
        return cdiv(self.M, self.BM)

    @property
    def tiles_n(self) -> int:
        return cdiv(self.N, self.BN)

    @property
    def tiles(self) -> int:
        return self.tiles_m * self.tiles_n

    @property
    def ipt(self) -> int:
        """Iterations (k-tiles) per output tile."""
        return cdiv(self.K, self.BK)


@dataclass
class Schedule:
    name: str
    per_sm: list[list[Work]]
    tiles: int
    ipt: int

    @property
    def makespan(self) -> int:
        """Time of the busiest SM, in iterations."""
        return max((sum(w.iters for w in ws) for ws in self.per_sm), default=0)

    @property
    def utilization(self) -> float:
        busy = self.tiles * self.ipt
        span = self.makespan * len(self.per_sm)
        return busy / span if span else 0.0

    @property
    def partial_tiles(self) -> int:
        """Tiles computed by more than one piece: each needs a fixup reduction."""
        pieces: dict[int, int] = {}
        for ws in self.per_sm:
            for w in ws:
                pieces[w.tile] = pieces.get(w.tile, 0) + 1
        return sum(1 for n in pieces.values() if n > 1)

    def validate(self) -> None:
        """Every (tile, k) iteration is covered exactly once."""
        seen = [[0] * self.ipt for _ in range(self.tiles)]
        for ws in self.per_sm:
            for w in ws:
                if not (0 <= w.k_begin < w.k_end <= self.ipt):
                    raise ValueError(f"bad k range {w}")
                for k in range(w.k_begin, w.k_end):
                    seen[w.tile][k] += 1
        if any(c != 1 for row in seen for c in row):
            raise ValueError(f"{self.name}: iteration space not covered exactly once")


def _round_robin(units: list[Work], sms: int) -> list[list[Work]]:
    """Hardware-like launch: unit i goes to SM i % sms (waves of `sms`)."""
    per_sm: list[list[Work]] = [[] for _ in range(sms)]
    for i, u in enumerate(units):
        per_sm[i % sms].append(u)
    return per_sm


def data_parallel(p: Problem, sms: int) -> Schedule:
    units = [Work(t, 0, p.ipt) for t in range(p.tiles)]
    return Schedule("data-parallel", _round_robin(units, sms), p.tiles, p.ipt)


def split_k(p: Problem, sms: int, splits: int) -> Schedule:
    splits = max(1, min(splits, p.ipt))
    units = []
    for t in range(p.tiles):
        for s in range(splits):
            kb, ke = s * p.ipt // splits, (s + 1) * p.ipt // splits
            units.append(Work(t, kb, ke))
    return Schedule(f"split-K({splits})", _round_robin(units, sms), p.tiles, p.ipt)


def _stream_k_ranges(first_tile: int, n_tiles: int, ipt: int, ctas: int) -> list[list[Work]]:
    """Cut the flat iteration space of n_tiles tiles into `ctas` equal ranges."""
    total = n_tiles * ipt
    out: list[list[Work]] = []
    for c in range(ctas):
        lo, hi = c * total // ctas, (c + 1) * total // ctas
        ws: list[Work] = []
        it = lo
        while it < hi:
            t, k = divmod(it, ipt)
            end = min(hi, (t + 1) * ipt)
            ws.append(Work(first_tile + t, k, k + (end - it)))
            it = end
        out.append(ws)
    return out


def stream_k(p: Problem, sms: int) -> Schedule:
    ctas = min(sms, p.tiles * p.ipt)
    per_sm = _stream_k_ranges(0, p.tiles, p.ipt, ctas)
    per_sm += [[] for _ in range(sms - ctas)]
    return Schedule("Stream-K", per_sm, p.tiles, p.ipt)


def hybrid(p: Problem, sms: int) -> Schedule:
    """Data-parallel full waves + Stream-K over (remainder + one wave) of tiles."""
    full_waves, rem = divmod(p.tiles, sms)
    if rem == 0:
        s = data_parallel(p, sms)
        s.name = "hybrid (= DP)"
        return s
    if full_waves == 0:
        s = stream_k(p, sms)
        s.name = "hybrid (= SK)"
        return s
    sk_tiles = sms + rem
    dp_tiles = p.tiles - sk_tiles
    per_sm = _stream_k_ranges(dp_tiles, sk_tiles, p.ipt, sms)
    for t in range(dp_tiles):
        per_sm[t % sms].insert(0, Work(t, 0, p.ipt))
    return Schedule("hybrid DP+SK", per_sm, p.tiles, p.ipt)


# ---------------------------------------------------------------- execution


def matmul(A: list[list[int]], B: list[list[int]]) -> list[list[int]]:
    K, N = len(B), len(B[0])
    return [[sum(row[k] * B[k][j] for k in range(K)) for j in range(N)] for row in A]


def execute(p: Problem, s: Schedule, A: list[list[int]], B: list[list[int]]) -> list[list[int]]:
    """Run a schedule: each piece writes a partial tile; the owner reduces them."""
    s.validate()
    workspace: dict[int, list[list[list[int]]]] = {}  # tile -> partial tiles
    owners: dict[int, Work] = {}
    for ws in s.per_sm:
        for w in ws:
            tm, tn = divmod(w.tile, p.tiles_n)
            r0, c0 = tm * p.BM, tn * p.BN
            rows = range(r0, min(r0 + p.BM, p.M))
            cols = range(c0, min(c0 + p.BN, p.N))
            ks = range(w.k_begin * p.BK, min(w.k_end * p.BK, p.K))
            part = [[sum(A[i][k] * B[k][j] for k in ks) for j in cols] for i in rows]
            workspace.setdefault(w.tile, []).append(part)
            if w.k_end == p.ipt:
                owners[w.tile] = w
    C = [[0] * p.N for _ in range(p.M)]
    for t, parts in workspace.items():
        if t not in owners:
            raise ValueError(f"tile {t} has no owner piece")
        tm, tn = divmod(t, p.tiles_n)
        for part in parts:  # the owner's fixup: sum every partial
            for di, row in enumerate(part):
                for dj, v in enumerate(row):
                    C[tm * p.BM + di][tn * p.BN + dj] += v
    return C


def random_matrix(rows: int, cols: int, rng: random.Random) -> list[list[int]]:
    return [[rng.randint(-3, 3) for _ in range(cols)] for _ in range(rows)]


def compare(p: Problem, sms: int) -> list[Schedule]:
    return [data_parallel(p, sms), split_k(p, sms, 2), stream_k(p, sms), hybrid(p, sms)]


def main() -> None:
    sms = 132  # H100 SXM
    shapes = [
        (1536, 1536, 4096),   # 144 tiles: one full wave + 12
        (4096, 4096, 4096),   # 1024 tiles: 7 waves + 100
        (1024, 1024, 16384),  # 64 tiles, long K: under one wave
        (2048, 8448, 1024),   # 1056 tiles = exactly 8 waves
    ]
    print(f"{sms} SMs, 128x128 tiles, BK = 64. Time in k-iterations; fixup not timed.\n")
    for M, N, K in shapes:
        p = Problem(M, N, K)
        print(f"M={M} N={N} K={K}: {p.tiles} tiles x {p.ipt} iters "
              f"= {p.tiles / sms:.2f} waves")
        for s in compare(p, sms):
            print(f"   {s.name:16s} makespan {s.makespan:6d}  util {s.utilization:6.1%}  "
                  f"partial tiles {s.partial_tiles:5d}")
        print()

    rng = random.Random(0)
    p = Problem(M=40, N=24, K=50, BM=16, BN=8, BK=8)
    A, B = random_matrix(p.M, p.K, rng), random_matrix(p.K, p.N, rng)
    ref = matmul(A, B)
    ok = all(execute(p, s, A, B) == ref for s in compare(p, 5))
    print(f"Executed every schedule on a {p.M}x{p.N}x{p.K} problem with 5 SMs: "
          f"{'all match' if ok else 'MISMATCH'} the plain matmul.")


if __name__ == "__main__":
    main()
