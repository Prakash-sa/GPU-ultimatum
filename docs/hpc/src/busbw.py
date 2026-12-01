"""Collective bandwidth helpers: nccl-tests busbw and an alpha-beta time model.

nccl-tests prints two numbers per message size:

    algbw = size / time
    busbw = algbw * factor(op, n)

busbw takes out the extra data a collective has to move, so it can be
compared directly with the link speed. For all-reduce the factor is
2(n-1)/n: a ring sends each byte out and back almost twice.

The time model is the usual alpha-beta (latency-bandwidth) model:

    T = steps * alpha + bytes_on_the_wire_per_rank / beta

It ignores congestion, protocol overhead and compute, so treat the
output as a lower bound for checking measured numbers, not a forecast.

Run:  python docs/hpc/src/busbw.py
"""

from __future__ import annotations

import math

# Correction factors used by nccl-tests (see its PERFORMANCE.md).
_BUSBW_FACTOR = {
    "all_reduce": lambda n: 2 * (n - 1) / n,
    "reduce_scatter": lambda n: (n - 1) / n,
    "all_gather": lambda n: (n - 1) / n,
    "alltoall": lambda n: (n - 1) / n,
    "broadcast": lambda n: 1.0,
    "reduce": lambda n: 1.0,
    "sendrecv": lambda n: 1.0,
}


def busbw_factor(op: str, n: int) -> float:
    """Factor that turns algbw into busbw for `op` on `n` ranks."""
    if n < 1:
        raise ValueError("n must be >= 1")
    try:
        return _BUSBW_FACTOR[op](n)
    except KeyError:
        raise ValueError(f"unknown op {op!r}; one of {sorted(_BUSBW_FACTOR)}") from None


def algbw(size_bytes: float, seconds: float) -> float:
    """Algorithm bandwidth in bytes/s."""
    if seconds <= 0:
        raise ValueError("seconds must be > 0")
    return size_bytes / seconds


def busbw(size_bytes: float, seconds: float, op: str, n: int) -> float:
    """Bus bandwidth in bytes/s, as nccl-tests reports it."""
    return algbw(size_bytes, seconds) * busbw_factor(op, n)


def ring_allreduce_time(size_bytes: float, n: int, alpha: float, beta: float) -> float:
    """Ring all-reduce: reduce-scatter then all-gather, 2(n-1) steps.

    Each step moves size/n bytes per rank, so each rank sends
    2(n-1)/n * size in total. alpha in seconds, beta in bytes/s.
    """
    if n == 1:
        return 0.0
    steps = 2 * (n - 1)
    return steps * alpha + (2 * (n - 1) / n) * size_bytes / beta


def tree_allreduce_time(
    size_bytes: float, n: int, alpha: float, beta: float, chunk_bytes: float = 512 * 1024
) -> float:
    """Pipelined tree all-reduce (reduce up, broadcast down), simplified.

    The message is cut into k chunks that flow through a tree of depth
    d = ceil(log2 n). Each pass costs (d + k - 1) chunk steps:

        T = 2 * (d + k - 1) * (alpha + chunk / beta)

    Small messages: k = 1, so latency grows with log2(n) instead of n and
    the tree wins. Large messages: every chunk pays alpha, so the ring,
    whose step count stays 2(n-1), wins. NCCL picks between them per size.
    """
    if n == 1:
        return 0.0
    d = math.ceil(math.log2(n))
    k = max(1, math.ceil(size_bytes / chunk_bytes))
    return 2 * (d + k - 1) * (alpha + size_bytes / k / beta)


def hierarchical_allreduce_time(
    size_bytes: float,
    gpus_per_node: int,
    nodes: int,
    intra_beta: float,
    inter_beta: float,
    intra_alpha: float = 2e-6,
    inter_alpha: float = 5e-6,
) -> float:
    """Reduce-scatter inside the node, all-reduce across nodes, all-gather inside.

    inter_beta is the network bandwidth available to ONE GPU (one rail).
    Each GPU only sends size/gpus_per_node across the network, which is
    why rail-optimized fabrics give every GPU its own NIC.
    """
    g, m = gpus_per_node, nodes
    intra = 0.0
    if g > 1:
        # reduce-scatter + all-gather inside the node
        intra = 2 * ((g - 1) * intra_alpha + (g - 1) / g * size_bytes / intra_beta)
    inter = ring_allreduce_time(size_bytes / g, m, inter_alpha, inter_beta)
    return intra + inter


def _fmt_bytes(x: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if x < 1024 or unit == "GB":
            return f"{x:,.0f} {unit}" if unit == "B" else f"{x:,.1f} {unit}"
        x /= 1024
    return f"{x}"


def main() -> None:
    gb = 1e9
    print("1) Reading an nccl-tests line: 1 GiB all_reduce on 16 GPUs in 9.2 ms")
    size, t, n = 2**30, 9.2e-3, 16
    print(f"   algbw = {algbw(size, t) / gb:6.1f} GB/s")
    print(f"   busbw = {busbw(size, t, 'all_reduce', n) / gb:6.1f} GB/s  (factor {busbw_factor('all_reduce', n):.3f})")
    print()

    print("2) Ring vs tree on 256 GPUs, alpha = 5 us, beta = 50 GB/s (one 400G port)")
    print(f"   {'size':>10} {'ring (ms)':>10} {'tree (ms)':>10}  faster")
    for size in (8 * 2**10, 256 * 2**10, 8 * 2**20, 256 * 2**20, 2 * 2**30):
        r = ring_allreduce_time(size, 256, 5e-6, 50 * gb) * 1e3
        tr = tree_allreduce_time(size, 256, 5e-6, 50 * gb) * 1e3
        print(f"   {_fmt_bytes(size):>10} {r:10.3f} {tr:10.3f}  {'ring' if r < tr else 'tree'}")
    print()

    print("3) 1 GiB gradient all-reduce, 8 GPUs/node, NVLink 450 GB/s, network 50 GB/s per GPU")
    for nodes in (1, 2, 4, 16, 64):
        t = hierarchical_allreduce_time(2**30, 8, nodes, 450 * gb, 50 * gb)
        print(f"   {nodes:3d} nodes: {t * 1e3:7.2f} ms")


if __name__ == "__main__":
    main()
