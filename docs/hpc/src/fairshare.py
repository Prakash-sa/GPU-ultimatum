"""Slurm priority arithmetic: usage decay, classic fair-share, Fair Tree, multifactor.

These follow the formulas in Slurm's priority/multifactor and Fair Tree
documentation, simplified so they fit on one screen:

* Decayed usage: each past usage record counts 0.5 ** (age / half_life).
* Classic fair-share factor: F = 2 ** (-U / S), with U and S normalized.
  F = 0.5 means you used exactly your share; more usage pushes F to 0.
* Fair Tree: at each level of the account tree, siblings are sorted by
  Level FS = S / U; users get ranks in depth-first order, and
  factor = rank / user_count. Slurm gives tied siblings the same rank;
  here ties are broken by name to keep the code short.
* Multifactor priority: a weighted sum of factors that are all in [0, 1].

Run:  python docs/hpc/src/fairshare.py
"""

from __future__ import annotations

from dataclasses import dataclass, field


def decayed_usage(records: list[tuple[float, float]], half_life: float) -> float:
    """Sum of (usage, age) records, each halved every `half_life` (same time units)."""
    if half_life <= 0:
        raise ValueError("half_life must be > 0")
    return sum(u * 0.5 ** (age / half_life) for u, age in records)


def classic_fairshare(norm_usage: float, norm_shares: float) -> float:
    """F = 2^(-U/S). Both arguments are fractions of the cluster in [0, 1]."""
    if norm_shares <= 0:
        return 0.0
    return 2.0 ** (-norm_usage / norm_shares)


@dataclass
class Node:
    """An account (has children) or a user (leaf, has usage)."""

    name: str
    shares: float
    usage: float = 0.0
    children: list["Node"] = field(default_factory=list)

    def total_usage(self) -> float:
        if not self.children:
            return self.usage
        return sum(c.total_usage() for c in self.children)


def level_fs(siblings: list[Node]) -> dict[str, float]:
    """Level FS = S / U for each sibling, both normalized among the siblings."""
    total_s = sum(c.shares for c in siblings)
    total_u = sum(c.total_usage() for c in siblings)
    out = {}
    for c in siblings:
        s = c.shares / total_s if total_s else 0.0
        u = c.total_usage() / total_u if total_u else 0.0
        out[c.name] = float("inf") if u == 0 else s / u
    return out


def fair_tree(root: Node) -> dict[str, float]:
    """Fair-share factor per user (leaf) using the Fair Tree algorithm."""
    order: list[str] = []

    def visit(node: Node) -> None:
        lfs = level_fs(node.children)
        for child in sorted(node.children, key=lambda c: (-lfs[c.name], c.name)):
            if child.children:
                visit(child)
            else:
                order.append(child.name)

    visit(root)
    n = len(order)
    # The first user visited gets the highest rank (n), the last gets 1.
    return {name: (n - i) / n for i, name in enumerate(order)}


@dataclass
class Weights:
    age: int = 1000
    fairshare: int = 10000
    jobsize: int = 0
    partition: int = 1000
    qos: int = 2000


def multifactor_priority(
    w: Weights,
    age_factor: float,
    fairshare_factor: float,
    jobsize_factor: float = 0.0,
    partition_factor: float = 0.0,
    qos_factor: float = 0.0,
) -> int:
    """Job priority = sum(weight * factor). Factors must be in [0, 1]."""
    factors = (age_factor, fairshare_factor, jobsize_factor, partition_factor, qos_factor)
    if any(not 0.0 <= f <= 1.0 for f in factors):
        raise ValueError("every factor must be in [0, 1]")
    return int(
        w.age * age_factor
        + w.fairshare * fairshare_factor
        + w.jobsize * jobsize_factor
        + w.partition * partition_factor
        + w.qos * qos_factor
    )


def age_factor(wait: float, max_age: float) -> float:
    """Grows linearly with queue wait time and caps at 1 after PriorityMaxAge."""
    return min(wait / max_age, 1.0)


def main() -> None:
    print("1) Usage decay, half-life 7 days: 100 GPU-hours used 0, 7 and 14 days ago")
    print(f"   effective usage = {decayed_usage([(100, 0), (100, 7), (100, 14)], 7):.1f} GPU-hours")
    print()

    print("2) Classic fair-share: one group owns 25% of the cluster")
    for used in (0.0, 0.125, 0.25, 0.5, 0.75):
        print(f"   used {used:5.1%} -> F = {classic_fairshare(used, 0.25):.3f}")
    print()

    tree = Node("root", 1, children=[
        Node("research", 60, children=[
            Node("alice", 1, usage=500),
            Node("bob", 1, usage=50),
        ]),
        Node("ml", 40, children=[
            Node("carol", 1, usage=10),
            Node("dave", 1, usage=0),
        ]),
    ])
    print("3) Fair Tree: research (60 shares) used 550 h, ml (40 shares) used 10 h")
    for name, f in fair_tree(tree).items():
        print(f"   {name:6s} fair-share factor {f:.2f}")
    print()

    w = Weights()
    print(f"4) Multifactor priority with {w}")
    for user, fs in fair_tree(tree).items():
        p = multifactor_priority(w, age_factor(12, 7 * 24), fs, partition_factor=1.0)
        print(f"   {user:6s} waited 12 h -> priority {p}")


if __name__ == "__main__":
    main()
