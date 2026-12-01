"""Tests for the HPC study tools in docs/hpc/src/.

Run:  python -m unittest discover -s tests/hpc -v
"""

import math
import random
import struct
import sys
import unittest
import zlib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "docs" / "hpc" / "src"))

import busbw as bb  # noqa: E402
import fairshare as fs  # noqa: E402
import ts_compress as tc  # noqa: E402


class BusBw(unittest.TestCase):
    def test_factors_match_nccl_tests(self):
        self.assertAlmostEqual(bb.busbw_factor("all_reduce", 8), 1.75)
        self.assertAlmostEqual(bb.busbw_factor("all_gather", 8), 0.875)
        self.assertAlmostEqual(bb.busbw_factor("reduce_scatter", 4), 0.75)
        self.assertEqual(bb.busbw_factor("broadcast", 64), 1.0)
        self.assertEqual(bb.busbw_factor("all_reduce", 1), 0.0)

    def test_busbw_from_measurement(self):
        # 1 GB in 10 ms on 8 ranks: algbw 100 GB/s, busbw 175 GB/s
        self.assertAlmostEqual(bb.algbw(1e9, 0.01), 1e11)
        self.assertAlmostEqual(bb.busbw(1e9, 0.01, "all_reduce", 8), 1.75e11)

    def test_bad_inputs(self):
        with self.assertRaises(ValueError):
            bb.busbw_factor("allreduce", 8)
        with self.assertRaises(ValueError):
            bb.algbw(1, 0)

    def test_ring_bandwidth_term_saturates(self):
        # With alpha = 0, ring time approaches 2 * S / beta as n grows.
        t = bb.ring_allreduce_time(1e9, 1024, 0.0, 1e10)
        self.assertAlmostEqual(t, 2 * 1e9 / 1e10, delta=1e-3)
        self.assertEqual(bb.ring_allreduce_time(1e9, 1, 1e-6, 1e10), 0.0)

    def test_tree_wins_small_ring_wins_large(self):
        a, b, n = 5e-6, 5e10, 256
        self.assertLess(bb.tree_allreduce_time(8192, n, a, b), bb.ring_allreduce_time(8192, n, a, b))
        self.assertLess(bb.ring_allreduce_time(2**31, n, a, b), bb.tree_allreduce_time(2**31, n, a, b))

    def test_hierarchical_single_node_is_intra_only(self):
        t = bb.hierarchical_allreduce_time(1e9, 8, 1, 4.5e11, 5e10, 0.0, 0.0)
        self.assertAlmostEqual(t, 2 * (7 / 8) * 1e9 / 4.5e11)

    def test_hierarchical_beats_flat_ring_over_network(self):
        flat = bb.ring_allreduce_time(1e9, 64, 5e-6, 5e10)
        hier = bb.hierarchical_allreduce_time(1e9, 8, 8, 4.5e11, 5e10)
        self.assertLess(hier, flat)


class FairShare(unittest.TestCase):
    def test_decay(self):
        self.assertAlmostEqual(fs.decayed_usage([(100, 7)], 7), 50)
        self.assertAlmostEqual(fs.decayed_usage([(100, 0), (100, 7), (100, 14)], 7), 175)
        with self.assertRaises(ValueError):
            fs.decayed_usage([], 0)

    def test_classic(self):
        self.assertEqual(fs.classic_fairshare(0.0, 0.25), 1.0)
        self.assertAlmostEqual(fs.classic_fairshare(0.25, 0.25), 0.5)
        self.assertAlmostEqual(fs.classic_fairshare(0.5, 0.25), 0.25)
        self.assertEqual(fs.classic_fairshare(0.1, 0.0), 0.0)

    def test_fair_tree_order(self):
        tree = fs.Node("root", 1, children=[
            fs.Node("research", 60, children=[fs.Node("alice", 1, usage=500), fs.Node("bob", 1, usage=50)]),
            fs.Node("ml", 40, children=[fs.Node("carol", 1, usage=10), fs.Node("dave", 1, usage=0)]),
        ])
        f = fs.fair_tree(tree)
        # ml is far under its share, so both ml users outrank both research users.
        self.assertEqual(f, {"dave": 1.0, "carol": 0.75, "bob": 0.5, "alice": 0.25})

    def test_level_fs_zero_usage_is_inf(self):
        lfs = fs.level_fs([fs.Node("a", 1, usage=0), fs.Node("b", 1, usage=10)])
        self.assertTrue(math.isinf(lfs["a"]))
        self.assertAlmostEqual(lfs["b"], 0.5)

    def test_multifactor(self):
        w = fs.Weights(age=1000, fairshare=10000, jobsize=0, partition=1000, qos=2000)
        self.assertEqual(fs.multifactor_priority(w, 0.5, 0.5, partition_factor=1.0), 500 + 5000 + 1000)
        with self.assertRaises(ValueError):
            fs.multifactor_priority(w, 1.5, 0.5)
        self.assertEqual(fs.age_factor(14, 7), 1.0)
        self.assertAlmostEqual(fs.age_factor(3.5, 7), 0.5)


class TsCompress(unittest.TestCase):
    def setUp(self):
        self.ts, self.px, self.sz = tc.synthetic_ticks(5000, seed=1)

    def test_zigzag(self):
        self.assertEqual([tc.zigzag(x) for x in (0, -1, 1, -2, 2)], [0, 1, 2, 3, 4])
        for x in (0, 1, -1, 63, -64, 2**40, -(2**40)):
            self.assertEqual(tc.unzigzag(tc.zigzag(x)), x)

    def test_delta_roundtrips(self):
        for xs in ([], [5], [5, 7], self.ts):
            self.assertEqual(tc.undelta(tc.delta(xs)), list(xs))
            self.assertEqual(tc.undelta_of_delta(tc.delta_of_delta(xs)), list(xs))

    def test_regular_grid_gives_zero_dod(self):
        xs = list(range(1000, 2000, 10))
        self.assertTrue(all(x == 0 for x in tc.delta_of_delta(xs)[2:]))

    def test_varint(self):
        self.assertEqual(tc.varint_encode([0, -1, 1, 63, -64]), bytes([0, 1, 2, 126, 127]))
        self.assertEqual(len(tc.varint_encode([64])), 2)
        vals = [random.Random(3).randint(-(2**62), 2**62) for _ in range(200)] + self.ts
        self.assertEqual(tc.varint_decode(tc.varint_encode(vals)), vals)

    def test_delta_of_delta_shrinks_timestamps(self):
        raw = 8 * len(self.ts)
        packed = len(tc.varint_encode(tc.delta_of_delta(self.ts)))
        self.assertLess(packed * 4, raw)

    def test_byte_shuffle(self):
        raw = struct.pack(f"<{len(self.ts)}q", *self.ts)
        sh = tc.byte_shuffle(raw, 8)
        self.assertEqual(tc.byte_unshuffle(sh, 8), raw)
        self.assertLess(len(zlib.compress(sh)), len(zlib.compress(raw)))
        with self.assertRaises(ValueError):
            tc.byte_shuffle(b"abc", 2)

    def test_gorilla_roundtrip_exact(self):
        rng = random.Random(7)
        cases = [
            [],
            [1.5],
            [1.0, 1.0, 1.0],
            self.px,
            [rng.uniform(-1e9, 1e9) for _ in range(500)],
            [0.0, -0.0, float("inf"), -float("inf"), 5e-324, 1.7976931348623157e308],
        ]
        for xs in cases:
            out = tc.gorilla_decode(tc.gorilla_encode(xs))
            self.assertEqual([struct.pack(">d", x) for x in out], [struct.pack(">d", x) for x in xs])

    def test_gorilla_compresses_slow_moving_prices(self):
        self.assertLess(len(tc.gorilla_encode(self.px)) * 3, 8 * len(self.px))

    def test_main_runs(self):
        import contextlib
        import io

        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            tc.main(2000)
            bb.main()
            fs.main()
        self.assertIn("Gorilla", buf.getvalue())


if __name__ == "__main__":
    unittest.main()
