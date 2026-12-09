"""Tests for docs/h100/src/stream_k.py.

Run:  python -m unittest discover -s tests/h100 -v
"""

import random
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "docs" / "h100" / "src"))

import stream_k as sk  # noqa: E402


class Shapes(unittest.TestCase):
    def test_problem_counts(self):
        p = sk.Problem(1536, 1536, 4096)
        self.assertEqual((p.tiles_m, p.tiles_n, p.tiles, p.ipt), (12, 12, 144, 64))
        q = sk.Problem(130, 129, 65)
        self.assertEqual((q.tiles, q.ipt), (4, 2))


class Schedules(unittest.TestCase):
    def setUp(self):
        self.p = sk.Problem(1536, 1536, 4096)  # 144 tiles x 64 iters on 132 SMs

    def test_all_cover_exactly_once(self):
        for p in (self.p, sk.Problem(300, 200, 700, 64, 64, 32), sk.Problem(64, 64, 64)):
            for sms in (1, 7, 132):
                for s in sk.compare(p, sms):
                    s.validate()

    def test_data_parallel_wave_quantization(self):
        s = sk.data_parallel(self.p, 132)
        self.assertEqual(s.makespan, 2 * 64)  # 2 waves
        self.assertAlmostEqual(s.utilization, 144 / 264)
        self.assertEqual(s.partial_tiles, 0)

    def test_stream_k_is_balanced(self):
        s = sk.stream_k(self.p, 132)
        self.assertEqual(s.makespan, -(-144 * 64 // 132))  # ceil(9216/132) = 70
        loads = [sum(w.iters for w in ws) for ws in s.per_sm]
        self.assertLessEqual(max(loads) - min(loads), 1)
        self.assertGreater(s.partial_tiles, 0)

    def test_hybrid(self):
        s = sk.hybrid(self.p, 132)
        # one full wave + 12 tiles -> all 144 tiles go to Stream-K, no DP part
        self.assertEqual(s.makespan, sk.stream_k(self.p, 132).makespan)
        big = sk.Problem(4096, 4096, 4096)  # 32 x 32 = 1024 tiles = 7 waves + 100
        self.assertEqual(big.tiles, 1024)
        h, dp = sk.hybrid(big, 132), sk.data_parallel(big, 132)
        self.assertLess(h.makespan, dp.makespan)
        # 7 full waves + 100: DP part is 6 waves of whole tiles
        dp_pieces = sum(1 for ws in h.per_sm for w in ws if w.iters == big.ipt and w.k_begin == 0)
        self.assertGreaterEqual(dp_pieces, 6 * 132)
        self.assertLess(h.partial_tiles, 132 + 100 + 1)

    def test_hybrid_exact_waves_is_data_parallel(self):
        p = sk.Problem(2048, 8448, 1024)  # 16 * 66 = 1056 = 8 * 132
        h = sk.hybrid(p, 132)
        self.assertEqual(h.partial_tiles, 0)
        self.assertEqual(h.utilization, 1.0)

    def test_split_k(self):
        s = sk.split_k(self.p, 132, 2)
        self.assertEqual(s.partial_tiles, 144)
        self.assertEqual(s.makespan, 3 * 32)  # 288 units of 32 iters -> 3 waves
        self.assertEqual(sk.split_k(self.p, 132, 1).makespan, sk.data_parallel(self.p, 132).makespan)

    def test_more_sms_than_iterations(self):
        p = sk.Problem(64, 64, 128)  # 1 tile x 2 iters
        s = sk.stream_k(p, 8)
        s.validate()
        self.assertEqual(s.makespan, 1)

    def test_validate_catches_gaps_and_overlaps(self):
        bad = sk.Schedule("bad", [[sk.Work(0, 0, 2)], [sk.Work(0, 1, 3)]], tiles=1, ipt=3)
        with self.assertRaises(ValueError):
            bad.validate()
        gap = sk.Schedule("gap", [[sk.Work(0, 0, 1)]], tiles=1, ipt=2)
        with self.assertRaises(ValueError):
            gap.validate()


class Execution(unittest.TestCase):
    def test_every_schedule_matches_matmul(self):
        rng = random.Random(42)
        for M, N, K, BM, BN, BK, sms in ((40, 24, 50, 16, 8, 8, 5), (17, 9, 23, 8, 4, 4, 3), (8, 8, 64, 8, 8, 8, 16)):
            p = sk.Problem(M, N, K, BM, BN, BK)
            A, B = sk.random_matrix(M, K, rng), sk.random_matrix(K, N, rng)
            ref = sk.matmul(A, B)
            for s in sk.compare(p, sms) + [sk.split_k(p, sms, 3)]:
                self.assertEqual(sk.execute(p, s, A, B), ref, s.name)

    def test_main_runs(self):
        import contextlib
        import io

        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            sk.main()
        self.assertIn("all match", buf.getvalue())


if __name__ == "__main__":
    unittest.main()
