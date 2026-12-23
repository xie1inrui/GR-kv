import csv
import gzip
import itertools
import json
import tempfile
import unittest
from functools import lru_cache
from pathlib import Path

from grbench.budget import budget
from grbench.cache import evaluate
from grbench.traces import amazon, synthetic
from scripts.assets import REPO


def exact_hits(trace, capacity):
    """Enumerate all legal evictions on short traces with mandatory admission."""
    @lru_cache(None)
    def visit(i, resident):
        if i == len(trace):
            return 0
        key = trace[i]
        if key in resident:
            return 1 + visit(i + 1, resident)
        if len(resident) < capacity:
            return visit(i + 1, resident | {key})
        return max(visit(i + 1, (resident - {victim}) | {key}) for victim in resident)
    return visit(0, frozenset())


class ReferenceTests(unittest.TestCase):
    def setUp(self):
        self.spec = json.loads((REPO / "configs/reference.json").read_text())

    def test_budget(self):
        size = budget(self.spec)
        self.assertEqual(size["history_mib"], 109.375)
        self.assertEqual(size["raw_slots"], 205)
        self.assertEqual(size["paged_spare_mib_example"], 128)
        self.assertEqual(size["scheduled_requests"], 63000)
        self.assertEqual(size["max_misses_for_strict_target"], 3149)
        self.assertAlmostEqual(size["cold_ceiling_if_all_seen"], 33000 / 63000)
        self.spec["model"]["kv_dtype"] = "float16"
        self.assertEqual(budget(self.spec), size)
        self.spec["benchmark"]["kv_pool_gib"] = 18
        with self.assertRaises(ValueError):
            budget(self.spec)

    def test_cold_and_revisits(self):
        stats = evaluate([1, 2, 1, 3, 2, 1], 2)
        self.assertEqual((stats["first_visit_misses"], stats["lru_hits"],
                          stats["lru_revisit_misses"]), (3, 1, 2))
        self.assertEqual(evaluate([1, 1], 0)["belady_hits"], 0)
        self.assertEqual(evaluate([1, 2, 1], 3)["lru_hits"], 1)

    def test_belady_against_exhaustive_search(self):
        for trace in itertools.product(range(3), repeat=6):
            stats = evaluate(trace, 2)
            self.assertEqual(stats["belady_hits"], exact_hits(trace, 2))
            self.assertLessEqual(stats["lru_hits"], stats["belady_hits"])

    def test_generators(self):
        for kind in ("uniform", "zipf"):
            a = synthetic(kind, 30000, 63000, 42, 1.2)
            self.assertEqual(a, synthetic(kind, 30000, 63000, 42, 1.2))
            self.assertEqual(len(a), 63000)
            self.assertTrue(0 <= min(a) <= max(a) < 30000)

    def test_public_window(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "tiny.csv.gz"
            with gzip.open(path, "wt", newline="") as stream:
                csv.writer(stream).writerows([
                    ["user_id", "parent_asin", "rating", "timestamp"],
                    ["a", "m", 5, 20], ["b", "n", 4, 10],
                    ["b", "m", 3, 20], ["a", "n", 4, 30]])
            keys, stats = amazon(path, 2, 3, 42)
            self.assertEqual(keys[0], keys[2])
            self.assertNotEqual(keys[0], keys[1])
            self.assertEqual(stats["dataset_events"], 4)
            with self.assertRaises(ValueError):
                amazon(path, 2, 5, 42)


if __name__ == "__main__":
    unittest.main()
