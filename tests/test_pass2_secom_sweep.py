"""Pass 2 SECOM sweep: the cost-threshold rule itself, tested on toy scores.

The sweep's claim rests on cost_threshold choosing, on TRAIN scores only,
the threshold that minimises ratio*FN + FP. These tests pin that behaviour
(and its edge cases) so the Pass 2 numbers can't silently change meaning.
"""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from run_pass2_secom_sweep import cost_threshold, test_cost  # noqa: E402


class TestCostThreshold(unittest.TestCase):
    def test_picks_cheaper_threshold_at_high_ratio(self):
        # fails score high, passes low; a missed fail costs 10x a false alarm
        y = np.array([0, 0, 0, 1, 1])
        s = np.array([0.1, 0.2, 0.3, 0.8, 0.9])
        t = cost_threshold(y, s, ratio=10)
        pred = s >= t
        fn = int(((~pred) & (y == 1)).sum())
        fp = int((pred & (y == 0)).sum())
        self.assertEqual(fn, 0)          # at 10:1, catching every fail wins
        self.assertLessEqual(10 * fn + fp, 3)

    def test_ratio_changes_the_answer(self):
        # one fail sits BELOW three passes: catching it costs 3 false alarms;
        # the cheapest let-go threshold (0.7) costs 1 FN + 1 FP = 2 at 1:1
        y = np.array([0, 0, 0, 1])
        s = np.array([0.6, 0.65, 0.7, 0.5])
        t10 = cost_threshold(y, s, ratio=10)   # catch: 3 < let-go 11 -> catch
        t1 = cost_threshold(y, s, ratio=1)     # catch: 3 > let-go 2 -> let go
        self.assertLessEqual(t10, 0.5)
        self.assertGreater(t1, 0.5)

    def test_test_cost_counts(self):
        y = np.array([0, 1, 1])
        s = np.array([0.9, 0.8, 0.2])
        cost, fn, fp = test_cost(y, s, 0.5, ratio=10)
        self.assertEqual((fn, fp), (1, 1))
        self.assertEqual(cost, 11)


if __name__ == "__main__":
    unittest.main()
