"""Selective prediction: the curve must behave the way Alawieh's does."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.selective import accuracy_at_coverage, coverage_risk_curve  # noqa: E402


class TestCoverageRisk(unittest.TestCase):
    def test_confident_correct_examples_lower_risk_when_abstaining(self):
        # 8 confident+correct, 2 unconfident+wrong
        y = np.array([0] * 8 + [1] * 2)
        p = np.array([[0.99, 0.01]] * 8 + [[0.55, 0.45]] * 2)
        out = coverage_risk_curve(y, p)
        self.assertAlmostEqual(out["risk_at_full_coverage"], 0.2)
        self.assertAlmostEqual(out["curve"][0.8], 0.0)   # abstain on the 2 unsure

    def test_accuracy_at_coverage_pairs_with_coverage(self):
        y = np.array([0, 1])
        p = np.array([[0.9, 0.1], [0.4, 0.6]])
        self.assertAlmostEqual(accuracy_at_coverage(y, p, 1.0), 1.0)


if __name__ == "__main__":
    unittest.main()
