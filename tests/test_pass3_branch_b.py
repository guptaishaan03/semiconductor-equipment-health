"""Pass 3 Branch B: the inner validation split must be stratified,
disjoint, complete, and identical across calls (same split every seed)."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from run_pass3_branch_b import inner_val_split  # noqa: E402


class TestInnerValSplit(unittest.TestCase):
    def setUp(self):
        self.y = np.repeat(np.arange(4), 100)

    def test_disjoint_and_complete(self):
        fit, val = inner_val_split(self.y)
        self.assertEqual(len(set(fit) & set(val)), 0)
        self.assertEqual(len(fit) + len(val), len(self.y))

    def test_stratified_ten_percent_each_class(self):
        _, val = inner_val_split(self.y)
        for c in range(4):
            self.assertEqual(int((self.y[val] == c).sum()), 10)

    def test_same_split_every_call(self):
        f1, v1 = inner_val_split(self.y)
        f2, v2 = inner_val_split(self.y)
        self.assertTrue(np.array_equal(v1, v2))
        self.assertTrue(np.array_equal(f1, f2))


if __name__ == "__main__":
    unittest.main()
