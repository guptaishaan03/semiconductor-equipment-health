"""Tests for the lot-disjoint split helper.

Run with the standard library only (no pytest required):
    python3 -m unittest discover -s tests -v
Run from the staging/ folder.
"""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.splits import assert_no_lot_overlap, lot_disjoint_split


class TestAssertNoLotOverlap(unittest.TestCase):
    def test_disjoint_lots_pass(self):
        self.assertTrue(assert_no_lot_overlap(["A", "B"], ["C", "D"]))

    def test_overlapping_lot_is_detected(self):
        with self.assertRaises(AssertionError):
            assert_no_lot_overlap(["A", "B"], ["B", "C"])

    def test_empty_sides_pass(self):
        self.assertTrue(assert_no_lot_overlap([], []))


class TestLotDisjointSplit(unittest.TestCase):
    def setUp(self):
        # 10 lots x 5 wafers each = 50 items
        self.item_lots = [f"lot-{i // 5}" for i in range(50)]

    def test_no_lot_in_both_sides(self):
        train_idx, test_idx = lot_disjoint_split(
            self.item_lots, test_fraction=0.2, seed=0)
        assert_no_lot_overlap(
            [self.item_lots[i] for i in train_idx],
            [self.item_lots[i] for i in test_idx],
        )

    def test_all_items_preserved_exactly_once(self):
        train_idx, test_idx = lot_disjoint_split(
            self.item_lots, test_fraction=0.2, seed=0)
        self.assertEqual(sorted(train_idx + test_idx), list(range(50)))

    def test_test_side_is_nonempty_and_smaller(self):
        train_idx, test_idx = lot_disjoint_split(
            self.item_lots, test_fraction=0.2, seed=0)
        self.assertGreater(len(test_idx), 0)
        self.assertLess(len(test_idx), len(train_idx))

    def test_deterministic_for_same_seed(self):
        a = lot_disjoint_split(self.item_lots, test_fraction=0.2, seed=42)
        b = lot_disjoint_split(self.item_lots, test_fraction=0.2, seed=42)
        self.assertEqual(a, b)


if __name__ == "__main__":
    unittest.main()
