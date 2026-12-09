"""Tests for dedupe in src/data_loading.py — stdlib + numpy only.

Run from staging/:  python3 -m unittest discover -s tests -v
"""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data_loading import CLASS_NAMES, load_from_arrays  # noqa: E402

CENTER = CLASS_NAMES.index("Center")
NONE = CLASS_NAMES.index("None")


def _map(fill_failed: bool = False) -> np.ndarray:
    m = np.ones((5, 5), dtype=np.uint8)
    if fill_failed:
        m[2, 2] = 2
    return m


class TestDedupe(unittest.TestCase):
    def test_exact_duplicates_removed_and_counted(self):
        a, b = _map(), _map(fill_failed=True)
        data = load_from_arrays([a, a.copy(), b], [CENTER, CENTER, NONE],
                                ["lot-1", "lot-1", "lot-2"])
        self.assertEqual(len(data), 2)
        self.assertEqual(data.report.n_exact_duplicates_removed, 1)
        self.assertEqual(data.report.n_conflicting_rows_removed, 0)
        self.assertEqual(data.report.n_kept, 2)
        self.assertEqual(data.report.n_input, 3)

    def test_conflicting_label_map_dropped_entirely(self):
        a = _map()
        data = load_from_arrays([a, a.copy()], [CENTER, NONE],
                                ["lot-1", "lot-1"])
        self.assertEqual(len(data), 0)
        self.assertEqual(data.report.n_conflicting_maps, 1)
        # Both rows dropped: the kept original + the conflicting row.
        self.assertEqual(data.report.n_conflicting_rows_removed, 2)

    def test_conflict_after_duplicate_counts_all_rows(self):
        a = _map()
        data = load_from_arrays([a, a.copy(), a.copy()],
                                [CENTER, CENTER, NONE],
                                ["lot-1"] * 3)
        self.assertEqual(len(data), 0)
        self.assertEqual(data.report.n_exact_duplicates_removed, 1)
        self.assertEqual(data.report.n_conflicting_rows_removed, 2)

    def test_same_pixels_different_size_are_not_duplicates(self):
        data = load_from_arrays([np.ones((4, 4), np.uint8),
                                 np.ones((5, 5), np.uint8)],
                                [NONE, NONE], ["lot-1", "lot-1"])
        self.assertEqual(len(data), 2)

    def test_string_labels_accepted(self):
        data = load_from_arrays([_map()], ["Center"], ["lot-1"])
        self.assertEqual(int(data.labels[0]), CENTER)

    def test_values_outside_0_1_2_rejected(self):
        bad = np.full((3, 3), 7, dtype=np.uint8)
        with self.assertRaises(ValueError):
            load_from_arrays([bad], [NONE], ["lot-1"])


if __name__ == "__main__":
    unittest.main()
