"""Tests for src/metrics.py on a tiny hand-checkable example.

Hand example (3 classes A, B, C):
    y_true = [A, A, B, B, C]
    y_pred = [A, B, B, B, C]
Confusion (rows true, cols pred):
    A: [1, 1, 0]   recall 1/2, precision 1/1
    B: [0, 2, 0]   recall 2/2, precision 2/3
    C: [0, 0, 1]   recall 1/1, precision 1/1
F1: A = 2*(1*0.5)/(1.5) = 0.6667; B = 2*((2/3)*1)/(5/3) = 0.8; C = 1.0
macro-F1 = (0.6667 + 0.8 + 1.0) / 3 = 0.8222; accuracy = 4/5 = 0.8
"""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.metrics import (  # noqa: E402
    confusion_matrix_data,
    evaluate,
    evaluate_always_none,
)

NAMES = ["A", "B", "C"]


class TestMetrics(unittest.TestCase):
    def setUp(self):
        self.y_true = [0, 0, 1, 1, 2]
        self.y_pred = [0, 1, 1, 1, 2]

    def test_confusion_matrix(self):
        cm = confusion_matrix_data(self.y_true, self.y_pred, n_classes=3)
        self.assertEqual(cm.tolist(), [[1, 1, 0], [0, 2, 0], [0, 0, 1]])

    def test_hand_checked_scores(self):
        res = evaluate(self.y_true, self.y_pred, class_names=NAMES)
        self.assertAlmostEqual(res["macro_f1"], 0.8222, places=4)
        self.assertAlmostEqual(res["accuracy"], 0.8, places=4)
        self.assertEqual(res["per_class_recall"], {"A": 0.5, "B": 1.0, "C": 1.0})
        self.assertAlmostEqual(res["per_class_precision"]["B"], 0.6667, places=4)

    def test_always_none_is_scored_not_special_cased(self):
        # All true labels are "None" (index 8 in real CLASS_NAMES usage
        # is passed implicitly); here use a 3-name set where None is last
        # by monkey-free direct call: predictions are all index of 'None'
        # only in the real 9-class default, so test the 9-class path.
        from src.data_loading import CLASS_NAMES
        y = [CLASS_NAMES.index("None")] * 4 + [CLASS_NAMES.index("Center")]
        res = evaluate_always_none(y)
        self.assertAlmostEqual(res["accuracy"], 0.8, places=4)
        self.assertEqual(res["per_class_recall"]["Center"], 0.0)
        self.assertEqual(res["per_class_recall"]["None"], 1.0)
        # Macro-F1 must be far below accuracy — the whole point.
        self.assertLess(res["macro_f1"], res["accuracy"])


if __name__ == "__main__":
    unittest.main()
