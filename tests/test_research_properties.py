"""Research-based property tests: each test pins a claim from the paper
library (REFERENCES.md) that the project's numbers depend on.

- Saxena & Goebel 2008: the NASA score punishes LATE predictions harder
  than early ones of the same size.
- Ramasso & Saxena 2014 / project gate: a lot-disjoint split shares no
  lot between train and test, ever.
- Preprocessing docstring (Nakazawa & Kulkarni discipline): NN resize
  output values are a subset of input die states — it never invents one.
- Pass 3 Branch A: max-pool resize NEVER loses a map's last failed die.
- Park et al. 2024 discipline: threshold_at_far is set on train and its
  achieved train false-alarm rate respects the target.
"""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.adapters.cmapss import nasa_score  # noqa: E402
from src.adapters.secom import threshold_at_far  # noqa: E402
from src.preprocess import resize_wafer_map, resize_wafer_map_maxpool  # noqa: E402
from src.splits import lot_disjoint_split  # noqa: E402


class TestNasaScoreAsymmetry(unittest.TestCase):
    def test_perfect_prediction_scores_zero(self):
        self.assertAlmostEqual(nasa_score([100, 50], [100, 50]), 0.0)

    def test_late_punished_more_than_early(self):
        late = nasa_score([100], [110])    # +10: predicts life that is gone
        early = nasa_score([100], [90])    # -10: cautious
        self.assertGreater(late, early)


class TestLotDisjointProperty(unittest.TestCase):
    def test_no_lot_on_both_sides_randomised(self):
        rng = np.random.default_rng(3)
        lots = [f"lot-{rng.integers(0, 40)}" for _ in range(500)]
        tr, te = lot_disjoint_split(lots, test_fraction=0.2, seed=0)
        self.assertFalse(set(np.array(lots)[tr]) & set(np.array(lots)[te]))
        self.assertEqual(len(tr) + len(te), 500)


class TestResizeProperties(unittest.TestCase):
    def test_nn_never_invents_a_die_state(self):
        rng = np.random.default_rng(1)
        for _ in range(25):
            m = rng.integers(0, 3, size=(40, 55)).astype(np.uint8)
            out = resize_wafer_map(m, (32, 32))
            self.assertTrue(set(np.unique(out)) <= set(np.unique(m)))

    def test_maxpool_never_loses_the_last_failed_die(self):
        rng = np.random.default_rng(2)
        for _ in range(25):
            m = rng.integers(0, 2, size=(48, 48)).astype(np.uint8)  # 0/1 only
            i, j = rng.integers(0, 48, size=2)
            m[i, j] = 2                       # exactly one failed die
            out = resize_wafer_map_maxpool(m, (32, 32))
            self.assertGreaterEqual(int((out == 2).sum()), 1)


class TestThresholdAtFar(unittest.TestCase):
    def test_train_far_respects_target(self):
        rng = np.random.default_rng(0)
        y = np.array([0] * 900 + [1] * 100)
        scores = np.concatenate([rng.normal(0.3, 0.1, 900),
                                 rng.normal(0.6, 0.1, 100)])
        t = threshold_at_far(y, scores, target_far=0.05)
        achieved = float((scores[y == 0] >= t).mean())
        self.assertLessEqual(achieved, 0.05 + 1e-9)


if __name__ == "__main__":
    unittest.main()
