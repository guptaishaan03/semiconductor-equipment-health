"""Unit tests for the C-MAPSS adapter (aero-engine ANALOGUE data).

Covers: RUL computation + the 125 cap, RUL columns added per engine,
engine-disjoint split integrity on tiny fake data, window features being
backward-looking, and the NASA score's asymmetry. Tiny hand-built frames
only — no real dataset needed.
"""

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.adapters.cmapss import (ALL_COLS, RUL_CAP, add_rul,  # noqa: E402
                                 assert_no_engine_overlap, compute_rul,
                                 engine_disjoint_split, nasa_score,
                                 window_features)


def _fake_df(engine_cycles: dict[int, int]) -> pd.DataFrame:
    rows = []
    for eng, n in engine_cycles.items():
        for cyc in range(1, n + 1):
            row = {c: float(cyc) for c in ALL_COLS}
            row["engine_id"] = eng
            row["cycle"] = cyc
            rows.append(row)
    return pd.DataFrame(rows, columns=ALL_COLS)


class TestComputeRul(unittest.TestCase):
    def test_plain(self):
        self.assertEqual(compute_rul(200, 150), 50.0)

    def test_at_failure_is_zero(self):
        self.assertEqual(compute_rul(200, 200), 0.0)

    def test_cap_applies(self):
        self.assertEqual(RUL_CAP, 125)
        self.assertEqual(compute_rul(500, 10), 125.0)
        self.assertEqual(compute_rul(500, 10, cap=50), 50.0)

    def test_negative_rejected(self):
        with self.assertRaises(ValueError):
            compute_rul(100, 101)


class TestAddRul(unittest.TestCase):
    def test_per_engine_max_and_cap(self):
        df = add_rul(_fake_df({1: 200, 2: 10}))
        e1 = df[df.engine_id == 1].sort_values("cycle")
        e2 = df[df.engine_id == 2].sort_values("cycle")
        self.assertEqual(e1.iloc[0]["rul_raw"], 199.0)
        self.assertEqual(e1.iloc[0]["rul"], 125.0)   # capped
        self.assertEqual(e1.iloc[-1]["rul"], 0.0)    # at failure
        self.assertEqual(e2.iloc[0]["rul_raw"], 9.0)
        self.assertEqual(e2.iloc[0]["rul"], 9.0)     # under cap, unchanged


class TestEngineDisjointSplit(unittest.TestCase):
    def test_no_overlap_and_all_engines_kept(self):
        engines = list(range(1, 51))
        tr, te = engine_disjoint_split(engines, test_fraction=0.2, seed=0)
        self.assertTrue(assert_no_engine_overlap(tr, te))
        self.assertEqual(sorted(tr + te), engines)
        self.assertEqual(len(te), 10)
        self.assertEqual(len(tr), 40)

    def test_deterministic_same_seed(self):
        engines = list(range(1, 31))
        a = engine_disjoint_split(engines, 0.25, seed=7)
        b = engine_disjoint_split(engines, 0.25, seed=7)
        self.assertEqual(a, b)

    def test_overlap_detector_fires(self):
        with self.assertRaises(AssertionError):
            assert_no_engine_overlap([1, 2, 3], [3, 4])

    def test_bad_fraction_rejected(self):
        with self.assertRaises(ValueError):
            engine_disjoint_split([1, 2, 3], test_fraction=1.0)


class TestWindowFeatures(unittest.TestCase):
    def test_shape_and_last_value(self):
        df = _fake_df({1: 40})
        feats = window_features(df, end_pos=39, window=30)
        self.assertEqual(feats.shape, (72,))  # 24 last + 24 mean + 24 std
        # last-cycle block: s1 at cycle 40 equals 40.0 in the fake frame
        idx = 3 + 0  # op1..op3 then s1
        self.assertAlmostEqual(feats[idx], 40.0)

    def test_backward_looking_only(self):
        df = _fake_df({1: 40})
        before = window_features(df, end_pos=19, window=30)
        df2 = df.copy()
        df2.loc[df2.cycle > 20, "s1"] = 99999.0  # corrupt the future
        after = window_features(df2, end_pos=19, window=30)
        np.testing.assert_allclose(before, after)


class TestNasaScore(unittest.TestCase):
    def test_perfect_is_zero(self):
        self.assertEqual(nasa_score([10.0, 20.0], [10.0, 20.0]), 0.0)

    def test_late_punished_more_than_early(self):
        late = nasa_score([100.0], [110.0])   # d=+10 -> exp(1)-1
        early = nasa_score([100.0], [90.0])   # d=-10 -> exp(10/13)-1
        self.assertGreater(late, early)


if __name__ == "__main__":
    unittest.main()
