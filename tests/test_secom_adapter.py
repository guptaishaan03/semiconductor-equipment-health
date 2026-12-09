"""Tests for the SECOM adapter's data-quality checks.

Hand-made tiny frame with known problems, so every count is checkable
by eye:
  rows 0..5, sensors s0..s3
  - s0 has a missing cell (row 2)
  - s1 is constant (7.0 everywhere)
  - rows 3 and 4 are exact duplicates with the SAME label
  - rows 0 and 5 are exact duplicates with CONFLICTING labels
Near-constant needs >=99% dominance, so the tiny frame uses a separate
100-row check for that class.
"""

import unittest

import numpy as np
import pandas as pd

from src.adapters.secom import (data_quality_report,
                                fail_rate_by_time_quarters)


def tiny_frame():
    X = pd.DataFrame({
        "s0": [1.0, 2.0, np.nan, 4.0, 4.0, 1.0],
        "s1": [7.0, 7.0, 7.0, 7.0, 7.0, 7.0],          # constant
        "s2": [0.5, 0.6, 0.7, 0.8, 0.8, 0.5],
        "s3": [10.0, 20.0, 30.0, 40.0, 40.0, 10.0],
    })
    y = np.array([0, 0, 0, 1, 1, 1])  # rows 0/5 identical X, labels differ
    ts = pd.to_datetime(["2008-07-19 10:00", "2008-07-19 11:00",
                         "2008-07-19 12:00", "2008-07-19 13:00",
                         "2008-07-19 14:00", "2008-07-19 15:00"])
    return X, y, ts


class TestDataQualityReport(unittest.TestCase):
    def setUp(self):
        X, y, ts = tiny_frame()
        self.rep = data_quality_report(X, y, ts)

    def test_shape_and_missing(self):
        self.assertEqual(self.rep["n_rows"], 6)
        self.assertEqual(self.rep["n_sensors"], 4)
        self.assertEqual(self.rep["missing_cells"], 1)
        self.assertEqual(self.rep["columns_with_missing"], 1)
        self.assertEqual(self.rep["rows_with_any_missing"], 1)

    def test_constant_sensor_detected(self):
        self.assertEqual(self.rep["constant_sensors"], ["s1"])
        self.assertEqual(self.rep["n_constant_sensors"], 1)
        self.assertEqual(self.rep["n_all_missing_sensors"], 0)

    def test_duplicates_and_conflicts(self):
        # extra copies: row 4 (dup of 3) + row 5 (dup of 0) = 2
        self.assertEqual(self.rep["duplicate_rows_extra_copies"], 2)
        # only the rows 0/5 group disagrees on the label
        self.assertEqual(self.rep["conflicting_duplicate_groups"], 1)
        self.assertEqual(self.rep["conflicting_duplicate_rows"], 2)

    def test_label_balance(self):
        self.assertEqual(self.rep["n_pass"], 3)
        self.assertEqual(self.rep["n_fail"], 3)
        self.assertEqual(self.rep["fail_rate"], 0.5)

    def test_timestamps_monotonic(self):
        t = self.rep["timestamp"]
        self.assertTrue(t["monotonic_nondecreasing"])
        self.assertEqual(t["n_out_of_order_steps"], 0)
        self.assertEqual(t["n_equal_timestamp_steps"], 0)

    def test_out_of_order_detected(self):
        X, y, ts = tiny_frame()
        ts = list(ts)
        ts[3], ts[4] = ts[4], ts[3]  # swap -> one backwards step
        rep = data_quality_report(X, y, ts)
        self.assertFalse(rep["timestamp"]["monotonic_nondecreasing"])
        self.assertEqual(rep["timestamp"]["n_out_of_order_steps"], 1)


class TestNearConstantAndAllMissing(unittest.TestCase):
    def test_near_constant_and_all_missing(self):
        rng = np.random.default_rng(0)
        X = pd.DataFrame({
            "nc": [1.0] * 99 + [2.0],               # 99% one value
            "gone": [np.nan] * 100,                  # all missing
            "ok": rng.normal(size=100),
        })
        y = np.zeros(100, dtype=int)
        rep = data_quality_report(X, y)
        self.assertEqual(rep["near_constant_sensors"], ["nc"])
        self.assertEqual(rep["all_missing_sensors"], ["gone"])
        self.assertIn("gone", rep["constant_sensors"])


class TestDriftQuarters(unittest.TestCase):
    def test_quarters_cover_all_rows_and_rates(self):
        y = np.array([1, 1, 0, 0, 0, 0, 0, 0])  # fails all in first half
        ts = pd.date_range("2008-07-19", periods=8, freq="h")
        q = fail_rate_by_time_quarters(y, ts)
        self.assertEqual(sum(d["n"] for d in q), 8)
        self.assertEqual(q[0]["fail_rate"], 1.0)
        self.assertEqual(q[-1]["fail_rate"], 0.0)


if __name__ == "__main__":
    unittest.main()
