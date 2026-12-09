"""Tests for the SKAB adapter: data-quality counts, episode scoring,
series-disjoint split — all on tiny hand-made frames."""

import unittest

import numpy as np
import pandas as pd

from src.adapters.skab import (assert_no_series_overlap, contiguous_runs,
                               data_quality_report, evaluate_episodes,
                               evaluate_pointwise, fit_robust_zscore,
                               series_disjoint_split, threshold_at_quantile,
                               zscore_max_score)

SENSORS = ["Accelerometer1RMS", "Accelerometer2RMS", "Current", "Pressure",
           "Temperature", "Thermocouple", "Voltage", "Volume Flow RateRMS"]


def tiny_table():
    """2 series x 6 rows. Series a/0: one anomaly episode at rows 2-3.
    Series b/0: no anomaly, and it is the series without label columns."""
    rows = []
    for i in range(6):
        rows.append({"series_id": "a/0", "timestamp": pd.Timestamp("2020-01-01") + pd.Timedelta(seconds=i),
                     **{c: float(i) for c in SENSORS},
                     "anomaly": 1 if i in (2, 3) else 0,
                     "changepoint": 1 if i == 2 else 0, "labels_present": True})
    for i in range(6):
        rows.append({"series_id": "b/0", "timestamp": pd.Timestamp("2020-01-02") + pd.Timedelta(seconds=i),
                     **{c: 1.0 for c in SENSORS},
                     "anomaly": 0, "changepoint": 0, "labels_present": False})
    df = pd.DataFrame(rows)
    df.loc[0, "Current"] = np.nan  # one missing cell
    return df


class TestSkabQuality(unittest.TestCase):
    def setUp(self):
        self.rep = data_quality_report(tiny_table(), SENSORS)

    def test_counts(self):
        self.assertEqual(self.rep["n_series"], 2)
        self.assertEqual(self.rep["n_rows"], 12)
        self.assertEqual(self.rep["missing_cells"], 1)
        self.assertEqual(self.rep["total_anomaly_episodes"], 1)
        self.assertAlmostEqual(self.rep["anomaly_share_overall"], 2 / 12, places=4)

    def test_no_anomaly_and_unlabelled_series(self):
        self.assertEqual(self.rep["series_with_no_anomaly"], ["b/0"])
        self.assertEqual(self.rep["series_without_label_columns"], ["b/0"])


class TestEpisodes(unittest.TestCase):
    def test_runs(self):
        self.assertEqual(contiguous_runs([0, 1, 1, 0, 1]), [(1, 2), (4, 4)])
        self.assertEqual(contiguous_runs([0, 0]), [])
        self.assertEqual(contiguous_runs([1, 1]), [(0, 1)])

    def test_detected_and_false_alarm(self):
        y = [0, 0, 1, 1, 0, 0, 0]
        alert = [1, 0, 0, 1, 0, 1, 1]  # FA run at 0; hit inside episode; FA run at 5-6
        ev = evaluate_episodes(y, alert)
        self.assertEqual(ev["n_episodes"], 1)
        self.assertEqual(ev["detected"], 1)
        self.assertEqual(ev["false_alarm_episodes"], 2)

    def test_missed_episode(self):
        ev = evaluate_episodes([0, 1, 1, 0], [0, 0, 0, 0])
        self.assertEqual(ev["detected"], 0)
        self.assertEqual(ev["false_alarm_episodes"], 0)

    def test_pointwise(self):
        pw = evaluate_pointwise([1, 1, 0, 0], [1, 0, 1, 0])
        self.assertEqual((pw["tp"], pw["fp"], pw["fn"]), (1, 1, 1))
        self.assertAlmostEqual(pw["f1"], 0.5)


class TestSeriesSplit(unittest.TestCase):
    def test_no_overlap_and_stratified(self):
        ids = ([f"valve1/{i}" for i in range(10)] + [f"other/{i}" for i in range(10)]
               + ["anomaly-free/anomaly-free"])
        tr, te = series_disjoint_split(ids, test_fraction=0.3, seed=0)
        assert_no_series_overlap(tr, te)
        self.assertEqual(sorted(tr + te), sorted(ids))
        # lone anomaly-free series stays in train by design
        self.assertIn("anomaly-free/anomaly-free", tr)
        self.assertTrue(any(s.startswith("valve1/") for s in te))
        tr2, te2 = series_disjoint_split(ids, test_fraction=0.3, seed=0)
        self.assertEqual((tr, te), (tr2, te2))  # deterministic


class TestRobustZScore(unittest.TestCase):
    def test_outlier_scores_highest(self):
        rng = np.random.default_rng(0)
        X = rng.normal(0, 1, size=(200, 8))
        stats = fit_robust_zscore(X)
        scores = zscore_max_score(np.vstack([X[:5], [[10.0] * 8]]), stats)
        self.assertEqual(int(np.argmax(scores)), 5)
        thr = threshold_at_quantile(scores, 0.99)
        self.assertGreater(scores[-1], thr)


if __name__ == "__main__":
    unittest.main()
