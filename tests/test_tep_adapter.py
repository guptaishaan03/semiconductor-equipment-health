"""Tests for the TEP adapter: quality counts, per-run summaries,
run-disjoint split — on a tiny hand-made raw frame (2 faults x 2 runs
x 4 samples, 3 variables)."""

import unittest

import numpy as np
import pandas as pd

from src.adapters.tep import (assert_no_run_overlap, data_quality_report,
                              run_disjoint_split, run_id_of,
                              run_summary_features)

VARS = ["xmeas_1", "xmeas_2", "xmv_1"]


def tiny_frame():
    rows = []
    for fault in (0, 1):
        for run in (1, 2):
            for sample in range(1, 5):
                rows.append({"faultNumber": float(fault),
                             "simulationRun": float(run), "sample": sample,
                             "xmeas_1": float(sample),          # 1..4 each run
                             "xmeas_2": 7.0,                     # constant
                             "xmv_1": float(fault * 10 + sample)})
    df = pd.DataFrame(rows)
    df.loc[0, "xmeas_1"] = np.nan  # one missing cell
    return df


class TestTepQuality(unittest.TestCase):
    def setUp(self):
        self.rep = data_quality_report(tiny_frame(), VARS)

    def test_counts(self):
        self.assertEqual(self.rep["n_rows"], 16)
        self.assertEqual(self.rep["n_runs"], 4)
        self.assertEqual(self.rep["runs_per_fault"], {0: 2, 1: 2})
        self.assertEqual(self.rep["rows_per_run_min"], 4)
        self.assertEqual(self.rep["rows_per_run_max"], 4)
        self.assertEqual(self.rep["missing_cells"], 1)
        self.assertEqual(self.rep["duplicate_fault_run_sample_rows"], 0)

    def test_constant_variable(self):
        self.assertEqual(self.rep["constant_variables"], ["xmeas_2"])


class TestRunSummaries(unittest.TestCase):
    def setUp(self):
        self.summ = run_summary_features(tiny_frame(), VARS)

    def test_shape_and_ids(self):
        self.assertEqual(len(self.summ), 4)
        self.assertEqual(run_id_of(1, 2), "fault01_run002")
        self.assertIn("fault00_run001", set(self.summ["run_id"]))
        self.assertEqual(set(self.summ["n_samples"]), {4})

    def test_summary_values(self):
        row = self.summ[self.summ["run_id"] == "fault01_run001"].iloc[0]
        # xmv_1 for fault 1 = 11,12,13,14 -> mean 12.5
        self.assertAlmostEqual(row["mean_xmv_1"], 12.5)
        self.assertAlmostEqual(row["mean_xmeas_2"], 7.0)
        self.assertAlmostEqual(row["std_xmeas_2"], 0.0)


class TestRunSplit(unittest.TestCase):
    def test_stratified_no_overlap_deterministic(self):
        rows = [{"run_id": run_id_of(f, r), "fault": f}
                for f in (0, 1) for r in range(1, 11)]
        summ = pd.DataFrame(rows)
        tr, te = run_disjoint_split(summ, test_fraction=0.3, seed=0)
        assert_no_run_overlap(tr, te)
        self.assertEqual(sorted(tr + te), sorted(summ["run_id"]))
        self.assertTrue(any(s.startswith("fault00") for s in te))
        self.assertTrue(any(s.startswith("fault01") for s in te))
        tr2, te2 = run_disjoint_split(summ, test_fraction=0.3, seed=0)
        self.assertEqual((tr, te), (tr2, te2))


if __name__ == "__main__":
    unittest.main()
