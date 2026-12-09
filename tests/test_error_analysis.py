"""Tests for the Pass 2 error-analysis grouping functions.

Tiny hand-made records with known categories, so every count is
checkable by eye. The grouping functions are pure (scripts/error_analysis.py);
the real-data runs are not re-run here.
"""

import unittest

from scripts.error_analysis import (categorise_cmapss_engine,
                                    categorise_secom_failure,
                                    rank_engines_worst_first,
                                    summarise_engine_groups,
                                    summarise_groups)

MISSING_THR = 20  # hand-set threshold for the fake SECOM records


def secom_rec(**kw):
    rec = {"error_type": "missed_fail", "missing_cells": 0,
           "test_time_fraction": 0.5, "margin": 0.2}
    rec.update(kw)
    return rec


class TestSecomCategorise(unittest.TestCase):
    def test_plain_missed_fail_is_other(self):
        cats = categorise_secom_failure(secom_rec(), MISSING_THR)
        self.assertEqual(cats, ["missed_fail", "other"])

    def test_high_missingness_at_threshold(self):
        cats = categorise_secom_failure(
            secom_rec(missing_cells=20, error_type="false_alarm"), MISSING_THR)
        self.assertIn("high_missingness", cats)
        self.assertIn("false_alarm", cats)
        self.assertNotIn("other", cats)

    def test_below_missing_threshold_not_flagged(self):
        cats = categorise_secom_failure(secom_rec(missing_cells=19), MISSING_THR)
        self.assertNotIn("high_missingness", cats)

    def test_late_and_confident_stack(self):
        cats = categorise_secom_failure(
            secom_rec(test_time_fraction=0.9, margin=0.45), MISSING_THR)
        self.assertIn("late_in_test_period", cats)
        self.assertIn("confident_error", cats)
        self.assertNotIn("borderline_score", cats)

    def test_borderline(self):
        cats = categorise_secom_failure(secom_rec(margin=0.03), MISSING_THR)
        self.assertIn("borderline_score", cats)
        self.assertNotIn("confident_error", cats)


class TestSecomSummarise(unittest.TestCase):
    def test_counts_and_order(self):
        records = [
            secom_rec(missing_cells=30),                    # missed + high-miss
            secom_rec(missing_cells=25, margin=0.5),        # missed + high-miss + confident
            secom_rec(error_type="false_alarm", margin=0.02),  # alarm + borderline
        ]
        groups = summarise_groups(records, MISSING_THR)
        counts = dict(groups)
        self.assertEqual(counts["missed_fail"], 2)
        self.assertEqual(counts["high_missingness"], 2)
        self.assertEqual(counts["false_alarm"], 1)
        self.assertEqual(counts["borderline_score"], 1)
        self.assertEqual(counts["confident_error"], 1)
        # biggest first; the two count-2 groups tie-break alphabetically
        self.assertEqual(groups[0], ("high_missingness", 2))
        self.assertEqual(groups[1], ("missed_fail", 2))
        # error types split the set exactly
        self.assertEqual(counts["missed_fail"] + counts["false_alarm"], 3)

    def test_empty(self):
        self.assertEqual(summarise_groups([], MISSING_THR), [])


def engine_rec(**kw):
    rec = {"engine_id": 1, "life_cycles": 100, "true_rul": 50.0,
           "pred_rul": 50.0, "error": 0.0, "abs_error": 0.0}
    rec.update(kw)
    return rec


class TestCmapssCategorise(unittest.TestCase):
    def test_late_short_very_large(self):
        cats = categorise_cmapss_engine(
            engine_rec(error=60.0, abs_error=60.0, life_cycles=80),
            median_life=150)
        self.assertEqual(cats, ["late_prediction", "short_life", "very_large_error"])

    def test_early_long_large(self):
        cats = categorise_cmapss_engine(
            engine_rec(error=-35.0, abs_error=35.0, life_cycles=200),
            median_life=150)
        self.assertEqual(cats, ["early_prediction", "long_life", "large_error"])

    def test_exact_moderate(self):
        cats = categorise_cmapss_engine(
            engine_rec(error=0.0, abs_error=0.0, life_cycles=200),
            median_life=150)
        self.assertEqual(cats, ["exact_prediction", "long_life", "moderate_error"])

    def test_median_life_boundary_is_short(self):
        cats = categorise_cmapss_engine(
            engine_rec(error=5.0, abs_error=5.0, life_cycles=150),
            median_life=150)
        self.assertIn("short_life", cats)


class TestCmapssSummariseAndRank(unittest.TestCase):
    def setUp(self):
        self.records = [
            engine_rec(engine_id=1, error=60.0, abs_error=60.0, life_cycles=80),
            engine_rec(engine_id=2, error=-40.0, abs_error=40.0, life_cycles=90),
            engine_rec(engine_id=3, error=10.0, abs_error=10.0, life_cycles=300),
        ]

    def test_summarise(self):
        groups = dict(summarise_engine_groups(self.records, median_life=150))
        self.assertEqual(groups["late_prediction"], 2)
        self.assertEqual(groups["early_prediction"], 1)
        self.assertEqual(groups["short_life"], 2)
        self.assertEqual(groups["long_life"], 1)
        self.assertEqual(groups["very_large_error"], 1)
        self.assertEqual(groups["large_error"], 1)
        self.assertEqual(groups["moderate_error"], 1)

    def test_rank_worst_first(self):
        ranked = rank_engines_worst_first(self.records)
        self.assertEqual([r["engine_id"] for r in ranked], [1, 2, 3])

    def test_rank_ties_by_engine_id(self):
        recs = [engine_rec(engine_id=9, abs_error=20.0),
                engine_rec(engine_id=4, abs_error=20.0)]
        ranked = rank_engines_worst_first(recs)
        self.assertEqual([r["engine_id"] for r in ranked], [4, 9])


if __name__ == "__main__":
    unittest.main()
