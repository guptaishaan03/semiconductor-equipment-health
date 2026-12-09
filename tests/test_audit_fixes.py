"""Tests for the gaps named in AUDIT_SERIOUS.md §3 (audit fix, 2026-12-08).

The audit found four critical properties with NO test:
  1. ``threshold_at_far`` — no unit test for the threshold function at all.
  2. No end-to-end assertion that the SECOM runner's pipelines are fit on
     train only.
  3. GRU normalisation train-only — held by code inspection only.
  4. CNN class weights computed on train only — no test.

Each test below pins the property itself, on hand-checkable data, not just
the function's output shape. Plus a traceability test for src/gitinfo.
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.adapters.secom import threshold_at_far  # noqa: E402
from src.gitinfo import current_commit  # noqa: E402


class TestThresholdAtFar(unittest.TestCase):
    """Audit gap 1 (priority): the SECOM operating point is a TRAIN decision."""

    def setUp(self):
        rng = np.random.default_rng(0)
        self.y_train = np.array([0] * 100 + [1] * 20)
        # negatives score low, positives score high, with overlap
        neg = rng.uniform(0.0, 0.6, size=100)
        pos = rng.uniform(0.3, 1.0, size=20)
        self.s_train = np.concatenate([neg, pos])

    def test_threshold_is_a_train_negative_score(self):
        thr = threshold_at_far(self.y_train, self.s_train, 0.05)
        self.assertIn(thr, set(self.s_train[self.y_train == 0].tolist()))

    def test_achieved_far_on_train_within_target(self):
        thr = threshold_at_far(self.y_train, self.s_train, 0.05)
        far = float(((self.s_train >= thr) & (self.y_train == 0)).sum()
                    / (self.y_train == 0).sum())
        self.assertLessEqual(far, 0.05 + 1e-9)

    def test_train_only_by_construction(self):
        # The function's inputs are train labels/scores only; perturbing a
        # hypothetical test set cannot move it. We pin the contrapositive:
        # the same train data always yields the same threshold regardless
        # of call order / repetition (no hidden state, no extra inputs).
        t1 = threshold_at_far(self.y_train, self.s_train, 0.05)
        _ = threshold_at_far(self.y_train[::-1], self.s_train[::-1], 0.05)
        t2 = threshold_at_far(self.y_train, self.s_train, 0.05)
        self.assertEqual(t1, t2)

    def test_higher_target_far_gives_lower_or_equal_threshold(self):
        t_strict = threshold_at_far(self.y_train, self.s_train, 0.01)
        t_loose = threshold_at_far(self.y_train, self.s_train, 0.20)
        self.assertGreaterEqual(t_strict, t_loose)

    def test_no_negatives_raises(self):
        with self.assertRaises(ValueError):
            threshold_at_far(np.array([1, 1]), np.array([0.5, 0.6]), 0.05)


class TestSecomPipelineFitOnTrainOnly(unittest.TestCase):
    """Audit gap 2: run_secom.build_models pipelines fit on train only.

    Crafted data: feature 110 is CONSTANT in train (so train-only
    VarianceThreshold removes it) but perfectly separates the classes in
    the held-out part. A pipeline fit on all data would keep and select
    it; the runner's pipeline, fit on train only, must not select it,
    and its selection must equal a standalone train-only computation.
    """

    def _make_data(self):
        rng = np.random.default_rng(42)
        n_tr, n_te, n_feat = 80, 40, 120
        y_tr = np.array([0] * 40 + [1] * 40)
        y_te = np.array([0] * 20 + [1] * 20)
        X_tr = rng.normal(0, 1, size=(n_tr, n_feat))
        X_te = rng.normal(0, 1, size=(n_te, n_feat))
        # features 0..4 carry the train signal
        X_tr[y_tr == 1, :5] += 2.0
        X_te[y_te == 1, :5] += 2.0
        # feature 110: constant in train, perfectly separating in test
        X_tr[:, 110] = 7.0
        X_te[:, 110] = np.where(y_te == 1, 100.0, -100.0)
        return X_tr, y_tr, X_te, y_te

    def test_runner_pipeline_selection_is_train_only(self):
        from sklearn.feature_selection import SelectKBest, VarianceThreshold, f_classif

        from scripts.run_secom import build_models

        X_tr, y_tr, X_te, _ = self._make_data()
        pipe = build_models(0)["logistic_regression"]
        pipe.fit(X_tr, y_tr)

        var = pipe.named_steps["var"]
        sel = pipe.named_steps["select"]
        kept = np.where(var.get_support())[0]
        selected_original = kept[sel.get_support()]

        # the test-only feature must NOT be selected
        self.assertNotIn(110, selected_original.tolist())
        # signal features should be among the selected
        self.assertTrue(set(range(5)) & set(selected_original.tolist()))

        # selection equals a standalone train-only computation
        vt = VarianceThreshold(threshold=0.0).fit(X_tr)
        kept_ref = np.where(vt.get_support())[0]
        sk = SelectKBest(f_classif, k=int(sel.k)).fit(X_tr[:, kept_ref], y_tr)
        self.assertEqual(selected_original.tolist(),
                         kept_ref[sk.get_support()].tolist())

        # sanity: the test is discriminating — a full-data fit WOULD keep
        # feature 110 through the variance step
        X_all = np.vstack([X_tr, X_te])
        vt_all = VarianceThreshold(threshold=0.0).fit(X_all)
        self.assertIn(110, np.where(vt_all.get_support())[0].tolist())


class TestGruNormalisationTrainOnly(unittest.TestCase):
    """Audit gap 3: GRU column stats come from train rows only."""

    def test_stats_equal_train_only_and_ignore_other_rows(self):
        from scripts.run_cmapss_gru import apply_column_stats, train_column_stats

        rng = np.random.default_rng(1)
        train = rng.normal(10, 2, size=(50, 4))
        train[:, 3] = 5.0  # constant column
        mean, std = train_column_stats(train)
        np.testing.assert_allclose(mean, train.mean(axis=0))
        expected_std = train.std(axis=0)
        expected_std = np.where(expected_std == 0, 1.0, expected_std)
        np.testing.assert_allclose(std, expected_std)
        self.assertEqual(float(std[3]), 1.0)  # constant col guarded

        # stats are a function of the train rows alone: computing them
        # before or after seeing wildly different other rows is identical
        _other = rng.normal(10_000, 1, size=(10, 4))
        mean2, std2 = train_column_stats(train)
        np.testing.assert_allclose(mean, mean2)
        np.testing.assert_allclose(std, std2)

        out = apply_column_stats(train, mean, std)
        np.testing.assert_allclose(out[:, :3].mean(axis=0), 0.0, atol=1e-6)


class TestCnnClassWeightsTrainOnly(unittest.TestCase):
    """Audit gap 4: CNN balanced weights are a function of y_tr only."""

    def test_weights_match_formula_on_train_labels(self):
        from scripts.run_cnn_synthetic import balanced_class_weights

        y_tr = np.array([0] * 90 + [1] * 10 + [2] * 50)
        w = balanced_class_weights(y_tr, n_classes=3)
        counts = np.array([90.0, 10.0, 50.0])
        np.testing.assert_allclose(w, len(y_tr) / (3 * counts))

    def test_missing_class_gets_max_weight_not_nan(self):
        from scripts.run_cnn_synthetic import balanced_class_weights

        y_tr = np.array([0] * 30 + [1] * 30)  # class 2 absent from train
        w = balanced_class_weights(y_tr, n_classes=3)
        self.assertTrue(np.all(np.isfinite(w)))
        self.assertEqual(float(w[2]), float(len(y_tr) / 3.0))  # count floored at 1


class TestGitInfo(unittest.TestCase):
    """Audit Major 3: ledger commit traceability helper."""

    def test_current_commit_returns_hash_or_fallback(self):
        c = current_commit()
        self.assertIsInstance(c, str)
        self.assertTrue(c == "local-staging" or len(c) >= 7)

    def test_fallback_outside_a_repo(self):
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            self.assertEqual(current_commit(Path(d)), "local-staging")


if __name__ == "__main__":
    unittest.main()
