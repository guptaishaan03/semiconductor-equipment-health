"""SECOM chapter run: load -> data-quality report -> split BOTH ways ->
baselines -> evaluate -> append ledger rows.

    venv/bin/python scripts/run_secom.py

Hard gates honoured here (context/README.md):
  - split BEFORE any preprocessing; imputation / variance threshold /
    feature selection / scaling are fit on train only, inside sklearn
    Pipelines (Park et al. 2024, Batch B #16 — the paper that calls out
    oversampling-before-split leakage on this very dataset)
  - the 5% false-alarm operating point is set on TRAIN scores only and
    applied unchanged to test (van Kollenburg et al. 2024, Batch B #17)
  - PR-AUC headline with its no-skill baseline (= test fail rate) always
    printed next to it; recall at the operating point, geometric mean and
    the confusion matrix always reported; accuracy secondary, never alone
    (Saito & Rehmsmeier 2015, Batch C #14)
  - single seed (0): this is a baseline smoke run, and every ledger row
    says so — headline claims need 3-5 seeds per the hard gates

Splits:
  (a) random_stratified — sklearn StratifiedShuffleSplit, test 20%
  (b) time_based        — earliest 80% by timestamp train, latest 20% test
"""

from __future__ import annotations

import argparse
import csv
import json
import platform
import sys
from datetime import date
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, VarianceThreshold, f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.gitinfo import current_commit  # noqa: E402
from src.adapters.secom import (evaluate_binary, load_secom,  # noqa: E402
                                threshold_at_far)

ROOT = Path(__file__).resolve().parent.parent
LEDGER = ROOT / "experiments" / "ledger.csv"
LEDGER_FIELDS = ["date", "commit", "data_version", "split", "config", "seed",
                 "runs", "metric_definition", "mean", "std", "hardware",
                 "conclusion"]
DATA_VERSION = ("SECOM UCI doi:10.24432/C54305 CC BY 4.0 "
                "(secom.data + secom_labels.data, downloaded 2026-12-08)")
TARGET_FAR = 0.05
SEED = 0
TEST_FRACTION = 0.2
K_FEATURES = 100


def build_models(seed: int = SEED):
    """Preprocessing lives inside the pipelines -> fit on train only."""
    def pre(scaled: bool):
        steps = [("imputer", SimpleImputer(strategy="median")),
                 ("var", VarianceThreshold(threshold=0.0)),
                 ("select", SelectKBest(f_classif, k=K_FEATURES))]
        if scaled:
            steps.append(("scaler", StandardScaler()))
        return steps

    return {
        "logistic_regression": Pipeline(pre(True) + [
            ("clf", LogisticRegression(max_iter=1000,
                                       class_weight="balanced"))]),
        "random_forest": Pipeline(pre(False) + [
            ("clf", RandomForestClassifier(n_estimators=300,
                                           class_weight="balanced",
                                           random_state=seed, n_jobs=-1))]),
    }


def run_one_seed(seed: int = SEED, verbose: bool = True) -> dict:
    """Run both splits x all models for one seed; return the summary dict.

    The seed drives the random stratified split and the random forest.
    The time-based split itself is deterministic (same for every seed);
    on that split logistic regression is also deterministic, so only the
    random forest varies there — that is expected, not a bug.
    """
    data = load_secom(ROOT / "data" / "raw" / "secom")
    if verbose:
        print("=== SECOM data-quality report ===")
        print(json.dumps(data.report, indent=2, default=str))

    X, y = data.X, data.y
    ts_order = data.table["time_order"].to_numpy()

    sss = StratifiedShuffleSplit(n_splits=1, test_size=TEST_FRACTION,
                                 random_state=seed)
    rnd_tr, rnd_te = next(sss.split(X, y))
    time_sorted = np.argsort(ts_order, kind="stable")
    cut = int(len(y) * (1 - TEST_FRACTION))
    splits = {
        "random_stratified": (np.sort(rnd_tr), np.sort(rnd_te)),
        "time_based": (time_sorted[:cut], time_sorted[cut:]),
    }

    summary = {}
    for split_name, (tr, te) in splits.items():
        if verbose:
            print(f"\n=== split={split_name}  train={len(tr)} test={len(te)} "
                  f"test_fail_rate={y[te].mean():.4f} ===")
        summary[split_name] = {}
        # always-pass floor: constant score 0, threshold 0.5 -> never alarms
        res = evaluate_binary(y[te], np.zeros(len(te)), threshold=0.5)
        if verbose:
            print(f"  always_pass: {res}")
        summary[split_name]["always_pass"] = res
        for name, model in build_models(seed).items():
            model.fit(X[tr], y[tr])
            s_tr = model.predict_proba(X[tr])[:, 1]
            s_te = model.predict_proba(X[te])[:, 1]
            thr = threshold_at_far(y[tr], s_tr, TARGET_FAR)
            res = evaluate_binary(y[te], s_te, thr)
            if verbose:
                print(f"  {name}: {res}")
            summary[split_name][name] = res
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=SEED,
                    help="split + random-forest seed (default 0, as before)")
    args = ap.parse_args()
    seed = args.seed

    summary = run_one_seed(seed)
    hardware = (f"{platform.system()} {platform.machine()}, "
                f"python {platform.python_version()}")
    rows = []
    for split_name, results in summary.items():
        for model_name, r in results.items():
            rows.append({
                "date": str(date.today()),
                "commit": current_commit(),
                "data_version": DATA_VERSION,
                "split": split_name,
                "config": f"configs/secom_baseline.json; model={model_name}",
                "seed": seed,
                "runs": 1,
                "metric_definition": (
                    "pr_auc headline (no-skill = test fail rate); recall at "
                    "threshold set on train for 5% FAR, geometric mean and "
                    "confusion matrix in conclusion; accuracy secondary"),
                "mean": r["pr_auc"],
                "std": 0.0,
                "hardware": hardware,
                "conclusion": (
                    f"SECOM chapter, {split_name} split, single-seed baseline "
                    f"smoke (seed {seed}, commit=local-staging, no git repo yet) — "
                    f"NOT a headline claim. no_skill_pr_auc="
                    f"{r['pr_auc_no_skill_baseline']}, recall@5%FAR(train-set)="
                    f"{r['recall_at_threshold']} (test FAR="
                    f"{r['false_alarm_rate_at_threshold']}), GM="
                    f"{r['geometric_mean']}, confusion[[TN,FP],[FN,TP]]="
                    f"{r['confusion_matrix [[TN,FP],[FN,TP]]']}, "
                    f"accuracy={r['accuracy_secondary']} (secondary)."),
            })

    write_header = not LEDGER.exists() or LEDGER.stat().st_size == 0
    with open(LEDGER, "a", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=LEDGER_FIELDS)
        if write_header:
            writer.writeheader()
        writer.writerows(rows)
    print(f"\nappended {len(rows)} rows to {LEDGER}")
    print(json.dumps({s: {m: r["pr_auc"] for m, r in v.items()}
                      for s, v in summary.items()}, indent=2))


if __name__ == "__main__":
    main()
