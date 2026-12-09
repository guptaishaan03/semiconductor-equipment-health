"""TEP chapter run: load training .RData files -> per-run summaries ->
data-quality report -> split BY RUN -> baselines -> append ledger rows.

    venv/bin/python scripts/run_tep.py

Uses the two TRAINING files (fault-free = fault 0 only; faulty =
faults 1..20). The testing files are downloaded and carded but not
used in this split evaluation — the run-disjoint split inside the
training runs is the honest internal evaluation.

Hard gates honoured (context/README.md):
  - split is by composite RUN (fault, simulationRun), never by row —
    rows of one run are one trajectory; a row split would leak the
    same trajectory into both sides (stated in every ledger row)
  - scaling is fit on train runs only, inside sklearn Pipelines
  - headline for binary rows = binary macro-F1 (normal runs are only
    500 of 10,500 — accuracy would flatter the fault class); headline
    for the multiclass row = macro-F1 over 21 faults; accuracy is
    secondary, never alone
  - faults 3, 9, 15 are near-undetectable BY DESIGN in TEP (Rieth et
    al. 2017) — per-fault recall is printed so they are visible, not
    averaged away silently
  - single seed (0): baseline smoke run, every ledger row says so
"""

from __future__ import annotations

import csv
import json
import platform
import sys
from datetime import date
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (balanced_accuracy_score, f1_score,
                             precision_score, recall_score)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.gitinfo import current_commit  # noqa: E402
from src.adapters.tep import load_tep_summaries, run_disjoint_split  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
LEDGER = ROOT / "experiments" / "ledger.csv"
LEDGER_FIELDS = ["date", "commit", "data_version", "split", "config", "seed",
                 "runs", "metric_definition", "mean", "std", "hardware",
                 "conclusion"]
DATA_VERSION = ("TEP Rieth et al. 2017, Harvard Dataverse "
                "doi:10.7910/DVN/6C3JR1, CC0 (TEP_FaultFree_Training.RData + "
                "TEP_Faulty_Training.RData, downloaded 2026-12-08)")
SEED = 0
TEST_FRACTION = 0.3
FILES = ["TEP_FaultFree_Training.RData", "TEP_Faulty_Training.RData"]


def main() -> None:
    data = load_tep_summaries(ROOT / "data" / "raw" / "tep", FILES)
    rep = data.report
    print("=== TEP data-quality report (summary) ===")
    print(json.dumps({k: v for k, v in rep.items() if k != "per_file"},
                     indent=2, default=str))
    for name, frep in rep["per_file"].items():
        print(f"  {name}: rows={frep['n_rows']} runs={frep['n_runs']} "
              f"faults={frep['faults_present'][:3]}... "
              f"missing={frep['missing_cells']} "
              f"constant={frep['constant_variables']}")

    summ = data.summaries
    feats = data.features
    train_ids, test_ids = run_disjoint_split(summ, test_fraction=TEST_FRACTION,
                                             seed=SEED)
    tr = summ[summ["run_id"].isin(train_ids)]
    te = summ[summ["run_id"].isin(test_ids)]
    print(f"\nrun split (seed {SEED}): train={len(tr)} runs, test={len(te)} runs "
          f"(test normal={(te['fault'] == 0).sum()}, faulty={(te['fault'] > 0).sum()})")

    Xtr, Xte = tr[feats].to_numpy(dtype=float), te[feats].to_numpy(dtype=float)
    ytr_bin = (tr["fault"] > 0).astype(int).to_numpy()
    yte_bin = (te["fault"] > 0).astype(int).to_numpy()
    ytr_mc = tr["fault"].astype(int).to_numpy()
    yte_mc = te["fault"].astype(int).to_numpy()

    hardware = (f"{platform.system()} {platform.machine()}, "
                f"python {platform.python_version()}")
    results = {}

    # floor: always normal (never fault)
    pred = np.zeros(len(te), dtype=int)
    results["always_normal"] = {
        "task": "binary", "macro_f1": f1_score(yte_bin, pred, average="macro", zero_division=0),
        "fault_f1": f1_score(yte_bin, pred, average="binary", zero_division=0),
        "fault_precision": precision_score(yte_bin, pred, zero_division=0),
        "fault_recall": recall_score(yte_bin, pred, zero_division=0),
        "balanced_accuracy": balanced_accuracy_score(yte_bin, pred),
        "accuracy": float((pred == yte_bin).mean()),
    }

    models_bin = {
        "logistic_regression": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, class_weight="balanced"))]),
        "random_forest": Pipeline([
            ("clf", RandomForestClassifier(n_estimators=300,
                                           class_weight="balanced",
                                           random_state=SEED, n_jobs=-1))]),
    }
    for name, model in models_bin.items():
        model.fit(Xtr, ytr_bin)
        pred = model.predict(Xte)
        results[name] = {
            "task": "binary",
            "macro_f1": f1_score(yte_bin, pred, average="macro", zero_division=0),
            "fault_f1": f1_score(yte_bin, pred, average="binary", zero_division=0),
            "fault_precision": precision_score(yte_bin, pred, zero_division=0),
            "fault_recall": recall_score(yte_bin, pred, zero_division=0),
            "balanced_accuracy": balanced_accuracy_score(yte_bin, pred),
            "accuracy": float((pred == yte_bin).mean()),
        }
        print(f"\nbinary {name}: " + json.dumps(
            {k: round(v, 4) for k, v in results[name].items() if k != 'task'}))

    # multiclass random forest (21 faults) on the same split/features
    rf_mc = RandomForestClassifier(n_estimators=300, class_weight="balanced",
                                   random_state=SEED, n_jobs=-1)
    rf_mc.fit(Xtr, ytr_mc)
    pred_mc = rf_mc.predict(Xte)
    per_fault_recall = recall_score(yte_mc, pred_mc, labels=list(range(21)),
                                    average=None, zero_division=0)
    results["random_forest_multiclass"] = {
        "task": "multiclass21",
        "macro_f1": f1_score(yte_mc, pred_mc, average="macro", zero_division=0),
        "accuracy": float((pred_mc == yte_mc).mean()),
        "per_fault_recall": {int(f): round(float(r), 4)
                             for f, r in zip(range(21), per_fault_recall)},
    }
    print(f"\nmulticlass random_forest: macro_f1="
          f"{results['random_forest_multiclass']['macro_f1']:.4f} "
          f"accuracy={results['random_forest_multiclass']['accuracy']:.4f}")
    print("per-fault recall: " + json.dumps(
        results["random_forest_multiclass"]["per_fault_recall"]))

    rows = []
    for name, r in results.items():
        if r["task"] == "binary":
            metric_def = ("binary macro-F1 (fault vs normal, run-level, "
                          "headline); fault-class precision/recall, balanced "
                          "accuracy and accuracy (secondary) in conclusion")
            conclusion_extra = (
                f"fault_f1={r['fault_f1']:.4f}, fault_precision="
                f"{r['fault_precision']:.4f}, fault_recall={r['fault_recall']:.4f}, "
                f"balanced_accuracy={r['balanced_accuracy']:.4f}, accuracy="
                f"{r['accuracy']:.4f} (secondary; normal runs are only 500 of "
                f"10,500 so accuracy flatters the fault class)")
        else:
            metric_def = ("macro-F1 over 21 fault classes (run-level, "
                          "headline); per-fault recall and accuracy "
                          "(secondary) in conclusion")
            conclusion_extra = (
                f"accuracy={r['accuracy']:.4f} (secondary), per-fault recall="
                f"{json.dumps(r['per_fault_recall'])} (faults 3, 9, 15 are "
                f"near-undetectable by design in TEP — visible here, not "
                f"averaged away)")
        rows.append({
            "date": str(date.today()), "commit": current_commit(),
            "data_version": DATA_VERSION, "split": "run_disjoint",
            "config": f"configs/tep_baseline.json; model={name}; task={r['task']}",
            "seed": SEED, "runs": 1, "metric_definition": metric_def,
            "mean": round(float(r["macro_f1"]), 4), "std": 0.0,
            "hardware": hardware,
            "conclusion": (
                f"TEP chapter, run-disjoint split (train {len(tr)} runs / "
                f"test {len(te)} runs, stratified by fault), single-seed "
                f"baseline smoke (seed 0, commit=local-staging, no git repo "
                f"yet) — NOT a headline claim. {conclusion_extra}. A row "
                f"split would leak the same simulation trajectory into "
                f"both sides; the split unit here is the composite run "
                f"(fault, simulationRun)."),
        })
    write_header = not LEDGER.exists() or LEDGER.stat().st_size == 0
    with open(LEDGER, "a", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=LEDGER_FIELDS)
        if write_header:
            writer.writeheader()
        writer.writerows(rows)
    print(f"\nappended {len(rows)} rows to {LEDGER}")


if __name__ == "__main__":
    main()
