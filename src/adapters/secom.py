"""SECOM adapter — fab sensor pass/fail data in the project's common shape.

SECOM (McCann & Johnston 2008, UCI, CC BY 4.0, doi:10.24432/C54305;
REFERENCES.md Batch B #15): 1,567 production units, 590 anonymised sensor
signals per unit, label = pass (-1) / fail (+1) from in-house line testing,
plus a timestamp per unit. 104 fails (6.6%) — heavily imbalanced, so this
chapter never reports accuracy alone (hard gate; Saito & Rehmsmeier 2015).

Common internal shape produced here (the same shape every future adapter
must emit, whatever the source format):

    run_id     int, 0..n-1 in source order
    timestamp  datetime of the unit's test point
    time_order int, rank of the unit in chronological order (0 = earliest)
    group      int 1..4, chronological quarter of the timeline the unit
               falls in (time-order group; used for drift slices)
    sensor_000 .. sensor_589   float sensor signals (NaN = missing)
    y          int, 1 = fail (the positive / expensive class), 0 = pass

The adapter also emits a data-quality report (Ishaan's standing
data-quality rule: predict the standard error classes — missing fields,
constant sensors, duplicates, conflicting duplicates, drift — and count
them, don't trip over them later). See :func:`data_quality_report`.

Papers behind the design (Batch B): Park et al. 2024 (#16) — split before
any preprocessing, fit everything on train only (enforced in
scripts/run_secom.py, not here); van Kollenburg et al. 2024 (#17) —
thresholds chosen by cost / operating point, here a fixed 5% false-alarm
rate set on TRAIN scores only.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

N_SENSORS = 590
NEAR_CONSTANT_SHARE = 0.99  # dominant value in >=99% of non-missing cells


@dataclass
class SecomData:
    """SECOM in the common internal shape."""

    table: pd.DataFrame          # run_id, timestamp, time_order, group, sensors..., y
    sensor_columns: list[str]
    report: dict                 # data-quality report, see data_quality_report

    @property
    def X(self) -> np.ndarray:
        return self.table[self.sensor_columns].to_numpy(dtype=float)

    @property
    def y(self) -> np.ndarray:
        return self.table["y"].to_numpy(dtype=int)


# ----------------------------------------------------------------------
# Data-quality report — pure function, hand-checkable (see tests)
# ----------------------------------------------------------------------
def data_quality_report(X, y, timestamps=None) -> dict:
    """Count the standard database error classes in a sensor matrix.

    ``X``: DataFrame or 2D array-like of sensor values (NaN = missing).
    ``y``: 1D array-like of labels (1 = fail, 0 = pass here).
    ``timestamps``: optional 1D array-like of datetimes, in row order.
    """
    if isinstance(X, pd.DataFrame):
        frame = X.reset_index(drop=True)
    else:
        frame = pd.DataFrame(np.asarray(X, dtype=float))
    y = np.asarray(y)
    n_rows, n_cols = frame.shape
    values = frame.to_numpy(dtype=float)

    # --- missing data -------------------------------------------------
    missing_mask = np.isnan(values)
    missing_cells = int(missing_mask.sum())
    all_missing_cols = [str(frame.columns[i]) for i in range(n_cols)
                        if missing_mask[:, i].all()]
    cols_with_missing = int((missing_mask.sum(axis=0) > 0).sum())

    # --- constant / near-constant sensors -----------------------------
    constant_cols, near_constant_cols = [], []
    for i in range(n_cols):
        col = values[:, i]
        col = col[~np.isnan(col)]
        if col.size == 0:
            constant_cols.append(str(frame.columns[i]))  # all-missing = constant-empty
            continue
        uniq, counts = np.unique(col, return_counts=True)
        if len(uniq) <= 1:
            constant_cols.append(str(frame.columns[i]))
        elif counts.max() / col.size >= NEAR_CONSTANT_SHARE:
            near_constant_cols.append(str(frame.columns[i]))

    # --- duplicates -----------------------------------------------------
    # pandas' duplicated() treats NaN == NaN, which is what we want:
    # two runs with the same readings in the same places are duplicates.
    dup_mask = frame.duplicated(keep=False)
    duplicate_rows = int(frame.duplicated(keep="first").sum())  # extra copies
    conflicting_groups = 0
    conflicting_rows = 0
    if dup_mask.any():
        grouped = frame[dup_mask].groupby(list(frame.columns), dropna=False)
        for _, idx in grouped.groups.items():
            idx = list(idx)
            if len(np.unique(y[idx])) > 1:
                conflicting_groups += 1
                conflicting_rows += len(idx)

    # --- label balance --------------------------------------------------
    n_fail = int((y == 1).sum())
    n_pass = int((y == 0).sum())

    report = {
        "n_rows": int(n_rows),
        "n_sensors": int(n_cols),
        "missing_cells": missing_cells,
        "missing_fraction": round(missing_cells / values.size, 4) if values.size else 0.0,
        "columns_with_missing": cols_with_missing,
        "rows_with_any_missing": int((missing_mask.sum(axis=1) > 0).sum()),
        "all_missing_sensors": all_missing_cols,
        "n_all_missing_sensors": len(all_missing_cols),
        "constant_sensors": constant_cols,
        "n_constant_sensors": len(constant_cols),
        "near_constant_sensors": near_constant_cols,
        "n_near_constant_sensors": len(near_constant_cols),
        "duplicate_rows_extra_copies": duplicate_rows,
        "conflicting_duplicate_groups": conflicting_groups,
        "conflicting_duplicate_rows": conflicting_rows,
        "n_pass": n_pass,
        "n_fail": n_fail,
        "fail_rate": round(n_fail / n_rows, 4) if n_rows else 0.0,
    }

    # --- timestamps + drift --------------------------------------------
    if timestamps is not None:
        ts = pd.to_datetime(pd.Series(list(timestamps))).reset_index(drop=True)
        diffs = ts.diff().dt.total_seconds().to_numpy()[1:]
        report["timestamp"] = {
            "n": int(len(ts)),
            "start": str(ts.min()),
            "end": str(ts.max()),
            "monotonic_nondecreasing": bool((diffs >= 0).all()),
            "n_out_of_order_steps": int((diffs < 0).sum()),
            "n_equal_timestamp_steps": int((diffs == 0).sum()),
            "n_unparseable": int(ts.isna().sum()),
        }
        report["drift_quarters"] = fail_rate_by_time_quarters(y, ts)
    return report


def fail_rate_by_time_quarters(y, timestamps, n_quarters: int = 4) -> list[dict]:
    """Fail rate in each chronological quarter of the timeline.

    Rows are ordered by timestamp and split into ``n_quarters`` consecutive
    blocks as equal in size as possible. This is the drift check: if the
    fail rate moves a lot between quarters, a random split hides it and a
    time-based split exposes it.
    """
    y = np.asarray(y)
    ts = pd.to_datetime(pd.Series(list(timestamps)))
    order = np.argsort(ts.to_numpy(), kind="stable")
    y_sorted = y[order]
    ts_sorted = ts.iloc[order].reset_index(drop=True)
    quarters = []
    for q, idx in enumerate(np.array_split(np.arange(len(y_sorted)), n_quarters)):
        if len(idx) == 0:
            continue
        quarters.append({
            "quarter": q + 1,
            "n": int(len(idx)),
            "n_fail": int((y_sorted[idx] == 1).sum()),
            "fail_rate": round(float((y_sorted[idx] == 1).mean()), 4),
            "start": str(ts_sorted.iloc[idx[0]]),
            "end": str(ts_sorted.iloc[idx[-1]]),
        })
    return quarters


# ----------------------------------------------------------------------
# Loader — raw UCI files -> common shape
# ----------------------------------------------------------------------
def load_secom(raw_dir) -> SecomData:
    """Load the UCI SECOM files from ``raw_dir`` into the common shape.

    Expects ``secom.data`` (space-separated floats, 'NaN' = missing) and
    ``secom_labels.data`` (label -1/+1 and a quoted timestamp per row).
    """
    raw = Path(raw_dir)
    data_path, labels_path = raw / "secom.data", raw / "secom_labels.data"
    if not data_path.exists() or not labels_path.exists():
        raise FileNotFoundError(
            f"SECOM raw files not found in {raw} — expected secom.data and "
            "secom_labels.data from https://archive.ics.uci.edu/dataset/179/secom"
        )
    values = np.genfromtxt(data_path, dtype=float)
    if values.ndim != 2 or values.shape[1] != N_SENSORS:
        raise ValueError(f"unexpected SECOM data shape {values.shape}, "
                         f"expected (n, {N_SENSORS})")
    labels = pd.read_csv(labels_path, sep=" ", header=None,
                         names=["raw_label", "timestamp"], quotechar='"')
    if len(labels) != len(values):
        raise ValueError(f"row mismatch: {len(values)} data rows vs "
                         f"{len(labels)} label rows")
    timestamps = pd.to_datetime(labels["timestamp"], format="%d/%m/%Y %H:%M:%S")
    y = (labels["raw_label"].to_numpy() == 1).astype(int)  # +1 fail -> 1

    sensor_columns = [f"sensor_{i:03d}" for i in range(N_SENSORS)]
    table = pd.DataFrame(values, columns=sensor_columns)
    table.insert(0, "run_id", np.arange(len(values)))
    table.insert(1, "timestamp", timestamps)
    order = np.argsort(timestamps.to_numpy(), kind="stable")
    time_order = np.empty(len(values), dtype=int)
    time_order[order] = np.arange(len(values))
    table.insert(2, "time_order", time_order)
    # chronological quarter (time-order group): earliest quarter = group 1
    group = np.empty(len(values), dtype=int)
    for q, idx in enumerate(np.array_split(np.arange(len(values)), 4)):
        group[order[idx]] = q + 1
    table.insert(3, "group", group)
    table["y"] = y

    report = data_quality_report(table[sensor_columns], y, timestamps)
    return SecomData(table=table, sensor_columns=sensor_columns, report=report)


# ----------------------------------------------------------------------
# Binary evaluation for the SECOM chapter (fail = positive class)
# ----------------------------------------------------------------------
def threshold_at_far(y_train, scores_train, target_far: float = 0.05) -> float:
    """Score threshold that hits ``target_far`` on TRAIN negatives.

    Set on train only and applied unchanged to test — the operating point
    is a train decision, never tuned on test (Park et al. 2024 discipline;
    van Kollenburg et al. 2024: choose the operating point by cost).
    """
    neg = np.sort(np.asarray(scores_train)[np.asarray(y_train) == 0])
    if len(neg) == 0:
        raise ValueError("no negative (pass) examples in train")
    # Smallest threshold whose train FPR <= target_far, where FPR counts
    # scores >= threshold (the evaluate_binary convention). With neg
    # sorted ascending and threshold = neg[k], the count at-or-above is
    # len(neg) - k (absent ties), so k = ceil((1 - target_far) * n).
    # Audit fix 2026-12-08: the previous "- 1" made the achieved train
    # FAR overshoot the target by one negative (e.g. 6% for a 5% target
    # on 100 negatives) — caught by tests/test_audit_fixes.py. Historical
    # ledger rows were produced with the old index and stand as recorded;
    # their conclusions already report the achieved test FAR.
    k = int(np.ceil((1.0 - target_far) * len(neg)))
    k = min(max(k, 0), len(neg) - 1)
    return float(neg[k])


def evaluate_binary(y_true, scores, threshold: float) -> dict:
    """Binary metrics at a fixed threshold. Fail (1) is positive.

    PR-AUC is average precision; its no-skill baseline is the fail rate,
    which is always reported next to it (Saito & Rehmsmeier 2015).
    Confusion matrix layout: [[TN, FP], [FN, TP]] — rows true [pass, fail],
    cols predicted [pass, fail]. Accuracy is included but never alone.
    """
    from sklearn.metrics import average_precision_score

    y_true = np.asarray(y_true, dtype=int)
    scores = np.asarray(scores, dtype=float)
    pred = (scores >= threshold).astype(int)
    tp = int(((pred == 1) & (y_true == 1)).sum())
    fp = int(((pred == 1) & (y_true == 0)).sum())
    fn = int(((pred == 0) & (y_true == 1)).sum())
    tn = int(((pred == 0) & (y_true == 0)).sum())
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    specificity = tn / (tn + fp) if (tn + fp) else 0.0
    far = fp / (fp + tn) if (fp + tn) else 0.0
    return {
        "pr_auc": round(float(average_precision_score(y_true, scores)), 4)
        if len(np.unique(y_true)) > 1 else 0.0,
        "pr_auc_no_skill_baseline": round(float(y_true.mean()), 4),
        "threshold": round(float(threshold), 6),
        "recall_at_threshold": round(float(recall), 4),
        "false_alarm_rate_at_threshold": round(float(far), 4),
        "geometric_mean": round(float(np.sqrt(recall * specificity)), 4),
        "confusion_matrix [[TN,FP],[FN,TP]]": [[tn, fp], [fn, tp]],
        "accuracy_secondary": round(float((tp + tn) / len(y_true)), 4),
        "n_test": int(len(y_true)),
    }
