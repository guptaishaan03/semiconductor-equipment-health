"""SKAB adapter — water-circulation testbed anomaly episodes.

SKAB (Skoltech Anomaly Benchmark, waico/SkAB, GPL-3.0 — research use,
licence noted in docs/DATA_CARD_SKAB.md): 35 CSV files from a real
water-circulation testbed. Each CSV is ONE series / episode file:
~1,000 rows at 1 Hz, 8 sensors, and (except the anomaly-free file)
two label columns per row — ``anomaly`` (point label) and
``changepoint`` (collective view). Groups in the source tree:
valve1 (16 files), valve2 (4), other (14), anomaly-free (1).

Common internal shape produced here:

    series_id   str, e.g. "valve1/0"  — the GROUP / split unit
    timestamp   datetime
    <8 sensor columns, source names>
    anomaly     int 0/1 point label (0-filled for the anomaly-free file,
                which ships WITHOUT label columns — see labels_present)
    changepoint int 0/1
    labels_present  bool, False only for the anomaly-free file

Evaluation discipline (Wu & Keogh 2023, Batch C #12 — anomaly
benchmarks flatter): the headline is PER-EPISODE scoring — did we
alert during the anomalous segment, and how many false-alarm episodes
did we raise on normal segments. Per-point F1 is reported second and
explicitly labelled flattering: anomalous segments are long (~35% of
points are anomalous in SKAB), so a detector that fires anywhere
inside a long segment collects many "correct" points.

Split discipline: by SERIES, never by row. Rows inside one series are
one trajectory; a row split would leak it into both sides.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path
from typing import Hashable, Iterable, Sequence

import numpy as np
import pandas as pd

SENSOR_COLS = ["Accelerometer1RMS", "Accelerometer2RMS", "Current",
               "Pressure", "Temperature", "Thermocouple", "Voltage",
               "Volume Flow RateRMS"]


@dataclass
class SkabData:
    """SKAB in the common internal shape (one combined table)."""

    table: pd.DataFrame          # series_id, timestamp, sensors..., anomaly, changepoint, labels_present
    sensor_columns: list[str]
    report: dict

    def series_ids(self) -> list[str]:
        return sorted(self.table["series_id"].unique())


# ----------------------------------------------------------------------
# Data-quality report — pure function, hand-checkable (see tests)
# ----------------------------------------------------------------------
def data_quality_report(table: pd.DataFrame,
                        sensor_columns: Sequence[str] = SENSOR_COLS) -> dict:
    """Count the standard error classes over the combined SKAB table."""
    sensor_columns = list(sensor_columns)
    per_series = []
    for sid, g in table.groupby("series_id"):
        per_series.append({
            "series_id": str(sid),
            "n_rows": int(len(g)),
            "anomaly_points": int((g["anomaly"] == 1).sum()),
            "anomaly_share": round(float((g["anomaly"] == 1).mean()), 4) if len(g) else 0.0,
            "n_anomaly_episodes": len(anomaly_episodes(g["anomaly"].to_numpy())),
            "n_changepoints": int((g["changepoint"] == 1).sum()),
            "labels_present": bool(g["labels_present"].iloc[0]) if len(g) else False,
            "missing_cells": int(g[sensor_columns].isna().sum().sum()),
        })
    values = table[sensor_columns].to_numpy(dtype=float)
    constant_global = [c for c in sensor_columns
                       if table[c].nunique(dropna=True) <= 1]
    shares = [s["anomaly_share"] for s in per_series]
    return {
        "n_series": len(per_series),
        "n_rows": int(len(table)),
        "rows_per_series_min": min((s["n_rows"] for s in per_series), default=0),
        "rows_per_series_median": float(np.median([s["n_rows"] for s in per_series])) if per_series else 0.0,
        "rows_per_series_max": max((s["n_rows"] for s in per_series), default=0),
        "missing_cells": int(np.isnan(values).sum()),
        "missing_fraction": round(float(np.isnan(values).mean()), 6) if values.size else 0.0,
        "constant_sensors_global": constant_global,
        "n_constant_sensors_global": len(constant_global),
        "anomaly_points_total": int((table["anomaly"] == 1).sum()),
        "anomaly_share_overall": round(float((table["anomaly"] == 1).mean()), 4) if len(table) else 0.0,
        "anomaly_share_per_series_min": min(shares, default=0.0),
        "anomaly_share_per_series_max": max(shares, default=0.0),
        "series_with_no_anomaly": [s["series_id"] for s in per_series if s["anomaly_points"] == 0],
        "series_without_label_columns": [s["series_id"] for s in per_series if not s["labels_present"]],
        "total_anomaly_episodes": int(sum(s["n_anomaly_episodes"] for s in per_series)),
        "per_series": per_series,
    }


# ----------------------------------------------------------------------
# Loader — raw CSV tree -> common shape
# ----------------------------------------------------------------------
def load_skab(raw_dir) -> SkabData:
    """Load every SKAB CSV under ``raw_dir`` (valve1/, valve2/, other/,
    anomaly-free/) into the common shape."""
    raw = Path(raw_dir)
    files = sorted(raw.rglob("*.csv"))
    if not files:
        raise FileNotFoundError(f"no SKAB CSVs found under {raw}")
    frames = []
    for path in files:
        series_id = f"{path.parent.name}/{path.stem}"
        df = pd.read_csv(path, sep=";")
        df.columns = [c.strip() for c in df.columns]
        labels_present = "anomaly" in df.columns and "changepoint" in df.columns
        out = pd.DataFrame(index=df.index)
        out["series_id"] = series_id
        out["timestamp"] = pd.to_datetime(df["datetime"])
        for c in SENSOR_COLS:
            out[c] = pd.to_numeric(df[c], errors="coerce")
        out["anomaly"] = (df["anomaly"].fillna(0).astype(int) if labels_present
                          else 0)
        out["changepoint"] = (df["changepoint"].fillna(0).astype(int)
                              if labels_present else 0)
        out["labels_present"] = labels_present
        frames.append(out)
    table = pd.concat(frames, ignore_index=True)
    report = data_quality_report(table)
    return SkabData(table=table, sensor_columns=list(SENSOR_COLS), report=report)


# ----------------------------------------------------------------------
# Series-disjoint split — the split unit is the SERIES, never a row
# ----------------------------------------------------------------------
def assert_no_series_overlap(train_ids: Iterable[Hashable],
                             test_ids: Iterable[Hashable]) -> bool:
    overlap = set(train_ids) & set(test_ids)
    if overlap:
        raise AssertionError(f"Series leakage: {sorted(overlap, key=repr)} "
                             "on both sides")
    return True


def series_disjoint_split(series_ids: Sequence[str], test_fraction: float = 0.3,
                          seed: int = 0) -> tuple[list[str], list[str]]:
    """Deterministic split of series ids, stratified by source group
    (the part before '/': valve1 / valve2 / other / anomaly-free) so
    every group lands on both sides where it has >= 2 series."""
    if not 0.0 < test_fraction < 1.0:
        raise ValueError("test_fraction must be between 0 and 1")
    rng = random.Random(seed)
    by_group: dict[str, list[str]] = {}
    for sid in series_ids:
        by_group.setdefault(str(sid).split("/")[0], []).append(str(sid))
    train, test = [], []
    for group in sorted(by_group):
        ids = sorted(by_group[group])
        rng.shuffle(ids)
        if len(ids) == 1:
            train.extend(ids)  # a lone series (anomaly-free) stays in train
            continue
        n_test = min(max(int(round(len(ids) * test_fraction)), 1), len(ids) - 1)
        test.extend(ids[:n_test])
        train.extend(ids[n_test:])
    assert_no_series_overlap(train, test)
    return sorted(train), sorted(test)


# ----------------------------------------------------------------------
# Episodes + per-episode evaluation (the headline) and per-point (second)
# ----------------------------------------------------------------------
def contiguous_runs(mask: Sequence[int]) -> list[tuple[int, int]]:
    """Inclusive (start, end) runs of 1s in a 0/1 sequence."""
    mask = np.asarray(mask, dtype=int)
    runs, start = [], None
    for i, v in enumerate(mask):
        if v == 1 and start is None:
            start = i
        elif v == 0 and start is not None:
            runs.append((start, i - 1))
            start = None
    if start is not None:
        runs.append((start, len(mask) - 1))
    return runs


def anomaly_episodes(anomaly: Sequence[int]) -> list[tuple[int, int]]:
    return contiguous_runs(anomaly)


def evaluate_episodes(anomaly: Sequence[int], alert: Sequence[int]) -> dict:
    """Per-episode scoring for ONE series.

    - a true episode is DETECTED if >= 1 alert point falls inside it
    - a false-alarm episode is a contiguous alert run that overlaps
      NO true episode
    """
    anomaly = np.asarray(anomaly, dtype=int)
    alert = np.asarray(alert, dtype=int)
    episodes = contiguous_runs(anomaly)
    detected = sum(1 for (s, e) in episodes if alert[s:e + 1].any())
    fa_episodes = 0
    for (s, e) in contiguous_runs(alert):
        if not anomaly[s:e + 1].any():
            fa_episodes += 1
    return {"n_episodes": len(episodes), "detected": int(detected),
            "false_alarm_episodes": int(fa_episodes)}


def evaluate_pointwise(anomaly: Sequence[int], alert: Sequence[int]) -> dict:
    """Per-point precision / recall / F1 — SECONDARY, flattering on SKAB
    (long anomalous segments, ~35% prevalence). Never the headline."""
    y = np.asarray(anomaly, dtype=int)
    p = np.asarray(alert, dtype=int)
    tp = int(((p == 1) & (y == 1)).sum())
    fp = int(((p == 1) & (y == 0)).sum())
    fn = int(((p == 0) & (y == 1)).sum())
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return {"precision": round(float(precision), 4), "recall": round(float(recall), 4),
            "f1": round(float(f1), 4), "tp": tp, "fp": fp, "fn": fn}


# ----------------------------------------------------------------------
# Simple baseline: robust z-score distance, fit on TRAIN series only
# ----------------------------------------------------------------------
def fit_robust_zscore(X_train: np.ndarray) -> dict:
    """Per-sensor median / MAD from train rows only (robust to the
    anomalous points that contaminate train series — SKAB train series
    contain anomalies by design)."""
    X = np.asarray(X_train, dtype=float)
    median = np.nanmedian(X, axis=0)
    mad = np.nanmedian(np.abs(X - median), axis=0)
    scale = 1.4826 * mad
    scale = np.where(scale > 0, scale, np.nanstd(X, axis=0))
    scale = np.where(scale > 0, scale, 1.0)
    return {"median": median, "scale": scale}


def zscore_max_score(X: np.ndarray, stats: dict) -> np.ndarray:
    """Per-row score = max |robust z| across sensors. No reconstruction,
    no model — a distance score, deliberately simple (baseline chapter)."""
    X = np.asarray(X, dtype=float)
    z = np.abs((X - stats["median"]) / stats["scale"])
    z = np.where(np.isnan(z), 0.0, z)
    return z.max(axis=1)


def threshold_at_quantile(train_scores: np.ndarray, quantile: float = 0.99) -> float:
    """Alert threshold = the given quantile of TRAIN scores only.
    Applied unchanged to test series."""
    return float(np.quantile(np.asarray(train_scores, dtype=float), quantile))
