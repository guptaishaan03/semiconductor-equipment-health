"""C-MAPSS adapter — aero-engine ANALOGUE for equipment health.

IMPORTANT: C-MAPSS is simulated turbofan (aero-engine) run-to-failure data
from NASA (Saxena & Goebel et al., PHM08). It is used here ONLY as a public
run-to-failure analogue to prove the equipment-health method (sequence /
window features, engine-disjoint evaluation, RUL regression). It is NOT
semiconductor data, NOT fab data, and no result on it is a semiconductor
result. Every output of this module's runners says so.

Common internal shape produced here:
  engine_id  group id (the split unit — splits are by engine, never by window)
  cycle      time index within the engine
  op1..op3   3 operating settings
  s1..s21    21 sensor channels
  rul_raw    max_cycle_of_engine - cycle          (train only)
  rul        min(rul_raw, RUL_CAP)                 (train only)

RUL CAP = 125 cycles everywhere (Ramasso & Saxena 2014 / Batch C paper #9
protocol discipline; Babu et al. 2016 / Zheng et al. 2017 both show scores
are not comparable across different caps, so the cap is stated on every
result this project reports).
"""

from __future__ import annotations

import random
from pathlib import Path
from typing import Hashable, Iterable, Sequence

import numpy as np
import pandas as pd

RUL_CAP = 125
WINDOW = 30

OP_COLS = ["op1", "op2", "op3"]
SENSOR_COLS = [f"s{i}" for i in range(1, 22)]
FEATURE_SOURCE_COLS = OP_COLS + SENSOR_COLS
ALL_COLS = ["engine_id", "cycle"] + FEATURE_SOURCE_COLS


# --------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------

def load_cmapss(raw_dir: str | Path, subset: str = "FD001") -> dict:
    """Load one C-MAPSS subset (default FD001) from ``raw_dir``.

    Returns {"train": df, "test": df, "test_rul": np.ndarray | None}.
    Train frames carry rul_raw and rul (capped at RUL_CAP).
    Test frames carry no RUL columns — test engines are cut off before
    failure; their true RUL lives in RUL_<subset>.txt, one value per engine
    in engine order.
    """
    raw_dir = Path(raw_dir)
    train = _read_table(raw_dir / f"train_{subset}.txt")
    test = _read_table(raw_dir / f"test_{subset}.txt")
    train = add_rul(train, cap=RUL_CAP)
    rul_path = raw_dir / f"RUL_{subset}.txt"
    test_rul = None
    if rul_path.exists():
        test_rul = np.loadtxt(rul_path).astype(float)
        if test_rul.ndim == 0:
            test_rul = test_rul.reshape(1)
    return {"train": train, "test": test, "test_rul": test_rul}


def _read_table(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"C-MAPSS file not found: {path}")
    df = pd.read_csv(path, sep=r"\s+", header=None, names=ALL_COLS)
    df["engine_id"] = df["engine_id"].astype(int)
    df["cycle"] = df["cycle"].astype(int)
    return df.sort_values(["engine_id", "cycle"]).reset_index(drop=True)


def compute_rul(max_cycle: float, cycle: float, cap: int = RUL_CAP) -> float:
    """RUL at one cycle, capped. Pure function — unit-tested."""
    raw = float(max_cycle) - float(cycle)
    if raw < 0:
        raise ValueError("cycle is after max_cycle — RUL cannot be negative")
    return min(raw, float(cap))


def add_rul(df: pd.DataFrame, cap: int = RUL_CAP) -> pd.DataFrame:
    """Add rul_raw (= max_cycle - cycle, per engine) and rul (capped)."""
    out = df.copy()
    max_cycle = out.groupby("engine_id")["cycle"].transform("max")
    out["rul_raw"] = (max_cycle - out["cycle"]).astype(float)
    out["rul"] = out["rul_raw"].clip(upper=float(cap))
    return out


# --------------------------------------------------------------------------
# Engine-disjoint splitting — the split unit is the ENGINE, never a window
# --------------------------------------------------------------------------

def assert_no_engine_overlap(train_engines: Iterable[Hashable],
                             test_engines: Iterable[Hashable]) -> bool:
    """Raise AssertionError if any engine appears on both sides."""
    overlap = set(train_engines) & set(test_engines)
    if overlap:
        raise AssertionError(
            f"Engine leakage: {len(overlap)} engine(s) on both sides, "
            f"e.g. {sorted(overlap, key=repr)[:5]}"
        )
    return True


def engine_disjoint_split(engine_ids: Sequence[Hashable],
                          test_fraction: float = 0.2,
                          seed: int = 0) -> tuple[list, list]:
    """Split unique engine ids into (train_engines, test_engines).

    Deterministic for a given seed. Windows/rows are never split — callers
    select rows by engine membership, so every window of an engine stays
    on one side.
    """
    if not 0.0 < test_fraction < 1.0:
        raise ValueError("test_fraction must be between 0 and 1")
    engines = sorted(set(engine_ids), key=repr)
    random.Random(seed).shuffle(engines)
    n_test = int(round(len(engines) * test_fraction))
    n_test = min(max(n_test, 1), len(engines) - 1) if len(engines) > 1 else 0
    test_engines = engines[:n_test]
    train_engines = engines[n_test:]
    assert_no_engine_overlap(train_engines, test_engines)
    return sorted(train_engines, key=repr), sorted(test_engines, key=repr)


# --------------------------------------------------------------------------
# Window features — last-cycle value + mean/std over the last `window` cycles
# --------------------------------------------------------------------------

def window_features(df_engine_sorted: pd.DataFrame, end_pos: int,
                    window: int = WINDOW) -> np.ndarray:
    """Feature vector for one anchor position in ONE engine's frame.

    ``end_pos`` is an inclusive positional index. Uses rows
    [end_pos-window+1 .. end_pos] (fewer at the start of life).
    Layout: last-cycle values of op1..op3,s1..s21 (24), then per-column
    mean (24), then per-column std (24) = 72 features. Purely backward-
    looking — no future rows are touched, so no lag/neighbour leakage
    (Di, Jia & Lee 2017, Batch B #20, pitfall).
    """
    start = max(0, end_pos - window + 1)
    seg = df_engine_sorted.iloc[start:end_pos + 1]
    vals = seg[FEATURE_SOURCE_COLS].to_numpy(dtype=float)
    last = vals[-1]
    mean = vals.mean(axis=0)
    std = vals.std(axis=0)
    return np.concatenate([last, mean, std])


FEATURE_NAMES = (
    [f"last_{c}" for c in FEATURE_SOURCE_COLS]
    + [f"mean30_{c}" for c in FEATURE_SOURCE_COLS]
    + [f"std30_{c}" for c in FEATURE_SOURCE_COLS]
)


def build_anchor_dataset(df: pd.DataFrame, engines: Sequence[int],
                         anchor_step: int = 5, window: int = WINDOW,
                         truncate_frac: dict[int, float] | None = None,
                         cap: int = RUL_CAP) -> tuple[np.ndarray, np.ndarray]:
    """Build (X, y) anchor examples for the given engines.

    One anchor every ``anchor_step`` cycles plus each engine's final
    available cycle. y is capped RUL at the anchor cycle.

    ``truncate_frac`` (engine -> fraction of life to keep) cuts an engine's
    series at that fraction of its max cycle and makes the cut point the
    final anchor — this mimics the official test set, whose engines are
    cut off before failure, for held-out train engines (whose true final
    cycle has RUL 0 by construction and would be a degenerate target).
    """
    X_rows, y_vals = [], []
    for eng in engines:
        g = df[df["engine_id"] == eng].sort_values("cycle")
        if truncate_frac and eng in truncate_frac:
            cut_cycle = int(g["cycle"].max() * truncate_frac[eng])
            g = g[g["cycle"] <= max(cut_cycle, 1)]
        if g.empty:
            continue
        max_cycle_full = df[df["engine_id"] == eng]["cycle"].max()
        positions = list(range(0, len(g), anchor_step))
        if positions[-1] != len(g) - 1:
            positions.append(len(g) - 1)
        for pos in positions:
            X_rows.append(window_features(g, pos, window=window))
            anchor_cycle = float(g.iloc[pos]["cycle"])
            y_vals.append(compute_rul(float(max_cycle_full), anchor_cycle, cap=cap))
    return np.asarray(X_rows), np.asarray(y_vals)


def build_last_cycle_dataset(df: pd.DataFrame,
                             window: int = WINDOW) -> tuple[np.ndarray, list[int]]:
    """One feature vector per engine, at its last recorded cycle."""
    X_rows, engines = [], []
    for eng, g in df.groupby("engine_id"):
        g = g.sort_values("cycle")
        X_rows.append(window_features(g, len(g) - 1, window=window))
        engines.append(int(eng))
    return np.asarray(X_rows), engines


# --------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------

def rmse(y_true: Sequence[float], y_pred: Sequence[float]) -> float:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def nasa_score(y_true: Sequence[float], y_pred: Sequence[float]) -> float:
    """Official PHM08 asymmetric score (lower is better).

    d = pred - true. Late predictions (d >= 0, predicting MORE life than
    remains — the dangerous direction) are punished with exp(d/10)-1;
    early predictions with exp(-d/13)-1. Saxena & Goebel 2008 (Batch C #8).
    """
    d = np.asarray(y_pred, dtype=float) - np.asarray(y_true, dtype=float)
    terms = np.where(d < 0, np.exp(-d / 13.0) - 1.0, np.exp(d / 10.0) - 1.0)
    return float(np.sum(terms))


# --------------------------------------------------------------------------
# Data-quality report (Ishaan's standing data-quality rule)
# --------------------------------------------------------------------------

def data_quality_report(train: pd.DataFrame, test: pd.DataFrame) -> dict:
    """Data-quality facts for the data card. No modelling, just counting."""

    def _frame_report(df: pd.DataFrame) -> dict:
        per_engine = df.groupby("engine_id")["cycle"].agg(["count", "max"])
        dup_rows = int(df.duplicated(subset=["engine_id", "cycle"]).sum())
        ranges = {
            c: [float(df[c].min()), float(df[c].max())] for c in FEATURE_SOURCE_COLS
        }
        constant_global = [c for c in FEATURE_SOURCE_COLS if df[c].nunique() <= 1]
        # FD001 has ONE operating condition (sea level); group cycles by the
        # rounded operating settings to check constancy per condition.
        cond_key = list(zip(
            df["op1"].round(3), df["op2"].round(3), df["op3"].round(1)))
        dfc = df.assign(_cond=cond_key)
        per_cond_consts: list[set] = []
        for cond, g in dfc.groupby("_cond"):
            if len(g) < 50:
                continue
            per_cond_consts.append({c for c in SENSOR_COLS if g[c].nunique() <= 1})
        if per_cond_consts:
            union = sorted(set().union(*per_cond_consts))
            inter = sorted(set.intersection(*per_cond_consts))
            constant_per_cond = {
                "conditions_checked": len(per_cond_consts),
                "constant_in_at_least_one_condition": union,
                "constant_in_all_conditions": inter,
            }
        else:
            constant_per_cond = {"conditions_checked": 0,
                                 "constant_in_at_least_one_condition": [],
                                 "constant_in_all_conditions": []}
        return {
            "rows": int(len(df)),
            "engines": int(df["engine_id"].nunique()),
            "cycles_per_engine_min": int(per_engine["count"].min()),
            "cycles_per_engine_median": float(per_engine["count"].median()),
            "cycles_per_engine_max": int(per_engine["count"].max()),
            "missing_values_total": int(df[ALL_COLS].isna().sum().sum()),
            "duplicate_engine_cycle_rows": dup_rows,
            "constant_cols_global": constant_global,
            "constant_sensors_per_condition": constant_per_cond,
            "n_operating_conditions_rounded": int(dfc["_cond"].nunique()),
            "sensor_ranges": ranges,
        }

    return {"train": _frame_report(train), "test": _frame_report(test)}
