"""Tennessee Eastman Process adapter — multivariate runs, many per fault.

TEP, Rieth et al. 2017 version (Harvard Dataverse, doi:10.7910/DVN/
6C3JR1, CC0): a simulated chemical plant. Each file is .RData holding
one data frame with columns faultNumber (0 = normal, 1..20 = faults),
simulationRun, sample, and 52 process variables (xmeas_1..41 measured,
xmv_1..11 manipulated). Training files: 500 runs per condition x 500
samples per run; testing files: 500 runs x 960 samples. Per Rieth et
al., in faulty runs the fault is introduced part-way through the run
(sample 161) — a run is one trajectory, normal head and faulty tail.

Common internal shape produced here (run level — the level at which
evaluation happens, because the split unit is the RUN):

    run_id    str, "fault00_run001" — the GROUP / split unit
              (simulationRun numbers repeat across faults; the
              composite (fault, run) is the independent trajectory)
    fault     int 0..20 (0 = normal)
    n_samples int, rows in the run
    mean_<var>, std_<var>  per-run summary stats for the 52 variables

Raw rows are reduced to per-run summaries file by file in
:func:`load_tep_summaries`, so the 5M-row faulty training frame is
never held next to another raw frame. :func:`run_summary_features`
and :func:`data_quality_report` are pure functions over a raw frame
(hand-checkable, see tests).

Split discipline: BY RUN, never by row. Rows of one run are one
trajectory — a row split puts the same trajectory on both sides and
leaks it. Every ledger row for this chapter says so.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Hashable, Iterable, Sequence

import numpy as np
import pandas as pd

VAR_COLS = [f"xmeas_{i}" for i in range(1, 42)] + [f"xmv_{i}" for i in range(1, 12)]
ID_COLS = ["faultNumber", "simulationRun", "sample"]


def run_id_of(fault: int, run: int) -> str:
    return f"fault{int(fault):02d}_run{int(run):03d}"


# ----------------------------------------------------------------------
# Data-quality report — pure function over a raw frame (see tests)
# ----------------------------------------------------------------------
def data_quality_report(df: pd.DataFrame,
                        var_columns: Sequence[str] = VAR_COLS) -> dict:
    """Count the standard error classes in one raw TEP frame."""
    var_columns = list(var_columns)
    runs = df.groupby(["faultNumber", "simulationRun"])
    rows_per_run = runs.size()
    runs_per_fault = (df.groupby("faultNumber")["simulationRun"]
                      .nunique().sort_index())
    values = df[var_columns].to_numpy(dtype=float)
    constant_vars = [c for c in var_columns if df[c].nunique(dropna=True) <= 1]
    return {
        "n_rows": int(len(df)),
        "n_variables": len(var_columns),
        "n_runs": int(runs.ngroups),
        "faults_present": [int(f) for f in runs_per_fault.index],
        "runs_per_fault": {int(f): int(n) for f, n in runs_per_fault.items()},
        "rows_per_run_min": int(rows_per_run.min()) if len(rows_per_run) else 0,
        "rows_per_run_median": float(rows_per_run.median()) if len(rows_per_run) else 0.0,
        "rows_per_run_max": int(rows_per_run.max()) if len(rows_per_run) else 0,
        "missing_cells": int(np.isnan(values).sum()),
        "missing_fraction": round(float(np.isnan(values).mean()), 6) if values.size else 0.0,
        "constant_variables": constant_vars,
        "n_constant_variables": len(constant_vars),
        "duplicate_fault_run_sample_rows": int(
            df.duplicated(subset=ID_COLS).sum()),
    }


def merge_quality_reports(reports: dict[str, dict]) -> dict:
    """Aggregate per-file quality reports into one dataset-level dict."""
    runs_per_fault: dict[int, int] = {}
    total_rows = total_runs = total_missing = total_cells = total_dups = 0
    constant_sets = []
    rows_per_run_all = []
    for rep in reports.values():
        total_rows += rep["n_rows"]
        total_runs += rep["n_runs"]
        total_missing += rep["missing_cells"]
        total_cells += rep["n_rows"] * rep.get("n_variables", 52)
        total_dups += rep["duplicate_fault_run_sample_rows"]
        for f, n in rep["runs_per_fault"].items():
            runs_per_fault[int(f)] = runs_per_fault.get(int(f), 0) + int(n)
        constant_sets.append(set(rep["constant_variables"]))
        rows_per_run_all += [rep["rows_per_run_min"], rep["rows_per_run_max"]]
    return {
        "n_rows": total_rows,
        "n_runs": total_runs,
        "runs_per_fault": dict(sorted(runs_per_fault.items())),
        "missing_cells": total_missing,
        "missing_fraction": round(total_missing / total_cells, 6) if total_cells else 0.0,
        "constant_variables_in_all_files": sorted(set.intersection(*constant_sets)) if constant_sets else [],
        "duplicate_fault_run_sample_rows": total_dups,
        "per_file": reports,
    }


# ----------------------------------------------------------------------
# Per-run summary features — pure function over a raw frame (see tests)
# ----------------------------------------------------------------------
def run_summary_features(df: pd.DataFrame,
                         var_columns: Sequence[str] = VAR_COLS) -> pd.DataFrame:
    """One row per (fault, run): mean and std of each variable over the
    run's samples. Feature names: mean_<var>, std_<var>."""
    var_columns = list(var_columns)
    grouped = df.groupby(["faultNumber", "simulationRun"])
    means = grouped[var_columns].mean()
    means.columns = [f"mean_{c}" for c in var_columns]
    stds = grouped[var_columns].std(ddof=0)
    stds.columns = [f"std_{c}" for c in var_columns]
    sizes = grouped.size().rename("n_samples")
    out = pd.concat([sizes, means, stds], axis=1).reset_index()
    out.insert(0, "run_id", [run_id_of(f, r) for f, r in
                             zip(out["faultNumber"], out["simulationRun"])])
    out = out.rename(columns={"faultNumber": "fault",
                              "simulationRun": "simulation_run"})
    out["fault"] = out["fault"].astype(int)
    out["simulation_run"] = out["simulation_run"].astype(int)
    return out


def feature_columns(summaries: pd.DataFrame) -> list[str]:
    return [c for c in summaries.columns
            if c.startswith("mean_") or c.startswith("std_")]


# ----------------------------------------------------------------------
# Run-disjoint split — the split unit is the composite RUN, never a row
# ----------------------------------------------------------------------
def assert_no_run_overlap(train_ids: Iterable[Hashable],
                          test_ids: Iterable[Hashable]) -> bool:
    overlap = set(train_ids) & set(test_ids)
    if overlap:
        raise AssertionError(f"Run leakage: {sorted(overlap, key=repr)[:5]} "
                             "on both sides")
    return True


def run_disjoint_split(summaries: pd.DataFrame, test_fraction: float = 0.3,
                       seed: int = 0) -> tuple[list[str], list[str]]:
    """Deterministic split of run_ids, stratified by fault so every
    fault (including normal) lands on both sides."""
    if not 0.0 < test_fraction < 1.0:
        raise ValueError("test_fraction must be between 0 and 1")
    rng = random.Random(seed)
    train, test = [], []
    for fault, g in summaries.groupby("fault"):
        ids = sorted(g["run_id"])
        rng.shuffle(ids)
        n_test = min(max(int(round(len(ids) * test_fraction)), 1), len(ids) - 1)
        test.extend(ids[:n_test])
        train.extend(ids[n_test:])
    assert_no_run_overlap(train, test)
    return sorted(train), sorted(test)


# ----------------------------------------------------------------------
# Loader — .RData files -> per-run summaries + quality report
# ----------------------------------------------------------------------
@dataclass
class TepData:
    summaries: pd.DataFrame      # run_id, fault, simulation_run, n_samples, mean_*/std_*
    features: list[str]
    report: dict


def _read_rdata_frame(path: Path) -> pd.DataFrame:
    import pyreadr
    result = pyreadr.read_r(str(path))
    if len(result) != 1:
        raise ValueError(f"{path.name}: expected exactly 1 object, "
                         f"got {list(result)}")
    return next(iter(result.values()))


def load_tep_summaries(raw_dir, filenames: Sequence[str]) -> TepData:
    """Read the named .RData files one at a time; each raw frame is
    reduced to per-run summaries + a quality report and released
    before the next file is read (memory discipline for the 5M-row
    faulty training file)."""
    raw = Path(raw_dir)
    summaries, reports = [], {}
    for name in filenames:
        path = raw / name
        if not path.exists():
            raise FileNotFoundError(f"TEP raw file not found: {path}")
        df = _read_rdata_frame(path)
        reports[name] = data_quality_report(df)
        summaries.append(run_summary_features(df))
        del df
    combined = pd.concat(summaries, ignore_index=True)
    if combined["run_id"].duplicated().any():
        raise ValueError("duplicate run_id across files — files overlap "
                         "(training/testing mixed?)")
    report = merge_quality_reports(reports)
    return TepData(summaries=combined, features=feature_columns(combined),
                   report=report)
