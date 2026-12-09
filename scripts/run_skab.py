"""SKAB chapter run: load -> data-quality report -> split BY SERIES ->
robust z-score baseline -> PER-EPISODE evaluation (headline) ->
append ledger rows.

    venv/bin/python scripts/run_skab.py

Hard gates honoured (context/README.md):
  - split is by series (group), never by row within a series — rows of
    one series are one trajectory
  - baseline statistics (median/MAD) and the alert threshold (99th
    percentile of train scores) are fit on TRAIN series only and
    applied unchanged to test series (split before preprocessing)
  - headline metric is per-episode detection rate + false-alarm
    episodes; per-point F1 is printed second and labelled FLATTERING
    (Wu & Keogh 2023, Batch C #12: anomaly benchmarks flatter;
    SKAB anomalous segments are long, ~35% of points)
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

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.gitinfo import current_commit  # noqa: E402
from src.adapters.skab import (evaluate_episodes, evaluate_pointwise,  # noqa: E402
                               fit_robust_zscore, load_skab,
                               series_disjoint_split, threshold_at_quantile,
                               zscore_max_score)

ROOT = Path(__file__).resolve().parent.parent
LEDGER = ROOT / "experiments" / "ledger.csv"
LEDGER_FIELDS = ["date", "commit", "data_version", "split", "config", "seed",
                 "runs", "metric_definition", "mean", "std", "hardware",
                 "conclusion"]
DATA_VERSION = ("SKAB waico/SkAB GitHub master (35 CSVs, downloaded "
                "2026-12-08), GPL-3.0")
SEED = 0
TEST_FRACTION = 0.3
THRESHOLD_QUANTILE = 0.99


def main() -> None:
    data = load_skab(ROOT / "data" / "raw" / "skab")
    rep = data.report
    print("=== SKAB data-quality report (summary) ===")
    summary_keys = {k: v for k, v in rep.items() if k != "per_series"}
    print(json.dumps(summary_keys, indent=2, default=str))

    table = data.table
    sensors = data.sensor_columns
    train_ids, test_ids = series_disjoint_split(
        data.series_ids(), test_fraction=TEST_FRACTION, seed=SEED)
    print(f"\nseries split (seed {SEED}): train={len(train_ids)} "
          f"test={len(test_ids)}")
    print(f"  train: {train_ids}")
    print(f"  test:  {test_ids}")

    train_mask = table["series_id"].isin(train_ids)
    stats = fit_robust_zscore(table.loc[train_mask, sensors].to_numpy(dtype=float))
    train_scores = zscore_max_score(
        table.loc[train_mask, sensors].to_numpy(dtype=float), stats)
    thr = threshold_at_quantile(train_scores, THRESHOLD_QUANTILE)
    print(f"\nalert threshold (train q{THRESHOLD_QUANTILE}): {thr:.4f}")

    hardware = (f"{platform.system()} {platform.machine()}, "
                f"python {platform.python_version()}")
    models = {}
    # model 1: never alert (floor)
    # model 2: robust z-score max distance
    for model_name in ["no_alert", "robust_zscore_max"]:
        tot_ep = tot_det = tot_fa = 0
        pt_tp = pt_fp = pt_fn = 0
        for sid in test_ids:
            g = table[table["series_id"] == sid]
            y = g["anomaly"].to_numpy(dtype=int)
            if model_name == "no_alert":
                alert = np.zeros(len(g), dtype=int)
            else:
                scores = zscore_max_score(g[sensors].to_numpy(dtype=float), stats)
                alert = (scores > thr).astype(int)
            ev = evaluate_episodes(y, alert)
            pw = evaluate_pointwise(y, alert)
            tot_ep += ev["n_episodes"]; tot_det += ev["detected"]
            tot_fa += ev["false_alarm_episodes"]
            pt_tp += pw["tp"]; pt_fp += pw["fp"]; pt_fn += pw["fn"]
        det_rate = tot_det / tot_ep if tot_ep else 0.0
        prec = pt_tp / (pt_tp + pt_fp) if (pt_tp + pt_fp) else 0.0
        rec = pt_tp / (pt_tp + pt_fn) if (pt_tp + pt_fn) else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
        models[model_name] = {
            "episode_detection_rate": round(float(det_rate), 4),
            "episodes_detected": tot_det, "episodes_total": tot_ep,
            "false_alarm_episodes": tot_fa,
            "false_alarm_episodes_per_test_series": round(tot_fa / len(test_ids), 4),
            "per_point_precision_secondary": round(float(prec), 4),
            "per_point_recall_secondary": round(float(rec), 4),
            "per_point_f1_secondary_flattering": round(float(f1), 4),
        }
        print(f"\n{model_name}: {json.dumps(models[model_name], indent=2)}")

    rows = []
    for model_name, r in models.items():
        rows.append({
            "date": str(date.today()),
            "commit": current_commit(),
            "data_version": DATA_VERSION,
            "split": "series_disjoint",
            "config": (f"configs/skab_baseline.json; model={model_name}; "
                       f"threshold_quantile={THRESHOLD_QUANTILE}"),
            "seed": SEED, "runs": 1,
            "metric_definition": (
                "PER-EPISODE detection rate on held-out series (headline): "
                "fraction of true anomalous segments with >=1 alert inside; "
                "false-alarm episodes counted separately; per-point F1 in "
                "conclusion is SECONDARY and FLATTERING (long segments, "
                "~35% prevalence)"),
            "mean": r["episode_detection_rate"], "std": 0.0,
            "hardware": hardware,
            "conclusion": (
                f"SKAB chapter, series-disjoint split (train "
                f"{len(train_ids)} series / test {len(test_ids)} series), "
                f"single-seed baseline smoke (seed 0, commit=local-staging, "
                f"no git repo yet) — NOT a headline claim. episodes "
                f"detected {r['episodes_detected']}/{r['episodes_total']}, "
                f"false-alarm episodes={r['false_alarm_episodes']} "
                f"({r['false_alarm_episodes_per_test_series']} per test "
                f"series), per-point F1 (secondary, flattering)="
                f"{r['per_point_f1_secondary_flattering']}, per-point "
                f"precision={r['per_point_precision_secondary']}, recall="
                f"{r['per_point_recall_secondary']}. A row split would "
                f"leak each series' trajectory into both sides."),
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
