"""C-MAPSS FD001 run — aero-engine ANALOGUE for equipment health.

C-MAPSS is simulated NASA turbofan data (Saxena & Goebel 2008). It is NOT
semiconductor data. This runner proves the equipment-health method —
engine-disjoint evaluation, window features, RUL capped at 125 — on a
public run-to-failure analogue. No number from here is a semiconductor
result.

Usage:
    venv/bin/python scripts/run_cmapss.py
    (expects data/raw/cmapss/{train,test}_FD001.txt and RUL_FD001.txt)

Evaluations (both split by ENGINE, never by window):
  A. Held-out train engines: engines split 80/20 by engine (seed 0).
     Held-out engines are truncated at 75% of life for the final-anchor
     evaluation, mimicking the official test set (cut off before failure);
     intermediate anchors every 5 cycles are also evaluated.
  B. Official test set: model trained on ALL train engines, one
     prediction per test engine at its last cycle, scored against
     RUL_FD001.txt (capped at 125 for the headline RMSE; uncapped RMSE
     and the NASA asymmetric score are also reported).

Baselines: (a) constant RUL predictor (train-anchor mean),
(b) ridge regression, (c) random forest — both on last-cycle values +
mean/std over the last 30 cycles. Scaling is fit on train only, inside
the sklearn Pipeline (split-before-preprocessing gate).

Single seed (0) — this is a smoke run, NOT a headline result. Headline
claims need 3-5 seeds per the hard gates.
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
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.gitinfo import current_commit  # noqa: E402
from src.adapters.cmapss import (RUL_CAP, build_anchor_dataset,  # noqa: E402
                                 build_last_cycle_dataset,
                                 data_quality_report, engine_disjoint_split,
                                 load_cmapss, nasa_score, rmse)

ROOT = Path(__file__).resolve().parent.parent
LEDGER = ROOT / "experiments" / "ledger.csv"
LEDGER_FIELDS = ["date", "commit", "data_version", "split", "config", "seed",
                 "runs", "metric_definition", "mean", "std", "hardware",
                 "conclusion"]
DATA_VERSION = "C-MAPSS FD001 (NASA PCoE via data.nasa.gov legacy, CMAPSSData.zip)"
ANALOGUE = "C-MAPSS aero-engine analogue — NOT semiconductor data"


def _fit_predict(X_tr, y_tr, X_te, seed: int = 0):
    """Fit ridge + RF (scaling inside pipelines, train only); predict."""
    ridge = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
    ridge.fit(X_tr, y_tr)
    rf = RandomForestRegressor(n_estimators=300, min_samples_leaf=2,
                               n_jobs=-1, random_state=seed)
    rf.fit(X_tr, y_tr)
    return {
        "constant": np.full(len(X_te), float(np.mean(y_tr))),
        "ridge": np.clip(ridge.predict(X_te), 0, RUL_CAP),
        "random_forest": np.clip(rf.predict(X_te), 0, RUL_CAP),
    }


def _score_block(tag, y_true_capped, y_true_raw, preds):
    out = {}
    print(f"\n[{tag}] n={len(y_true_capped)}  (RUL cap {RUL_CAP})")
    for name, p in preds.items():
        r_c = rmse(y_true_capped, p)
        line = f"  {name:14s} RMSE(cap125)={r_c:.2f}"
        if y_true_raw is not None:
            line += f"  RMSE(uncapped)={rmse(y_true_raw, p):.2f}  NASA score={nasa_score(y_true_raw, p):.1f}"
        print(line)
        out[name] = {"rmse_cap125": round(r_c, 2)}
        if y_true_raw is not None:
            out[name]["rmse_uncapped"] = round(rmse(y_true_raw, p), 2)
            out[name]["nasa_score"] = round(nasa_score(y_true_raw, p), 1)
    return out


def _write_data_card(report: dict, raw_dir: Path) -> Path:
    card = ROOT / "docs" / "DATA_CARD_CMAPSS.md"
    tr, te = report["train"], report["test"]

    def _frame_md(name, r):
        ranges = "\n".join(
            f"| {c} | {v[0]:.4g} | {v[1]:.4g} |" for c, v in r["sensor_ranges"].items())
        return f"""### {name}
- Rows: {r['rows']} · Engines: {r['engines']} · Train/test engine counts are
  disjoint by construction (official split) — and this project's own
  hold-out is also by engine, never by window.
- Cycles per engine: min {r['cycles_per_engine_min']}, median {r['cycles_per_engine_median']:.0f}, max {r['cycles_per_engine_max']}
- Missing values (all 26 columns): {r['missing_values_total']}
- Duplicate (engine, cycle) rows: {r['duplicate_engine_cycle_rows']}
- Constant columns (whole frame): {r['constant_cols_global'] or 'none'}
- Operating conditions (rounded op settings): {r['n_operating_conditions_rounded']} — FD001 is documented as ONE condition (sea level); the rounded count is inflated by small numeric jitter in op1/op2.
- Constant sensors per operating condition (rounded op settings, conditions with >=50 rows; {r['constant_sensors_per_condition'].get('conditions_checked', 0)} checked): constant in ALL checked conditions: {r['constant_sensors_per_condition'].get('constant_in_all_conditions') or 'none'}; constant in at least one: {r['constant_sensors_per_condition'].get('constant_in_at_least_one_condition') or 'none'}

| Column | Min | Max |
|---|---|---|
{ranges}
"""

    card.write_text(f"""# Data Card — C-MAPSS FD001 (aero-engine ANALOGUE)

> **This is NOT semiconductor data.** C-MAPSS is a simulated NASA turbofan
> (aero-engine) run-to-failure dataset (Saxena, Goebel, Simon & Eklund,
> PHM08, doi:10.1109/PHM.2008.4711414). It is used in this project ONLY as
> a public analogue to prove the equipment-health method: window features,
> engine-disjoint evaluation, RUL regression. No result on it says
> anything about semiconductor equipment.

- **Source used:** NASA — downloaded from the NASA Prognostics Center of
  Excellence data set repository via the official NASA legacy mirror at
  data.nasa.gov (`https://data.nasa.gov/docs/legacy/CMAPSSData.zip`,
  12 MB zip, downloaded 2026-12-08). The phm-datasets S3 mirror was tried
  first and returned 403; the NASA source was used, no third-party mirror
  was needed. Files extracted for FD001 only: `train_FD001.txt`,
  `test_FD001.txt`, `RUL_FD001.txt`, `readme.txt`. Stored under
  `data/raw/cmapss/` (gitignored, never committed).
- **Subset:** FD001 — 1 operating condition (sea level), 1 fault mode
  (HPC degradation). FD002–FD004 are not loaded yet.
- **Shape:** 26 columns = engine_id (group), cycle (time), 3 operating
  settings, 21 sensors. Adapted to the project's common shape in
  `src/adapters/cmapss.py`.
- **Target:** RUL = max_cycle − cycle per engine, **capped at {RUL_CAP}**
  everywhere. The cap is stated on every result; scores across different
  caps are not comparable (Ramasso & Saxena 2014).
- **Splits:** by ENGINE, never by window. Train/test engines in the
  official files are disjoint; this project's held-out evaluation also
  splits whole engines.

{_frame_md("Train (train_FD001.txt) — engines run to failure", tr)}
{_frame_md("Test (test_FD001.txt) — engines cut off before failure; true RUL in RUL_FD001.txt (100 engines)", te)}
## Known pitfalls (from the paper library, Batch C)
- Splitting by window instead of engine = direct leakage. Never done here.
- Scaling / any fitted preprocessing fit on train only.
- The RUL cap changes the score — always reported alongside it.
- Simulated, clean exponential degradation (Saxena et al. 2008) — a good
  score here does NOT transfer to real fab equipment.
""")
    return card


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", default=str(ROOT / "data" / "raw" / "cmapss"))
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    print(f"[{ANALOGUE}] loading FD001 from {args.raw_dir} ...")
    data = load_cmapss(args.raw_dir, "FD001")
    train, test, test_rul = data["train"], data["test"], data["test_rul"]
    print(f"[{ANALOGUE}] train rows={len(train)} engines={train.engine_id.nunique()} "
          f"| test rows={len(test)} engines={test.engine_id.nunique()}")

    report = data_quality_report(train, test)
    card_path = _write_data_card(report, Path(args.raw_dir))
    print(f"[{ANALOGUE}] data card written: {card_path}")
    print(f"[{ANALOGUE}] DQ train: missing={report['train']['missing_values_total']} "
          f"dup={report['train']['duplicate_engine_cycle_rows']} "
          f"constant_global={report['train']['constant_cols_global']} "
          f"constant_per_condition={report['train']['constant_sensors_per_condition']}")

    results = {}

    # --- A. Held-out train engines (engine-disjoint, truncated at 75%) ---
    all_engines = sorted(train["engine_id"].unique())
    tr_eng, ho_eng = engine_disjoint_split(all_engines, test_fraction=0.2, seed=args.seed)
    trunc = {int(e): 0.75 for e in ho_eng}
    X_tr, y_tr = build_anchor_dataset(train, tr_eng, anchor_step=5)
    X_ho, y_ho = build_anchor_dataset(train, ho_eng, anchor_step=5, truncate_frac=trunc)
    print(f"\n[{ANALOGUE}] A. held-out engines: train_engines={len(tr_eng)} "
          f"held_out={len(ho_eng)} anchors train={len(X_tr)} heldout={len(X_ho)} "
          f"(held-out truncated at 75% of life)")
    preds_ho = _fit_predict(X_tr, y_tr, X_ho, seed=args.seed)
    results["heldout_engines"] = _score_block("A held-out engines", y_ho, None, preds_ho)

    # --- B. Official test set (train on ALL train engines) ---
    if test_rul is not None:
        X_all, y_all = build_anchor_dataset(train, all_engines, anchor_step=5)
        X_te, te_engines = build_last_cycle_dataset(test)
        assert te_engines == sorted(test["engine_id"].unique())
        y_te_raw = np.asarray(test_rul, dtype=float)
        y_te_cap = np.clip(y_te_raw, 0, RUL_CAP)
        print(f"\n[{ANALOGUE}] B. official test: train anchors={len(X_all)} "
              f"test engines={len(X_te)} (last-cycle prediction)")
        preds_te = _fit_predict(X_all, y_all, X_te, seed=args.seed)
        results["official_test"] = _score_block("B official test", y_te_cap, y_te_raw, preds_te)
    else:
        print(f"\n[{ANALOGUE}] B. SKIPPED — RUL_FD001.txt not present")

    # --- Ledger ---
    hardware = f"{platform.system()} {platform.machine()}, python {platform.python_version()}"
    rows = []
    for block_name, block in results.items():
        for model_name, vals in block.items():
            extra = (f" rmse_uncapped={vals['rmse_uncapped']} nasa_score={vals['nasa_score']}"
                     if "rmse_uncapped" in vals else "")
            rows.append({
                "date": str(date.today()),
                "commit": current_commit(),
                "data_version": DATA_VERSION,
                "split": f"engine_disjoint ({block_name})",
                "config": f"src/adapters/cmapss.py + scripts/run_cmapss.py; model={model_name}; window=30; anchor_step=5; RUL cap {RUL_CAP}",
                "seed": args.seed,
                "runs": 1,
                "metric_definition": f"RMSE on held-out engines, RUL capped at {RUL_CAP} (headline); uncapped RMSE + NASA score where true RUL known",
                "mean": vals["rmse_cap125"],
                "std": 0.0,
                "hardware": hardware,
                "conclusion": (
                    f"{ANALOGUE}; FD001, RUL cap {RUL_CAP}, engine-disjoint, "
                    f"single-seed smoke run — NOT a headline result "
                    f"(commit=local-staging).{extra}"
                ),
            })
    write_header = not LEDGER.exists() or LEDGER.stat().st_size == 0
    with open(LEDGER, "a", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=LEDGER_FIELDS)
        if write_header:
            writer.writeheader()
        writer.writerows(rows)
    print(f"\n[{ANALOGUE}] appended {len(rows)} rows to {LEDGER}")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
