"""Multi-seed hardening run — SECOM (5 seeds) + C-MAPSS FD001 (3 seeds).

Why this exists (hard gate 2, context/README.md): the SECOM and C-MAPSS
chapters were single-seed (seed 0) smoke runs. Headline numbers need
3-5 seeds reported as mean ± std. This script re-runs the EXISTING
pipelines unchanged (same preprocessing, same splits logic, same
operating point) across seeds and appends SUMMARY rows to the ledger —
one row per split/model, with the per-seed spread in the conclusion.

SECOM key question: seed 0 showed a ranking flip — random forest beats
logistic regression on the random split (PR-AUC 0.264 vs 0.110) but
loses on the time split (0.101 vs 0.148). Does that flip survive
5 seeds, or was it a one-seed artefact?

C-MAPSS: official test set, ridge + random forest, seeds 0-2 (the seed
drives the random forest; ridge is deterministic). RUL cap 125.
C-MAPSS is an aero-engine ANALOGUE — NOT semiconductor data.

    venv/bin/python scripts/run_multiseed.py
"""

from __future__ import annotations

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

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import run_secom  # noqa: E402  (reuses the exact SECOM pipeline)
from src.gitinfo import current_commit  # noqa: E402
from src.adapters.cmapss import (RUL_CAP, build_anchor_dataset,  # noqa: E402
                                 build_last_cycle_dataset, load_cmapss,
                                 nasa_score, rmse)

LEDGER = ROOT / "experiments" / "ledger.csv"
LEDGER_FIELDS = ["date", "commit", "data_version", "split", "config", "seed",
                 "runs", "metric_definition", "mean", "std", "hardware",
                 "conclusion"]
HARDWARE = (f"{platform.system()} {platform.machine()}, "
            f"python {platform.python_version()}")
SECOM_SEEDS = [0, 1, 2, 3, 4]
CMAPSS_SEEDS = [0, 1, 2]
MODELS = ["logistic_regression", "random_forest"]
METRICS = ["pr_auc", "recall_at_threshold", "false_alarm_rate_at_threshold",
           "geometric_mean"]


def ms(values) -> tuple[float, float]:
    """Mean ± sample std (ddof=1), rounded to 4 dp."""
    a = np.asarray(values, dtype=float)
    return round(float(a.mean()), 4), round(float(a.std(ddof=1)), 4) if len(a) > 1 else 0.0


def fmt(values) -> str:
    m, s = ms(values)
    return f"{m:.4f} ± {s:.4f}"


# ---------------------------------------------------------------- SECOM
def run_secom_multiseed() -> dict:
    per = {}  # (split, model, metric) -> [per-seed values]
    for seed in SECOM_SEEDS:
        summary = run_secom.run_one_seed(seed, verbose=False)
        for split_name, models in summary.items():
            for model in MODELS:
                for metric in METRICS:
                    per.setdefault((split_name, model, metric), []).append(
                        models[model][metric])
        print(f"SECOM seed {seed} done: "
              + ", ".join(f"{sp}/{m} PR-AUC={summary[sp][m]['pr_auc']}"
                          for sp in summary for m in MODELS))
    return per


# -------------------------------------------------------------- C-MAPSS
def run_cmapss_multiseed() -> dict:
    data = load_cmapss(ROOT / "data" / "raw" / "cmapss", "FD001")
    train, test, test_rul = data["train"], data["test"], data["test_rul"]
    all_engines = sorted(train["engine_id"].unique())
    X_all, y_all = build_anchor_dataset(train, all_engines, anchor_step=5)
    X_te, _ = build_last_cycle_dataset(test)
    y_raw = np.asarray(test_rul, dtype=float)
    y_cap = np.clip(y_raw, 0, RUL_CAP)

    out = {"ridge": {"cap": [], "uncapped": [], "nasa": []},
           "random_forest": {"cap": [], "uncapped": [], "nasa": []},
           "constant": {"cap": rmse(y_cap, np.full(len(y_cap), y_all.mean())),
                          "uncapped": rmse(y_raw, np.full(len(y_raw), y_all.mean())),
                          "nasa": nasa_score(y_raw, np.full(len(y_raw), y_all.mean()))}}
    for seed in CMAPSS_SEEDS:
        ridge = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
        ridge.fit(X_all, y_all)
        rf = RandomForestRegressor(n_estimators=300, min_samples_leaf=2,
                                   n_jobs=-1, random_state=seed)
        rf.fit(X_all, y_all)
        for name, model in [("ridge", ridge), ("random_forest", rf)]:
            p = np.clip(model.predict(X_te), 0, RUL_CAP)
            out[name]["cap"].append(rmse(y_cap, p))
            out[name]["uncapped"].append(rmse(y_raw, p))
            out[name]["nasa"].append(nasa_score(y_raw, p))
        print(f"C-MAPSS seed {seed} done: ridge cap={out['ridge']['cap'][-1]:.2f} "
              f"RF cap={out['random_forest']['cap'][-1]:.2f}")
    return out


def main() -> None:
    per = run_secom_multiseed()

    # --- ranking-flip verdict -------------------------------------------
    pr = {(sp, m): per[(sp, m, "pr_auc")]
          for sp in ["random_stratified", "time_based"] for m in MODELS}
    flip_random = np.mean(pr[("random_stratified", "random_forest")]) > \
        np.mean(pr[("random_stratified", "logistic_regression")])
    flip_time = np.mean(pr[("time_based", "random_forest")]) < \
        np.mean(pr[("time_based", "logistic_regression")])
    per_seed_flips = sum(
        1 for i in range(len(SECOM_SEEDS))
        if pr[("random_stratified", "random_forest")][i]
        > pr[("random_stratified", "logistic_regression")][i]
        and pr[("time_based", "random_forest")][i]
        < pr[("time_based", "logistic_regression")][i])
    flip_holds = bool(flip_random and flip_time)
    verdict = ("FLIP HOLDS on mean PR-AUC" if flip_holds
               else "FLIP DOES NOT HOLD on mean PR-AUC")
    print(f"\nSECOM ranking-flip verdict: {verdict} "
          f"(full flip in {per_seed_flips}/{len(SECOM_SEEDS)} individual seeds)")

    cm = run_cmapss_multiseed()

    # --- ledger summary rows --------------------------------------------
    rows = []
    for split_name in ["random_stratified", "time_based"]:
        for model in MODELS:
            m, s = ms(per[(split_name, model, "pr_auc")])
            rows.append({
                "date": str(date.today()), "commit": current_commit(),
                "data_version": run_secom.DATA_VERSION,
                "split": split_name,
                "config": f"configs/secom_baseline.json; model={model}; "
                          f"multiseed summary via scripts/run_multiseed.py",
                "seed": ",".join(str(x) for x in SECOM_SEEDS),
                "runs": len(SECOM_SEEDS),
                "metric_definition": (
                    "pr_auc headline (mean ± sample std over 5 seeds); recall "
                    "at threshold set on train for 5% FAR, achieved test FAR "
                    "and geometric mean in conclusion; accuracy never alone"),
                "mean": m, "std": s, "hardware": HARDWARE,
                "conclusion": (
                    f"SECOM chapter MULTI-SEED (seeds 0-4): {split_name} / "
                    f"{model}: PR-AUC {fmt(per[(split_name, model, 'pr_auc')])}, "
                    f"recall@5%FAR(train-set) "
                    f"{fmt(per[(split_name, model, 'recall_at_threshold')])}, "
                    f"achieved test FAR "
                    f"{fmt(per[(split_name, model, 'false_alarm_rate_at_threshold')])}, "
                    f"GM {fmt(per[(split_name, model, 'geometric_mean')])}. "
                    f"Ranking-flip verdict over 5 seeds: {verdict} "
                    f"(full flip in {per_seed_flips}/5 seeds). "
                    f"Per-seed PR-AUC: "
                    f"{per[(split_name, model, 'pr_auc')]}."),
            })
    for model in ["ridge", "random_forest"]:
        m, s = ms(cm[model]["cap"])
        rows.append({
            "date": str(date.today()), "commit": current_commit(),
            "data_version": ("C-MAPSS FD001 (NASA PCoE via data.nasa.gov "
                             "legacy, CMAPSSData.zip)"),
            "split": "engine_disjoint (official_test)",
            "config": f"src/adapters/cmapss.py + scripts/run_multiseed.py; "
                      f"model={model}; window=30; anchor_step=5; RUL cap {RUL_CAP}",
            "seed": ",".join(str(x) for x in CMAPSS_SEEDS),
            "runs": len(CMAPSS_SEEDS),
            "metric_definition": (
                f"RMSE on official test engines (last cycle), RUL capped at "
                f"{RUL_CAP} (headline, mean ± sample std over 3 seeds); "
                f"uncapped RMSE + NASA score in conclusion"),
            "mean": m, "std": s, "hardware": HARDWARE,
            "conclusion": (
                f"C-MAPSS aero-engine analogue — NOT semiconductor data; "
                f"FD001, RUL cap {RUL_CAP}, engine-disjoint (official test), "
                f"MULTI-SEED (seeds 0-2): {model} RMSE cap125 "
                f"{fmt(cm[model]['cap'])}, uncapped {fmt(cm[model]['uncapped'])}, "
                f"NASA score {fmt(cm[model]['nasa'])}. "
                f"Constant baseline (no seed): cap125={cm['constant']['cap']:.2f}, "
                f"uncapped={cm['constant']['uncapped']:.2f}, "
                f"NASA={cm['constant']['nasa']:.1f}. "
                + ("Ridge is deterministic; its std reflects only the "
                   "repeated identical runs (expected 0)."
                   if model == "ridge" else
                   "Seed drives the random forest only on this evaluation "
                   "(official test engines are fixed).")),
        })

    write_header = not LEDGER.exists() or LEDGER.stat().st_size == 0
    with open(LEDGER, "a", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=LEDGER_FIELDS)
        if write_header:
            writer.writeheader()
        writer.writerows(rows)
    print(f"\nappended {len(rows)} summary rows to {LEDGER}")

    result = {"secom": {f"{sp}|{m}|{met}": v for (sp, m, met), v in per.items()},
              "flip": {"holds_on_means": flip_holds,
                       "per_seed_full_flips": per_seed_flips, "verdict": verdict},
              "cmapss": cm}
    (ROOT / "experiments" / "multiseed_results.json").write_text(
        json.dumps(result, indent=2, default=float))
    print(json.dumps(result["flip"], indent=2))
    print("C-MAPSS:", json.dumps(cm, indent=2, default=float))


if __name__ == "__main__":
    main()
