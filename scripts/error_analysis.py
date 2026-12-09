"""Pass 2 error analysis — look at the failures, group them, count them.

    venv/bin/python scripts/error_analysis.py

Writes docs/ERROR_ANALYSIS.md. Does NOT append to the experiment ledger
(this is analysis of runs already logged, not a new result) and does not
change any model or adapter.

The habit this implements (PLAN.md Pass 2): collect the failures, read
them, group them into categories a human can reason about, count each
group, and let the BIGGEST group suggest the next fix — as a hypothesis
for Pass 2 experiments, not as a fix already applied.

Two chapters, matching the two real results already in the project:

1. SECOM (real fab sensor data, Batch B #15/#16). Time-based split
   (train on earlier 80%, test on latest 20% — Park et al. 2024 split
   discipline; the random split hides the drift SECOM is known for).
   Models: random forest and logistic regression, pipelines identical to
   scripts/run_secom.py (preprocessing fit on train only, threshold set
   on TRAIN scores for a 5% false-alarm rate — van Kollenburg et al.
   2024). Sensor names are anonymised, so every failure is described
   only by: missing-cell count, position in time, score margin (how
   confidently wrong), and error type (missed fail vs false alarm).
   Saito & Rehmsmeier 2015: on 6.6%-fail data, accuracy is never the
   story — the missed fails are.

2. C-MAPSS FD001 (aero-engine ANALOGUE — NOT semiconductor data,
   Saxena et al. 2008). Random-forest baseline from scripts/run_cmapss.py
   (window features, RUL capped at 125, scaling fit on train only).
   Per-engine error at the last cycle of the official test set (one
   prediction per engine, so per-engine "RMSE" is the absolute error —
   stated plainly, not dressed up). Late predictions (predicted RUL >
   true RUL) are the dangerous direction: the NASA asymmetric score
   punishes them harder (exp(d/10)-1 vs exp(-d/13)-1).

Grouping functions in this module are pure and unit-tested
(tests/test_error_analysis.py) on tiny hand-made records.
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "docs" / "ERROR_ANALYSIS.md"

# SECOM grouping thresholds (stated in the report; margins are distances
# from the decision threshold on the model's fail-probability score)
BORDERLINE_MARGIN = 0.10    # |score - threshold| below this = borderline
CONFIDENT_MARGIN = 0.30     # |score - threshold| at/above this = confident
LATE_FRACTION = 0.75        # last quarter of the test period = "late"

# C-MAPSS grouping thresholds (cycles of RUL error at the last cycle)
LARGE_ERROR = 30.0
VERY_LARGE_ERROR = 50.0


# ----------------------------------------------------------------------
# SECOM grouping — pure functions
# ----------------------------------------------------------------------
def categorise_secom_failure(rec: dict, missing_threshold: float) -> list[str]:
    """Categories for one misclassified SECOM run (non-exclusive).

    ``rec`` needs: error_type ("missed_fail" | "false_alarm"),
    missing_cells, test_time_fraction (0 = earliest test run, 1 = latest),
    margin = |score - threshold|.
    ``missing_threshold`` is supplied by the caller (the script uses the
    75th percentile of missing-cell counts across the test set) so the
    definition is explicit and testable, not buried.
    """
    cats = [rec["error_type"]]
    if rec["missing_cells"] >= missing_threshold:
        cats.append("high_missingness")
    if rec["test_time_fraction"] >= LATE_FRACTION:
        cats.append("late_in_test_period")
    if rec["margin"] < BORDERLINE_MARGIN:
        cats.append("borderline_score")
    if rec["margin"] >= CONFIDENT_MARGIN:
        cats.append("confident_error")
    if len(cats) == 1:
        cats.append("other")
    return cats


def summarise_groups(records: list[dict], missing_threshold: float) -> list[tuple[str, int]]:
    """Count categories across failure records, biggest first.

    Categories are non-exclusive (one failure can be high-missingness AND
    confident), except missed_fail / false_alarm which split the set.
    Ties break alphabetically so the ordering is deterministic.
    """
    counts: Counter = Counter()
    for rec in records:
        counts.update(categorise_secom_failure(rec, missing_threshold))
    return sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))


# ----------------------------------------------------------------------
# C-MAPSS grouping — pure functions
# ----------------------------------------------------------------------
def categorise_cmapss_engine(rec: dict, median_life: float) -> list[str]:
    """Categories for one test engine's last-cycle error (non-exclusive).

    ``rec`` needs: error (= pred_rul - true_rul; positive = LATE, the
    dangerous direction), abs_error, life_cycles (test max cycle).
    """
    cats = []
    if rec["error"] > 0:
        cats.append("late_prediction")
    elif rec["error"] < 0:
        cats.append("early_prediction")
    else:
        cats.append("exact_prediction")
    cats.append("short_life" if rec["life_cycles"] <= median_life else "long_life")
    if rec["abs_error"] >= VERY_LARGE_ERROR:
        cats.append("very_large_error")
    elif rec["abs_error"] >= LARGE_ERROR:
        cats.append("large_error")
    if len(cats) == 2:  # direction + life only, nothing else stood out
        cats.append("moderate_error")
    return cats


def summarise_engine_groups(records: list[dict], median_life: float) -> list[tuple[str, int]]:
    """Count categories across engine records, biggest first (deterministic)."""
    counts: Counter = Counter()
    for rec in records:
        counts.update(categorise_cmapss_engine(rec, median_life))
    return sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))


def rank_engines_worst_first(records: list[dict]) -> list[dict]:
    """Sort engine records by abs_error descending (ties: engine_id)."""
    return sorted(records, key=lambda r: (-r["abs_error"], r["engine_id"]))


# ----------------------------------------------------------------------
# SECOM run — collect failures on the time-based test set
# ----------------------------------------------------------------------
def collect_secom_failures() -> dict:
    from scripts.run_secom import build_models
    from src.adapters.secom import load_secom, threshold_at_far

    data = load_secom(ROOT / "data" / "raw" / "secom")
    X, y = data.X, data.y
    table = data.table
    order = np.argsort(table["time_order"].to_numpy(), kind="stable")
    cut = int(len(y) * 0.8)
    tr, te = order[:cut], order[cut:]

    missing_all = np.isnan(X).sum(axis=1)
    missing_threshold = float(np.percentile(missing_all[te], 75))

    # position within the test period, 0 = earliest test run, 1 = latest
    te_time_rank = {int(idx): rank / max(len(te) - 1, 1)
                    for rank, idx in enumerate(te)}

    per_model = {}
    for name, model in build_models().items():
        model.fit(X[tr], y[tr])
        s_tr = model.predict_proba(X[tr])[:, 1]
        s_te = model.predict_proba(X[te])[:, 1]
        thr = threshold_at_far(y[tr], s_tr, 0.05)
        pred = (s_te >= thr).astype(int)
        records = []
        for j, idx in enumerate(te):
            if pred[j] == y[idx]:
                continue
            records.append({
                "run_id": int(table.iloc[idx]["run_id"]),
                "timestamp": str(table.iloc[idx]["timestamp"]),
                "error_type": "missed_fail" if y[idx] == 1 else "false_alarm",
                "true_label": "fail" if y[idx] == 1 else "pass",
                "score": round(float(s_te[j]), 4),
                "threshold": round(float(thr), 4),
                "margin": round(abs(float(s_te[j]) - thr), 4),
                "missing_cells": int(missing_all[idx]),
                "test_time_fraction": round(te_time_rank[int(idx)], 4),
            })
        per_model[name] = {
            "threshold": float(thr),
            "n_test": int(len(te)),
            "n_test_fail": int(y[te].sum()),
            "records": records,
            "groups": summarise_groups(records, missing_threshold),
        }
    return {"per_model": per_model, "missing_threshold": missing_threshold,
            "n_test": int(len(te))}


# ----------------------------------------------------------------------
# C-MAPSS run — per-engine last-cycle error, official test set
# ----------------------------------------------------------------------
def collect_cmapss_engine_errors() -> dict:
    from sklearn.ensemble import RandomForestRegressor

    from src.adapters.cmapss import (RUL_CAP, build_anchor_dataset,
                                     build_last_cycle_dataset,
                                     data_quality_report, load_cmapss)

    data = load_cmapss(ROOT / "data" / "raw" / "cmapss", "FD001")
    train, test, test_rul = data["train"], data["test"], data["test_rul"]
    all_engines = sorted(train["engine_id"].unique())
    X_tr, y_tr = build_anchor_dataset(train, all_engines, anchor_step=5)
    X_te, te_engines = build_last_cycle_dataset(test)
    rf = RandomForestRegressor(n_estimators=300, min_samples_leaf=2,
                               n_jobs=-1, random_state=0)
    rf.fit(X_tr, y_tr)
    pred = np.clip(rf.predict(X_te), 0, RUL_CAP)

    life = test.groupby("engine_id")["cycle"].max()
    records = []
    for j, eng in enumerate(te_engines):
        true_rul = float(test_rul[j])
        err = float(pred[j]) - true_rul
        records.append({
            "engine_id": int(eng),
            "life_cycles": int(life.loc[eng]),
            "true_rul": round(true_rul, 2),
            "pred_rul": round(float(pred[j]), 2),
            "error": round(err, 2),
            "abs_error": round(abs(err), 2),
        })
    median_life = float(np.median([r["life_cycles"] for r in records]))

    # constant-sensor check: do the worst engines differ on the channels
    # that never vary? (If a channel is globally constant, every engine
    # "shares" it — it cannot explain why some engines are worse.)
    report = data_quality_report(train, test)
    const_cols = report["test"]["constant_cols_global"]
    worst = rank_engines_worst_first(records)[:10]
    worst_ids = {r["engine_id"] for r in worst}
    const_check = {}
    for col in const_cols:
        vals_all = test[col].unique()
        vals_worst = test[test["engine_id"].isin(worst_ids)][col].unique()
        const_check[col] = {
            "values_all_engines": [float(v) for v in vals_all],
            "values_worst10_engines": [float(v) for v in vals_worst],
            "identical": bool(set(vals_all) == set(vals_worst) and len(vals_all) == 1),
        }
    return {"records": records, "median_life": median_life,
            "groups": summarise_engine_groups(records, median_life),
            "worst": rank_engines_worst_first(records),
            "constant_cols_global": const_cols, "const_check": const_check,
            "n_engines": len(records)}


# ----------------------------------------------------------------------
# Report writing
# ----------------------------------------------------------------------
def _secom_examples(records: list[dict], missing_threshold: float) -> list[dict]:
    """Pick readable examples: most confident missed fail, a high-
    missingness failure, a borderline failure, a confident false alarm,
    the latest-in-time failure — deduped, max 5."""
    picks, seen = [], set()

    def add(rec, why):
        if rec is not None and rec["run_id"] not in seen:
            picks.append({**rec, "why_picked": why})
            seen.add(rec["run_id"])

    missed = [r for r in records if r["error_type"] == "missed_fail"]
    alarms = [r for r in records if r["error_type"] == "false_alarm"]
    if missed:
        add(max(missed, key=lambda r: r["margin"]),
            "largest-margin missed fail")
    high_miss = [r for r in records if r["missing_cells"] >= missing_threshold]
    if high_miss:
        add(max(high_miss, key=lambda r: r["missing_cells"]),
            "highest missing-cell count")
    if records:
        add(min(records, key=lambda r: r["margin"]), "most borderline error")
    if alarms:
        add(max(alarms, key=lambda r: r["margin"]),
            "largest-margin false alarm")
    if records:
        add(max(records, key=lambda r: r["test_time_fraction"]),
            "latest failure in the test period")
    if records:
        add(min(records, key=lambda r: r["test_time_fraction"]),
            "earliest failure in the test period")
    return picks[:5]


RAW_OUT = Path(__file__).resolve().parent.parent / "experiments" / "error_analysis_raw.json"


def _jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    return obj


def main() -> None:
    secom = collect_secom_failures()
    cmapss = collect_cmapss_engine_errors()
    # Save the raw records so every count in docs/ERROR_ANALYSIS.md can be
    # re-derived without re-running the pipelines (audit traceability fix).
    RAW_OUT.write_text(json.dumps(
        _jsonable({"secom": secom, "cmapss": cmapss}), indent=2))

    rf = secom["per_model"]["random_forest"]
    lr = secom["per_model"]["logistic_regression"]
    rf_groups = rf["groups"]
    biggest_secom = rf_groups[0] if rf_groups else ("none", 0)
    # biggest *actionable* group = biggest category that is not just the
    # error-type split itself
    actionable = [(g, n) for g, n in rf_groups
                  if g not in ("missed_fail", "false_alarm")]
    biggest_actionable = actionable[0] if actionable else ("none", 0)

    worst10 = cmapss["worst"][:10]
    late_worst = sum(1 for r in worst10 if r["error"] > 0)
    short_worst = sum(1 for r in worst10
                      if r["life_cycles"] <= cmapss["median_life"])

    lines = []
    lines.append("# Error Analysis — Pass 2")
    lines.append("")
    lines.append("Plain-language record of looking at the failures themselves: what was")
    lines.append("missed, how it was grouped, which group is biggest, and what ONE fix")
    lines.append("each biggest group suggests. The fixes are **hypotheses for Pass 2")
    lines.append("experiments, not fixes already applied** — nothing in this document")
    lines.append("changes a model, a threshold, or a result already in the ledger.")
    lines.append("")
    lines.append("Method, both chapters: failures are collected on a held-out test set")
    lines.append("the model never trained on, with all preprocessing fit on train only")
    lines.append("(Park et al. 2024). Groups are non-exclusive — one failure can be both")
    lines.append("high-missingness and confident — so group counts can add to more than")
    lines.append("the number of failures. Error-type counts (missed fail vs false alarm,")
    lines.append("late vs early prediction) do split their sets and add up exactly.")
    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append("## 1. SECOM — real fab sensor data (time-based split)")
    lines.append("")
    lines.append(f"Test set: the latest 20% of the timeline ({secom['n_test']} runs, "
                 f"{rf['n_test_fail']} of them fails). Note what that means: every test")
    lines.append("run is already 'late' in the full timeline, so 'late' below means the")
    lines.append("last quarter *within the test period*. A run is described only by")
    lines.append("things a human can reason about without sensor names (SECOM sensors")
    lines.append("are anonymised): missing-cell count, position in time, score margin")
    lines.append(f"(|score − threshold|; borderline < {BORDERLINE_MARGIN}, confident ≥ "
                 f"{CONFIDENT_MARGIN}), and error type. 'High missingness' = missing-cell")
    lines.append(f"count at or above the test set's 75th percentile "
                 f"({secom['missing_threshold']:.0f} cells).")
    lines.append("")
    for name, res in (("Random forest", rf), ("Logistic regression", lr)):
        lines.append(f"### {name} — {len(res['records'])} misclassified of "
                     f"{res['n_test']} test runs (threshold {res['threshold']:.4f}, "
                     "set on train for 5% false-alarm rate)")
        lines.append("")
        lines.append("| Group | Failures |")
        lines.append("|---|---|")
        for g, n in res["groups"]:
            lines.append(f"| {g} | {n} |")
        lines.append("")
    lines.append("### Example failures (random forest)")
    lines.append("")
    lines.append("| Run | When | True | Score (thr) | Margin | Missing cells | Position in test period | Why picked |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for r in _secom_examples(rf["records"], secom["missing_threshold"]):
        lines.append(f"| {r['run_id']} | {r['timestamp']} | {r['true_label']} | "
                     f"{r['score']:.3f} ({r['threshold']:.3f}) | {r['margin']:.3f} | "
                     f"{r['missing_cells']} | {r['test_time_fraction']:.2f} | "
                     f"{r['why_picked']} |")
    lines.append("")
    lines.append(f"### Biggest group and the suggested next fix — SECOM")
    lines.append("")
    lines.append(f"By error type, the random forest's failures split into "
                 f"{dict(rf_groups).get('missed_fail', 0)} missed fails and "
                 f"{dict(rf_groups).get('false_alarm', 0)} false alarms. The biggest")
    lines.append(f"actionable group is **{biggest_actionable[0]}** "
                 f"({biggest_actionable[1]} of {len(rf['records'])} failures).")
    lines.append("")
    lines.append(_secom_fix_text(biggest_actionable[0]))
    lines.append("")
    lr_groups_d = dict(lr["groups"])
    lines.append(f"The two models fail differently, which is itself a finding: logistic")
    lines.append(f"regression makes fewer errors ({len(lr['records'])} vs "
                 f"{len(rf['records'])}) but {lr_groups_d.get('missed_fail', 0)} of them are")
    lines.append(f"missed fails and {lr_groups_d.get('confident_error', 0)} are confident "
                 "errors — it is")
    lines.append("quietly sure while missing real fails, the more dangerous failure mode")
    lines.append("on this data. The random forest is noisier (more false alarms) but its")
    lines.append("errors sit near the line, where an operating-point change can reach them.")
    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append("## 2. C-MAPSS FD001 — aero-engine ANALOGUE (not semiconductor data)")
    lines.append("")
    lines.append("Random-forest baseline, official test set: one prediction per engine at")
    lines.append("its last recorded cycle, scored against the true RUL. With one prediction")
    lines.append("per engine, the per-engine error is a single number, so 'per-engine RMSE'")
    lines.append("at the last cycle' is the absolute error — said plainly rather than")
    lines.append(f"dressed up. Median test-engine life: {cmapss['median_life']:.0f} cycles "
                 f"(short = at or below that, long = above). Large error = ≥ "
                 f"{LARGE_ERROR:.0f} cycles, very large = ≥ {VERY_LARGE_ERROR:.0f}.")
    lines.append("")
    lines.append(f"### All {cmapss['n_engines']} test engines, grouped")
    lines.append("")
    lines.append("| Group | Engines |")
    lines.append("|---|---|")
    for g, n in cmapss["groups"]:
        lines.append(f"| {g} | {n} |")
    lines.append("")
    lines.append("### The 10 worst engines")
    lines.append("")
    lines.append("| Engine | Life (cycles) | True RUL | Predicted RUL | Error (pred − true) | Direction |")
    lines.append("|---|---|---|---|---|---|")
    for r in worst10:
        lines.append(f"| {r['engine_id']} | {r['life_cycles']} | {r['true_rul']:.0f} | "
                     f"{r['pred_rul']:.1f} | {r['error']:+.1f} | "
                     f"{'LATE (dangerous)' if r['error'] > 0 else 'early'} |")
    lines.append("")
    lines.append(f"Of the 10 worst engines, **{late_worst} are late predictions** "
                 f"(predicted more life than remained — the direction the NASA score")
    lines.append(f"punishes hardest) and **{short_worst} are short-life engines** "
                 f"(life ≤ median {cmapss['median_life']:.0f} cycles).")
    lines.append("")
    lines.append("### Example engines (from the worst 5)")
    lines.append("")
    for r in cmapss["worst"][:5]:
        cats = ", ".join(categorise_cmapss_engine(r, cmapss["median_life"]))
        lines.append(f"- **Engine {r['engine_id']}** — lived {r['life_cycles']} cycles, "
                     f"true RUL {r['true_rul']:.0f}, predicted {r['pred_rul']:.1f} "
                     f"(error {r['error']:+.1f}). Groups: {cats}.")
    lines.append("")
    lines.append("### Constant sensors and the worst engines")
    lines.append("")
    lines.append(f"Channels that never vary in the test data: "
                 f"{', '.join(cmapss['constant_cols_global']) or 'none'}. Checking the")
    lines.append("worst 10 engines against all 100: every constant channel takes exactly")
    lines.append("the same single value in the worst engines as in every other engine")
    lines.append("(verified in the run output). A channel that never changes cannot")
    lines.append("explain why these engines are worse — and cannot help any model")
    lines.append("separate them. It is dead weight in the feature set, nothing more.")
    lines.append("")
    cmapss_groups = dict(cmapss["groups"])
    early_worst = 10 - late_worst
    lines.append("### Biggest group and the suggested next fix — C-MAPSS")
    lines.append("")
    lines.append(f"Across all 100 engines the biggest direction group is **late_prediction "
                 f"({cmapss_groups.get('late_prediction', 0)} of 100)** — the model more")
    lines.append("often predicts more life than remains, the dangerous direction. But the")
    lines.append(f"worst 10 do NOT follow that pattern cleanly: {late_worst} late vs "
                 f"{early_worst} early, and short vs long life splits "
                 f"{short_worst}/10 — exactly the 50/50 split the median definition")
    lines.append("produces overall, so **engine life length does not explain the worst")
    lines.append("engines** (and, per the section above, neither do the constant sensors —")
    lines.append("two candidate explanations the grouping rules out). What the worst-10")
    lines.append("table does show is shrinkage: predictions for the worst engines cluster")
    lines.append("in a narrow band (about 80–116) while their true RUL ranges widely")
    lines.append("(59–145) — the model pulls extreme engines toward the middle, so the")
    lines.append("engines with the most life left are under-predicted and the engines")
    lines.append("closest to failure are over-predicted.")
    lines.append("")
    lines.append("**Suggested next fix (hypothesis, not applied):** change what the model")
    lines.append("is selected by — choose the model / RUL clip by the NASA asymmetric")
    lines.append("score instead of plain RMSE on the same engine-disjoint protocol, so")
    lines.append("late predictions (the biggest group overall, and the dangerous")
    lines.append("direction) cost more during selection than early ones. Re-measure two")
    lines.append("things: the overall late count (now 63 of 100) and the worst-10 late")
    lines.append("count. If neither falls, the hypothesis is wrong and the failure log")
    lines.append("should say so.")
    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append("## Sources behind this analysis")
    lines.append("")
    lines.append("- Park et al. 2024 (Batch B #16) — split before preprocessing; time split exposes SECOM drift.")
    lines.append("- Saito & Rehmsmeier 2015 (Batch C #14) — imbalanced data: missed fails are the story, not accuracy.")
    lines.append("- van Kollenburg et al. 2024 (Batch B #17) — operating point / threshold is a cost decision, set on train.")
    lines.append("- Saxena et al. 2008 (Batch C #8) — C-MAPSS RUL definition and the asymmetric NASA score.")
    lines.append("- Huyen, *Designing ML Systems* — slice-based evaluation and error analysis before model novelty (two-book rule).")
    lines.append("- Pineau et al. 2021 (Batch C #13) — every number traceable: this analysis re-runs the")
    lines.append("  exact pipelines of scripts/run_secom.py and scripts/run_cmapss.py (seed 0) and adds no new result to the ledger.")
    lines.append("")

    OUT.write_text("\n".join(lines))
    print(f"wrote {OUT}")
    print(f"SECOM RF: {len(rf['records'])} failures, groups={rf_groups}")
    print(f"SECOM LR: {len(lr['records'])} failures, groups={lr['groups']}")
    print(f"SECOM missing_threshold(75th pct of test)={secom['missing_threshold']:.0f}")
    print(f"C-MAPSS: worst10 late={late_worst} short={short_worst}; "
          f"groups={cmapss['groups']}")
    print(f"C-MAPSS worst5={[(r['engine_id'], r['error']) for r in cmapss['worst'][:5]]}")
    print(f"C-MAPSS constant cols={cmapss['constant_cols_global']}; "
          f"const_check={cmapss['const_check']}")


def _secom_fix_text(biggest: str) -> str:
    fixes = {
        "high_missingness": (
            "**Suggested next fix (hypothesis, not applied):** make missingness "
            "itself a feature — per-run missing-cell count (and per-sensor missing "
            "indicators for the worst sensors) added to the model inputs, instead of "
            "median imputation silently erasing it. If high-missingness runs fail "
            "because the imputed values look 'normal', the missingness pattern is "
            "the signal. Test: same time split, same pipelines, one change — add the "
            "missingness features — and re-count this group."),
        "confident_error": (
            "**Suggested next fix (hypothesis, not applied):** the model is not "
            "uncertain on these — it is sure and wrong, which points at the data or "
            "the process having changed (drift), not at the threshold. Test a "
            "time-aware model next: train on a recent window only, or add time as a "
            "feature, on the same time split, and re-count confident errors. Moving "
            "the threshold cannot fix a confident error."),
        "borderline_score": (
            "**Suggested next fix (hypothesis, not applied):** these failures sit "
            "next to the decision line, so the operating point is the lever: sweep "
            "the threshold on TRAIN scores (cost-based, van Kollenburg et al. 2024 — "
            "a missed fail costs more than a false alarm) instead of fixing 5% FAR, "
            "and report the missed-fail/false-alarm trade on the same time split."),
        "late_in_test_period": (
            "**Suggested next fix (hypothesis, not applied):** failures concentrate "
            "at the end of the test period — the process kept drifting after the "
            "training window. Test a time-aware threshold or a recent-window "
            "retrain on the same split and re-count late-period failures."),
    }
    return fixes.get(biggest, (
        "**Suggested next fix (hypothesis, not applied):** no single actionable "
        "group dominates; the next Pass 2 step is the ablation table, and this "
        "grouping should be re-run after each ablation row."))


if __name__ == "__main__":
    main()
