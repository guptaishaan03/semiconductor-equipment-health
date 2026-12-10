"""Pass 2 SECOM: cost-based threshold sweep (van Kollenburg et al. 2024).

Pass 1 set the operating point by a fixed 5% train FAR, which did NOT
transfer (achieved test FAR ~8.2% on the time split), and 35 of 42
time-split RF errors were borderline. Pass 2 changes ONLY the threshold
rule — same pipelines (run_secom.build_models), same time split:

  - For each seed 0-4 and each model (logreg, random forest): fit on the
    time-train, sweep the threshold over TRAIN scores, pick the threshold
    minimising train cost = ratio * FN + FP for ratio in {10, 5}
    (missed fail : false alarm).
  - Evaluate ONCE on the time-split test at that threshold.
  - Paired comparators on the same seed/model: the Pass 1 rules —
    threshold 0.5 default and the 5%-train-FAR threshold.
  - Report per operating point: achieved test FAR, fail recall, GM,
    PR-AUC (threshold-free, for reference), test cost at the ratio.

Time split is deterministic; the seed drives the random forest only
(logreg is deterministic on this split — expected, stated in run_secom).
"""
from __future__ import annotations

import csv
import json
import platform
import sys
from datetime import date
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import run_secom  # noqa: E402
from src.adapters.secom import evaluate_binary, load_secom, threshold_at_far  # noqa: E402
from src.gitinfo import current_commit  # noqa: E402

LEDGER = ROOT / "experiments" / "ledger.csv"
LEDGER_FIELDS = ["date", "commit", "data_version", "split", "config", "seed",
                 "runs", "metric_definition", "mean", "std", "hardware",
                 "conclusion"]
SEEDS = [0, 1, 2, 3, 4]
RATIOS = [10, 5]
HARDWARE = (f"{platform.system()} {platform.machine()}, "
            f"python {platform.python_version()}")


def cost_threshold(y_tr, s_tr, ratio):
    """Threshold minimising ratio*FN + FP on TRAIN scores only."""
    order = np.argsort(s_tr)
    cand = np.unique(s_tr)
    best_t, best_c = float(cand[0]), None
    y = np.asarray(y_tr)
    for t in cand:
        pred = s_tr >= t
        fn = int(((~pred) & (y == 1)).sum())
        fp = int((pred & (y == 0)).sum())
        c = ratio * fn + fp
        if best_c is None or c < best_c:
            best_c, best_t = c, float(t)
    return best_t


def test_cost(y_te, s_te, thr, ratio):
    pred = s_te >= thr
    fn = int(((~pred) & (y_te == 1)).sum())
    fp = int((pred & (y_te == 0)).sum())
    return ratio * fn + fp, fn, fp


def ms(vals):
    a = np.asarray(vals, dtype=float)
    return round(float(a.mean()), 4), round(float(a.std(ddof=1)), 4) if len(a) > 1 else 0.0


def main() -> None:
    data = load_secom(ROOT / "data" / "raw" / "secom")
    X, y = data.X, data.y
    ts_order = data.table["time_order"].to_numpy()
    time_sorted = np.argsort(ts_order, kind="stable")
    cut = int(len(y) * (1 - run_secom.TEST_FRACTION))
    tr, te = time_sorted[:cut], time_sorted[cut:]
    print(f"[P2-SECOM] time split train={len(tr)} test={len(te)} "
          f"test_fail_rate={y[te].mean():.4f}", flush=True)

    results = {}  # (model, rule) -> per-seed dicts
    for seed in SEEDS:
        for name, model in run_secom.build_models(seed).items():
            model.fit(X[tr], y[tr])
            s_tr = model.predict_proba(X[tr])[:, 1]
            s_te = model.predict_proba(X[te])[:, 1]
            rules = {"default_0.5": 0.5,
                     "far5_train": threshold_at_far(y[tr], s_tr, 0.05)}
            for r in RATIOS:
                rules[f"cost_{r}to1"] = cost_threshold(y[tr], s_tr, r)
            for rule, thr in rules.items():
                res = evaluate_binary(y[te], s_te, thr)
                ratio = 10 if "cost" not in rule else int(rule.split("_")[1].split("to")[0])
                c, fn, fp = test_cost(y[te], s_te, thr, ratio)
                res["test_cost_at_10to1"], _, _ = test_cost(y[te], s_te, thr, 10)
                res["test_fn"] = fn if ratio == 10 else None
                results.setdefault((name, rule), []).append(res)
        print(f"[P2-SECOM] seed {seed} done", flush=True)

    out = {}
    for (name, rule), rows in sorted(results.items()):
        agg = {}
        for k in ("pr_auc", "recall_at_threshold",
                  "false_alarm_rate_at_threshold", "geometric_mean",
                  "test_cost_at_10to1"):
            agg[k] = ms([r[k] for r in rows])
        out[f"{name}|{rule}"] = agg
        print(f"[P2-SECOM] {name} {rule}: recall={agg['recall_at_threshold']} "
              f"FAR={agg['false_alarm_rate_at_threshold']} "
              f"GM={agg['geometric_mean']} cost10={agg['test_cost_at_10to1']}",
              flush=True)

    (ROOT / "experiments" / "pass2_secom_sweep.json").write_text(
        json.dumps({"seeds": SEEDS, "ratios": RATIOS, "results": out,
                    "per_seed": {f"{n}|{r}": rows for (n, r), rows
                                 in results.items()}}, indent=2, default=str))

    for (name, rule), rows in sorted(results.items()):
        if not rule.startswith("cost"):
            continue
        m, s = ms([r["recall_at_threshold"] for r in rows])
        fm, _ = ms([r["false_alarm_rate_at_threshold"] for r in rows])
        row = {"date": str(date.today()), "commit": current_commit(),
               "data_version": run_secom.DATA_VERSION, "split": "time_based",
               "config": (f"scripts/run_pass2_secom_sweep.py; model={name}; "
                          f"threshold chosen on TRAIN by cost ratio {rule}; "
                          "same pipelines/split as Pass 1"),
               "seed": ",".join(str(x) for x in SEEDS), "runs": len(SEEDS),
               "metric_definition": ("fail recall at the cost-chosen "
                                     "threshold (headline here); achieved "
                                     "test FAR always reported beside it; "
                                     "PR-AUC threshold-free in experiments/"
                                     "pass2_secom_sweep.json"),
               "mean": m, "std": s, "hardware": HARDWARE,
               "conclusion": (f"PASS 2 SECOM cost sweep, {name}, {rule}: "
                              f"recall {m} ± {s}, achieved test FAR {fm} "
                              f"(mean) over {len(SEEDS)} seeds on the time "
                              "split. Comparators (default 0.5, 5%-FAR rule) "
                              "in experiments/pass2_secom_sweep.json.")}
        write_header = not LEDGER.exists() or LEDGER.stat().st_size == 0
        with open(LEDGER, "a", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=LEDGER_FIELDS)
            if write_header:
                w.writeheader()
            w.writerow(row)
    print("[P2-SECOM] ledger rows appended", flush=True)


if __name__ == "__main__":
    main()
