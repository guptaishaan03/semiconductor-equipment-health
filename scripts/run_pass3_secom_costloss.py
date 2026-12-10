"""Pass 3 reread experiment — cost in the LOSS vs cost in the THRESHOLD.

Beikmohammadi et al. 2026 (REFERENCES #19) put cost inside the loss;
Pass 2 put it in the threshold rule and the rule was killed on the time
split. This asks the remaining question on the identical SECOM time
split (same pipelines as run_secom.build_models, seeds 0-4): does
weighting the positive class 10x DURING training (decision threshold
left at 0.5) beat both the plain model at 0.5 and the Pass 2 threshold
rules, judged by test cost at 10:1, recall, FAR, GM and PR-AUC?
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import run_secom  # noqa: E402
from src.adapters.secom import load_secom  # noqa: E402

SEEDS = [0, 1, 2, 3, 4]
RATIO = 10
RESULTS = ROOT / "experiments" / "pass3_secom_costloss.json"


def evaluate_at(y, scores, thr):
    pred = scores >= thr
    tp = int((pred & (y == 1)).sum()); fn = int(((~pred) & (y == 1)).sum())
    fp = int((pred & (y == 0)).sum()); tn = int(((~pred) & (y == 0)).sum())
    rec = tp / max(tp + fn, 1); far = fp / max(fp + tn, 1)
    spec = tn / max(tn + fp, 1)
    return {"cost_at_10to1": RATIO * fn + fp, "recall": rec, "far": far,
            "gm": float(np.sqrt(rec * spec))}


def main() -> None:
    data = load_secom(ROOT / "data" / "raw" / "secom")
    X, y = data.X, data.y
    ts_order = data.table["time_order"].to_numpy()
    time_sorted = np.argsort(ts_order, kind="stable")
    cut = int(len(y) * (1 - run_secom.TEST_FRACTION))
    tr, te = time_sorted[:cut], time_sorted[cut:]
    print(f"[P3-SECOM-COSTLOSS] time split train={len(tr)} test={len(te)}", flush=True)

    rows = {}  # (model, variant) -> per-seed list
    for seed in SEEDS:
        for name, model in run_secom.build_models(seed).items():
            for variant in ("plain", "cost_in_loss"):
                m = model
                if variant == "cost_in_loss":
                    from sklearn.base import clone
                    m = clone(model)
                    m.set_params(clf__class_weight={0: 1.0, 1: float(RATIO)})
                m.fit(X[tr], y[tr])
                s_te = m.predict_proba(X[te])[:, 1]
                ev = evaluate_at(y[te], s_te, 0.5)
                ev["pr_auc"] = float(average_precision_score(y[te], s_te))
                rows.setdefault(f"{name}|{variant}", []).append(ev)
                print(f"[P3-SECOM-COSTLOSS] seed={seed} {name} {variant}: "
                      f"cost={ev['cost_at_10to1']} recall={ev['recall']:.3f} "
                      f"far={ev['far']:.3f} pr_auc={ev['pr_auc']:.4f}", flush=True)

    def agg(evs):
        return {k: {"mean": round(float(np.mean([e[k] for e in evs])), 4),
                    "std": round(float(np.std([e[k] for e in evs], ddof=1)), 4)
                    if len(evs) > 1 else 0.0}
                for k in ("cost_at_10to1", "recall", "far", "gm", "pr_auc")}
    out = {"protocol": "SECOM time split (identical to Pass 2 sweep); "
                       "threshold 0.5 for both variants; cost_in_loss = "
                       "class_weight {0:1, 1:10} during training",
           "seeds": SEEDS,
           "results": {k: agg(v) for k, v in rows.items()}}
    RESULTS.write_text(json.dumps(out, indent=2))
    print("[P3-SECOM-COSTLOSS] saved", RESULTS, flush=True)


if __name__ == "__main__":
    main()
