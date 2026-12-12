"""Pass 3 — DeepWaferCNN screen under the stabilized recipe.

Identical strict protocol + Branch B stabilized trainer; the ONLY
change vs the Branch B block is the model: DeepWaferCNN (residual,
3 stages) instead of SmallWaferCNN. Screened only AFTER stabilization
proved itself (PASS3_PLAN order), so a capacity effect — if any — is
not confounded with training instability.

Success bar (set in advance, same shape as Branch B's): macro-F1 mean
not worse than the Branch B block (0.6592 ± 0.0255) AND worst-class
recall not worse (0.4943 ± 0.0414); a higher mean bought with a wider
spread or a sacrificed class does not count.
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

from run_cnn_wm811k import CLASS_NAMES, stratified_cap  # noqa: E402
from run_pass3_branch_b import train_one_seed_stable  # noqa: E402
from src.data_loading import load_npz  # noqa: E402
from src.gitinfo import current_commit  # noqa: E402
from src.metrics import evaluate  # noqa: E402
from src.models import DeepWaferCNN  # noqa: E402
from src.preprocess import prep_split  # noqa: E402
from src.selective import coverage_risk_curve  # noqa: E402
from src.splits import lot_disjoint_split  # noqa: E402

LEDGER = ROOT / "experiments" / "ledger.csv"
LEDGER_FIELDS = ["date", "commit", "data_version", "split", "config", "seed",
                 "runs", "metric_definition", "mean", "std", "hardware",
                 "conclusion"]
DATA_VERSION = "MIR-WM811K (MIR Lab) deduped 169,684 maps / 10,762 lots"
RESULTS = ROOT / "experiments" / "pass3_deep_screen.json"
SPLIT_SEED, CAP, SEEDS = 0, 3000, [0, 1, 2]
HARDWARE = (f"{platform.system()} {platform.machine()}, "
            f"python {platform.python_version()}, CPU torch")
BRANCH_B_REF = "Branch B block: macro-F1 0.6592 ± 0.0255, worst-class 0.4943 ± 0.0414"


def ms(vals):
    a = np.asarray(vals, dtype=float)
    return (round(float(a.mean()), 4),
            round(float(a.std(ddof=1)), 4) if len(a) > 1 else 0.0)


def ledger_row(config, mean, std, conclusion):
    existing = LEDGER.read_text() if LEDGER.exists() else ""
    if config[:80] in existing:
        print("[P3-DEEP] ledger row already present, skipping", flush=True)
        return
    row = {"date": str(date.today()), "commit": current_commit(),
           "data_version": DATA_VERSION, "split": "lot_disjoint",
           "config": config, "seed": ",".join(str(s) for s in SEEDS),
           "runs": len(SEEDS),
           "metric_definition": ("macro_f1 headline: mean ± sample std over "
                                 "3 seeds; stability metrics in "
                                 "experiments/pass3_deep_screen.json"),
           "mean": mean, "std": std, "hardware": HARDWARE,
           "conclusion": conclusion}
    with open(LEDGER, "a", newline="") as fh:
        csv.DictWriter(fh, fieldnames=LEDGER_FIELDS).writerow(row)


def main() -> None:
    data = load_npz(ROOT / "data" / "processed" / "wm811k_deduped.npz")
    y = data.labels
    print(f"[P3-DEEP] loaded {len(data)} maps", flush=True)
    tr_all, te_all = lot_disjoint_split(list(data.lots), test_fraction=0.2,
                                        seed=SPLIT_SEED)
    rng = np.random.default_rng(12345)
    tr = np.asarray(stratified_cap(list(tr_all), y, CAP, rng))
    te = np.asarray(te_all)
    y_tr, y_te = y[tr], y[te]
    print(f"[P3-DEEP] split seed {SPLIT_SEED}: train capped n={len(tr)}, "
          f"FULL test n={len(te)}", flush=True)

    out = json.loads(RESULTS.read_text()) if RESULTS.exists() else {}
    out.update({"split_seed": SPLIT_SEED, "train_n": len(tr),
                "test_n": len(te), "seeds": SEEDS})
    X_tr = prep_split(data.maps, tr, size=(32, 32))
    X_te = prep_split(data.maps, te, size=(32, 32))

    f1s, recalls, worsts, extras = [], [], [], []
    partial = out.get("deep_stable_partial", {})
    for seed in SEEDS:
        if str(seed) in partial and partial[str(seed)].get("recalls"):
            e = partial[str(seed)]
            f1s.append(e["macro_f1"]); recalls.append(e["recalls"])
            worsts.append(min(e["recalls"])); extras.append(e.get("train_info", {}))
            print(f"[P3-DEEP] seed={seed}: already recorded "
                  f"(macro-F1={e['macro_f1']}), skipping", flush=True)
            continue
        pred, proba, info = train_one_seed_stable(
            X_tr, y_tr, X_te, seed,
            model_factory=lambda n_classes: DeepWaferCNN(n_classes=n_classes))
        if seed == 0:
            np.savez(ROOT / "data" / "processed" / "pass3_deep_seed0_probs.npz",
                     pred=pred, proba=proba, test_idx=np.array(te))
            out["coverage_risk_seed0"] = coverage_risk_curve(y_te, proba)
        res = evaluate(y_te, pred)
        rec = [res["per_class_recall"][n] for n in CLASS_NAMES]
        f1s.append(res["macro_f1"]); recalls.append(rec)
        worsts.append(min(rec)); extras.append(info)
        print(f"[P3-DEEP] seed={seed}: macro-F1={res['macro_f1']} "
              f"worst-class={min(rec):.4f} best_epoch={info['best_epoch']} "
              f"Loc={res['per_class_recall']['Loc']} "
              f"Scratch={res['per_class_recall']['Scratch']}", flush=True)
        partial[str(seed)] = {"macro_f1": res["macro_f1"], "recalls": rec,
                              "train_info": info}
        out["deep_stable_partial"] = partial
        RESULTS.write_text(json.dumps(out, indent=2))

    m, s = ms(f1s)
    wm, ws = ms(worsts)
    out["deep_stable"] = {
        "macro_f1_per_seed": f1s, "mean": m, "std": s,
        "per_class_recall_mean": {
            n: round(float(np.mean([r[i] for r in recalls])), 4)
            for i, n in enumerate(CLASS_NAMES)},
        "worst_class_recall_per_seed": worsts,
        "worst_class_recall_mean": wm, "worst_class_recall_std": ws,
        "train_info": extras}
    RESULTS.write_text(json.dumps(out, indent=2))
    print(f"[P3-DEEP] DEEP-STABLE: macro-F1 {m} ± {s}; worst-class {wm} ± {ws}",
          flush=True)
    ledger_row(
        "scripts/run_pass3_deep_screen.py; model=DeepWaferCNN; "
        "PASS 3 DEEP SCREEN: identical strict protocol + Branch B "
        "stabilized trainer, ONLY change vs Branch B block = the model",
        m, s,
        f"DeepWaferCNN under the stabilized recipe: macro-F1 {m} ± {s}, "
        f"worst-class {wm} ± {ws}. Compare {BRANCH_B_REF}.")


if __name__ == "__main__":
    main()
