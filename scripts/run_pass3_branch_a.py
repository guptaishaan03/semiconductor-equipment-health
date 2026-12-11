"""Pass 3, Branch A — failed-die-preserving resize vs the Pass 2 CNN32 block.

Runs ONLY if Pass 2's Gate 0 says input destruction is real (see
docs/PASS3_PLAN.md). Identical strict protocol to Pass 2
(scripts/run_pass2_wm811k.py): lot-disjoint split seed 0, train = Pass 1
cap 3,000/class drawn after the split (rng 12345), FULL lot-disjoint test
set, SmallWaferCNN trained by run_cnn_wm811k.train_one_seed, seeds 0-2.
The ONLY change is the resize: block max-pooling
(src.preprocess.resize_batch_maxpool) instead of nearest-neighbour, at
the same 32x32 — so any difference is the resize and nothing else.

Success bar (set in PASS3_PLAN.md in advance): Scratch recall up vs the
Pass 2 CNN32 block, macro-F1 not worse. Checkpointed per seed into
experiments/pass3_branch_a.json (same partial format as Pass 2).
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

import run_cnn_wm811k as rcnn  # noqa: E402  (train_one_seed, stratified_cap)

from src.data_loading import CLASS_NAMES, load_npz  # noqa: E402
from src.gitinfo import current_commit  # noqa: E402
from src.metrics import evaluate  # noqa: E402
from src.preprocess import prep_split, resize_batch_maxpool
from run_pass3_branch_b import train_one_seed_stable  # noqa: E402  # noqa: E402
from src.selective import coverage_risk_curve  # noqa: E402
from src.splits import lot_disjoint_split  # noqa: E402

LEDGER = ROOT / "experiments" / "ledger.csv"
LEDGER_FIELDS = ["date", "commit", "data_version", "split", "config", "seed",
                 "runs", "metric_definition", "mean", "std", "hardware",
                 "conclusion"]
DATA_VERSION = ("WM-811K MIR original, deduped npz "
                "data/processed/wm811k_deduped.npz (169,684 labelled maps)")
SEEDS = [0, 1, 2]
SPLIT_SEED = 0
HARDWARE = (f"{platform.system()} {platform.machine()}, "
            f"python {platform.python_version()}, CPU torch")
RESULTS = ROOT / "experiments" / "pass3_branch_a.json"


def ms(vals):
    a = np.asarray(vals, dtype=float)
    return round(float(a.mean()), 4), round(float(a.std(ddof=1)), 4) if len(a) > 1 else 0.0


def ledger_row(config, mean, std, conclusion):
    existing = LEDGER.read_text() if LEDGER.exists() else ""
    if config[:80] in existing:
        print(f"[P3-A] ledger row already present, skipping: {config[:60]}...", flush=True)
        return
    row = {"date": str(date.today()), "commit": current_commit(),
           "data_version": DATA_VERSION, "split": "lot_disjoint",
           "config": config, "seed": ",".join(str(s) for s in SEEDS),
           "runs": len(SEEDS),
           "metric_definition": ("macro_f1 headline: mean ± sample std over "
                                 "3 seeds; per-class recall in "
                                 "experiments/pass3_branch_a.json"),
           "mean": mean, "std": std, "hardware": HARDWARE,
           "conclusion": conclusion}
    write_header = not LEDGER.exists() or LEDGER.stat().st_size == 0
    with open(LEDGER, "a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=LEDGER_FIELDS)
        if write_header:
            w.writeheader()
        w.writerow(row)


def main() -> None:
    data = load_npz(ROOT / "data" / "processed" / "wm811k_deduped.npz")
    y = data.labels
    print(f"[P3-A] loaded {len(data)} maps", flush=True)

    tr_all, te_all = lot_disjoint_split(list(data.lots), test_fraction=0.2,
                                        seed=SPLIT_SEED)
    rng = np.random.default_rng(12345)
    tr = rcnn.stratified_cap(list(tr_all), y, rcnn.TRAIN_CAP_PER_CLASS, rng)
    te = list(te_all)
    print(f"[P3-A] split seed {SPLIT_SEED}: train capped n={len(tr)}, "
          f"FULL test n={len(te)}", flush=True)
    y_tr, y_te = y[tr], y[te]

    out = json.loads(RESULTS.read_text()) if RESULTS.exists() else {}
    out.update({"split_seed": SPLIT_SEED, "train_n": len(tr),
                "test_n": len(te), "seeds": SEEDS})

    X_tr = prep_split(data.maps, tr, size=(32, 32), maxpool=True)
    X_te = prep_split(data.maps, te, size=(32, 32), maxpool=True)
    f1s, recalls = [], []
    partial = out.get("cnn32_maxpool_partial", {})
    for seed in SEEDS:
        if str(seed) in partial and partial[str(seed)].get("recalls"):
            f1s.append(partial[str(seed)]["macro_f1"])
            recalls.append(partial[str(seed)]["recalls"])
            print(f"[P3-A] seed={seed}: already recorded "
                  f"(macro-F1={partial[str(seed)]['macro_f1']}), skipping", flush=True)
            continue
        pred, proba, info = train_one_seed_stable(X_tr, y_tr, X_te, seed)
        if seed == 0:
            np.savez(ROOT / "data" / "processed" /
                     "pass3_a_seed0_probs.npz",
                     pred=pred, proba=proba, test_idx=np.array(te))
            out["coverage_risk_seed0"] = coverage_risk_curve(y_te, proba)
        res = evaluate(y_te, pred)
        f1s.append(res["macro_f1"])
        recalls.append([res["per_class_recall"][n] for n in CLASS_NAMES])
        print(f"[P3-A] seed={seed}: macro-F1={res['macro_f1']} "
              f"Loc={res['per_class_recall']['Loc']} "
              f"Scratch={res['per_class_recall']['Scratch']}", flush=True)
        partial[str(seed)] = {
            "macro_f1": res["macro_f1"],
            "recalls": [res["per_class_recall"][n] for n in CLASS_NAMES],
            "train_info": info}
        out["cnn32_maxpool_partial"] = partial
        RESULTS.write_text(json.dumps(out, indent=2))

    m, s = ms(f1s)
    out["cnn32_maxpool"] = {"macro_f1_per_seed": f1s, "mean": m, "std": s,
                            "per_class_recall_mean": {
                                n: round(float(np.mean([r[i] for r in recalls])), 4)
                                for i, n in enumerate(CLASS_NAMES)}}
    RESULTS.write_text(json.dumps(out, indent=2))
    print(f"[P3-A] CNN32-MAXPOOL: macro-F1 {m} ± {s}", flush=True)
    ledger_row("scripts/run_pass3_branch_a.py; model=SmallWaferCNN; "
               "PASS 3 BRANCH A: identical strict protocol + Branch B "
               "stabilized trainer, ONLY change vs the Branch B block = "
               "MAXPOOL resize 32x32 (failed-die-preserving)",
               m, s,
               "PASS 3 Branch A verdict vs Pass 2 CNN32 NN-resize block is "
               "in docs/PASS3_PLAN.md terms: Scratch recall up with "
               "macro-F1 not worse = branch confirmed.")


if __name__ == "__main__":
    main()
