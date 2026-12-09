"""SmallWaferCNN on SYNTHETIC wafer maps — pipeline proof, NOT a result.

Trains src.models.SmallWaferCNN on the synthetic smoke data
(scripts/make_synthetic.py) on BOTH splits (random stratified and
lot-disjoint, split seed fixed at 0), 3 training seeds each, and reports
macro-F1 mean ± std next to the classical logreg baseline's synthetic
numbers (random 1.0000 / lot-disjoint 0.8664, single seed — see ledger).

Every number from this script is SYNTHETIC and is labelled as such in
the ledger and README. Synthetic scores say nothing about WM-811K.

Hard gates: split before any fitted preprocessing (the only fitted
preprocessing here is the balanced class weighting, computed on train
only); macro-F1 headline, accuracy secondary; 3 seeds, mean ± std.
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

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.data_loading import load_npz  # noqa: E402
from src.gitinfo import current_commit  # noqa: E402
from src.metrics import evaluate  # noqa: E402
from src.preprocess import resize_batch  # noqa: E402
from src.splits import lot_disjoint_split, random_stratified_split  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
LEDGER = ROOT / "experiments" / "ledger.csv"
LEDGER_FIELDS = ["date", "commit", "data_version", "split", "config", "seed",
                 "runs", "metric_definition", "mean", "std", "hardware",
                 "conclusion"]
DATA_VERSION = "SYNTHETIC-v1 (scripts/make_synthetic.py, seed 0)"
EPOCHS = 15


def balanced_class_weights(y_tr, n_classes: int = 9) -> np.ndarray:
    """Balanced class weights computed from TRAIN labels only.

    The test labels are never an input — that is the train-only property,
    and tests/test_audit_fixes.py pins it.
    """
    counts = np.bincount(np.asarray(y_tr), minlength=n_classes).astype(float)
    return len(y_tr) / (n_classes * np.maximum(counts, 1.0))


def train_one_seed(X_tr, y_tr, X_te, seed: int, n_classes: int = 9):
    import torch
    from torch import nn

    from src.models import SmallWaferCNN

    torch.manual_seed(seed)
    np.random.seed(seed)
    model = SmallWaferCNN(n_classes=n_classes)
    weights = balanced_class_weights(y_tr, n_classes)
    loss_fn = nn.CrossEntropyLoss(
        weight=torch.tensor(weights, dtype=torch.float32))
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    Xtr_t = torch.tensor(X_tr, dtype=torch.float32)
    ytr_t = torch.tensor(y_tr, dtype=torch.int64)
    n = len(Xtr_t)
    for _epoch in range(EPOCHS):
        model.train()
        perm = torch.randperm(n)
        for i in range(0, n, 64):
            idx = perm[i:i + 64]
            opt.zero_grad()
            loss = loss_fn(model(Xtr_t[idx]), ytr_t[idx])
            loss.backward()
            opt.step()
    model.eval()
    preds = []
    Xte_t = torch.tensor(X_te, dtype=torch.float32)
    with torch.no_grad():
        for i in range(0, len(Xte_t), 256):
            preds.append(model(Xte_t[i:i + 256]).argmax(dim=1).numpy())
    return np.concatenate(preds)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--split-seed", type=int, default=0)
    args = ap.parse_args()

    from src.models import TORCH_AVAILABLE
    if not TORCH_AVAILABLE:
        print("torch not available — CNN run skipped, nothing recorded.")
        sys.exit(2)

    src_path = ROOT / "data" / "synthetic" / "synthetic_v1.npz"
    data = load_npz(src_path)
    print(f"[SYNTHETIC] loaded: {data.report.as_dict()}")
    X = (resize_batch(data.maps) / 2.0).astype(np.float32)[:, None, :, :]
    y = data.labels
    print(f"[SYNTHETIC] X={X.shape} classes={len(set(y.tolist()))}")

    splits = {
        "random_stratified": random_stratified_split(
            list(y), test_fraction=0.2, seed=args.split_seed),
        "lot_disjoint": lot_disjoint_split(
            list(data.lots), test_fraction=0.2, seed=args.split_seed),
    }

    (ROOT / "experiments" / "cnn_synthetic_per_seed.json").write_text(
        json.dumps(per_seed_out, indent=2))
    hardware = (f"{platform.system()} {platform.machine()}, "
                f"python {platform.python_version()}, CPU torch")
    rows = []
    per_seed_out = {}
    for split_name, (tr, te) in splits.items():
        f1s, accs = [], []
        for seed in args.seeds:
            pred = train_one_seed(X[tr], y[tr], X[te], seed)
            res = evaluate(y[te], pred)
            f1s.append(res["macro_f1"])
            accs.append(res["accuracy"])
            print(f"[SYNTHETIC] {split_name} seed={seed}: "
                  f"macro-F1={res['macro_f1']} accuracy={res['accuracy']} "
                  f"(secondary) per-class recall={res['per_class_recall']}")
        per_seed_out[split_name] = {
            "macro_f1_per_seed": [round(float(v), 4) for v in f1s],
            "accuracy_per_seed": [round(float(v), 4) for v in accs],
            "seeds": list(args.seeds), "split_seed": args.split_seed}
        mean_f1 = round(float(np.mean(f1s)), 4)
        std_f1 = round(float(np.std(f1s, ddof=1)), 4)  # sample std, project convention (context/README.md gate 2)
        print(f"[SYNTHETIC] {split_name}: macro-F1 {mean_f1} ± {std_f1} "
              f"over seeds {args.seeds} (classical logreg single-seed: "
              f"{'1.0000' if split_name == 'random_stratified' else '0.8664'})")
        rows.append({
            "date": str(date.today()),
            "commit": current_commit(),
            "data_version": DATA_VERSION,
            "split": split_name,
            "config": (f"scripts/run_cnn_synthetic.py; model=SmallWaferCNN; "
                       f"epochs={EPOCHS}; batch=64; Adam lr=1e-3; "
                       f"balanced class weights fit on train only; "
                       f"split_seed={args.split_seed}"),
            "seed": ",".join(str(s) for s in args.seeds),
            "runs": len(args.seeds),
            "metric_definition": ("macro_f1 headline (mean ± std over "
                                  "training seeds); accuracy secondary, "
                                  "printed in run log"),
            "mean": mean_f1,
            "std": std_f1,
            "hardware": hardware,
            "conclusion": (
                f"SYNTHETIC smoke run — pipeline proof only, NOT a headline "
                f"result and NOT a WM-811K result (commit=local-staging). "
                f"accuracy mean={round(float(np.mean(accs)), 4)} (secondary). "
                f"Classical logreg SYNTHETIC single-seed comparison: "
                f"random=1.0000, lot_disjoint=0.8664."
            ),
        })

    write_header = not LEDGER.exists() or LEDGER.stat().st_size == 0
    with open(LEDGER, "a", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=LEDGER_FIELDS)
        if write_header:
            writer.writeheader()
        writer.writerows(rows)
    print(f"[SYNTHETIC] appended {len(rows)} rows to {LEDGER}")


if __name__ == "__main__":
    main()
