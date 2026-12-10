"""SmallWaferCNN on REAL WM-811K — modest Pass 1 run (lot-disjoint only).

Scope, stated plainly:
  - Data: the deduped labelled WM-811K set (data/processed/
    wm811k_deduped.npz, derived from the approved MIR Lab file —
    docs/DATA_CARD_WM811K.md). 169,684 maps after dedupe.
  - Split: LOT-DISJOINT only (split seed 0). The random-split CNN is
    deferred: the classical baseline already covers the random split,
    and the lot-disjoint number is the honest headline this project
    exists to produce. A random-split CNN would mostly re-measure the
    leakage inflation.
  - Subsample (DOCUMENTED, class-stratified, drawn AFTER the split so
    no test map can enter training): train capped at 3,000 maps/class,
    test capped at 1,000 maps/class. CPU compute is the reason; the
    classical baseline ran on the FULL set, this CNN did not.
  - 3 training seeds, macro-F1 mean ± sample std headline, per-class
    recall and accuracy (secondary) printed.
  - Balanced class weights computed on the (subsampled) train only.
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
from src.data_loading import CLASS_NAMES, load_npz  # noqa: E402
from src.gitinfo import current_commit  # noqa: E402
from src.metrics import evaluate  # noqa: E402
from src.preprocess import resize_batch  # noqa: E402
from src.splits import lot_disjoint_split  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
LEDGER = ROOT / "experiments" / "ledger.csv"
LEDGER_FIELDS = ["date", "commit", "data_version", "split", "config", "seed",
                 "runs", "metric_definition", "mean", "std", "hardware",
                 "conclusion"]
DATA_VERSION = ("WM-811K MIR original, deduped npz "
                "data/processed/wm811k_deduped.npz (169,684 labelled maps)")
EPOCHS = 10
TRAIN_CAP_PER_CLASS = 3000
TEST_CAP_PER_CLASS = 1000
SPLIT_SEED = 0


def stratified_cap(idxs, y, cap, rng):
    out = []
    for c in range(len(CLASS_NAMES)):
        sel = [i for i in idxs if y[i] == c]
        rng.shuffle(sel)
        out.extend(sel[:cap])
    rng.shuffle(out)
    return out


def train_one_seed(X_tr, y_tr, X_te, seed, return_proba: bool = False):
    import torch
    from torch import nn

    from src.models import SmallWaferCNN

    torch.manual_seed(seed)
    np.random.seed(seed)
    n_classes = len(CLASS_NAMES)
    model = SmallWaferCNN(n_classes=n_classes)
    counts = np.bincount(y_tr, minlength=n_classes).astype(float)
    weights = len(y_tr) / (n_classes * np.maximum(counts, 1.0))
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
    preds, probs = [], []
    Xte_t = torch.tensor(X_te, dtype=torch.float32)
    with torch.no_grad():
        for i in range(0, len(Xte_t), 256):
            logits = model(Xte_t[i:i + 256])
            preds.append(logits.argmax(dim=1).numpy())
            if return_proba:
                probs.append(torch.softmax(logits, dim=1).numpy())
    if return_proba:
        return np.concatenate(preds), np.concatenate(probs)
    return np.concatenate(preds)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    args = ap.parse_args()

    from src.models import TORCH_AVAILABLE
    if not TORCH_AVAILABLE:
        print("torch not available — CNN run skipped, nothing recorded.")
        sys.exit(2)

    data = load_npz(ROOT / "data" / "processed" / "wm811k_deduped.npz")
    y = data.labels
    print(f"[REAL] loaded deduped WM-811K: {len(data)} maps", flush=True)

    tr_all, te_all = lot_disjoint_split(
        list(data.lots), test_fraction=0.2, seed=SPLIT_SEED)
    rng = np.random.default_rng(12345)
    tr = stratified_cap(list(tr_all), y, TRAIN_CAP_PER_CLASS, rng)
    te = stratified_cap(list(te_all), y, TEST_CAP_PER_CLASS, rng)
    print(f"[REAL] lot-disjoint split_seed={SPLIT_SEED}: full train="
          f"{len(tr_all)} test={len(te_all)}; subsampled train={len(tr)} "
          f"test={len(te)} (caps {TRAIN_CAP_PER_CLASS}/{TEST_CAP_PER_CLASS} "
          f"per class)", flush=True)

    X = (resize_batch(data.maps) / 2.0).astype(np.float32)[:, None, :, :]
    X_tr, X_te, y_tr, y_te = X[tr], X[te], y[tr], y[te]
    print(f"[REAL] X_tr={X_tr.shape} X_te={X_te.shape}", flush=True)

    f1s, accs, recalls = [], [], []
    for seed in args.seeds:
        pred = train_one_seed(X_tr, y_tr, X_te, seed)
        res = evaluate(y_te, pred)
        f1s.append(res["macro_f1"])
        accs.append(res["accuracy"])
        recalls.append([res["per_class_recall"][n] for n in CLASS_NAMES])
        print(f"[REAL] lot_disjoint seed={seed}: macro-F1={res['macro_f1']} "
              f"accuracy={res['accuracy']} (secondary) "
              f"per-class recall={res['per_class_recall']}", flush=True)

    mean_f1 = round(float(np.mean(f1s)), 4)
    std_f1 = round(float(np.std(f1s, ddof=1)), 4) if len(f1s) > 1 else 0.0
    mean_recall = {name: round(float(np.mean([r[i] for r in recalls])), 4)
                   for i, name in enumerate(CLASS_NAMES)}
    print(f"[REAL] SUMMARY lot_disjoint SmallWaferCNN (subsampled): "
          f"macro-F1={mean_f1} ± {std_f1} over seeds {args.seeds}; "
          f"accuracy(mean)={round(float(np.mean(accs)), 4)} (secondary)")
    print(f"    per-class recall (mean): {mean_recall}")
    (ROOT / "experiments" / "cnn_wm811k_per_seed.json").write_text(json.dumps({
        "macro_f1_per_seed": [round(float(v), 4) for v in f1s],
        "accuracy_per_seed": [round(float(v), 4) for v in accs],
        "per_class_recall_mean": mean_recall,
        "seeds": list(args.seeds), "split_seed": SPLIT_SEED,
        "train_n": len(tr), "test_n": len(te),
        "train_cap_per_class": TRAIN_CAP_PER_CLASS,
        "test_cap_per_class": TEST_CAP_PER_CLASS, "epochs": EPOCHS,
    }, indent=2))

    hardware = (f"{platform.system()} {platform.machine()}, "
                f"python {platform.python_version()}, CPU torch")
    row = {
        "date": str(date.today()), "commit": current_commit(),
        "data_version": DATA_VERSION, "split": "lot_disjoint",
        "config": (f"scripts/run_cnn_wm811k.py; model=SmallWaferCNN; "
                   f"epochs={EPOCHS}; batch=64; Adam lr=1e-3; resize 32x32 "
                   f"nearest; balanced class weights on train only; "
                   f"split_seed={SPLIT_SEED}; DOCUMENTED subsample: train "
                   f"cap {TRAIN_CAP_PER_CLASS}/class (n={len(tr)}), test "
                   f"cap {TEST_CAP_PER_CLASS}/class (n={len(te)})"),
        "seed": ",".join(str(s) for s in args.seeds), "runs": len(args.seeds),
        "metric_definition": ("macro_f1 headline: mean ± sample std over "
                              f"{len(args.seeds)} training seeds; per-class "
                              "recall + accuracy in run log / experiments/"
                              "cnn_wm811k_per_seed.json"),
        "mean": mean_f1, "std": std_f1, "hardware": hardware,
        "conclusion": (
            f"REAL WM-811K (MIR source) SmallWaferCNN, lot-disjoint split "
            f"only (random-split CNN deferred — classical covers random; "
            f"lot-disjoint is the honest headline): macro-F1 {mean_f1} ± "
            f"{std_f1} over {len(args.seeds)} seeds; accuracy(mean)="
            f"{round(float(np.mean(accs)), 4)} (secondary). Subsampled for "
            f"CPU compute (train cap {TRAIN_CAP_PER_CLASS}/class, test cap "
            f"{TEST_CAP_PER_CLASS}/class, stratified, drawn after the "
            f"split) — NOT full-set; classical baseline is the full-set "
            f"number. commit={current_commit()}."),
    }
    write_header = not LEDGER.exists() or LEDGER.stat().st_size == 0
    with open(LEDGER, "a", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=LEDGER_FIELDS)
        if write_header:
            writer.writeheader()
        writer.writerow(row)
    print(f"[REAL] appended 1 row to {LEDGER}")


if __name__ == "__main__":
    main()
