"""Pass 3, Branch A — failed-die-preserving resize vs the Pass 2 baselines.

Runs ONLY if Pass 2's Gate 0 says input destruction is real (see
docs/PASS3_PLAN.md). Identical strict protocol to Pass 2: lot-disjoint
split seed 0, train cap 3,000/class drawn after the split, FULL test set
(33,949). The ONLY change vs the Pass 2 CNN32 block is the resize:
block max-pooling (src.preprocess.resize_batch_maxpool) instead of
nearest-neighbour sampling, at the same 32x32. 3 training seeds,
checkpointed per seed into experiments/pass3_branch_a.json.

Success bar (set in PASS3_PLAN.md in advance): Scratch recall up vs the
Pass 2 CNN32 block, macro-F1 not worse.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score, recall_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from run_cnn_wm811k import SmallWaferCNN  # noqa: E402
from run_pass2_wm811k import load_deduped, lot_disjoint_split, stratified_cap  # noqa: E402
from src import gitinfo  # noqa: E402
from src.data_loading import CLASS_NAMES  # noqa: E402
from src.ledger import append_row  # noqa: E402
from src.preprocess import resize_batch_maxpool  # noqa: E402

RESULTS = ROOT / "experiments" / "pass3_branch_a.json"
SEEDS = (0, 1, 2)
EPOCHS = 10


def train_one_seed(X_tr, y_tr, X_te, seed):
    """Same training recipe as Pass 2's CNN blocks; input array differs."""
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, TensorDataset

    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    counts = np.bincount(y_tr, minlength=len(CLASS_NAMES)).astype(np.float64)
    weights = torch.tensor(1.0 / np.maximum(counts, 1), dtype=torch.float32)
    weights = weights / weights.sum() * len(CLASS_NAMES)
    ds = TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(y_tr))
    dl = DataLoader(ds, batch_size=64, shuffle=True, generator=g)
    model = SmallWaferCNN(num_classes=len(CLASS_NAMES))
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.CrossEntropyLoss(weight=weights)
    for _ in range(EPOCHS):
        model.train()
        for xb, yb in dl:
            opt.zero_grad()
            loss_fn(model(xb), yb).backward()
            opt.step()
    model.eval()
    preds = []
    with torch.no_grad():
        for i in range(0, len(X_te), 4096):
            chunk = torch.from_numpy(X_te[i:i + 4096])
            preds.append(model(chunk).argmax(1).numpy())
    return np.concatenate(preds)


def main() -> None:
    t0 = time.time()
    data = load_deduped()
    tr_all, te = lot_disjoint_split(data.lot_index, 0.2, seed=0)
    tr = stratified_cap(tr_all, data.y, 3000, np.random.default_rng(12345))
    print(f"[P3-A] train capped n={len(tr)}, FULL test n={len(te)}", flush=True)

    out = json.loads(RESULTS.read_text()) if RESULTS.exists() else {}
    partial = out.get("cnn32_maxpool_partial", {})

    y_te = data.y[te]
    X_te = (resize_batch_maxpool([data.maps[i] for i in te], (32, 32)) / 2.0).astype(np.float32)[:, None]
    X_tr_full = None
    for seed in SEEDS:
        key = str(seed)
        if partial.get(key, {}).get("per_class_recall"):
            print(f"[P3-A] seed {seed} already recorded, skipping", flush=True)
            continue
        if X_tr_full is None:
            X_tr_full = (resize_batch_maxpool([data.maps[i] for i in tr], (32, 32)) / 2.0).astype(np.float32)[:, None]
        preds = train_one_seed(X_tr_full, data.y[tr], X_te, seed)
        rec = recall_score(y_te, preds, labels=list(range(len(CLASS_NAMES))),
                           average=None, zero_division=0)
        entry = {"seed": seed,
                 "macro_f1": float(f1_score(y_te, preds, average="macro")),
                 "per_class_recall": {CLASS_NAMES[i]: float(rec[i]) for i in range(len(CLASS_NAMES))}}
        partial[key] = entry
        out["cnn32_maxpool_partial"] = partial
        RESULTS.write_text(json.dumps(out, indent=2))
        print(f"[P3-A] seed {seed}: macro-F1={entry['macro_f1']:.4f} "
              f"Loc={entry['per_class_recall']['Loc']:.3f} "
              f"Scratch={entry['per_class_recall']['Scratch']:.3f}", flush=True)

    f1s = [partial[str(s)]["macro_f1"] for s in SEEDS]
    block = {"seeds": list(SEEDS), "train_n": int(len(tr)), "test_n": int(len(te)),
             "macro_f1_mean": float(np.mean(f1s)),
             "macro_f1_std": float(np.std(f1s, ddof=1)),
             "per_seed": [partial[str(s)] for s in SEEDS]}
    out["cnn32_maxpool"] = block
    RESULTS.write_text(json.dumps(out, indent=2))
    append_row({
        "dataset": "WM-811K (MIR Lab)", "model": "SmallWaferCNN (Pass 3 Branch A)",
        "config": "lot-disjoint split seed 0; train cap 3000/class; FULL test; "
                  "MAXPOOL resize 32x32 (failed-die-preserving); 10 epochs; Adam lr 1e-3",
        "seed": "0,1,2", "metric": "macro-F1 (mean±std, ddof=1)",
        "value": f"{block['macro_f1_mean']:.4f} ± {block['macro_f1_std']:.4f}",
        "commit": gitinfo.current_commit(), "notes": "Pass 3 Branch A vs Pass 2 CNN32 NN-resize block",
    })
    print(f"[P3-A] done in {(time.time() - t0) / 60:.1f} min: "
          f"macro-F1 {block['macro_f1_mean']:.4f} ± {block['macro_f1_std']:.4f}", flush=True)


if __name__ == "__main__":
    main()
