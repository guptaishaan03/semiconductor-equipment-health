"""Pass 3, Branch B (first candidate) — training stabilization.

Runs if Pass 2's Gate 0 says the resize is NOT the problem, OR alongside
Branch A if the stability target demands it (docs/PASS3_PLAN.md).
Evidence it answers: the Pass 2 CNN32 block's weak class rotates by seed
(Scratch 0.14 / Loc 0.37 / None 0.48) under a recipe with constant LR,
10 fixed epochs and no validation anchor.

Identical strict protocol to Pass 2 (split seed 0, cap 3,000/class rng
12345, FULL test, NN resize 32x32, seeds 0-2). The ONLY changes are
inside training:
  - an inner stratified validation split (10% of the capped train, SAME
    split for every seed, rng 999) used for model selection only;
  - cosine LR schedule, up to 20 epochs, early stop (patience 4) on
    validation macro-F1, best-checkpoint restored before testing.
Success bar (PASS3_PLAN.md stability target): seed spread and per-seed
worst-class recall improve vs the Pass 2 CNN32 block without the mean
falling. Checkpointed per seed into experiments/pass3_branch_b.json.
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

import run_cnn_wm811k as rcnn  # noqa: E402  (stratified_cap)

from src.data_loading import CLASS_NAMES, load_npz  # noqa: E402
from src.gitinfo import current_commit  # noqa: E402
from src.metrics import evaluate  # noqa: E402
from src.preprocess import prep_split, resize_batch  # noqa: E402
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
VAL_SEED = 999
MAX_EPOCHS = 20
PATIENCE = 4
HARDWARE = (f"{platform.system()} {platform.machine()}, "
            f"python {platform.python_version()}, CPU torch")
RESULTS = ROOT / "experiments" / "pass3_branch_b.json"


def ms(vals):
    a = np.asarray(vals, dtype=float)
    return round(float(a.mean()), 4), round(float(a.std(ddof=1)), 4) if len(a) > 1 else 0.0


def inner_val_split(y, frac=0.1, seed=VAL_SEED):
    """Stratified train/val index split of the capped train set.

    Same split for every training seed (seed is a fixed constant), so
    model selection is comparable across seeds. Returns (fit_idx, val_idx)
    as index arrays into the capped train arrays.
    """
    rng = np.random.default_rng(seed)
    fit, val = [], []
    for c in np.unique(y):
        idx = np.where(y == c)[0]
        rng.shuffle(idx)
        k = max(1, int(round(frac * len(idx))))
        val.extend(idx[:k])
        fit.extend(idx[k:])
    return np.array(sorted(fit)), np.array(sorted(val))


def train_one_seed_stable(X_tr, y_tr, X_te, seed, model_factory=None):
    """Branch B trainer: Pass 2 recipe + val-anchored early stopping.

    model_factory: optional callable(n_classes) -> nn.Module, used by
    the DeepWaferCNN screen so the ONLY change there is the model.
    """
    import copy

    import torch
    from torch import nn

    from src.models import SmallWaferCNN

    torch.manual_seed(seed)
    np.random.seed(seed)
    n_classes = len(CLASS_NAMES)
    fit_idx, val_idx = inner_val_split(y_tr)
    X_fit, y_fit = X_tr[fit_idx], y_tr[fit_idx]
    X_val, y_val = X_tr[val_idx], y_tr[val_idx]

    model = (model_factory or SmallWaferCNN)(n_classes=n_classes)
    counts = np.bincount(y_fit, minlength=n_classes).astype(float)
    weights = len(y_fit) / (n_classes * np.maximum(counts, 1.0))
    loss_fn = nn.CrossEntropyLoss(
        weight=torch.tensor(weights, dtype=torch.float32))
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=MAX_EPOCHS)
    Xtr_t = torch.tensor(X_fit, dtype=torch.float32)
    ytr_t = torch.tensor(y_fit, dtype=torch.int64)
    Xval_t = torch.tensor(X_val, dtype=torch.float32)
    n = len(Xtr_t)

    def predict(X_t, with_proba=False):
        model.eval()
        out, probs = [], []
        with torch.no_grad():
            for i in range(0, len(X_t), 256):
                logits = model(X_t[i:i + 256])
                out.append(logits.argmax(dim=1).numpy())
                if with_proba:
                    probs.append(torch.softmax(logits, dim=1).numpy())
        if with_proba:
            return np.concatenate(out), np.concatenate(probs)
        return np.concatenate(out)

    best_f1, best_state, best_epoch, bad = -1.0, None, -1, 0
    for epoch in range(MAX_EPOCHS):
        model.train()
        perm = torch.randperm(n)
        for i in range(0, n, 64):
            idx = perm[i:i + 64]
            opt.zero_grad()
            loss = loss_fn(model(Xtr_t[idx]), ytr_t[idx])
            loss.backward()
            opt.step()
        sched.step()
        val_f1 = evaluate(y_val, predict(Xval_t))["macro_f1"]
        if val_f1 > best_f1:
            best_f1, best_epoch, bad = val_f1, epoch, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            bad += 1
            if bad >= PATIENCE:
                break
    model.load_state_dict(best_state)
    Xte_t = torch.tensor(X_te, dtype=torch.float32)
    preds, proba = predict(Xte_t, with_proba=True)
    return preds, proba, {"best_epoch": best_epoch,
                          "val_macro_f1": best_f1}


def ledger_row(config, mean, std, conclusion):
    existing = LEDGER.read_text() if LEDGER.exists() else ""
    if config[:80] in existing:
        print(f"[P3-B] ledger row already present, skipping: {config[:60]}...", flush=True)
        return
    row = {"date": str(date.today()), "commit": current_commit(),
           "data_version": DATA_VERSION, "split": "lot_disjoint",
           "config": config, "seed": ",".join(str(s) for s in SEEDS),
           "runs": len(SEEDS),
           "metric_definition": ("macro_f1 headline: mean ± sample std over "
                                 "3 seeds; per-class recall + stability "
                                 "metrics in experiments/pass3_branch_b.json"),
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
    print(f"[P3-B] loaded {len(data)} maps", flush=True)

    tr_all, te_all = lot_disjoint_split(list(data.lots), test_fraction=0.2,
                                        seed=SPLIT_SEED)
    rng = np.random.default_rng(12345)
    tr = rcnn.stratified_cap(list(tr_all), y, rcnn.TRAIN_CAP_PER_CLASS, rng)
    te = list(te_all)
    print(f"[P3-B] split seed {SPLIT_SEED}: train capped n={len(tr)}, "
          f"FULL test n={len(te)}", flush=True)
    y_tr, y_te = y[tr], y[te]

    out = json.loads(RESULTS.read_text()) if RESULTS.exists() else {}
    out.update({"split_seed": SPLIT_SEED, "train_n": len(tr),
                "test_n": len(te), "seeds": SEEDS})

    X_tr = prep_split(data.maps, tr, size=(32, 32))
    X_te = prep_split(data.maps, te, size=(32, 32))
    f1s, recalls, worsts, extras = [], [], [], []
    partial = out.get("cnn32_stable_partial", {})
    for seed in SEEDS:
        if str(seed) in partial and partial[str(seed)].get("recalls"):
            e = partial[str(seed)]
            f1s.append(e["macro_f1"]); recalls.append(e["recalls"])
            worsts.append(min(e["recalls"])); extras.append(e.get("train_info", {}))
            print(f"[P3-B] seed={seed}: already recorded "
                  f"(macro-F1={e['macro_f1']}), skipping", flush=True)
            continue
        pred, proba, info = train_one_seed_stable(X_tr, y_tr, X_te, seed)
        if seed == 0:
            np.savez(ROOT / "data" / "processed" /
                     "pass3_b_seed0_probs.npz",
                     pred=pred, proba=proba, test_idx=np.array(te))
            out["coverage_risk_seed0"] = coverage_risk_curve(y_te, proba)
        res = evaluate(y_te, pred)
        rec = [res["per_class_recall"][n] for n in CLASS_NAMES]
        f1s.append(res["macro_f1"]); recalls.append(rec)
        worsts.append(min(rec)); extras.append(info)
        print(f"[P3-B] seed={seed}: macro-F1={res['macro_f1']} "
              f"worst-class={min(rec):.4f} best_epoch={info['best_epoch']} "
              f"Loc={res['per_class_recall']['Loc']} "
              f"Scratch={res['per_class_recall']['Scratch']}", flush=True)
        partial[str(seed)] = {"macro_f1": res["macro_f1"], "recalls": rec,
                              "train_info": info}
        out["cnn32_stable_partial"] = partial
        RESULTS.write_text(json.dumps(out, indent=2))

    m, s = ms(f1s)
    wm, ws = ms(worsts)
    out["cnn32_stable"] = {"macro_f1_per_seed": f1s, "mean": m, "std": s,
                           "per_class_recall_mean": {
                               n: round(float(np.mean([r[i] for r in recalls])), 4)
                               for i, n in enumerate(CLASS_NAMES)},
                           "worst_class_recall_per_seed": worsts,
                           "worst_class_recall_mean": wm,
                           "worst_class_recall_std": ws,
                           "train_info": extras}
    RESULTS.write_text(json.dumps(out, indent=2))
    print(f"[P3-B] CNN32-STABLE: macro-F1 {m} ± {s}; worst-class {wm} ± {ws}", flush=True)
    ledger_row("scripts/run_pass3_branch_b.py; model=SmallWaferCNN; "
               "PASS 3 BRANCH B (stabilization): identical strict protocol "
               "to Pass 2 CNN32 (split_seed=0, cap 3000/class, FULL test, "
               "NN resize 32), ONLY training changes = inner val split "
               "(10%, rng 999) + cosine LR + early stop patience 4, "
               "max 20 epochs, best checkpoint restored",
               m, s,
               "PASS 3 Branch B verdict in PASS3_PLAN.md stability terms: "
               "spread and worst-class recall vs Pass 2 CNN32 block "
               "(0.6426 ± 0.0862; worst-class seeds 0.1391/0.2068/0.2533).")


if __name__ == "__main__":
    main()
