"""Pass 2 WM-811K: strict head-to-head + Loc/Scratch error analysis + resize ablation.

Protocol (PASS2_REREAD.md workstreams a+b, Ramasso & Saxena comparability):
  - ONE split: lot-disjoint, split seed 0, test_fraction 0.2 (same as Pass 1 CNN).
  - ONE train set: the Pass 1 documented cap (3,000/class, stratified, rng 12345,
    drawn after the split) — applied IDENTICALLY to classical and CNN.
  - ONE test set: the FULL lot-disjoint test side. No test cap for either model.
    (Pass 1's CNN number used a 1,000/class capped test set; this run replaces
    that indicative comparison with a strict one.)
  - Classical: Wu features (cached data/features_wm811k.npz) + logreg, seeds 0-2.
  - CNN: SmallWaferCNN, seeds 0-2, at 32x32 (Pass 1 size) and 64x64 (resize
    ablation — one change at a time; Nakazawa & Kulkarni input-destruction
    hypothesis for thin Scratch patterns).
  - Error analysis on the CNN-32 seed-0 predictions: confusion pairs for Loc
    and Scratch, error rate sliced by original map area, and a direct
    resize-destruction measurement (fraction of failed dies surviving the
    resize, and % of Scratch maps left with ZERO failed dies at 32 vs 64).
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
from src.metrics import confusion_matrix_data, evaluate  # noqa: E402
from src.models import train_classical  # noqa: E402
from src.preprocess import resize_batch, resize_wafer_map  # noqa: E402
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


def ms(vals):
    a = np.asarray(vals, dtype=float)
    return round(float(a.mean()), 4), round(float(a.std(ddof=1)), 4) if len(a) > 1 else 0.0


def ledger_row(config, mean, std, conclusion):
    existing = LEDGER.read_text() if LEDGER.exists() else ""
    if config[:80] in existing:
        print(f"[P2-WM] ledger row already present, skipping: {config[:60]}...", flush=True)
        return
    row = {"date": str(date.today()), "commit": current_commit(),
           "data_version": DATA_VERSION, "split": "lot_disjoint",
           "config": config, "seed": ",".join(str(s) for s in SEEDS),
           "runs": len(SEEDS),
           "metric_definition": ("macro_f1 headline: mean ± sample std over "
                                 "3 seeds; per-class recall in "
                                 "experiments/pass2_wm811k.json"),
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
    print(f"[P2-WM] loaded {len(data)} maps", flush=True)

    tr_all, te_all = lot_disjoint_split(list(data.lots), test_fraction=0.2,
                                        seed=SPLIT_SEED)
    rng = np.random.default_rng(12345)
    tr = rcnn.stratified_cap(list(tr_all), y, rcnn.TRAIN_CAP_PER_CLASS, rng)
    te = list(te_all)
    print(f"[P2-WM] split seed {SPLIT_SEED}: train capped n={len(tr)}, "
          f"FULL test n={len(te)}", flush=True)
    y_tr, y_te = y[tr], y[te]

    # Resume across relaunches (fixed 2026-12-09, Pass 2 monitor finding):
    # the original code built `out` fresh and overwrote the results file
    # after the classical stage, wiping cnn*_partial checkpoints from any
    # previous run. Loading the existing file first makes the per-seed
    # checkpoints below survive process kills, as designed.
    _results_path = ROOT / "experiments" / "pass2_wm811k.json"
    if _results_path.exists():
        out = json.loads(_results_path.read_text())
        print("[P2-WM] resuming from existing pass2_wm811k.json "
              f"(keys: {sorted(out.keys())})", flush=True)
    else:
        out = {}
    out.update({"split_seed": SPLIT_SEED, "train_n": len(tr),
                "test_n": len(te), "seeds": SEEDS})

    # ---- classical on identical train/test -------------------------------
    if "classical" in out:
        print("[P2-WM] classical already recorded "
              f"({out['classical']['mean']} ± {out['classical']['std']}), "
              "skipping", flush=True)
        m, s = out["classical"]["mean"], out["classical"]["std"]
        seed_iter = []
    else:
        seed_iter = SEEDS
    X_feat = np.load(ROOT / "data" / "features_wm811k.npz")["X"]
    f1s, recalls = [], []
    for seed in seed_iter:
        model = train_classical(X_feat[tr], y_tr, kind="logreg", seed=seed)
        pred = model.predict(X_feat[te])
        res = evaluate(y_te, pred)
        f1s.append(res["macro_f1"])
        recalls.append([res["per_class_recall"][n] for n in CLASS_NAMES])
        print(f"[P2-WM] classical seed={seed}: macro-F1={res['macro_f1']}",
              flush=True)
    if seed_iter:
        m, s = ms(f1s)
        out["classical"] = {"macro_f1_per_seed": f1s, "mean": m, "std": s,
                        "per_class_recall_mean": {
                            n: round(float(np.mean([r[i] for r in recalls])), 4)
                            for i, n in enumerate(CLASS_NAMES)}}
    ledger_row("scripts/run_pass2_wm811k.py; model=classical_logreg (Wu "
               "features, cached); PASS 2 STRICT PROTOCOL: split_seed=0, "
               f"train = Pass 1 cap {rcnn.TRAIN_CAP_PER_CLASS}/class "
               f"(n={len(tr)}), test = FULL lot-disjoint test (n={len(te)})",
               m, s,
               f"PASS 2 strict head-to-head, classical side: macro-F1 {m} ± "
               f"{s} on the identical train/test the CNN sees. Replaces the "
               "Pass 1 full-train classical number (0.5991 ± 0.0082, different "
               "train set) for comparison purposes only.")

    (ROOT / "experiments" / "pass2_wm811k.json").write_text(json.dumps(out, indent=2))
    print("[P2-WM] partial results saved after classical", flush=True)

    # ---- CNN at 32 and 64 -------------------------------------------------
    maps = data.maps
    preds32_seed0 = None
    for size in (32, 64):
        X = (resize_batch(maps, size=(size, size)) / 2.0).astype(np.float32)[:, None, :, :]
        X_tr, X_te = X[tr], X[te]
        f1s, recalls = [], []
        partial = out.get(f"cnn{size}_partial", {})
        for seed in SEEDS:
            if str(seed) in partial and partial[str(seed)].get("recalls"):
                f1s.append(partial[str(seed)]["macro_f1"])
                recalls.append(partial[str(seed)]["recalls"])
                print(f"[P2-WM] CNN{size} seed={seed}: already recorded "
                      f"(macro-F1={partial[str(seed)]['macro_f1']}), skipping",
                      flush=True)
                if size == 32 and seed == 0:
                    z = np.load(ROOT / "data" / "processed" /
                                "pass2_cnn32_seed0_preds.npz")
                    preds32_seed0 = z["pred"]
                continue
            pred = rcnn.train_one_seed(X_tr, y_tr, X_te, seed)
            res = evaluate(y_te, pred)
            f1s.append(res["macro_f1"])
            recalls.append([res["per_class_recall"][n] for n in CLASS_NAMES])
            print(f"[P2-WM] CNN{size} seed={seed}: macro-F1={res['macro_f1']} "
                  f"Loc={res['per_class_recall']['Loc']} "
                  f"Scratch={res['per_class_recall']['Scratch']}", flush=True)
            partial[str(seed)] = {
                "macro_f1": res["macro_f1"],
                "recalls": [res["per_class_recall"][n] for n in CLASS_NAMES]}
            out[f"cnn{size}_partial"] = partial
            (ROOT / "experiments" / "pass2_wm811k.json").write_text(
                json.dumps(out, indent=2))
            if size == 32 and seed == 0:
                preds32_seed0 = pred
                np.savez(ROOT / "data" / "processed" /
                         "pass2_cnn32_seed0_preds.npz",
                         pred=pred, test_idx=np.array(te))
        m, s = ms(f1s)
        out[f"cnn{size}"] = {"macro_f1_per_seed": f1s, "mean": m, "std": s,
                             "per_class_recall_mean": {
                                 n: round(float(np.mean([r[i] for r in recalls])), 4)
                                 for i, n in enumerate(CLASS_NAMES)}}
        (ROOT / "experiments" / "pass2_wm811k.json").write_text(json.dumps(out, indent=2))
        print(f"[P2-WM] partial results saved after CNN{size}", flush=True)
        if size == 32 and preds32_seed0 is not None:
            np.savez(ROOT / "data" / "processed" / "pass2_cnn32_seed0_preds.npz",
                     pred=preds32_seed0, test_idx=np.array(te))
        ledger_row(f"scripts/run_pass2_wm811k.py; model=SmallWaferCNN; "
                   f"epochs={rcnn.EPOCHS}; resize {size}x{size} nearest; "
                   "PASS 2 STRICT PROTOCOL: split_seed=0, train = Pass 1 cap "
                   f"(n={len(tr)}), test = FULL lot-disjoint test (n={len(te)})",
                   m, s,
                   f"PASS 2 strict head-to-head, CNN {size}x{size}: macro-F1 "
                   f"{m} ± {s} on the FULL test set — directly comparable to "
                   "the classical row above (same split, same train, same "
                   "test). Pass 1 CNN (capped test n=5,211) was 0.6920 ± "
                   "0.0215 — indicative only.")
        del X, X_tr, X_te

    # ---- error analysis on CNN32 seed 0 ----------------------------------
    pred = preds32_seed0
    cm = confusion_matrix_data(y_te, pred, n_classes=len(CLASS_NAMES))
    ea = {"confusion_matrix_rows_true_cols_pred": cm.tolist()}
    for cls in ("Loc", "Scratch"):
        ci = CLASS_NAMES.index(cls)
        row = cm[ci].copy()
        row[ci] = 0
        top = np.argsort(row)[::-1][:3]
        ea[cls] = {"n_test": int(cm[ci].sum()), "n_errors": int(row.sum()),
                   "recall": round(float(cm[ci][ci] / cm[ci].sum()), 4),
                   "top_confusions": {CLASS_NAMES[j]: int(row[j])
                                      for j in top if row[j] > 0}}
    # error rate by original map area bucket
    areas = np.array([maps[i].shape[0] * maps[i].shape[1] for i in te])
    buckets = [(0, 500), (500, 1000), (1000, 2000), (2000, 10 ** 9)]
    ea["error_by_area"] = {}
    for lo, hi in buckets:
        sel = (areas >= lo) & (areas < hi)
        if sel.sum():
            ea["error_by_area"][f"{lo}-{hi if hi < 10**9 else 'inf'}"] = {
                "n": int(sel.sum()),
                "error_rate": round(float((pred[sel] != y_te[sel]).mean()), 4)}
    # resize destruction: failed-die (value 2) survival for Scratch/Loc maps
    rng2 = np.random.default_rng(7)
    dest = {}
    for cls in ("Scratch", "Loc"):
        ci = CLASS_NAMES.index(cls)
        idxs = [te[k] for k in range(len(te)) if y_te[k] == ci]
        if len(idxs) > 400:
            idxs = list(rng2.choice(idxs, size=400, replace=False))
        surv32, surv64, zero32, zero64 = [], [], 0, 0
        for i in idxs:
            orig = int((maps[i] == 2).sum())
            if orig == 0:
                continue
            r32 = int((resize_wafer_map(maps[i], (32, 32)) == 2).sum())
            r64 = int((resize_wafer_map(maps[i], (64, 64)) == 2).sum())
            surv32.append(r32 / orig)
            surv64.append(r64 / orig)
            zero32 += r32 == 0
            zero64 += r64 == 0
        dest[cls] = {"n_measured": len(surv32),
                     "mean_failed_die_survival_32": round(float(np.mean(surv32)), 4),
                     "mean_failed_die_survival_64": round(float(np.mean(surv64)), 4),
                     "pct_maps_zero_failed_dies_32": round(100.0 * zero32 / len(surv32), 2),
                     "pct_maps_zero_failed_dies_64": round(100.0 * zero64 / len(surv64), 2)}
    ea["resize_destruction"] = dest
    out["error_analysis_cnn32_seed0"] = ea
    np.savez(ROOT / "data" / "processed" / "pass2_cnn32_seed0_preds.npz",
             pred=pred, test_idx=np.array(te))
    (ROOT / "experiments" / "pass2_wm811k.json").write_text(
        json.dumps(out, indent=2))
    print("[P2-WM] wrote experiments/pass2_wm811k.json", flush=True)
    print(json.dumps({k: out[k] for k in ("classical", "cnn32", "cnn64")},
                     indent=2), flush=True)


if __name__ == "__main__":
    main()
