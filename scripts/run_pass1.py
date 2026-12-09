"""Pass 1 end-to-end run: load -> dedupe -> split BOTH ways -> train
classical baseline -> evaluate -> append ledger rows.

Usage:
    python scripts/make_synthetic.py            # SYNTHETIC smoke data
    python scripts/run_pass1.py --source synthetic
    python scripts/run_pass1.py --source data/raw/LSWMD.pkl   # real, later

Hard gates honoured here:
  - dedupe before any split (inside the loaders)
  - split before any fitted preprocessing (scaling lives inside the
    sklearn Pipeline in src/models.py, fit on train only)
  - macro-F1 headline, per-class recall always printed, accuracy secondary
  - every run appends ledger rows with commit/config/data version/seed

The ledger commit column uses src.gitinfo.current_commit() — the real
git short hash of HEAD (staging became a local git repo on 2026-12-09);
it falls back to 'local-staging' only when run outside a repo, which is
what the pre-git rows honestly recorded.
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
from src.data_loading import CLASS_NAMES, load_npz, load_wm811k  # noqa: E402
from src.gitinfo import current_commit  # noqa: E402
from src.features import extract_feature_matrix  # noqa: E402
from src.metrics import evaluate, evaluate_always_none  # noqa: E402
from src.models import train_classical  # noqa: E402
from src.splits import lot_disjoint_split, random_stratified_split  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
LEDGER = ROOT / "experiments" / "ledger.csv"
LEDGER_FIELDS = ["date", "commit", "data_version", "split", "config", "seed",
                 "runs", "metric_definition", "mean", "std", "hardware",
                 "conclusion"]


def _print_result(tag: str, res: dict) -> None:
    print(f"  {tag}: macro-F1={res['macro_f1']}  accuracy={res['accuracy']} "
          f"(secondary)  n_test={res['n_test']}")
    print(f"    per-class recall: {res['per_class_recall']}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="synthetic",
                    help="'synthetic' or a path to LSWMD.pkl / a .npz file")
    ap.add_argument("--seed", type=int, default=0,
                    help="single seed (ignored when --seeds is given)")
    ap.add_argument("--seeds", default=None,
                    help="comma-separated seed list, e.g. '0,1,2' — headline "
                         "runs use 3+ seeds (hard gate: no single-seed claims)")
    ap.add_argument("--model", default="logreg", choices=["logreg", "random_forest"])
    ap.add_argument("--test-fraction", type=float, default=0.2)
    ap.add_argument("--cache-features", default=None,
                    help="optional .npz path: load the feature matrix from "
                         "it if present, else compute and save it there "
                         "(features are unfitted per-map statistics, so "
                         "caching them cannot leak across the split)")
    args = ap.parse_args()
    seeds = ([int(s) for s in args.seeds.split(",") if s.strip()]
             if args.seeds else [args.seed])

    synthetic = args.source == "synthetic"
    if synthetic:
        src_path = ROOT / "data" / "synthetic" / "synthetic_v1.npz"
        data = load_npz(src_path)
        data_version = "SYNTHETIC-v1 (scripts/make_synthetic.py, seed 0)"
    elif args.source.endswith(".npz"):
        data = load_npz(args.source)
        data_version = f"npz:{Path(args.source).name}"
    else:
        data = load_wm811k(args.source)
        data_version = (f"WM-811K pickle file={Path(args.source).name} "
                        "(labelled, deduped; source named in "
                        "docs/DATA_CARD_WM811K.md)")

    label = "SYNTHETIC" if synthetic else "REAL"
    print(f"[{label}] loaded: {data.report.as_dict()}")
    counts = {CLASS_NAMES[i]: int((data.labels == i).sum())
              for i in range(len(CLASS_NAMES))}
    print(f"[{label}] class counts after dedupe: {counts}")

    if args.cache_features and Path(args.cache_features).exists():
        print(f"[{label}] loading cached features from {args.cache_features}")
        X = np.load(args.cache_features)["X"]
        if len(X) != len(data):
            raise ValueError("cached feature matrix length != dataset length")
    else:
        print(f"[{label}] extracting classical features (Wu et al. 2015 style)...")
        X = extract_feature_matrix(data.maps)
        if args.cache_features:
            np.savez(args.cache_features, X=X)
            print(f"[{label}] saved feature cache to {args.cache_features}")
    y = data.labels

    hardware = f"{platform.system()} {platform.machine()}, python {platform.python_version()}"
    # Collect per-(split, model) results across seeds first; ledger rows are
    # written once per (split, model) with mean ± std over seeds (hard gate:
    # headline numbers are multi-seed, never single-seed).
    collected: dict = {}
    for seed in seeds:
        splits = {
            "random_stratified": random_stratified_split(
                list(y), test_fraction=args.test_fraction, seed=seed),
            "lot_disjoint": lot_disjoint_split(
                list(data.lots), test_fraction=args.test_fraction, seed=seed),
        }
        for split_name, (tr, te) in splits.items():
            print(f"\n[{label}] seed={seed} split={split_name}  "
                  f"train={len(tr)} test={len(te)}")
            none_res = evaluate_always_none(y[te])
            _print_result("always-None baseline", none_res)

            model = train_classical(X[tr], y[tr], kind=args.model, seed=seed)
            pred = model.predict(X[te])
            res = evaluate(y[te], pred)
            _print_result(f"classical ({args.model})", res)

            for model_name, r in (("always_none", none_res),
                                  ("classical_" + args.model, res)):
                slot = collected.setdefault((split_name, model_name),
                                            {"macro_f1": [], "accuracy": [],
                                             "per_class_recall": []})
                slot["macro_f1"].append(r["macro_f1"])
                slot["accuracy"].append(r["accuracy"])
                slot["per_class_recall"].append(
                    [r["per_class_recall"][name] for name in CLASS_NAMES])

    rows = []
    summary = {}
    for (split_name, model_name), slot in sorted(collected.items()):
        f1s = np.asarray(slot["macro_f1"], dtype=float)
        accs = np.asarray(slot["accuracy"], dtype=float)
        mean_f1 = round(float(f1s.mean()), 4)
        std_f1 = round(float(f1s.std(ddof=1)), 4) if len(f1s) > 1 else 0.0
        mean_recall = {
            name: round(float(np.mean([r[i] for r in slot["per_class_recall"]])), 4)
            for i, name in enumerate(CLASS_NAMES)
        }
        summary.setdefault(split_name, {})[model_name] = {
            "macro_f1_mean": mean_f1, "macro_f1_std": std_f1,
            "accuracy_mean": round(float(accs.mean()), 4),
            "per_class_recall_mean": mean_recall,
        }
        print(f"\n[{label}] SUMMARY split={split_name} model={model_name}: "
              f"macro-F1={mean_f1} ± {std_f1} over {len(seeds)} seeds "
              f"{seeds}; accuracy(mean)={round(float(accs.mean()), 4)} (secondary)")
        print(f"    per-class recall (mean over seeds): {mean_recall}")
        multi = len(seeds) >= 3
        commit = current_commit()
        if synthetic:
            # Audit minor 1: name the actual disqualifier. Synthetic rows
            # are not headline results because the DATA is synthetic —
            # not because of the seed count (these runs use 3 seeds).
            gate_note = (f"NOT a headline result (synthetic data is the "
                         f"disqualifier; this was a {len(seeds)}-seed run; "
                         f"commit={commit}).")
        elif multi:
            gate_note = (f"Meets the 3-seed gate for a Pass 1 baseline "
                         f"number (commit={commit}).")
        else:
            gate_note = (f"NOT a headline result ({len(seeds)} seed(s), "
                         f"below the 3-seed gate; commit={commit}).")
        rows.append({
            "date": str(date.today()),
            "commit": commit,
            "data_version": data_version,
            "split": split_name,
            "config": f"configs/pass1_baseline.json; model={model_name}",
            "seed": ",".join(str(s) for s in seeds),
            "runs": len(seeds),
            "metric_definition": ("macro_f1 headline: mean ± sample std over "
                                  f"{len(seeds)} seeds; per-class recall and "
                                  "accuracy in run log / README snapshot"),
            "mean": mean_f1,
            "std": std_f1,
            "hardware": hardware,
            "conclusion": (
                f"{label} classical-baseline run on split={split_name}: "
                f"macro-F1 {mean_f1} ± {std_f1} over {len(seeds)} seeds "
                f"({','.join(str(s) for s in seeds)}); "
                f"accuracy(mean)={round(float(accs.mean()), 4)} (secondary). "
                f"Source: {data_version}. "
                + gate_note
            ),
        })

    write_header = not LEDGER.exists() or LEDGER.stat().st_size == 0
    with open(LEDGER, "a", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=LEDGER_FIELDS)
        if write_header:
            writer.writeheader()
        writer.writerows(rows)
    print(f"\n[{label}] appended {len(rows)} rows to {LEDGER}")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
