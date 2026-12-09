"""C-MAPSS FD001 GRU sequence model — aero-engine ANALOGUE.

C-MAPSS is simulated NASA turbofan data (Saxena & Goebel 2008). It is NOT
semiconductor data; this runner tests whether a deep sequence model beats
the window-feature random-forest baseline on the equipment-health method
(RF official test: RMSE cap125 16.84 / uncapped 17.99, NASA score 702.1,
single seed — scripts/run_cmapss.py).

Model: GRU (src/deep_models.py — chosen over LSTM for ~25% fewer
parameters on only 100 training engines; Zheng et al. 2017, Batch C #11,
establish the recurrent family for RUL).

Protocol (hard gates):
  - Sequences are backward-looking windows of SEQ_LEN cycles per engine.
    Train anchors every ANCHOR_STEP cycles plus each engine's final cycle.
  - The official test set is a different set of engines by construction,
    so train/test are engine-disjoint; no window ever crosses engines.
  - Normalisation (per-column mean/std) is fit on TRAIN engines' rows
    only, applied unchanged to test.
  - RUL cap 125 everywhere; predictions clipped to [0, 125] exactly as in
    the RF runner, so capped AND uncapped RMSE are directly comparable.
  - Multiple seeds; per-seed numbers printed, mean ± std in the ledger.

Usage: venv/bin/python scripts/run_cmapss_gru.py [--seeds 0 1 2]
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
from src.gitinfo import current_commit  # noqa: E402
from src.adapters.cmapss import (FEATURE_SOURCE_COLS, RUL_CAP, load_cmapss,  # noqa: E402
                                 nasa_score, rmse)

ROOT = Path(__file__).resolve().parent.parent
LEDGER = ROOT / "experiments" / "ledger.csv"
LEDGER_FIELDS = ["date", "commit", "data_version", "split", "config", "seed",
                 "runs", "metric_definition", "mean", "std", "hardware",
                 "conclusion"]
DATA_VERSION = "C-MAPSS FD001 (NASA PCoE via data.nasa.gov legacy, CMAPSSData.zip)"
ANALOGUE = "C-MAPSS aero-engine analogue — NOT semiconductor data"
SEQ_LEN = 30
ANCHOR_STEP = 5
EPOCHS = 30
RF_REF = "RF baseline (single seed): cap125=16.84 uncapped=17.99 NASA=702.1"


def build_sequences(df, engines, seq_len: int = SEQ_LEN,
                    anchor_step: int = ANCHOR_STEP, cap: int = RUL_CAP):
    """Backward-looking windows for the given engines.

    Returns (X float32 (N, seq_len, F) using RAW column values — the
    caller normalises with train-only statistics — and y capped RUL at
    each window's last cycle). Windows are left-padded by repeating the
    engine's first row when the engine has fewer than seq_len cycles
    before the anchor (padding uses only that engine's own past).
    """
    X_rows, y_vals = [], []
    for eng in engines:
        g = df[df["engine_id"] == eng].sort_values("cycle")
        vals = g[FEATURE_SOURCE_COLS].to_numpy(dtype=np.float32)
        max_cycle = float(g["cycle"].max())
        cycles = g["cycle"].to_numpy(dtype=float)
        positions = list(range(0, len(g), anchor_step))
        if positions[-1] != len(g) - 1:
            positions.append(len(g) - 1)
        for pos in positions:
            start = pos - seq_len + 1
            if start >= 0:
                window = vals[start:pos + 1]
            else:
                pad = np.repeat(vals[:1], -start, axis=0)
                window = np.concatenate([pad, vals[:pos + 1]], axis=0)
            X_rows.append(window)
            y_vals.append(min(max_cycle - cycles[pos], float(cap)))
    return np.asarray(X_rows), np.asarray(y_vals, dtype=np.float32)


def last_cycle_sequences(df, seq_len: int = SEQ_LEN):
    """One window per engine, ending at its last recorded cycle."""
    engines = sorted(df["engine_id"].unique())
    X_rows = []
    for eng in engines:
        g = df[df["engine_id"] == eng].sort_values("cycle")
        vals = g[FEATURE_SOURCE_COLS].to_numpy(dtype=np.float32)
        if len(vals) >= seq_len:
            window = vals[-seq_len:]
        else:
            pad = np.repeat(vals[:1], seq_len - len(vals), axis=0)
            window = np.concatenate([pad, vals], axis=0)
        X_rows.append(window)
    return np.asarray(X_rows), engines


def train_one_seed(X_tr, y_tr, X_te, seed: int):
    import torch
    from torch import nn

    from src.deep_models import GRURulModel

    torch.manual_seed(seed)
    np.random.seed(seed)
    model = GRURulModel(n_features=X_tr.shape[2])
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.MSELoss()
    Xtr_t = torch.tensor(X_tr, dtype=torch.float32)
    ytr_t = torch.tensor(y_tr, dtype=torch.float32)
    n = len(Xtr_t)
    for _epoch in range(EPOCHS):
        model.train()
        perm = torch.randperm(n)
        for i in range(0, n, 256):
            idx = perm[i:i + 256]
            opt.zero_grad()
            loss = loss_fn(model(Xtr_t[idx]), ytr_t[idx])
            loss.backward()
            opt.step()
    model.eval()
    preds = []
    Xte_t = torch.tensor(X_te, dtype=torch.float32)
    with torch.no_grad():
        for i in range(0, len(Xte_t), 256):
            preds.append(model(Xte_t[i:i + 256]).numpy())
    return np.clip(np.concatenate(preds), 0, RUL_CAP)


def train_column_stats(raw: np.ndarray):
    """Per-column mean/std computed from the given (TRAIN-only) rows.

    Test rows are never an input — that is the train-only property, and
    tests/test_audit_fixes.py pins it. Constant columns get std 1.0 so
    they normalise to 0 instead of dividing by zero.
    """
    col_mean = raw.mean(axis=0)
    col_std = raw.std(axis=0)
    col_std = np.where(col_std == 0, 1.0, col_std)
    return col_mean, col_std


def apply_column_stats(vals: np.ndarray, col_mean, col_std) -> np.ndarray:
    return (vals - col_mean) / col_std


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", default=str(ROOT / "data" / "raw" / "cmapss"))
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    args = ap.parse_args()

    from src.deep_models import TORCH_AVAILABLE
    if not TORCH_AVAILABLE:
        print("torch not available — GRU run skipped, nothing recorded.")
        sys.exit(2)

    print(f"[{ANALOGUE}] loading FD001 from {args.raw_dir} ...")
    data = load_cmapss(args.raw_dir, "FD001")
    train, test, test_rul = data["train"], data["test"], data["test_rul"]
    if test_rul is None:
        print("RUL_FD001.txt missing — cannot score official test. Stop.")
        sys.exit(2)
    train_engines = sorted(train["engine_id"].unique())
    print(f"[{ANALOGUE}] train engines={len(train_engines)} "
          f"test engines={test['engine_id'].nunique()}")

    # Normalisation fit on TRAIN engines only (hard gate).
    raw = train[FEATURE_SOURCE_COLS].to_numpy(dtype=np.float32)
    col_mean, col_std = train_column_stats(raw)

    def norm(df):
        out = df.copy()
        vals = out[FEATURE_SOURCE_COLS].to_numpy(dtype=np.float32)
        out[FEATURE_SOURCE_COLS] = apply_column_stats(vals, col_mean, col_std)
        return out

    train_n, test_n = norm(train), norm(test)
    X_tr, y_tr = build_sequences(train_n, train_engines)
    X_te, te_engines = last_cycle_sequences(test_n)
    assert te_engines == sorted(test["engine_id"].unique())
    y_te_raw = np.asarray(test_rul, dtype=float)
    y_te_cap = np.clip(y_te_raw, 0, RUL_CAP)
    print(f"[{ANALOGUE}] train windows={len(X_tr)} test windows={len(X_te)} "
          f"seq_len={SEQ_LEN} features={X_tr.shape[2]}")

    per_seed = []
    for seed in args.seeds:
        pred = train_one_seed(X_tr, y_tr, X_te, seed)
        r_cap = rmse(y_te_cap, pred)
        r_unc = rmse(y_te_raw, pred)
        score = nasa_score(y_te_raw, pred)
        per_seed.append((r_cap, r_unc, score))
        print(f"[{ANALOGUE}] seed={seed}: RMSE(cap125)={r_cap:.2f} "
              f"RMSE(uncapped)={r_unc:.2f} NASA={score:.1f}   [{RF_REF}]")

    caps = [s[0] for s in per_seed]
    mean_cap = round(float(np.mean(caps)), 2)
    std_cap = round(float(np.std(caps, ddof=1)), 2)  # sample std, project convention (context/README.md gate 2)
    mean_unc = round(float(np.mean([s[1] for s in per_seed])), 2)
    mean_nasa = round(float(np.mean([s[2] for s in per_seed])), 1)
    verdict = ("BEATS the RF baseline on capped RMSE"
               if mean_cap < 16.84 else
               "does NOT beat the RF baseline on capped RMSE")
    print(f"[{ANALOGUE}] GRU over {len(args.seeds)} seeds: "
          f"RMSE(cap125) {mean_cap} ± {std_cap}, uncapped {mean_unc}, "
          f"NASA {mean_nasa} — {verdict} ({RF_REF})")

    (ROOT / "experiments" / "cmapss_gru_per_seed.json").write_text(
        json.dumps({"seeds": list(args.seeds),
                    "rmse_cap125_per_seed": [round(float(s[0]), 4) for s in per_seed],
                    "rmse_uncapped_per_seed": [round(float(s[1]), 4) for s in per_seed],
                    "nasa_per_seed": [round(float(s[2]), 4) for s in per_seed]}, indent=2))
    hardware = (f"{platform.system()} {platform.machine()}, "
                f"python {platform.python_version()}, CPU torch")
    row = {
        "date": str(date.today()),
        "commit": current_commit(),
        "data_version": DATA_VERSION,
        "split": "engine_disjoint (official_test)",
        "config": (f"scripts/run_cmapss_gru.py; model=GRU(hidden=64,1 layer); "
                   f"seq_len={SEQ_LEN}; anchor_step={ANCHOR_STEP}; "
                   f"epochs={EPOCHS}; batch=256; Adam lr=1e-3; MSE loss; "
                   f"normalisation fit on train engines only; RUL cap {RUL_CAP}"),
        "seed": ",".join(str(s) for s in args.seeds),
        "runs": len(args.seeds),
        "metric_definition": (f"RMSE on official test engines (last cycle), "
                              f"RUL capped at {RUL_CAP} (headline, mean ± std "
                              f"over seeds); uncapped RMSE + NASA score in "
                              f"conclusion"),
        "mean": mean_cap,
        "std": std_cap,
        "hardware": hardware,
        "conclusion": (
            f"{ANALOGUE}; FD001, RUL cap {RUL_CAP}, engine-disjoint "
            f"(official test engines), {len(args.seeds)} seeds "
            f"(commit=local-staging). Per-seed cap125 RMSE: "
            f"{[round(c, 2) for c in caps]}. rmse_uncapped_mean={mean_unc} "
            f"nasa_score_mean={mean_nasa}. GRU {verdict}: {RF_REF}. "
            f"Zheng et al. 2017 (Batch C #11) recurrent-family protocol."
        ),
    }
    write_header = not LEDGER.exists() or LEDGER.stat().st_size == 0
    with open(LEDGER, "a", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=LEDGER_FIELDS)
        if write_header:
            writer.writeheader()
        writer.writerow(row)
    print(f"[{ANALOGUE}] appended 1 row to {LEDGER}")


if __name__ == "__main__":
    main()
