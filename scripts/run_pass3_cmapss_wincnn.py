"""Pass 3 C-MAPSS lane — window-CNN RUL baseline (Babu et al. 2016).

C-MAPSS is an aero-engine ANALOGUE — never semiconductor data.

Identical protocol to the GRU run (scripts/run_cmapss_gru.py): FD001,
engine-disjoint official test, normalisation fit on train engines only,
backward-looking windows seq_len=30 (anchor step 5), RUL cap 125,
epochs=30, batch=256, Adam lr 1e-3, MSE loss, seeds 0-2. The ONLY change
is the model: convolutions over time (WindowCNNRulModel) instead of a
GRU — Babu's clean deep baseline, so CNN-vs-GRU-vs-RF is a fair
same-pipeline ablation (Zheng 2017's shape; Ramasso & Saxena 2014:
compare only under the same protocol).

Also reports error slices by true-RUL band (Lim & Dutta 2025's regime
slicing, queued at the Pass 3 reread): RMSE and mean signed error for
true RUL <=50 / 50-100 / >100 — late predictions are the dangerous ones.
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

from run_cmapss_gru import (ANCHOR_STEP, EPOCHS, SEQ_LEN,  # noqa: E402
                            apply_column_stats, build_sequences,
                            last_cycle_sequences, train_column_stats)
from src.adapters.cmapss import (FEATURE_SOURCE_COLS, RUL_CAP,  # noqa: E402
                                 load_cmapss, nasa_score, rmse)
from src.gitinfo import current_commit  # noqa: E402

LEDGER = ROOT / "experiments" / "ledger.csv"
LEDGER_FIELDS = ["date", "commit", "data_version", "split", "config", "seed",
                 "runs", "metric_definition", "mean", "std", "hardware",
                 "conclusion"]
DATA_VERSION = "C-MAPSS FD001 (NASA PCoE via data.nasa.gov legacy, CMAPSSData.zip)"
ANALOGUE = "C-MAPSS aero-engine analogue — NOT semiconductor data"
SEEDS = [0, 1, 2]
RESULTS = ROOT / "experiments" / "pass3_cmapss_wincnn.json"
RF_REF = "RF baseline: cap125=16.89 ± 0.07 NASA=733.6 (Pass 2 ranking)"
GRU_REF = "GRU: cap125=17.76 ± 1.28 NASA=1339.5 ± 705.4 (Pass 2 ranking)"


def train_one_seed(X_tr, y_tr, X_te, seed: int):
    import torch
    from torch import nn

    from src.deep_models import WindowCNNRulModel

    torch.manual_seed(seed)
    np.random.seed(seed)
    model = WindowCNNRulModel(n_features=X_tr.shape[2])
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


def rul_band_slices(y_true, pred):
    bands = {"rul_le_50": y_true <= 50, "rul_50_100": (y_true > 50) & (y_true <= 100),
             "rul_gt_100": y_true > 100}
    out = {}
    for name, mask in bands.items():
        if mask.sum() == 0:
            continue
        err = pred[mask] - y_true[mask]
        out[name] = {"n": int(mask.sum()),
                     "rmse": round(float(np.sqrt(np.mean(err ** 2))), 2),
                     "mean_signed_error": round(float(np.mean(err)), 2),
                     "n_late": int((err > 0).sum())}
    return out


def ms(vals):
    a = np.asarray(vals, dtype=float)
    return (round(float(a.mean()), 2),
            round(float(a.std(ddof=1)), 2) if len(a) > 1 else 0.0)


def main() -> None:
    raw_dir = ROOT / "data" / "raw" / "cmapss"
    print(f"[{ANALOGUE}] loading FD001 ...", flush=True)
    data = load_cmapss(raw_dir, "FD001")
    train, test, test_rul = data["train"], data["test"], data["test_rul"]
    train_engines = sorted(train["engine_id"].unique())
    raw = train[FEATURE_SOURCE_COLS].to_numpy(dtype=np.float32)
    col_mean, col_std = train_column_stats(raw)

    def norm(df):
        out = df.copy()
        vals = out[FEATURE_SOURCE_COLS].to_numpy(dtype=np.float32)
        out[FEATURE_SOURCE_COLS] = apply_column_stats(vals, col_mean, col_std)
        return out

    train_n, test_n = norm(train), norm(test)
    X_tr, y_tr = build_sequences(train_n, train_engines)
    X_te, _ = last_cycle_sequences(test_n)
    y_te_raw = np.asarray(test_rul, dtype=float)
    y_te_cap = np.clip(y_te_raw, 0, RUL_CAP)
    print(f"[{ANALOGUE}] train windows={len(X_tr)} test windows={len(X_te)}", flush=True)

    per_seed, slices_seed0 = [], None
    for seed in SEEDS:
        pred = train_one_seed(X_tr, y_tr, X_te, seed)
        caps = rmse(y_te_cap, pred)
        unc = rmse(y_te_raw, pred)
        score = nasa_score(y_te_raw, pred)
        per_seed.append({"seed": seed, "rmse_cap125": round(float(caps), 4),
                         "rmse_uncapped": round(float(unc), 4),
                         "nasa": round(float(score), 4)})
        if seed == 0:
            slices_seed0 = rul_band_slices(y_te_raw, pred)
        print(f"[{ANALOGUE}] seed={seed}: RMSE(cap125)={caps:.2f} "
              f"uncapped={unc:.2f} NASA={score:.1f}", flush=True)

    m_cap, s_cap = ms([r["rmse_cap125"] for r in per_seed])
    m_nasa, s_nasa = ms([r["nasa"] for r in per_seed])
    out = {"analogue": ANALOGUE, "seeds": SEEDS, "per_seed": per_seed,
           "rmse_cap125_mean": m_cap, "rmse_cap125_std": s_cap,
           "nasa_mean": m_nasa, "nasa_std": s_nasa,
           "rul_band_slices_seed0": slices_seed0,
           "references": {"rf": RF_REF, "gru": GRU_REF}}
    RESULTS.write_text(json.dumps(out, indent=2))

    config = (f"scripts/run_pass3_cmapss_wincnn.py; model=WindowCNNRulModel"
              f"(channels=64); seq_len={SEQ_LEN}; anchor_step={ANCHOR_STEP}; "
              f"epochs={EPOCHS}; batch=256; Adam lr=1e-3; MSE loss; "
              f"normalisation fit on train engines only; RUL cap {RUL_CAP}; "
              f"PASS 3 Babu window-CNN lane, identical protocol to GRU run")
    existing = LEDGER.read_text() if LEDGER.exists() else ""
    if config[:80] not in existing:
        row = {"date": str(date.today()), "commit": current_commit(),
               "data_version": DATA_VERSION,
               "split": "engine_disjoint (official_test)", "config": config,
               "seed": ",".join(str(s) for s in SEEDS), "runs": len(SEEDS),
               "metric_definition": ("RMSE cap125 headline (mean ± sample std "
                                     "over 3 seeds); NASA score + RUL-band "
                                     "slices in experiments/pass3_cmapss_wincnn.json"),
               "mean": m_cap, "std": s_cap,
               "hardware": (f"{platform.system()} {platform.machine()}, "
                            f"python {platform.python_version()}, CPU torch"),
               "conclusion": (f"Window-CNN (Babu 2016) on identical protocol: "
                              f"cap125 {m_cap} ± {s_cap}, NASA {m_nasa} ± {s_nasa}. "
                              f"Compare RF 16.89/733.6, GRU 17.76/1339.5 "
                              f"(Pass 2 ranking). {ANALOGUE}.")}
        with open(LEDGER, "a", newline="") as fh:
            csv.DictWriter(fh, fieldnames=LEDGER_FIELDS).writerow(row)
    print(f"[{ANALOGUE}] WIN-CNN done: cap125 {m_cap} ± {s_cap}, "
          f"NASA {m_nasa} ± {s_nasa}", flush=True)


if __name__ == "__main__":
    main()
