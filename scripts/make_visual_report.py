"""Visual report generator — every chart is built ONLY from recorded
experiment JSONs (and, for the gallery, the deduped dataset itself).
No number is typed in by hand except where a caption says so.

Outputs (docs/assets/):
  head_to_head.png    WM-811K macro-F1 per approach, mean ± sample std
  worst_class.png     per-seed worst-class recall: instability vs cure
  per_class.png       per-class recall, classical vs stabilized CNN
  wafer_gallery.png   one real map per class (deduped WM-811K)
  cmapss_ranking.png  C-MAPSS: RMSE rank vs NASA-score rank (the flip)
  coverage_risk.png   selective prediction: risk as coverage falls
  secom_drift.png     SECOM fail rate by quarter (from the data card)

Run: ./venv/bin/python scripts/make_visual_report.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402

sys.path.insert(0, str(ROOT / "scripts"))
from run_cnn_wm811k import CLASS_NAMES  # noqa: E402

ASSETS = ROOT / "docs" / "assets"
ASSETS.mkdir(parents=True, exist_ok=True)
EXP = ROOT / "experiments"


def load(name):
    return json.loads((EXP / name).read_text())


def save(fig, name):
    fig.tight_layout()
    fig.savefig(ASSETS / name, dpi=150)
    plt.close(fig)
    print("wrote", name)


def head_to_head():
    wm = load("pass2_wm811k.json")
    b = load("pass3_branch_b.json")["cnn32_stable"]
    a = load("pass3_branch_a.json")["cnn32_maxpool"]
    rows = [
        ("Classical\n(hand features)", wm["classical"]["mean"], wm["classical"]["std"]),
        ("CNN 32×32\n(Pass 1 recipe)", wm["cnn32"]["mean"], wm["cnn32"]["std"]),
        ("CNN 64×64\n(bigger input)", wm["cnn64"]["mean"], wm["cnn64"]["std"]),
        ("CNN 32×32\nstabilized (B)", b["mean"], b["std"]),
        ("CNN 32×32\nstabilized + maxpool (A)", a["mean"], a["std"]),
    ]
    try:
        deep = load("pass3_deep_screen.json")["deep_stable"]
        rows.append(("DeepWaferCNN\nstabilized", deep["mean"], deep["std"]))
    except Exception:
        pass
    labels = [r[0] for r in rows]
    means = [r[1] for r in rows]
    stds = [r[2] for r in rows]
    colors = ["#8d99ae"] + ["#c1666b"] * 2 + ["#2a9d8f"] * (len(rows) - 3)
    fig, ax = plt.subplots(figsize=(8.6, 4.4))
    ax.bar(labels, means, yerr=stds, capsize=4, color=colors)
    ax.set_ylabel("Macro-F1 (full lot-disjoint test, 33,949 maps)")
    ax.set_title("WM-811K: every approach on the identical protocol\n"
                 "error bars = ±1 sample std over 3 seeds (classical is deterministic)")
    ax.set_ylim(0, 0.85)
    for i, m in enumerate(means):
        ax.text(i, m + stds[i] + 0.02, f"{m:.3f}", ha="center", fontsize=9)
    save(fig, "head_to_head.png")


def worst_class():
    wm = load("pass2_wm811k.json")
    b = load("pass3_branch_b.json")["cnn32_stable"]
    a_part = load("pass3_branch_a.json")["cnn32_maxpool_partial"]
    old = [min(wm["cnn32_partial"][str(s)]["recalls"]) for s in range(3)]
    new = b["worst_class_recall_per_seed"]
    amp = [min(a_part[str(s)]["recalls"]) for s in range(3)]
    x = np.arange(3)
    w = 0.27
    fig, ax = plt.subplots(figsize=(8.2, 4.2))
    ax.bar(x - w, old, w, label="CNN32, Pass 1 recipe", color="#c1666b")
    ax.bar(x, new, w, label="Stabilized (Branch B)", color="#2a9d8f")
    ax.bar(x + w, amp, w, label="Stabilized + maxpool (Branch A)", color="#e9c46a")
    ax.set_xticks(x, ["seed 0", "seed 1", "seed 2"])
    ax.set_ylabel("Worst-class recall")
    ax.set_title("The instability story: which class each seed sacrificed\n"
                 "stabilization ends the sacrifice; maxpool does not beat it")
    ax.legend()
    ax.set_ylim(0, 0.75)
    save(fig, "worst_class.png")


def per_class():
    wm = load("pass2_wm811k.json")
    b = load("pass3_branch_b.json")["cnn32_stable"]["per_class_recall_mean"]
    classical = wm["classical"]["per_class_recall_mean"]
    names = CLASS_NAMES
    x = np.arange(len(names))
    w = 0.38
    fig, ax = plt.subplots(figsize=(9.2, 4.4))
    ax.bar(x - w / 2, [classical[n] for n in names], w,
           label="Classical (hand features)", color="#8d99ae")
    ax.bar(x + w / 2, [b[n] for n in names], w,
           label="Stabilized CNN (Branch B)", color="#2a9d8f")
    ax.set_xticks(x, names, rotation=25, ha="right")
    ax.set_ylabel("Recall (mean over 3 seeds)")
    ax.set_title("Per-class recall: where the stabilized CNN wins and loses")
    ax.legend()
    ax.set_ylim(0, 1.05)
    save(fig, "per_class.png")


def wafer_gallery():
    from src.data_loading import load_npz
    data = load_npz(ROOT / "data" / "processed" / "wm811k_deduped.npz")
    cmap = ListedColormap(["#f1fa8c", "#6272a4", "#ff5555"])
    fig, axes = plt.subplots(3, 3, figsize=(7.6, 7.6))
    for ax, cls in zip(axes.ravel(), range(len(CLASS_NAMES))):
        idx = int(np.where(data.labels == cls)[0][0])
        ax.imshow(data.maps[idx], cmap=cmap, vmin=0, vmax=2,
                  interpolation="nearest")
        ax.set_title(f"{CLASS_NAMES[cls]}  (map #{idx})")
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle("WM-811K: one real wafer map per class (deduped set)\n"
                 "yellow = outside wafer, blue = good die, red = failed die")
    save(fig, "wafer_gallery.png")


def cmapss_ranking():
    nasa = load("pass2_cmapss_nasa.json")["models"]
    win = load("pass3_cmapss_wincnn.json")
    models = ["Random forest", "Ridge", "GRU", "Window-CNN"]
    rmse = [nasa["random_forest"]["rmse_cap125"][0], nasa["ridge"]["rmse_cap125"][0],
            nasa["gru"]["rmse_cap125"][0], win["rmse_cap125_mean"]]
    score = [nasa["random_forest"]["nasa"][0], nasa["ridge"]["nasa"][0],
             nasa["gru"]["nasa"][0], win["nasa_mean"]]
    x = np.arange(len(models))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.4, 4.0))
    ax1.bar(x, rmse, 0.6, color="#457b9d")
    ax1.set_xticks(x, models, rotation=20, ha="right")
    ax1.set_ylabel("RMSE (cap 125)")
    ax1.set_title("By RMSE: RF < GRU < window-CNN < ridge")
    ax2.bar(x, score, 0.6, color="#c1666b")
    ax2.set_xticks(x, models, rotation=20, ha="right")
    ax2.set_ylabel("NASA asymmetric score (lower = better)")
    ax2.set_title("By NASA score: RF < ridge < window-CNN < GRU\n"
                  "second place flips with the metric")
    fig.suptitle("C-MAPSS FD001 (aero-engine ANALOGUE): choosing the metric chooses the model")
    save(fig, "cmapss_ranking.png")


def coverage_risk():
    b = load("pass3_branch_b.json")["coverage_risk_seed0"]
    curve = b["curve"]
    cov = sorted((float(k) for k in curve), reverse=True)
    risk = [curve[str(k)] if str(k) in curve else curve[f"{k:.1f}"] for k in cov]
    fig, ax = plt.subplots(figsize=(7.8, 4.2))
    ax.plot(cov, risk, marker="o", ms=3, color="#2a9d8f")
    ax.set_xlabel("Coverage (fraction of maps the model answers)")
    ax.set_ylabel("Risk (error rate on answered maps)")
    ax.set_title("Selective prediction (Branch B, seed 0):\n"
                 "risk falls as the model is allowed to abstain (Alawieh et al.)")
    ax.invert_xaxis()
    save(fig, "coverage_risk.png")


def secom_drift():
    # Quarterly fail rates measured in Pass 1 and recorded in
    # docs/DATA_CARD_SECOM.md (1,567 runs, 104 fails).
    quarters = ["Q1", "Q2", "Q3", "Q4"]
    rates = [13.52, 3.57, 3.32, 6.14]
    fig, ax = plt.subplots(figsize=(7.4, 4.0))
    ax.bar(quarters, rates, color="#c1666b")
    ax.set_ylabel("Fail rate (%)")
    ax.set_title("SECOM: the process itself drifted (fail rate by quarter)\n"
                 "why no fixed threshold chosen on train transfers to test")
    for i, r in enumerate(rates):
        ax.text(i, r + 0.3, f"{r}%", ha="center")
    ax.set_ylim(0, 15.5)
    save(fig, "secom_drift.png")


if __name__ == "__main__":
    head_to_head()
    worst_class()
    per_class()
    wafer_gallery()
    cmapss_ranking()
    coverage_risk()
    secom_drift()
    print("visual report done")
