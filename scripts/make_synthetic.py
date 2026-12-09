"""Generate SYNTHETIC wafer maps for the Pass 1 pipeline smoke test.

These are NOT real data and must never be reported as such. They exist to
prove the pipeline end to end (load -> dedupe -> split both ways -> train
-> evaluate -> ledger) before the real WM-811K download.

Design, deliberately WM-811K-like in spirit:
  - 9 classes, heavy imbalance (None ~50%, Near-Full rare).
  - Every map belongs to a lot. Each lot has its own pattern rotation
    angle and background noise rate — a lot "signature". A random split
    leaks that signature across train/test; a lot-disjoint split does
    not. That is exactly the gap this smoke test exists to measure.
  - 10 exact-duplicate rows and 5 conflicting-label duplicates are
    injected on purpose, to prove dedupe counts them.

Output: data/synthetic/synthetic_v1.npz  (data/ is git-ignored)
Run:    python scripts/make_synthetic.py [--seed 0] [--n 600]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.data_loading import CLASS_NAMES  # noqa: E402

OUT_PATH = (Path(__file__).resolve().parent.parent
            / "data" / "synthetic" / "synthetic_v1.npz")

# Class mix, in spirit like WM-811K: None dominates, Near-Full is rare.
CLASS_WEIGHTS = {
    "None": 0.50, "Center": 0.08, "Donut": 0.06, "Edge-Loc": 0.08,
    "Edge-Ring": 0.08, "Loc": 0.07, "Random": 0.06, "Scratch": 0.05,
    "Near-Full": 0.02,
}


def _base_map(rng: np.random.Generator, size: int) -> np.ndarray:
    """Circular wafer: 0 outside, 1 = good die."""
    yy, xx = np.mgrid[0:size, 0:size]
    c = (size - 1) / 2.0
    inside = (yy - c) ** 2 + (xx - c) ** 2 <= c ** 2
    return np.where(inside, 1, 0).astype(np.uint8)


def _pattern(rng, size, label, lot_angle, noise):
    m = _base_map(rng, size)
    yy, xx = np.mgrid[0:size, 0:size]
    c = (size - 1) / 2.0
    r = np.sqrt((yy - c) ** 2 + (xx - c) ** 2) / c  # 0 centre .. 1 edge
    ang = np.arctan2(yy - c, xx - c)
    on = m == 1

    def fail(mask, p=0.9):
        sel = on & mask & (rng.random((size, size)) < p)
        m[sel] = 2

    if label == "Center":
        fail(r < 0.35)
    elif label == "Donut":
        fail((r > 0.35) & (r < 0.6))
    elif label == "Edge-Ring":
        fail(r > 0.82)
    elif label == "Near-Full":
        fail(np.ones_like(on, dtype=bool), p=0.85)
    elif label == "Random":
        fail(np.ones_like(on, dtype=bool), p=0.12)
    elif label == "Edge-Loc":
        # Localised edge cluster around the lot's signature angle.
        d = np.abs((ang - lot_angle + np.pi) % (2 * np.pi) - np.pi)
        fail((r > 0.65) & (d < 0.6))
    elif label == "Loc":
        lr, lc = c + rng.uniform(-0.3, 0.3) * size, c + rng.uniform(-0.3, 0.3) * size
        fail((yy - lr) ** 2 + (xx - lc) ** 2 < (0.22 * size) ** 2)
    elif label == "Scratch":
        # A line through the wafer, rotated by the lot's signature angle.
        dist = np.abs((xx - c) * np.sin(lot_angle) - (yy - c) * np.cos(lot_angle)
                      + rng.uniform(-1, 1))
        fail(dist < 0.8, p=0.95)
    # Background noise: random failed dies at the lot's noise rate.
    noisy = on & (m == 1) & (rng.random((size, size)) < noise)
    m[noisy] = 2
    return m


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n", type=int, default=600)
    ap.add_argument("--out", type=str, default=str(OUT_PATH))
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    names = list(CLASS_WEIGHTS)
    weights = np.array([CLASS_WEIGHTS[n] for n in names])
    weights = weights / weights.sum()

    n_lots = 60
    lot_angle = {f"lot-{i:03d}": rng.uniform(-np.pi, np.pi) for i in range(n_lots)}
    lot_noise = {f"lot-{i:03d}": rng.uniform(0.0, 0.03) for i in range(n_lots)}

    maps, labels, lots = [], [], []
    for i in range(args.n):
        lot = f"lot-{i % n_lots:03d}"
        label = str(rng.choice(names, p=weights))
        size = int(rng.integers(22, 31))
        maps.append(_pattern(rng, size, label, lot_angle[lot], lot_noise[lot]))
        labels.append(label)
        lots.append(lot)

    # Inject duplicates on purpose: 10 exact, 5 conflicting-label.
    for k in range(10):
        maps.append(maps[k].copy()); labels.append(labels[k]); lots.append(lots[k])
    for k in range(10, 15):
        other = "None" if labels[k] != "None" else "Center"
        maps.append(maps[k].copy()); labels.append(other); lots.append(lots[k])

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out,
             maps=np.array(maps, dtype=object),
             labels=np.array(labels),
             lots=np.array(lots))
    print(f"SYNTHETIC data written: {out}  rows={len(maps)} "
          f"(incl. 10 exact + 5 conflicting injected duplicates)")


if __name__ == "__main__":
    main()
