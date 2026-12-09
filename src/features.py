"""Classical (hand-made) features, in the spirit of Wu et al. 2015.

Wu, Jang & Chen built WM-811K with rotation/scale-invariant hand-made
features — density, geometry, radon-like features — before deep learning
took over (REFERENCES.md Batch A #1). This project's classical baseline
uses the same *family* (density + geometry), re-implemented here:

  - overall failed-die density
  - density in a 3x3 grid of regions (where on the wafer?)
  - density in radial bins (centre vs edge — Donut / Edge-Ring live here)
  - failed density per angular sector (where around the circle?)
  - geometry of the failed set: centroid, spread, bounding box, edge share

These features are computed per map with no fitting, so computing them
before the split cannot leak. (Any *fitted* preprocessing — scaling —
still happens inside the model pipeline, fit on train only.)
"""

from __future__ import annotations

import numpy as np

FEATURE_NAMES = (
    ["density_failed_overall", "frac_dies_on_wafer", "n_failed_log"]
    + [f"grid_density_r{r}c{c}" for r in range(3) for c in range(3)]
    + [f"radial_failed_density_b{b}" for b in range(4)]
    + [f"radial_die_share_b{b}" for b in range(4)]
    + [f"angular_failed_density_s{s}" for s in range(8)]
    + [
        "centroid_row_norm", "centroid_col_norm",
        "spread_row", "spread_col",
        "bbox_row_frac", "bbox_col_frac",
        "edge_failed_share", "centre_failed_share",
        "max_row_failed_density", "max_col_failed_density",
    ]
)


def extract_features(wafer_map: np.ndarray) -> np.ndarray:
    """Feature vector for one wafer map. Order matches FEATURE_NAMES."""
    m = np.asarray(wafer_map)
    rows, cols = m.shape
    on_wafer = m > 0
    failed = m == 2
    n_on = int(on_wafer.sum())
    n_failed = int(failed.sum())

    density_overall = n_failed / n_on if n_on else 0.0
    frac_on = n_on / m.size
    n_failed_log = float(np.log1p(n_failed))

    # 3x3 grid densities (failed / on-wafer within each cell)
    grid = []
    for r in range(3):
        for c in range(3):
            cell_on = on_wafer[r * rows // 3:(r + 1) * rows // 3,
                               c * cols // 3:(c + 1) * cols // 3]
            cell_f = failed[r * rows // 3:(r + 1) * rows // 3,
                            c * cols // 3:(c + 1) * cols // 3]
            grid.append(float(cell_f.sum()) / float(cell_on.sum())
                        if cell_on.sum() else 0.0)

    # Radial bins from wafer centre, normalised by max radius
    cy, cx = (rows - 1) / 2.0, (cols - 1) / 2.0
    yy, xx = np.mgrid[0:rows, 0:cols]
    radius = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
    max_r = radius[on_wafer].max() if n_on else 1.0
    r_norm = radius / max_r if max_r > 0 else radius
    radial_density, radial_share = [], []
    for b in range(4):
        in_bin = on_wafer & (r_norm >= b / 4) & (r_norm < (b + 1) / 4 + (1e-9 if b == 3 else 0))
        radial_density.append(float(failed[in_bin].sum()) / float(in_bin.sum())
                              if in_bin.sum() else 0.0)
        radial_share.append(float(in_bin.sum()) / n_on if n_on else 0.0)

    # Angular sectors (8) — failed density within each sector's dies
    angle = (np.arctan2(yy - cy, xx - cx) + np.pi) / (2 * np.pi)  # 0..1
    angular = []
    for s in range(8):
        in_sector = on_wafer & (angle >= s / 8) & (angle < (s + 1) / 8)
        angular.append(float(failed[in_sector].sum()) / float(in_sector.sum())
                       if in_sector.sum() else 0.0)

    # Geometry of the failed set
    if n_failed:
        fr, fc = np.nonzero(failed)
        centroid_r, centroid_c = fr.mean() / rows, fc.mean() / cols
        spread_r, spread_c = fr.std() / rows, fc.std() / cols
        bbox_r = (fr.max() - fr.min() + 1) / rows
        bbox_c = (fc.max() - fc.min() + 1) / cols
        edge_failed_share = float((r_norm[failed] >= 0.85).mean())
        centre_failed_share = float((r_norm[failed] < 0.3).mean())
    else:
        centroid_r = centroid_c = 0.5
        spread_r = spread_c = 0.0
        bbox_r = bbox_c = 0.0
        edge_failed_share = centre_failed_share = 0.0

    row_density = np.where(on_wafer.sum(axis=1) > 0,
                           failed.sum(axis=1) / np.maximum(on_wafer.sum(axis=1), 1), 0)
    col_density = np.where(on_wafer.sum(axis=0) > 0,
                           failed.sum(axis=0) / np.maximum(on_wafer.sum(axis=0), 1), 0)

    return np.array(
        [density_overall, frac_on, n_failed_log]
        + grid + radial_density + radial_share + angular
        + [centroid_r, centroid_c, spread_r, spread_c, bbox_r, bbox_c,
           edge_failed_share, centre_failed_share,
           float(row_density.max()), float(col_density.max())],
        dtype=np.float64,
    )


def extract_feature_matrix(maps) -> np.ndarray:
    """Feature matrix (N, len(FEATURE_NAMES)) for a list of wafer maps."""
    return np.stack([extract_features(m) for m in maps])
