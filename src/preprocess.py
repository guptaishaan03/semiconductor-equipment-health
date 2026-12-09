"""Wafer-map preprocessing.

One rule, from the proposal: resize with NEAREST-NEIGHBOUR only.
Wafer-map values are die states {0 = outside wafer, 1 = good die,
2 = failed die}. Bilinear/bicubic resizing would invent values like
1.37 that are not a die state and never existed on a real wafer.
"""

from __future__ import annotations

import numpy as np

DEFAULT_SIZE = (32, 32)


def resize_wafer_map(wafer_map: np.ndarray,
                     size: tuple[int, int] = DEFAULT_SIZE) -> np.ndarray:
    """Nearest-neighbour resize to ``size`` (rows, cols).

    Output values are a subset of the input values, dtype preserved.
    """
    wafer_map = np.asarray(wafer_map)
    if wafer_map.ndim != 2:
        raise ValueError(f"wafer map must be 2-D, got shape {wafer_map.shape}")
    out_rows, out_cols = size
    in_rows, in_cols = wafer_map.shape
    row_idx = (np.arange(out_rows) * in_rows) // out_rows
    col_idx = (np.arange(out_cols) * in_cols) // out_cols
    return wafer_map[np.ix_(row_idx, col_idx)]


def resize_batch(maps, size: tuple[int, int] = DEFAULT_SIZE) -> np.ndarray:
    """Resize a list of wafer maps to a stacked uint8 array (N, H, W)."""
    return np.stack([resize_wafer_map(m, size) for m in maps]).astype(np.uint8)
