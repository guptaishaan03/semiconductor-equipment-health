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


def resize_wafer_map_maxpool(wafer_map: np.ndarray,
                             size: tuple[int, int] = DEFAULT_SIZE) -> np.ndarray:
    """Block max-pool resize (Pass 3, Branch A): a failed die is never
    sampled away.

    The map is partitioned into a grid of blocks (one per output cell) and
    each block takes its MAXIMUM die state. Die states are ordered
    0 (outside) < 1 (good) < 2 (failed), so a block containing even one
    failed die comes out failed, and a block with any wafer body comes out
    body. Nearest-neighbour resize, by contrast, samples one die per block
    and can drop a 1-2-die-wide scratch entirely — the destruction the
    Pass 2 ablation is measuring. Output values stay in {0, 1, 2}.
    Implemented with np.maximum.reduceat (C-speed block maxima).
    """
    wafer_map = np.asarray(wafer_map)
    if wafer_map.ndim != 2:
        raise ValueError(f"wafer map must be 2-D, got shape {wafer_map.shape}")
    out_rows, out_cols = size
    in_rows, in_cols = wafer_map.shape
    row_edges = (np.arange(out_rows + 1) * in_rows) // out_rows
    col_edges = (np.arange(out_cols + 1) * in_cols) // out_cols
    row_edges[-1] = in_rows
    col_edges[-1] = in_cols
    out = np.maximum.reduceat(wafer_map, row_edges[:-1], axis=0)
    out = np.maximum.reduceat(out, col_edges[:-1], axis=1)
    return out


def resize_batch_maxpool(maps, size: tuple[int, int] = DEFAULT_SIZE) -> np.ndarray:
    """Max-pool resize a list of wafer maps to a stacked uint8 array."""
    return np.stack([resize_wafer_map_maxpool(m, size) for m in maps]).astype(np.uint8)


def prep_split(maps, idxs, size: tuple[int, int] = DEFAULT_SIZE,
               maxpool: bool = False) -> np.ndarray:
    """Resize ONLY the given map indices to a float32 (N, 1, H, W) array
    scaled to 0 / 0.5 / 1.

    Memory rule (Pass 2 post-mortem, FAILURES.md): the old pattern
    ``(resize_batch(all_maps) / 2.0).astype(np.float32)`` resized all
    169,684 maps and divided a uint8 array, which numpy promotes to
    float64 — a ~5.6 GB temporary at 64x64 that OOM-killed the CNN64
    stage repeatedly. Resizing only the split's indices and converting
    to float32 BEFORE the (in-place) divide keeps the peak near the
    final array size. Values are identical per map: resize is a
    per-map deterministic operation.
    """
    fn = resize_batch_maxpool if maxpool else resize_batch
    arr = fn([maps[i] for i in idxs], size=size).astype(np.float32)
    arr /= 2.0
    return arr[:, None, :, :]
