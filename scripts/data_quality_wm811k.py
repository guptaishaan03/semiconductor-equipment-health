"""Data-quality pass for the REAL WM-811K file (MIR Lab original).

Approved load: Ishaan explicitly approved loading data/raw/WM811K.pkl on
2026-12-08 ("Yes, load the MIR Lab file and run") after the opcode scan
and SHA-256 were recorded in docs/DATA_CARD_WM811K.md. The caller must
verify the hash before running this script (see DATA_CARD).

Outputs:
  docs/wm811k_data_quality.json     — all measured counts/stats
  data/processed/wm811k_deduped.npz — labelled, deduped maps/labels/lots
                                      (our own derived file, so later runs
                                      never need to re-unpickle)
"""

from __future__ import annotations

import json
import pickle
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.data_loading import CLASS_NAMES, _label_count, _normalise_label, dedupe_maps  # noqa: E402
from src.features import extract_features  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "data" / "raw" / "WM811K.pkl"
OUT_JSON = ROOT / "docs" / "wm811k_data_quality.json"
OUT_NPZ = ROOT / "data" / "processed" / "wm811k_deduped.npz"


def size_stats(shapes):
    rows = np.array([s[0] for s in shapes])
    cols = np.array([s[1] for s in shapes])
    top = Counter(shapes).most_common(10)
    return {
        "n_unique_shapes": int(len(set(shapes))),
        "rows_min": int(rows.min()), "rows_median": float(np.median(rows)),
        "rows_max": int(rows.max()),
        "cols_min": int(cols.min()), "cols_median": float(np.median(cols)),
        "cols_max": int(cols.max()),
        "top10_shapes": [[f"{r}x{c}", int(n)] for (r, c), n in top],
    }


def main() -> None:
    t0 = time.time()
    print(f"loading {SRC} ...", flush=True)
    with open(SRC, "rb") as fh:
        df = pickle.load(fh)  # noqa: S301 — approved MIR file, hash verified
    print(f"loaded in {time.time()-t0:.1f}s; type={type(df).__name__} "
          f"shape={getattr(df, 'shape', None)} columns={list(df.columns)}",
          flush=True)

    maps_col = df["waferMap"]
    labels_col = df["failureType"]
    lots_col = df["lotName"] if "lotName" in df.columns else [None] * len(df)

    stats: dict = {"n_total_maps": int(len(df)),
                   "columns": [str(c) for c in df.columns]}
    stats["n_distinct_lots_all_rows"] = int(len(set(str(x) for x in lots_col)))

    raw_class_counts: Counter = Counter()
    n_unlabelled = n_multilabel = n_unknown = 0
    shapes_all, shapes_labelled = [], []
    maps, labels, lots = [], [], []
    for wm, raw_label, lot in zip(maps_col, labels_col, lots_col):
        wm = np.asarray(wm)
        shapes_all.append(wm.shape)
        # MIR serialization quirk: unlabelled rows carry a uint64
        # array([0, 0]) placeholder in failureType, NOT a multi-label
        # value. _label_count would miscount it as 2 tokens, so classify
        # numeric-ndarray placeholders as unlabelled here.
        if isinstance(raw_label, np.ndarray) and raw_label.dtype != object:
            n_unlabelled += 1
            continue
        n_lab = _label_count(raw_label)
        if n_lab == 0:
            n_unlabelled += 1
            continue
        if n_lab > 1:
            n_multilabel += 1
            continue
        name = _normalise_label(raw_label)
        if name is None:
            n_unknown += 1
            continue
        raw_class_counts[name] += 1
        shapes_labelled.append(wm.shape)
        maps.append(wm)
        labels.append(CLASS_NAMES.index(name))
        lots.append(str(lot))
    stats["n_single_label_rows_before_dedupe"] = int(len(maps))
    stats["n_unlabelled_excluded"] = int(n_unlabelled)
    stats["n_multilabel_excluded"] = int(n_multilabel)
    stats["n_unknown_label_excluded"] = int(n_unknown)
    stats["raw_class_counts_before_dedupe"] = {
        name: int(raw_class_counts.get(name, 0)) for name in CLASS_NAMES}
    stats["map_size_distribution_all_rows"] = size_stats(shapes_all)
    stats["map_size_distribution_labelled_rows"] = size_stats(shapes_labelled)
    del shapes_all, shapes_labelled
    print("raw pass done:", json.dumps({k: stats[k] for k in
          ("n_total_maps", "n_single_label_rows_before_dedupe",
           "n_unlabelled_excluded", "n_multilabel_excluded")}), flush=True)

    print("deduping ...", flush=True)
    data = dedupe_maps(maps, labels, lots)
    stats["dedupe_report"] = data.report.as_dict()
    stats["class_counts_after_dedupe"] = {
        CLASS_NAMES[i]: int((data.labels == i).sum())
        for i in range(len(CLASS_NAMES))}
    stats["n_distinct_lots_after_dedupe"] = int(len(set(data.lots)))
    print("dedupe report:", stats["dedupe_report"], flush=True)
    print("class counts after dedupe:", stats["class_counts_after_dedupe"],
          flush=True)

    # Feature-extraction timing sample (for the classical run estimate)
    sample = data.maps[:300]
    t1 = time.time()
    for m in sample:
        extract_features(m)
    per_map = (time.time() - t1) / len(sample)
    stats["feature_extract_seconds_per_map_sample300"] = round(per_map, 5)
    stats["feature_extract_estimated_total_minutes"] = round(
        per_map * len(data) / 60.0, 1)
    print(f"feature timing: {per_map*1000:.1f} ms/map, est total "
          f"{stats['feature_extract_estimated_total_minutes']} min", flush=True)

    OUT_NPZ.parent.mkdir(parents=True, exist_ok=True)
    np.savez(OUT_NPZ,
             maps=np.array(data.maps, dtype=object),
             labels=data.labels,
             lots=np.array(data.lots, dtype=object))
    stats["deduped_npz_saved"] = str(OUT_NPZ)
    OUT_JSON.write_text(json.dumps(stats, indent=2))
    print(f"saved {OUT_JSON} and {OUT_NPZ} in {time.time()-t0:.1f}s total",
          flush=True)


if __name__ == "__main__":
    main()
