"""WM-811K data loading.

Dataset: WM-811K / LSWMD (Wu, Jang & Chen 2015 — REFERENCES.md Batch A #1)
  - 811,457 wafer maps from 46,393 lots; 172,950 labelled, 9 classes.
  - Distributed as ``LSWMD.pkl`` (~2.1 GB) via the MIR Lab source / Kaggle
    mirror (dataset: qingyi/wm811k-wafer-map).

========================================================================
PICKLE SAFETY — READ BEFORE LOADING ANYTHING
========================================================================
``LSWMD.pkl`` is a Python pickle. **Unpickling a file executes arbitrary
code embedded in it.** Only ever load a pickle that you downloaded
yourself from the trusted source above, and only from the local path
``data/raw/LSWMD.pkl`` inside this project. :func:`load_wm811k` refuses
paths outside this project's ``data/`` folder for exactly this reason.
Never load a pickle sent by a third party, found in another repo, or
downloaded from a re-upload/mirror you cannot verify.
========================================================================

Download instructions (manual, by the project owner — never automated here):
  1. Obtain LSWMD.pkl from the Kaggle dataset page above (Kaggle account
     required) or the original MIR Lab distribution.
  2. Verify the file came from that trusted source before loading it.
  3. Place it under ``data/raw/`` in this project. That folder is
     git-ignored; the dataset is NEVER committed and NEVER re-uploaded.
     No clear licence is stated on the mirror — research use only.

Loader guarantees (enforced here):
  - Labelled maps only. Unlabelled rows and multi-pattern (mixed) rows
    are excluded and counted (mixed-type is a stated Pass 1 limitation —
    Wang et al. 2020, Batch A #5, is the later-pass multi-label framing).
  - Exact duplicate maps with the same label are removed and counted.
  - A map that appears with two different labels is a conflicting-label
    duplicate: **all** rows for that map are dropped and counted — there
    is no honest way to pick one label.
  - Dedupe happens BEFORE any split (context/README.md hard gates).
  - Every map's values must be in {0, 1, 2} only.
"""

from __future__ import annotations

import pickle
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
DATA_RAW_DIR = DATA_DIR / "raw"
EXPECTED_FILENAME = "LSWMD.pkl"
NUM_CLASSES = 9
CLASS_NAMES = (
    "Center", "Donut", "Edge-Loc", "Edge-Ring", "Loc",
    "Random", "Scratch", "Near-Full", "None",
)

# WM-811K spells labels a few ways across releases.
_LABEL_ALIASES = {
    "center": "Center",
    "donut": "Donut",
    "edge-loc": "Edge-Loc",
    "edge loc": "Edge-Loc",
    "edge-ring": "Edge-Ring",
    "edge ring": "Edge-Ring",
    "loc": "Loc",
    "random": "Random",
    "scratch": "Scratch",
    "near-full": "Near-Full",
    "near full": "Near-Full",
    "nearfull": "Near-Full",
    "none": "None",
    "no failure": "None",
    "nofailure": "None",
}


@dataclass
class DedupeReport:
    n_input: int = 0
    n_unlabelled_excluded: int = 0
    n_multilabel_excluded: int = 0
    n_exact_duplicates_removed: int = 0
    # Rows dropped because their map appeared with >1 label
    # (the originally kept row plus every conflicting row).
    n_conflicting_rows_removed: int = 0
    n_conflicting_maps: int = 0
    n_kept: int = 0

    def as_dict(self) -> dict:
        return dict(vars(self))


@dataclass
class WaferData:
    """Labelled, deduped wafer maps.

    maps:   list of 2-D numpy arrays, values in {0, 1, 2}, shapes may vary
    labels: int array, index into CLASS_NAMES
    lots:   list of lot ID strings, one per map (needed for lot split)
    report: DedupeReport with every exclusion counted
    """

    maps: list
    labels: np.ndarray
    lots: list
    report: DedupeReport = field(default_factory=DedupeReport)

    def __len__(self) -> int:
        return len(self.maps)


def _normalise_label(raw) -> str | None:
    """Map one raw WM-811K label value to a CLASS_NAMES entry, or None."""
    if raw is None:
        return None
    # LSWMD stores failureType as e.g. np.array([['Center']]) or a list.
    arr = np.asarray(raw, dtype=object).ravel()
    values = [str(v).strip() for v in arr if str(v).strip()]
    if len(values) != 1:
        return None  # 0 = unlabelled, >1 = mixed — caller distinguishes
    return _LABEL_ALIASES.get(values[0].lower())


def _label_count(raw) -> int:
    if raw is None:
        return 0
    arr = np.asarray(raw, dtype=object).ravel()
    return len([v for v in arr if str(v).strip()])


def dedupe_maps(maps: Sequence, labels: Sequence[int],
                lots: Sequence) -> WaferData:
    """Remove exact duplicates; drop conflicting-label maps entirely.

    This is the single dedupe implementation used by every source
    (pickle, npz, in-memory arrays) so the counts are comparable.
    """
    report = DedupeReport(n_input=len(maps))
    kept: dict[bytes, int] = {}       # map key -> index into out lists
    poisoned: set[bytes] = set()      # keys seen with >1 label
    out_maps: list = []
    out_labels: list[int] = []
    out_lots: list = []

    for wafer_map, label, lot in zip(maps, labels, lots):
        wafer_map = np.asarray(wafer_map)
        if wafer_map.ndim != 2:
            raise ValueError(f"wafer map must be 2-D, got shape {wafer_map.shape}")
        bad = set(np.unique(wafer_map)) - {0, 1, 2}
        if bad:
            raise ValueError(f"wafer map has values outside {{0,1,2}}: {bad}")
        key = wafer_map.shape.__repr__().encode() + wafer_map.astype(np.uint8).tobytes()

        if key in poisoned:
            report.n_conflicting_rows_removed += 1
            continue
        if key in kept:
            prev = kept[key]
            if out_labels[prev] == int(label):
                report.n_exact_duplicates_removed += 1
                continue
            # Conflict: drop the previously kept row as well.
            report.n_conflicting_maps += 1
            report.n_conflicting_rows_removed += 2
            poisoned.add(key)
            del kept[key]
            out_maps[prev] = None  # tombstone, filtered below
            continue
        kept[key] = len(out_maps)
        out_maps.append(wafer_map)
        out_labels.append(int(label))
        out_lots.append(str(lot))

    final_maps, final_labels, final_lots = [], [], []
    for wafer_map, label, lot in zip(out_maps, out_labels, out_lots):
        if wafer_map is not None:
            final_maps.append(wafer_map)
            final_labels.append(label)
            final_lots.append(lot)
    report.n_kept = len(final_maps)
    return WaferData(maps=final_maps,
                     labels=np.asarray(final_labels, dtype=np.int64),
                     lots=final_lots, report=report)


def load_from_arrays(maps: Sequence, labels: Sequence, lots: Sequence) -> WaferData:
    """Load from in-memory arrays (used by tests and the npz path).

    labels may be integer class indices or label-name strings.
    """
    int_labels = []
    for lab in labels:
        if isinstance(lab, str):
            name = _LABEL_ALIASES.get(lab.strip().lower())
            if name is None:
                raise ValueError(f"unknown label name: {lab!r}")
            int_labels.append(CLASS_NAMES.index(name))
        else:
            int_labels.append(int(lab))
    return dedupe_maps(list(maps), int_labels, list(lots))


def load_npz(path: str | Path) -> WaferData:
    """Load a plain .npz source: keys ``maps`` (object or stacked array),
    ``labels`` (ints or names), ``lots``. Safe format — no code execution,
    which is why the synthetic/test path uses it instead of pickle.
    """
    with np.load(Path(path), allow_pickle=True) as z:
        maps = list(z["maps"])
        labels = list(z["labels"])
        lots = list(z["lots"])
    return load_from_arrays(maps, labels, lots)


def dataset_path() -> Path:
    """Where the trusted WM-811K pickle is expected to live."""
    return DATA_RAW_DIR / EXPECTED_FILENAME


def load_wm811k(path: str | Path | None = None) -> WaferData:
    """Load the real WM-811K LSWMD pickle from this project's data/ folder.

    See the module docstring: pickle loading executes code, so the path
    must resolve inside ``data/`` and must be a file you obtained from
    the trusted MIR Lab / Kaggle source yourself.
    """
    p = Path(path) if path is not None else dataset_path()
    p = p.resolve()
    if DATA_DIR.resolve() not in p.parents:
        raise ValueError(
            f"Refusing to unpickle {p}: WM-811K pickle must live under "
            f"{DATA_DIR} (pickle files can execute code — trusted local "
            "path only)."
        )
    if not p.exists():
        raise FileNotFoundError(
            f"{p} not found. Follow the download instructions in "
            "src/data_loading.py (manual download, never committed)."
        )
    with open(p, "rb") as fh:
        raw = pickle.load(fh)  # noqa: S301 — trusted local path only, see above

    # LSWMD is a pandas DataFrame; accept a plain list of dicts too.
    if hasattr(raw, "to_dict"):
        records = raw.to_dict("records")
    else:
        records = list(raw)

    maps, labels, lots = [], [], []
    report_extra = {"unlabelled": 0, "multilabel": 0}
    for rec in records:
        raw_label = rec.get("failureType", rec.get("failureNum"))
        n_labels = _label_count(raw_label)
        if n_labels == 0:
            report_extra["unlabelled"] += 1
            continue
        if n_labels > 1:
            report_extra["multilabel"] += 1
            continue
        name = _normalise_label(raw_label)
        if name is None:
            report_extra["unlabelled"] += 1
            continue
        maps.append(np.asarray(rec["waferMap"]))
        labels.append(CLASS_NAMES.index(name))
        lots.append(str(rec.get("lotName", "unknown-lot")))

    data = dedupe_maps(maps, labels, lots)
    data.report.n_unlabelled_excluded = report_extra["unlabelled"]
    data.report.n_multilabel_excluded = report_extra["multilabel"]
    # n_input should describe the whole file, not just labelled rows.
    data.report.n_input = len(records)
    return data
