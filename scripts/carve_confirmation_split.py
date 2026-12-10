"""Carve the Pass 3 confirmation split (lot-disjoint, split seed 1).

From the Pass 2 self-critique: every pass so far tuned against the
same seed-0 test side (adaptive overfitting risk). This script records
the seed-1 lot-disjoint split indices ONCE; its test side stays
untouched until the final confirmation run. Only indices + lot counts
are saved — no model ever trains or evaluates on it here.
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.data_loading import load_npz  # noqa: E402
from src.splits import lot_disjoint_split  # noqa: E402

data = load_npz(ROOT / "data" / "processed" / "wm811k_deduped.npz")
tr, te = lot_disjoint_split(list(data.lots), test_fraction=0.2, seed=1)
np.savez(ROOT / "data" / "processed" / "confirmation_split_seed1.npz",
         train_idx=np.asarray(tr), test_idx=np.asarray(te))
meta = {"split_seed": 1, "train_n": len(tr), "test_n": len(te),
        "rule": "test side UNTOUCHED until the final confirmation run; "
                "used exactly once; if the headline gain does not "
                "replicate here, the write-up says so"}
(ROOT / "experiments" / "confirmation_split_seed1.json").write_text(
    json.dumps(meta, indent=2))
print(json.dumps(meta))
