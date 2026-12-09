# Data Card — WM-811K (real wafer maps)

**Status (2026-12-08): LOADED AND MEASURED.** Ishaan explicitly approved
loading this file on 2026-12-08 ("Yes, load the MIR Lab file and run").
Before loading, the SHA-256 was re-verified and matched the recorded
value exactly (`72060522…72ad`). All numbers in the "Measured" section
below come from the file itself (script:
`scripts/data_quality_wm811k.py`; raw stats:
`docs/wm811k_data_quality.json`). Literature values are marked as such.

## Source — exactly what was used

- **(a) Original source, used successfully:** MIR Lab, National Taiwan
  University (the dataset's creators — Wu, Jang & Chen 2015, REFERENCES.md
  Batch A #1). Direct file, no login, no account:
  `http://mirlab.org/dataset/public/MIR-WM811K.zip`
  - HTTP 200, `Content-Length: 344,542,743`, `Last-Modified: 2022-04-20`,
    server Microsoft-IIS/10.0 (mirlab.org).
  - Downloaded 2026-12-08 to `data/raw/wm811k_mir/MIR-WM811K.zip`
    (git-ignored, never committed).
  - SHA-256 of the zip: `81431a81ceac0e96caef08f50aaecc4970edc56e7df7703ee17fb9e321853eef`
  - Zip integrity test (`zipfile.testzip`): passed (None). Contents:
    `MIR-WM811K/Python/WM811K.pkl` (2,022,961,642 bytes),
    `MIR-WM811K/MATLAB/WM811K.mat` (3,596,549,129 bytes — NOT extracted,
    not needed), plus examples/readmes/screenshots.
- **Extracted file:** `data/raw/WM811K.pkl` (2,022,961,642 bytes)
  - SHA-256: `72060522b054d74b102308482b4c2e491d7cc79086d4d942c8d5b645ee9372ad`
  - Note: this differs from the widely published SHA-256 of the Kaggle
    copy `LSWMD.pkl` (`1d04fccb…e7b5c65`, reported by two independent
    projects). That is expected, not alarming: the MIR original and the
    Kaggle re-upload are different serialisations of the dataset (the
    Kaggle file is ~2.1 GB). The loader accepts either file; provenance
    for THIS project's run is the MIR original above.
- **(b) Zenodo / university mirrors:** not needed — the original source
  worked. (No Zenodo record hosts the full LSWMD/WM811K pickle; Zenodo
  records found were papers about WM-811K, not the dataset.)
- **(c) GitHub / HuggingFace mirrors:** not used. One exists
  (HuggingFace `lslattery/wafer-defect-detection`, `LSWMD.pkl` 2.1 GB,
  uploaded 2022, a Kaggle-copy re-upload) but the original source is
  strictly better provenance, so no mirror was downloaded.
- **Kaggle (`qingyi/wm811k-wafer-map`):** NOT used — it requires a Kaggle
  account/login. No account was created or used.

## Pickle safety checks — what was actually checked (no execution)

Pickle files can execute arbitrary code on load, so before any load:

1. **Size verified:** extracted pickle is exactly the size declared in
   the original zip's directory (2,022,961,642 bytes).
2. **Opcode scan with `pickletools` (parses opcodes, executes nothing):**
   - Protocol 5; 30,312,696 opcodes scanned; first opcodes are the
     standard pandas DataFrame header (`pandas.core.frame / DataFrame`).
   - Only 11 `STACK_GLOBAL` references in the whole file, and every one
     resolves to the standard pandas/numpy reconstruction set:
     `pandas.core.frame.DataFrame`,
     `pandas.core.internals.managers.BlockManager`,
     `pandas._libs.internals._unpickle_block`,
     `numpy.core.multiarray._reconstruct`, `numpy.ndarray`,
     `numpy.dtype`, `numpy.core.numeric._frombuffer`,
     `pandas.core.indexes.base._new_Index`, `pandas Index`,
     `pandas.core.indexes.range.RangeIndex`, `builtins.slice`.
   - **No** `os` / `sys` / `subprocess` / `eval` / `exec` / socket or
     file globals anywhere in the file.
3. **Environment execution-risk flag:** despite the clean scan, this
   environment flagged the extracted file as content that can run code
   during ordinary processing. Per that safeguard, the file has NOT been
   unpickled, and will not be until Ishaan explicitly approves loading
   this specific file (MIR Lab original, SHA-256 above).

## Expected contents (LITERATURE values — not yet measured here)

From Wu, Jang & Chen 2015 and the MIR/Kaggle dataset pages:

- 811,457 wafer maps from 46,393 lots; 172,950 labelled into 9 classes
  (Center, Donut, Edge-Loc, Edge-Ring, Loc, Random, Scratch, Near-Full,
  None); "None" ≈ 85% of labelled maps; maps are 2-D arrays with values
  in {0, 1, 2} at many different native sizes; columns include waferMap,
  failureType, lotName, waferIndex, dieSize, trainTestLabel.

## Measured at first (approved) load — 2026-12-08

File structure: pandas DataFrame, 811,457 rows × 6 columns
(`dieSize, failureType, lotName, trainTestLabel, waferIndex, waferMap`).

- **Total maps:** 811,457. **Distinct lots (all rows):** 46,293
  (literature says 46,393 — the measured value for THIS file is 46,293).
- **Labelled (single-label) rows:** 172,950 — exactly the literature
  count. In this MIR serialization the labelled rows store `failureType`
  as a plain string; the other **638,507 rows are UNLABELLED**, stored
  as a uint64 `array([0, 0])` placeholder. **Multi-label rows: 0**
  (no genuine mixed-type rows are present in this serialization).
  Counting quirk, recorded honestly: the generic `_label_count` helper
  in `src/data_loading.py` counts the `[0, 0]` placeholder as 2 tokens,
  so `load_wm811k`'s report fields call these 638,507 rows
  "multilabel_excluded". The *exclusion itself* is correct either way
  (they are not single-label rows); only the bucket name in that report
  is wrong for this serialization. `scripts/data_quality_wm811k.py`
  classifies them correctly as unlabelled.
- **Class balance before dedupe** (matches literature):
  Center 4,294 · Donut 555 · Edge-Loc 5,189 · Edge-Ring 9,680 ·
  Loc 3,593 · Random 866 · Scratch 1,193 · Near-Full 149 ·
  None 147,431 (85.2% of labelled).
- **Dedupe (before any split, `dedupe_maps`):** 3,238 exact duplicates
  removed; 14 conflicting-label maps (28 rows) dropped entirely;
  **169,684 maps kept**. After dedupe: Center 4,286 · Donut 555 ·
  Edge-Loc 5,151 · Edge-Ring 9,672 · Loc 3,572 · Random 852 ·
  Scratch 1,182 · Near-Full 141 · None 144,273.
  Distinct lots among kept maps: **10,762**.
- **Map sizes:** labelled maps span 346 distinct shapes; rows 15–212
  (median 33), cols 3–204 (median 33). All rows: 632 distinct shapes,
  rows 6–300, cols 3–205. Most common labelled shape: 25×27 (18,781).
  Values check {0,1,2} is enforced by the dedupe loader (it raises on
  any other value; no violation occurred).
- Derived file for later runs (our own, no re-unpickling):
  `data/processed/wm811k_deduped.npz` (git-ignored).

## Pass 1 classical baseline results (real data, full deduped set)

Wu-style features + logistic regression (`configs/pass1_baseline.json`),
full 169,684 deduped maps, 3 seeds (0,1,2), macro-F1 mean ± sample std:

| Split | Model | Macro-F1 | Accuracy (secondary) |
|---|---|---|---|
| Random stratified | always-None | 0.1021 ± 0.0000 | 0.8503 |
| Random stratified | classical logreg | 0.5958 ± 0.0047 | 0.7113 |
| Lot-disjoint | always-None | 0.1024 ± 0.0002 | 0.8545 |
| Lot-disjoint | classical logreg | **0.5991 ± 0.0082** | 0.7131 |

Per-class recall, lot-disjoint (mean over seeds): Center 0.899 ·
Donut 0.919 · Edge-Loc 0.694 · Edge-Ring 0.939 · Loc 0.445 ·
Random 0.904 · Scratch 0.474 · Near-Full 0.955 · None 0.701.

Honest readings: (1) For this feature-based model the lot-disjoint
score is NOT lower than the random score (0.599 vs 0.596) — the
leakage gap seen on synthetic data does not appear for these hand-made
features at this scale; the claim must wait for the CNN comparison.
(2) Loc and Scratch are the weak classes in BOTH splits (~0.44–0.47
recall) — a feature/model limit, not a split artefact. (3) Near-Full
recall looks high (0.955) but its lot-disjoint test support is tiny
(141 maps total in the whole deduped set), so that number is noisy.
(4) Balanced class weighting trades None recall (0.70) for minority
recall — accuracy (0.71) is BELOW the always-None accuracy (0.85)
while macro-F1 is ~6× higher, which is exactly why accuracy is not
the headline. Full rows in `experiments/ledger.csv`.

## SmallWaferCNN on real WM-811K (modest run, 2026-12-08)

`scripts/run_cnn_wm811k.py`: lot-disjoint split ONLY (split seed 0;
random-split CNN deferred — the classical baseline covers the random
split and lot-disjoint is the honest headline), 3 training seeds,
10 epochs, 32×32 nearest-neighbour resize, balanced class weights on
train only. DOCUMENTED subsample for CPU compute, drawn
class-stratified AFTER the split: train capped at 3,000/class
(n = 16,930 of 135,735), test capped at 1,000/class (n = 5,211 of
33,949). **Caveat: the CNN test set is this capped subsample, not the
full test set the classical baseline used — the two macro-F1 numbers
are indicative, not a strict head-to-head.**

Result: macro-F1 **0.6920 ± 0.0215** over 3 seeds (per-seed 0.7091 /
0.6989 / 0.6679), accuracy mean 0.7159 (secondary). Per-class recall
(mean): Center 0.810 · Donut 0.833 · Edge-Loc 0.628 · Edge-Ring 0.929 ·
Loc 0.369 · Random 0.922 · Scratch 0.382 · Near-Full 0.909 ·
None 0.802. Scratch is unstable across seeds (0.14 / 0.21 / 0.80) and
Loc is weak for both model families — those two classes are the
Pass 2 error-analysis target. Per-seed detail:
`experiments/cnn_wm811k_per_seed.json`.

## Licence

No clear licence is stated by MIR Lab for the original release (the
CC0-1.0 tag on the Kaggle copy was set by the Kaggle uploader, not the
authors). Research use only; the dataset is never re-uploaded and never
committed — only this card, the download instructions, and derived
aggregate numbers are kept in the project.
