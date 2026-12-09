# Data Card — Tennessee Eastman Process (Rieth et al. 2017)

**Source:** Harvard Dataverse, doi:10.7910/DVN/6C3JR1, **CC0**,
downloaded 2026-12-08 (`data/raw/tep/`, never committed). Files are
.RData, read in Python with pyreadr (installed in the venv).
**Chapter role:** multivariate time series family (DATASETS.md
rank 2) — many independent runs per fault. Adapter:
`src/adapters/tep.py`, runner: `scripts/run_tep.py`, config:
`configs/tep_baseline.json`.
**What it is:** a *simulated* chemical plant (not real plant data,
not semiconductor data). Per Rieth et al., in faulty runs the fault
is introduced part-way through the run (sample 161 of 500 in
training) — a run is one trajectory with a normal head and a faulty
tail. Run-level classification here answers "did this run develop
fault X", not online detection.

## Files and shape (counted from the downloaded data)

| File | Rows | Runs | Samples/run | Faults |
|---|---|---|---|---|
| TEP_FaultFree_Training.RData (24 MB) | 250,000 | 500 | 500 | 0 only |
| TEP_Faulty_Training.RData (494 MB) | 5,000,000 | 10,000 | 500 | 1–20, 500 runs each |
| TEP_FaultFree_Testing.RData (47 MB) | 480,000 | 500 | 960 | 0 only |
| TEP_Faulty_Testing.RData (837 MB) | not counted — see note | — | 960 (documented) | 1–20 (documented) |

Each row: faultNumber, simulationRun, sample + 52 variables
(xmeas_1..41 measured, xmv_1..11 manipulated).
**Note on the faulty testing file:** it downloaded completely
(836,882,037 bytes, byte-exact vs the Dataverse record) but a full
in-memory pyreadr read of its ~10.1M rows was OOM-killed in this
environment (see FAILURES.md). Its counts above are the record's
documented shape, not counted values — labelled as such, not
presented as measured. The split evaluation below uses the two
training files only, so no result depends on that file.

## Data quality (adapter report, counted on the training files)

- Missing cells: **0** of 273,000,000 sensor cells (both training files)
- Constant variables: **none** in either training file
- Duplicate (fault, run, sample) rows: **0**
- Runs per fault: exactly **500 for every fault 0–20** — perfectly
  balanced at run level by construction (simulated data; real fab
  data will never look like this, and the card says so)

## Evaluation design

- **Split by composite run** (fault, simulationRun): 7,350 train /
  3,150 test runs, stratified by fault, seed 0. Never by row — a row
  split would leak the same simulation trajectory into both sides.
- Features: per-run mean + std of the 52 variables (104 features),
  computed within each run only. Scaling fit on train runs only,
  inside sklearn Pipelines.
- Tasks: binary fault-vs-normal first (headline = binary macro-F1 —
  normal is only 500 of 10,500 runs, so accuracy flatters the fault
  class), then 21-class multiclass (headline = macro-F1), with
  per-fault recall printed in full.

## Baseline results (single seed 0 — smoke, NOT headline claims)

Binary (test: 150 normal + 3,000 faulty runs):

| Model | Binary macro-F1 | Fault F1 | Fault precision / recall | Balanced acc |
|---|---|---|---|---|
| always_normal (floor) | 0.046* | 0.000 | — / 0.000 | 0.500 |
| logistic_regression | 0.659 | 0.919 | 1.000 / 0.849 | 0.925 |
| random_forest | 0.673 | 0.963 | 0.972 / 0.954 | 0.704 |

*ledger value: always-normal macro-F1 = mean of normal-class F1
0.091 and fault-class F1 0.0.

Multiclass random forest: **macro-F1 0.899**, accuracy 0.898 (secondary).
Per-fault recall (test): most faults 0.89–1.00, but **fault 0 (normal)
0.16** and **fault 9: 0.15**, fault 15: 0.76, fault 10: 0.91,
fault 16: 0.89. Fault 3 — often cited as near-undetectable for
*online detection* — scored 0.98 here at run level with full-run
summary stats; the two tasks are different and this card does not
blur them.

Plain read: (1) telling "a fault happened" is easy (fault F1 ~0.96);
telling "this run was truly normal" is hard — the random forest
calls most normal runs faulty (normal recall 0.16 multiclass,
balanced accuracy 0.70 binary), which is exactly the false-alarm
failure mode a fab cares about. (2) Fault 9 is the genuinely hard
fault at run level too. Full rows: experiments/ledger.csv.
