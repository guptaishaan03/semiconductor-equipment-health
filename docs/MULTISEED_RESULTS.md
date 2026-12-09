# Multi-Seed Results — SECOM (5 seeds) + C-MAPSS FD001 (3 seeds)

Date: 2026-12-09 · Commit: local-staging · Runner: `scripts/run_multiseed.py`
(reuses the existing SECOM pipeline via `run_secom.run_one_seed`; C-MAPSS
official-test evaluation rebuilt from the adapter functions with the seed
threaded into the random forest).

Why: the SECOM and C-MAPSS chapters were single-seed (seed 0) smoke runs.
Hard gate 2 (context/README.md, Pineau et al. 2021): headline numbers are
mean ± std over 3–5 seeds. All values below are mean ± sample std (ddof=1)
unless a per-seed list is shown. Full per-seed data:
`experiments/multiseed_results.json`; summary rows appended to
`experiments/ledger.csv`.

## SECOM — seeds 0–4, both splits, both models

Operating point (unchanged from the single-seed run): threshold set on
TRAIN scores for 5% false-alarm rate, applied unchanged to test. Split
before preprocessing; imputation / variance threshold / SelectKBest /
scaling fit on train only.

### Random stratified split

| Model | PR-AUC | Recall @thr | Achieved test FAR | Geometric mean |
|---|---|---|---|---|
| Logistic regression | 0.1616 ± 0.0514 | 0.2000 ± 0.1233 | 0.0737 ± 0.0092 | 0.4136 ± 0.1315 |
| Random forest | **0.2439 ± 0.1082** | **0.5714 ± 0.2333** | 0.1857 ± 0.0277 | **0.6684 ± 0.1306** |

Per-seed PR-AUC — logreg: [0.1103, 0.2121, 0.1369, 0.2217, 0.1272];
RF: [0.2639, 0.3710, 0.1631, 0.3144, 0.1069].

### Time-based split (train = earliest 80%, test = latest 20%)

| Model | PR-AUC | Recall @thr | Achieved test FAR | Geometric mean |
|---|---|---|---|---|
| Logistic regression | **0.1482 ± 0.0000** | 0.0588 ± 0.0000 | 0.0168 ± 0.0000 | 0.2405 ± 0.0000 |
| Random forest | 0.0929 ± 0.0128 | **0.1647 ± 0.0767** | 0.0815 ± 0.0125 | **0.3782 ± 0.0970** |

Per-seed PR-AUC — logreg: [0.1482 ×5]; RF: [0.1014, 0.0941, 0.0800, 0.1089, 0.0801].

Notes:
- The time split is deterministic and logistic regression has no random
  component, so its time-split std is exactly 0 — expected, not a bug.
  Only the random forest varies across seeds on that split.
- The train-set 5% FAR target still does not transfer: RF achieves
  18.6% ± 2.8% test FAR (random) and 8.2% ± 1.3% (time). The earlier
  FAILURES.md rule stands: achieved FAR is always reported next to target.

### Ranking-flip verdict: **THE FLIP HOLDS**

Seed 0 said: RF beats logreg on the random split (0.264 vs 0.110) but
loses on the time split (0.101 vs 0.148). Over 5 seeds, on mean PR-AUC:

- Random split: RF 0.2439 > logreg 0.1616 — RF wins. ✔
- Time split: RF 0.0929 < logreg 0.1482 — RF loses. ✔
- The full flip appears in **4 of 5 individual seeds**. The exception is
  seed 4, where on the random split RF (0.1069) also fell below logreg
  (0.1272) — i.e. RF's random-split advantage is real on average but
  high-variance (std 0.1082, the largest in the table), while its
  time-split deficit is consistent (below logreg in all 5 seeds).

So the earlier headline was **not** a one-seed artefact — no FAILURES.md
entry for a seed artefact is warranted. The honest refinement the
multi-seed run adds: RF's random-split win is unstable across seeds;
its time-split loss is not.

## C-MAPSS FD001 — official test set, seeds 0–2 (analogue data)

C-MAPSS is simulated aero-engine data — **NOT semiconductor data**
(Saxena et al. 2008). Evaluation: train on all 100 train engines
(anchor step 5, window-30 last + mean/std features), predict each test
engine at its last cycle, RUL cap 125 stated on every number
(Ramasso & Saxena 2014). The seed drives the random forest; the engine
split seed is irrelevant here because the official test engines are
fixed and disjoint by construction (the runner's `--seed` also drives
the held-out-engine split in the A-evaluation of `run_cmapss.py`).

| Model | RMSE cap125 | RMSE uncapped | NASA score |
|---|---|---|---|
| Constant (train mean, no seed) | 41.57 | 42.74 | 29,639.8 |
| Ridge | 18.4825 ± 0.0000 | 19.8681 ± 0.0000 | 819.0 ± 0.0 |
| Random forest | **16.8944 ± 0.0726** | **18.0286 ± 0.0463** | **733.6 ± 27.5** |

Per-seed RF cap125 RMSE: [16.8428, 16.8629, 16.9774]. Ridge is
deterministic (std exactly 0 — the 3 runs are identical, as expected).
Seed-0 values reproduce the earlier single-seed smoke run exactly
(RF cap125 16.84, uncapped 17.99, NASA 702.1), confirming the multi-seed
harness runs the same pipeline. RF seed variance on this evaluation is
small (±0.07), so the single-seed RF number was representative — unlike
the GRU comparison in FAILURES.md, where seed choice alone would have
manufactured a win.

## What changed in code

- `scripts/run_secom.py`: added `--seed` (default 0 — default behaviour
  unchanged) and factored the per-seed run into `run_one_seed(seed)`;
  the seed drives the stratified split and the random forest.
- `scripts/run_cmapss.py`: `_fit_predict` now takes `seed` (default 0)
  and passes it to the random forest; `main` forwards `--seed` (which
  already drove the engine split). Default behaviour unchanged.
- `scripts/run_multiseed.py`: new driver (this run). Appends summary
  rows only — it does not rewrite the ledger or any data card.
- No adapter logic was touched (`src/adapters/secom.py`,
  `src/adapters/cmapss.py` unchanged); no `docs/DATA_CARD_*` file was
  edited by this work.

## Pending record-keeping (not done by this run)

- The dated README snapshot entry for this multi-seed run has **not**
  been added: during this session the README.md read was flagged by an
  execution-risk check, and the file was not edited on that basis.
  This document is the record of the run until that entry is added
  with approval.
