# Data Card — SECOM (fab sensor pass/fail)

Generated from the real download, 2026-12-08, by `src/adapters/secom.py`.
Numbers below are counted from the data, not copied from the UCI page —
where they agree with UCI, that is a check, not the source.

## Source

- **SECOM**, McCann & Johnston (2008), UCI Machine Learning Repository.
  DOI 10.24432/C54305, **CC BY 4.0**. Downloaded from UCI
  (`archive.ics.uci.edu/static/public/179/secom.zip`, ~1.9 MB zip) into
  `data/raw/secom/` — data is gitignored, never committed.
- Files: `secom.data` (1,567 rows × 590 sensor values, space-separated,
  `NaN` = missing) + `secom_labels.data` (label −1 pass / +1 fail, and a
  timestamp per row).
- REFERENCES.md Batch B #15. Sensor names are anonymised in the source —
  no units, no tool, no process step. **No sensor can be named, so no
  engineering story is told about any individual sensor in this project.**

## Common shape (what the adapter emits)

`run_id, timestamp, time_order, group, sensor_000 … sensor_589, y`
— `group` is the chronological quarter (1–4) of the timeline;
`y`: 1 = fail (104), 0 = pass (1,463).

## Data-quality report (counted, per Ishaan's standing data-quality rule)

| Check | Result |
|---|---|
| Rows / sensors | 1,567 / 590 |
| Missing cells | **41,951 of 924,530 (4.54%)** |
| Sensors with any missing value | 538 of 590 |
| Rows with any missing value | **1,567 of 1,567 — every single run** |
| All-missing sensors | 0 |
| Constant sensors | **116** (carry no information; removed by variance threshold, fit on train) |
| Near-constant sensors (≥99% one value) | 6 |
| Duplicate rows (extra copies) | 0 |
| Conflicting duplicates | 0 groups / 0 rows |
| Label balance | 1,463 pass / 104 fail — **fail rate 6.64%** |
| Timestamps | 2008-07-19 11:55 → 2008-10-17 06:07; monotonic non-decreasing, 0 out-of-order steps, 33 equal-timestamp steps, 0 unparseable |

## Drift — fail rate by chronological quarter

| Quarter | Dates | n | Fails | Fail rate |
|---|---|---|---|---|
| Q1 | 2008-07-19 → 2008-08-22 | 392 | 53 | **13.52%** |
| Q2 | 2008-08-22 → 2008-09-11 | 392 | 14 | 3.57% |
| Q3 | 2008-09-11 → 2008-09-29 | 392 | 13 | 3.32% |
| Q4 | 2008-09-29 → 2008-10-17 | 391 | 24 | 6.14% |

The fail rate falls ~4× from Q1 to Q2/Q3 and doubles again in Q4. **This
drift is the dataset's central fact:** a random split mixes all four
regimes into both sides and hides it; the time-based split (train on the
first 80%, test on the last 20%) exposes it. Both are always reported.

## Baseline results (single seed 0 — smoke level, NOT headline claims)

Preprocessing fit on train only, inside the pipelines: median imputation →
variance threshold → SelectKBest (f_classif, k=100) → scaling (logreg only).
Operating point: threshold set on **train** scores for a 5% false-alarm
rate, applied unchanged to test. Full rows in `experiments/ledger.csv`.

**Random stratified split** (test n=314, test fail rate 6.69%, no-skill PR-AUC = 0.0669)

| Model | PR-AUC | Recall @thr | Test FAR | Geom. mean | Confusion [[TN,FP],[FN,TP]] | Accuracy (secondary) |
|---|---|---|---|---|---|---|
| Always-pass | 0.0669 | 0.000 | 0.000 | 0.000 | [[293,0],[21,0]] | 0.9331 |
| Logistic regression | 0.1103 | 0.095 | 0.065 | 0.298 | [[274,19],[19,2]] | 0.8790 |
| Random forest | **0.2639** | 0.619 | 0.201 | 0.703 | [[234,59],[8,13]] | 0.7866 |

**Time-based split** (train = earliest 1,253, test = latest 314, test fail rate 5.41%, no-skill PR-AUC = 0.0541)

| Model | PR-AUC | Recall @thr | Test FAR | Geom. mean | Confusion [[TN,FP],[FN,TP]] | Accuracy (secondary) |
|---|---|---|---|---|---|---|
| Always-pass | 0.0541 | 0.000 | 0.000 | 0.000 | [[297,0],[17,0]] | **0.9459** |
| Logistic regression | **0.1482** | 0.059 | 0.017 | 0.241 | [[292,5],[16,1]] | 0.9331 |
| Random forest | 0.1014 | 0.235 | 0.098 | 0.461 | [[268,29],[13,4]] | 0.8662 |

## What this means (read before quoting any number)

1. **The ranking flips.** Random forest wins clearly on the random split
   (PR-AUC 0.264 vs 0.110) and *loses* to logistic regression on the
   time-based split (0.101 vs 0.148). Reporting only the random split
   would crown the wrong model — exactly the illusion the time split
   exists to prevent.
2. **Accuracy crowns the model that finds nothing.** Always-pass has the
   *highest* accuracy on the time split (0.9459) with recall 0. This is
   why accuracy is never a headline here.
3. **The operating point does not transfer.** The random-forest threshold
   chosen for 5% false alarms on train produced **20.1%** false alarms on
   the random test split and 9.8% on the time split. Thresholds drift
   with the process — achieved test FAR is always reported next to the
   target (see FAILURES.md, 2026-12-08 entry).
4. **Absolute level is low, and that is honest.** Best PR-AUC here is
   ~0.26 against a 0.067 no-skill floor — real signal, far from solved.
   Consistent with Batch B: leakage-safe, time-aware SECOM results in
   the literature are modest; the high published numbers come from
   random CV and preprocessing-before-split leakage (Park et al. 2024).
