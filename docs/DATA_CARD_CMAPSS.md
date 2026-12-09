# Data Card — C-MAPSS FD001 (aero-engine ANALOGUE)

> **This is NOT semiconductor data.** C-MAPSS is a simulated NASA turbofan
> (aero-engine) run-to-failure dataset (Saxena, Goebel, Simon & Eklund,
> PHM08, doi:10.1109/PHM.2008.4711414). It is used in this project ONLY as
> a public analogue to prove the equipment-health method: window features,
> engine-disjoint evaluation, RUL regression. No result on it says
> anything about semiconductor equipment.

- **Source used:** NASA — downloaded from the NASA Prognostics Center of
  Excellence data set repository via the official NASA legacy mirror at
  data.nasa.gov (`https://data.nasa.gov/docs/legacy/CMAPSSData.zip`,
  12 MB zip, downloaded 2026-12-08). The phm-datasets S3 mirror was tried
  first and returned 403; the NASA source was used, no third-party mirror
  was needed. Files extracted for FD001 only: `train_FD001.txt`,
  `test_FD001.txt`, `RUL_FD001.txt`, `readme.txt`. Stored under
  `data/raw/cmapss/` (gitignored, never committed).
- **Subset:** FD001 — 1 operating condition (sea level), 1 fault mode
  (HPC degradation). FD002–FD004 are not loaded yet.
- **Shape:** 26 columns = engine_id (group), cycle (time), 3 operating
  settings, 21 sensors. Adapted to the project's common shape in
  `src/adapters/cmapss.py`.
- **Target:** RUL = max_cycle − cycle per engine, **capped at 125**
  everywhere. The cap is stated on every result; scores across different
  caps are not comparable (Ramasso & Saxena 2014).
- **Splits:** by ENGINE, never by window. Train/test engines in the
  official files are disjoint; this project's held-out evaluation also
  splits whole engines.

### Train (train_FD001.txt) — engines run to failure
- Rows: 20631 · Engines: 100 · Train/test engine counts are
  disjoint by construction (official split) — and this project's own
  hold-out is also by engine, never by window.
- Cycles per engine: min 128, median 199, max 362
- Missing values (all 26 columns): 0
- Duplicate (engine, cycle) rows: 0
- Constant columns (whole frame): ['op3', 's1', 's5', 's10', 's16', 's18', 's19']
- Operating conditions (rounded op settings): 39 — FD001 is documented as ONE condition (sea level); the rounded count is inflated by small numeric jitter in op1/op2.
- Constant sensors per operating condition (rounded op settings, conditions with >=50 rows; 13 checked): constant in ALL checked conditions: ['s1', 's10', 's16', 's18', 's19', 's5']; constant in at least one: ['s1', 's10', 's16', 's18', 's19', 's5', 's6']

| Column | Min | Max |
|---|---|---|
| op1 | -0.0087 | 0.0087 |
| op2 | -0.0006 | 0.0006 |
| op3 | 100 | 100 |
| s1 | 518.7 | 518.7 |
| s2 | 641.2 | 644.5 |
| s3 | 1571 | 1617 |
| s4 | 1382 | 1441 |
| s5 | 14.62 | 14.62 |
| s6 | 21.6 | 21.61 |
| s7 | 549.9 | 556.1 |
| s8 | 2388 | 2389 |
| s9 | 9022 | 9245 |
| s10 | 1.3 | 1.3 |
| s11 | 46.85 | 48.53 |
| s12 | 518.7 | 523.4 |
| s13 | 2388 | 2389 |
| s14 | 8100 | 8294 |
| s15 | 8.325 | 8.585 |
| s16 | 0.03 | 0.03 |
| s17 | 388 | 400 |
| s18 | 2388 | 2388 |
| s19 | 100 | 100 |
| s20 | 38.14 | 39.43 |
| s21 | 22.89 | 23.62 |

### Test (test_FD001.txt) — engines cut off before failure; true RUL in RUL_FD001.txt (100 engines)
- Rows: 13096 · Engines: 100 · Train/test engine counts are
  disjoint by construction (official split) — and this project's own
  hold-out is also by engine, never by window.
- Cycles per engine: min 31, median 134, max 303
- Missing values (all 26 columns): 0
- Duplicate (engine, cycle) rows: 0
- Constant columns (whole frame): ['op3', 's1', 's5', 's10', 's16', 's18', 's19']
- Operating conditions (rounded op settings): 33 — FD001 is documented as ONE condition (sea level); the rounded count is inflated by small numeric jitter in op1/op2.
- Constant sensors per operating condition (rounded op settings, conditions with >=50 rows; 13 checked): constant in ALL checked conditions: ['s1', 's10', 's16', 's18', 's19', 's5']; constant in at least one: ['s1', 's10', 's16', 's18', 's19', 's5']

| Column | Min | Max |
|---|---|---|
| op1 | -0.0082 | 0.0078 |
| op2 | -0.0006 | 0.0007 |
| op3 | 100 | 100 |
| s1 | 518.7 | 518.7 |
| s2 | 641.1 | 644.3 |
| s3 | 1569 | 1608 |
| s4 | 1384 | 1433 |
| s5 | 14.62 | 14.62 |
| s6 | 21.6 | 21.61 |
| s7 | 550.9 | 555.8 |
| s8 | 2388 | 2388 |
| s9 | 9025 | 9155 |
| s10 | 1.3 | 1.3 |
| s11 | 46.8 | 48.26 |
| s12 | 519.4 | 523.8 |
| s13 | 2388 | 2388 |
| s14 | 8108 | 8220 |
| s15 | 8.333 | 8.541 |
| s16 | 0.03 | 0.03 |
| s17 | 389 | 397 |
| s18 | 2388 | 2388 |
| s19 | 100 | 100 |
| s20 | 38.31 | 39.41 |
| s21 | 22.94 | 23.64 |

## Known pitfalls (from the paper library, Batch C)
- Splitting by window instead of engine = direct leakage. Never done here.
- Scaling / any fitted preprocessing fit on train only.
- The RUL cap changes the score — always reported alongside it.
- Simulated, clean exponential degradation (Saxena et al. 2008) — a good
  score here does NOT transfer to real fab equipment.
