# Data Card — SKAB (Skoltech Anomaly Benchmark)

**Source:** waico/SkAB, GitHub master, downloaded 2026-12-08
(`data/raw/skab/`, never committed). **Licence: GPL-3.0** — research
use here; note the licence before any redistribution.
**Chapter role:** few-labelled anomaly family (DATASETS.md rank 1) —
one episode per short series. Adapter: `src/adapters/skab.py`,
runner: `scripts/run_skab.py`, config: `configs/skab_baseline.json`.

## Shape (counted from the downloaded data, 2026-12-08)

- 35 CSV files: valve1 ×16, valve2 ×4, other ×14, anomaly-free ×1
- 46,806 rows total; rows per series: min 745, median 1,141, max 9,405
  (the anomaly-free file is the long one)
- 8 sensors (source names): Accelerometer1RMS, Accelerometer2RMS,
  Current, Pressure, Temperature, Thermocouple, Voltage,
  Volume Flow RateRMS; plus `datetime`
- Labels: `anomaly` (point) + `changepoint` per row — **except the
  anomaly-free file, which ships without label columns at all**; the
  adapter fills 0 and flags `labels_present = False` for it

## Data quality (adapter report, counted — not assumed)

- Missing cells: **0** of 374,448 sensor cells
- Constant sensors (global): **none**
- Anomaly points: 13,067 of 46,806 = **27.9% overall**; per-series
  share ranges 0.0% (anomaly-free) to 49.2%
- Anomaly episodes (contiguous anomalous segments): **34** — one per
  labelled series, as designed
- Series with no anomaly: only `anomaly-free/anomaly-free`

The high anomaly share is SKAB's known trap: with ~28–49% of points
anomalous in long segments, per-point scores flatter any detector
that fires anywhere inside a segment (Wu & Keogh 2023, Batch C #12).

## Evaluation design

- **Split by series** (25 train / 10 test, stratified by source group,
  seed 0) — never by row; rows of one series are one trajectory.
- Baseline: per-sensor robust median/MAD fit on **train series only**;
  score = max |robust z| across sensors; alert threshold = 99th
  percentile of train scores, applied unchanged to test.
- **Headline = per-episode**: fraction of true anomalous segments
  with ≥ 1 alert inside, plus false-alarm episodes (contiguous alert
  runs overlapping no true segment). Per-point F1 is reported second
  and labelled flattering.

## Baseline result (single seed 0 — smoke, NOT a headline claim)

| Model | Episodes detected | False-alarm episodes | Per-point F1 (secondary, flattering) |
|---|---|---|---|
| no_alert (floor) | 0 / 10 | 0 | 0.000 |
| robust_zscore_max | 2 / 10 | 0 | 0.136 (precision 1.000, recall 0.073) |

Plain read: the simple z-score baseline is very conservative — when
it fires it is right (no false-alarm episodes, precision 1.0), but it
misses most anomalous segments. That gap is the documented case for a
learned detector in a later pass; the baseline's job was to set the
floor and prove the per-episode harness. Full rows: experiments/ledger.csv.

## Wu & Keogh (2023) four-flaw check — run 2026-12-09 (Pass 3 reread)

Wu & Keogh showed popular time-series anomaly benchmarks create an
"illusion of progress" via four flaws. Checked against SKAB as used here:
1. **Triviality** — would a one-line statistic solve it? Partly guarded:
   the robust z-score baseline IS close to that statistic and detects
   only 2/10 test episodes, so the benchmark is not trivially solved by
   it on this split. Not fully cleared: per-file triviality varies.
2. **Unrealistic anomaly density** — PRESENT and named: 27.9% of points
   are anomalous, far denser than real equipment monitoring. Scores here
   must never be quoted as field expectations.
3. **Mislabelled ground truth** — cannot be cleared from inside the
   dataset; SKAB labels come from the testbed's own change log. Treated
   as a stated limitation, not a verified fact.
4. **Run-to-failure bias** — largely absent by design: SKAB episodes are
   induced faults on a working bench, not end-of-life runs.
Verdict: usable as a methods benchmark with flaws 2 and 3 printed next
to any score — which is why this project reports episode detection, not
a single F1, for SKAB.
