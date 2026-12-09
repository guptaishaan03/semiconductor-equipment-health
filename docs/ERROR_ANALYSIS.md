# Error Analysis — Pass 2

Plain-language record of looking at the failures themselves: what was
missed, how it was grouped, which group is biggest, and what ONE fix
each biggest group suggests. The fixes are **hypotheses for Pass 2
experiments, not fixes already applied** — nothing in this document
changes a model, a threshold, or a result already in the ledger.

Method, both chapters: failures are collected on a held-out test set
the model never trained on, with all preprocessing fit on train only
(Park et al. 2024). Groups are non-exclusive — one failure can be both
high-missingness and confident — so group counts can add to more than
the number of failures. Error-type counts (missed fail vs false alarm,
late vs early prediction) do split their sets and add up exactly.

---

## 1. SECOM — real fab sensor data (time-based split)

Test set: the latest 20% of the timeline (314 runs, 17 of them fails). Note what that means: every test
run is already 'late' in the full timeline, so 'late' below means the
last quarter *within the test period*. A run is described only by
things a human can reason about without sensor names (SECOM sensors
are anonymised): missing-cell count, position in time, score margin
(|score − threshold|; borderline < 0.1, confident ≥ 0.3), and error type. 'High missingness' = missing-cell
count at or above the test set's 75th percentile (24 cells).

### Random forest — 42 misclassified of 314 test runs (threshold 0.1867, set on train for 5% false-alarm rate)

| Group | Failures |
|---|---|
| borderline_score | 34 |
| false_alarm | 29 |
| missed_fail | 13 |
| high_missingness | 11 |
| other | 4 |
| late_in_test_period | 3 |

### Logistic regression — 21 misclassified of 314 test runs (threshold 0.8444, set on train for 5% false-alarm rate)

| Group | Failures |
|---|---|
| missed_fail | 16 |
| confident_error | 13 |
| false_alarm | 5 |
| borderline_score | 3 |
| high_missingness | 3 |
| late_in_test_period | 2 |
| other | 2 |

### Example failures (random forest)

| Run | When | True | Score (thr) | Margin | Missing cells | Position in test period | Why picked |
|---|---|---|---|---|---|---|---|
| 1302 | 2008-10-04 23:18:00 | fail | 0.087 (0.187) | 0.100 | 16 | 0.16 | largest-margin missed fail |
| 1555 | 2008-10-16 04:50:00 | pass | 0.197 (0.187) | 0.010 | 60 | 0.96 | highest missing-cell count |
| 1365 | 2008-10-06 15:00:00 | fail | 0.180 (0.187) | 0.007 | 12 | 0.36 | most borderline error |
| 1326 | 2008-10-05 16:15:00 | pass | 0.340 (0.187) | 0.153 | 8 | 0.23 | largest-margin false alarm |
| 1254 | 2008-10-02 21:32:00 | fail | 0.127 (0.187) | 0.060 | 12 | 0.00 | earliest failure in the test period |

### Biggest group and the suggested next fix — SECOM

By error type, the random forest's failures split into 13 missed fails and 29 false alarms. The biggest
actionable group is **borderline_score** (34 of 42 failures).

**Suggested next fix (hypothesis, not applied):** these failures sit next to the decision line, so the operating point is the lever: sweep the threshold on TRAIN scores (cost-based, van Kollenburg et al. 2024 — a missed fail costs more than a false alarm) instead of fixing 5% FAR, and report the missed-fail/false-alarm trade on the same time split.

The two models fail differently, which is itself a finding: logistic
regression makes fewer errors (21 vs 42) but 16 of them are
missed fails and 13 are confident errors — it is
quietly sure while missing real fails, the more dangerous failure mode
on this data. The random forest is noisier (more false alarms) but its
errors sit near the line, where an operating-point change can reach them.

---

## 2. C-MAPSS FD001 — aero-engine ANALOGUE (not semiconductor data)

Random-forest baseline, official test set: one prediction per engine at
its last recorded cycle, scored against the true RUL. With one prediction
per engine, the per-engine error is a single number, so 'per-engine RMSE'
at the last cycle' is the absolute error — said plainly rather than
dressed up. Median test-engine life: 134 cycles (short = at or below that, long = above). Large error = ≥ 30 cycles, very large = ≥ 50.

### All 100 test engines, grouped

| Group | Engines |
|---|---|
| moderate_error | 88 |
| late_prediction | 63 |
| long_life | 50 |
| short_life | 50 |
| early_prediction | 37 |
| large_error | 11 |
| very_large_error | 1 |

### The 10 worst engines

| Engine | Life (cycles) | True RUL | Predicted RUL | Error (pred − true) | Direction |
|---|---|---|---|---|---|
| 79 | 101 | 63 | 116.3 | +53.3 | LATE (dangerous) |
| 27 | 140 | 66 | 106.1 | +40.1 | LATE (dangerous) |
| 93 | 244 | 85 | 46.2 | -38.8 | early |
| 12 | 217 | 124 | 87.1 | -36.9 | early |
| 47 | 73 | 135 | 99.2 | -35.8 | early |
| 98 | 121 | 59 | 94.5 | +35.5 | LATE (dangerous) |
| 55 | 113 | 137 | 101.6 | -35.4 | early |
| 43 | 172 | 59 | 94.3 | +35.3 | LATE (dangerous) |
| 25 | 48 | 145 | 110.1 | -34.9 | early |
| 45 | 152 | 114 | 80.7 | -33.3 | early |

Of the 10 worst engines, **4 are late predictions** (predicted more life than remained — the direction the NASA score
punishes hardest) and **5 are short-life engines** (life ≤ median 134 cycles).

### Example engines (from the worst 5)

- **Engine 79** — lived 101 cycles, true RUL 63, predicted 116.3 (error +53.3). Groups: late_prediction, short_life, very_large_error.
- **Engine 27** — lived 140 cycles, true RUL 66, predicted 106.1 (error +40.1). Groups: late_prediction, long_life, large_error.
- **Engine 93** — lived 244 cycles, true RUL 85, predicted 46.2 (error -38.8). Groups: early_prediction, long_life, large_error.
- **Engine 12** — lived 217 cycles, true RUL 124, predicted 87.1 (error -36.9). Groups: early_prediction, long_life, large_error.
- **Engine 47** — lived 73 cycles, true RUL 135, predicted 99.2 (error -35.8). Groups: early_prediction, short_life, large_error.

### Constant sensors and the worst engines

Channels that never vary in the test data: op3, s1, s5, s10, s16, s18, s19. Checking the
worst 10 engines against all 100: every constant channel takes exactly
the same single value in the worst engines as in every other engine
(verified in the run output). A channel that never changes cannot
explain why these engines are worse — and cannot help any model
separate them. It is dead weight in the feature set, nothing more.

### Biggest group and the suggested next fix — C-MAPSS

Across all 100 engines the biggest direction group is **late_prediction (63 of 100)** — the model more
often predicts more life than remains, the dangerous direction. But the
worst 10 do NOT follow that pattern cleanly: 4 late vs 6 early, and short vs long life splits 5/10 — exactly the 50/50 split the median definition
produces overall, so **engine life length does not explain the worst
engines** (and, per the section above, neither do the constant sensors —
two candidate explanations the grouping rules out). What the worst-10
table does show is shrinkage: predictions for the worst engines cluster
in a narrow band (about 80–116) while their true RUL ranges widely
(59–145) — the model pulls extreme engines toward the middle, so the
engines with the most life left are under-predicted and the engines
closest to failure are over-predicted.

**Suggested next fix (hypothesis, not applied):** change what the model
is selected by — choose the model / RUL clip by the NASA asymmetric
score instead of plain RMSE on the same engine-disjoint protocol, so
late predictions (the biggest group overall, and the dangerous
direction) cost more during selection than early ones. Re-measure two
things: the overall late count (now 63 of 100) and the worst-10 late
count. If neither falls, the hypothesis is wrong and the failure log
should say so.

---

## Sources behind this analysis

- Park et al. 2024 (Batch B #16) — split before preprocessing; time split exposes SECOM drift.
- Saito & Rehmsmeier 2015 (Batch C #14) — imbalanced data: missed fails are the story, not accuracy.
- van Kollenburg et al. 2024 (Batch B #17) — operating point / threshold is a cost decision, set on train.
- Saxena et al. 2008 (Batch C #8) — C-MAPSS RUL definition and the asymmetric NASA score.
- Huyen, *Designing ML Systems* — slice-based evaluation and error analysis before model novelty (two-book rule).
- Pineau et al. 2021 (Batch C #13) — every number traceable: this analysis re-runs the
  exact pipelines of scripts/run_secom.py and scripts/run_cmapss.py (seed 0) and adds no new result to the ledger.
