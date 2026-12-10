# Pass 2 — interim progress record (2026-12-09, ~21:30 PT)

Pass 2 is the "reread and fix the evaluation" pass: every Pass 1 headline was
re-checked against the papers it came from (docs/PASS2_REREAD.md). Three of
four workstreams are complete; the fourth is still training.

## Done — SECOM threshold sweep (workstream c)
Question: does choosing the alarm threshold by cost (a missed fail costs
10× a false alarm, chosen on TRAIN only) beat the old rules on a time split?
Answer: **no.** Over 5 seeds on the time split, cost-chosen thresholds did
not beat the Pass 1 5%-false-alarm rule for either model; for random forest
the train-optimal threshold caught **zero** of the 17 test fails. Lesson,
now a project rule: under process drift the *ranking* survives (PR-AUC
holds) but any fixed operating point chosen on old data does not transfer —
an alarm line must be re-checked as the process drifts, or set from recent
data only.

## Done — C-MAPSS model selection by the right metric (workstream d)
(Aero-engine ANALOGUE data, never semiconductor data.) Ranking ridge /
random forest / GRU by capped RMSE vs by the official NASA asymmetric
score (late predictions punished harder):

| Model | Capped RMSE | NASA score |
|---|---|---|
| Random forest | **16.89 ± 0.07** | **733.6 ± 27.5** |
| GRU | 17.76 ± 1.28 | 1339.5 ± 705.4 |
| Ridge | 18.48 ± 0.0 | 819.0 ± 0.0 |

Random forest wins both. **Second place flips with the metric**: RMSE
ranks the GRU above ridge; the NASA score ranks ridge far above the GRU,
whose NASA spread (±705) also shows it is unstable on the metric that
matters. Choosing the metric is choosing the model — demonstrated, not
asserted.

## Done — WM-811K classical side of the strict head-to-head (workstream b)
Identical lot-disjoint split (seed 0), identical train cap (16,930),
FULL test set (33,949 maps): classical (Wu features + logistic regression)
macro-F1 **0.6079** (deterministic — identical across seeds 0–2; reported
as such, not dressed up as a spread).

## Done — WM-811K CNN 32×32 block (workstream b, CNN side)
3 seeds, same protocol: macro-F1 **0.6426 ± 0.0862** (0.7152 / 0.6652 /
0.5473) vs classical 0.6079. The mean wins; the spread is the story.
Per-seed diagnosis (added 2026-12-09): the weak class ROTATES — seed 0
sacrifices Scratch (0.14) and Center (0.67), seed 1 sacrifices Loc
(0.37), seed 2 sacrifices None (0.48, while Scratch jumps to 0.80, the
best of any seed). Seed 2 did not get worse overall; it slid its
decision boundary toward calling normal wafers defective. That is
training instability (no validation anchor in the recipe), not a
capacity limit — and it makes per-seed worst-class recall a required
Pass 3 metric, not a nicety.

## In progress — WM-811K 64×64 stage + error analysis (workstreams a, b)
Remaining: the 64×64 stage
(3 seeds — the resize ablation that decides whether shrinking maps to
32×32 destroys the thin scratches the model keeps missing), and the error
analysis (confusion pairs, error rate by map size, failed-die survival
through the resize). The training jobs have been killed repeatedly by the
host environment; per-seed checkpoints mean each kill loses only the
in-flight seed, and a monitor relaunches them every 30 minutes.

## Infrastructure progress (not science, but real)
- GitHub Actions CI live: every push runs the full suite (85 tests) on a
  clean machine. It already caught one real error — a test importing a
  script that had never been committed (passed locally, failed clean).
- requirements.txt now pins the exact versions every result ran on; the
  previous pins described an environment nothing ever ran in.
- All Pass 2 scripts are committed; results and the ledger follow at
  close-out.
