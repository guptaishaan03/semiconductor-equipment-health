# Pass 3 — plan (drafted 2026-12-09, starts when Pass 2 closes)

Pass 3's direction is decided by Pass 2's resize verdict, not by taste.
Two branches are prepared; only one runs.

## Gate 0 — the resize verdict (from Pass 2)
Compare CNN 64×64 vs 32×32 on the identical strict protocol (same split,
same train cap, FULL test set, 3 seeds), plus the failed-die survival
measurement (what share of Scratch/Loc maps keep at least one failed die
after the resize).

## Branch A — input destruction confirmed (64×64 clearly rescues Scratch/Loc, or survival at 32×32 is low)
The fix is preprocessing, not a bigger model:
1. Replace nearest-neighbour sampling with a **failed-die-preserving
   downsample**: block max-pooling over die values, so one failed die in a
   block keeps the block marked failed. Same CNN, same protocol, 3 seeds.
2. Success bar, set in advance: Scratch recall up on the full test set
   with macro-F1 not worse than the 32×32 block. Judged on the same test
   set Pass 2 used — and flagged as the last pass allowed to tune against
   it (see the confirmation rule below).

## Stability target (both branches, from the Pass 2 CNN32 diagnosis)
The 32×32 block's weak class rotates by seed (Scratch 0.14 in seed 0,
None 0.48 in seed 2) — training instability, not capacity. Every Pass 3
run therefore reports, alongside macro-F1 mean ± std, the per-seed
WORST-class recall and the seed spread; a change that raises the mean
by widening the spread does not count as an improvement. First Branch B
candidate is now training stabilization (inner validation split +
early stopping, learning-rate schedule), because the evidence points
there before it points at architecture.

## Branch B — resize changes nothing (model is the ceiling)
Benchmark before building (project innovation rule: candidates first,
cheap tests first). Candidate list: training stabilization (above —
runner built, scripts/run_pass3_branch_b.py), a deeper residual CNN
(BUILT 2026-12-09: DeepWaferCNN in src/models.py — 3 residual stages
32/64/128, He et al. 2016 basis; shape- and capacity-tested, screened
only after stabilization, since depth is not the first suspect when
the weak class rotates by seed),
90°-rotation/flip augmentation
(position-sensitive classes like Edge-Loc may make flips invalid — test,
don't assume), class-balanced sampling vs class-weighted loss, focal
loss, longer training with a learning-rate schedule and an inner
validation split for early stopping, a residual CNN, and training on the
full uncapped train set. Each gets a one-seed screen on the strict
protocol; only the best two earn 3 seeds.

## Confirmation rule (new, from the Pass 2 self-critique)
Every pass so far has tuned against the same lot-disjoint test side.
Before Pass 3 tuning starts, carve a **second lot-disjoint split
(seed 1) whose test side stays untouched** until the final pass, where it
is used exactly once as a confirmation set. If the headline gain does not
replicate there, the write-up says so.

## Also queued for Pass 3/4 (data pass)
- MixedWM38 (multi-label wafer maps) as the second wafer dataset —
  adopted under the same rules: dedupe before split, lot-aware split,
  GAN-balanced near-copies named as a leakage risk in its data card.
- Per-class confidence intervals for the tiny classes (Near-Full has 141
  maps in the deduped WM-811K set; a recall on n=141 is a wide interval,
  and the reports should show it).
