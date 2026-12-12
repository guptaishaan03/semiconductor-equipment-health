# Pass 3 — progress record (2026-12-12)

Gate 0 verdict (from Pass 2): the resize-destruction hypothesis is
dead — 64×64 was worse (0.5400 ± 0.1971) and Loc/Scratch errors are
dominated by predicting None. Diagnosis: training instability.

## Branch B — stabilization (COMPLETE, passes its pre-set bar)
Identical strict protocol; ONLY training changed: inner stratified
validation split (10%, same for every seed), cosine LR, up to 20
epochs, early stop (patience 4) on validation macro-F1, best
checkpoint restored.
- Macro-F1 **0.6592 ± 0.0255** (was 0.6426 ± 0.0862) — mean up, spread /3.4
- Worst-class recall **0.4943 ± 0.0414** (was 0.139/0.207/0.253)
- Loc 0.503, Scratch 0.543 (means); no sacrificed class in any seed
- Seed 1's recompute after a save bug reproduced 0.6764 exactly
- Selective prediction on seed 0: risk 22.7% → 5.6% at 50% coverage

## Branch A — maxpool resize under the stabilized recipe (COMPLETE)
One variable vs Branch B: block max-pool resize instead of NN.
- Macro-F1 **0.6493 ± 0.0559** — slightly below Branch B, 2.2× the spread
- Worst class 0.539 / 0.603 / 0.259 (seed 2 stopped at epoch 2, Scratch dipped)
- Verdict: resize is not the lever. NN resize + stabilized recipe stands.

## C-MAPSS lane (COMPLETE)
Window-CNN (Babu 2016), identical engine-disjoint protocol:
RMSE cap125 17.73 ± 0.42, NASA 848.7 ± 78.9 — matches GRU's RMSE with
3× tighter spread; RF (16.89 / 733.6) still wins on 100 engines.
RUL-band slices: mid-life band (50–100) is the danger zone — RMSE
24.07, predictions late on 26/34 engines.

## Infrastructure fixes this pass
- prep_split: the CNN64 OOM root cause (uint8 / 2.0 → float64 temp,
  ~5.6 GB) fixed in all runners; stage RSS 3.7 GB → 2.0 GB
- Branch B save bug: test probabilities leaked into the results JSON
  on seeds 1–2; proba now returned separately from train info
- Confirmation split carved (seed 1; test side sealed until Pass 7)

## Still running / next
- DeepWaferCNN screen under the stabilized recipe (bar set in advance:
  beat 0.6592 without widening spread or sacrificing a class)
- Pass 4: MixedWM38 + targeted augmentation for Scratch/Loc
