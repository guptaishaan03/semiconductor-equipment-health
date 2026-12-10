# Pass 2 — WM-811K Error Analysis (CNN 32×32, seed 0) + 32-vs-64 Recall Comparison

Source: `experiments/pass2_wm811k.json` (`error_analysis_cnn32_seed0`,
`cnn32`, `cnn64`, `classical`). Protocol (strict head-to-head): split seed 0,
lot-disjoint, train = Pass 1 cap 3,000/class (n = 16,930), test = FULL
lot-disjoint test set (n = 33,949). Class order in the confusion matrix:
Center, Donut, Edge-Loc, Edge-Ring, Loc, Random, Scratch, Near-Full, None.

## Headline scores (macro-F1, mean ± sample std, seeds 0–2)

| Model | Macro-F1 |
|---|---|
| Classical (Wu features + logreg) | 0.6079 ± 0.0 (deterministic) |
| CNN 32×32 | **0.6426 ± 0.0862** (0.7152 / 0.6652 / 0.5473) |
| CNN 64×64 | 0.5400 ± 0.1971 (0.6540 / 0.6535 / 0.3124) |

The CNN at 32×32 beats the classical baseline on mean macro-F1. The CNN at
64×64 does not — its mean is below classical, and seed 2 collapsed
(macro-F1 0.3124, None recall 0.0004, Edge-Loc recall 0.0088).

## Loc / Scratch confusion pairs (CNN32, seed 0)

**Loc** — n = 750 test maps, 386 errors, recall 0.4853.
Top confusions: predicted **None 253** (two-thirds of all Loc errors),
Edge-Loc 76, Scratch 25. The dominant failure is not Loc↔Scratch mixing —
it is Loc maps being called normal.

**Scratch** — n = 266 test maps, 229 errors, recall 0.1391 (seed 0; the
weakest class in this seed).
Top confusions: predicted **None 169** (74% of Scratch errors), Loc 45,
Edge-Loc 14. Again the dominant failure is "called normal", not confusion
with another defect class. Loc is Scratch's second confusion (45), so the
Loc/Scratch pair confusion exists but is secondary to the None sink.

Pattern: for both weak classes the model mostly fails by *missing the
defect entirely* (predicting None), not by naming the wrong defect.

## Error rate by map area (CNN32, seed 0, all classes)

| Map area (dies) | n | Error rate |
|---|---|---|
| 500–1000 | 14,485 | 4.45% |
| 1000–2000 | 16,981 | 5.33% |
| 2000+ | 2,483 | 12.08% |

Errors concentrate on the largest maps: maps over 2,000 dies fail at
~2.7× the rate of the smallest band. (Area here is the original map size,
before resize.)

## Resize-destruction measurement

Mean number of failed dies surviving the nearest-neighbour resize, and the
share of maps left with **zero** failed dies after resize:

| Class | n measured | Mean surviving @32 | Mean surviving @64 | % maps zero @32 | % maps zero @64 |
|---|---|---|---|---|---|
| Scratch | 266 | 0.7233 | 2.9043 | 0.0% | 0.0% |
| Loc | 400 | 0.8940 | 3.5601 | 0.0% | 0.0% |

Verdict: the resize never *annihilates* a defect — 0% of maps lose every
failed die at either size. But at 32×32 the surviving signal is thinned to
under one failed die on average for both weak classes (Scratch 0.72,
Loc 0.89), versus ~3–3.6 dies at 64×64. So "32×32 destroys the scratches"
is wrong as stated; "32×32 thins them to a sub-one-die trace" is what the
measurement supports.

## 32-vs-64 per-class recall (mean over seeds 0–2)

| Class | CNN32 recall | CNN64 recall |
|---|---|---|
| Center | 0.8097 | 0.5490 |
| Donut | 0.8333 | 0.6731 |
| Edge-Loc | 0.6261 | 0.4125 |
| Edge-Ring | 0.9235 | 0.8899 |
| Loc | 0.3689 | 0.2391 |
| Random | 0.9222 | 0.6726 |
| Scratch | 0.3822 | 0.4185 |
| Near-Full | 0.9091 | 0.9091 |
| None | 0.8053 | 0.6565 |

Despite ~4× more surviving failed dies at 64×64, recall got *worse* for
7 of 9 classes — Loc fell 0.369 → 0.239, and only Scratch rose slightly
(0.382 → 0.419) with a collapsed seed in the average. More surviving
signal did not buy accuracy: the 64×64 run's problem is training
instability (seed 2 collapse), not input resolution. The hypothesis
"raise the input size to fix Loc/Scratch" is killed — see FAILURES.md.
