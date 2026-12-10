# Pass 2 Reread — Papers vs What Pass 1 Actually Did

Written 2026-12-09, BEFORE any Pass 2 modelling (PLAN.md Pass 2 protocol:
reread first, compare v1 against the papers, then fix evaluation).
Sources reread: project REFERENCES.md (21 papers), docs/ERROR_ANALYSIS.md
(Pass 1 error analysis), FAILURES.md, and the Pass 1 runner code.

## Per-paper comparison (relevant papers)

### Batch A — WM-811K

1. **Wu, Jang & Chen 2015** (dataset origin; hand-made invariant features).
   Pass 1 did: Wu-family features (density/geometry, src/features.py) as the
   classical baseline on the FULL deduped set, both splits, 3 seeds — matches
   the paper's feature family and its dedupe warning (3,238 exact duplicates
   removed, 14 conflicting-label maps dropped).
   Gap: none for the baseline itself; the gap is on the CNN side (below).

2. **Nakazawa & Kulkarni 2018** (CNN on wafer maps).
   Pass 1 did: SmallWaferCNN on real WM-811K, lot-disjoint split seed 0,
   3 training seeds, macro-F1 0.6920 ± 0.0215.
   Gap: Pass 1 resized every map to 32×32 with nearest-neighbour before the
   CNN saw it. Thin Scratch patterns are 1–2 dies wide; at 32×32 a scratch on
   a large map (up to 212 rows) can be sampled away entirely. Scratch recall
   was 0.382 and unstable across seeds (0.14 / 0.21 / 0.80) — consistent with
   input destruction, never tested. Pass 2 tests resize size as a one-change
   ablation IF the error analysis points there.

3. **Alawieh et al. 2020** (selective learning / reject option).
   Pass 1 did: nothing — full-coverage numbers only.
   Gap: no coverage-vs-risk curve. Not a Pass 2 workstream (named for a
   later pass); recorded here so the omission is explicit, not silent.

4. **Wang et al. 2019 (AdaBalGAN)** — adaptive effort toward worst classes.
   Pass 1 did: balanced class weights (fit on train only).
   Gap: no targeted response to the two failing classes (Loc recall 0.369,
   Scratch 0.382). Pass 2's job is diagnosis first (workstream a); targeted
   augmentation is Pass 4 by plan — do not jump ahead.

5. **Wang et al. 2020 (MixedWM38 / DC-Net)** — mixed defects are multi-label.
   Pass 1 did: excluded multi-label rows (0 genuine multi-label found in the
   deduped labelled set, so the exclusion cost nothing measurable).
   Gap: none material for Pass 2; the single-label framing stands.

6. **Tsai & Wang 2025** — random 70/30 split, accuracy-style reporting.
   Pass 1 did the opposite on purpose (lot-disjoint split, macro-F1
   headline) — this is the project's differentiator and the reread confirms
   no Batch A paper does a lot-disjoint split.
   Gap / killed assumption: Pass 1 found NO leakage gap for hand-made
   features (random macro-F1 0.5958 ± 0.0047 vs lot-disjoint 0.5991 ± 0.0082).
   The claim "lot-disjoint is harder" therefore cannot rest on the classical
   model; it needs the identical-protocol CNN comparison (workstream b).

7. **Alam & Kehtarnavaz 2024** (CycleGAN augmentation).
   Pass 1 did: no augmentation. Gap: none for Pass 2 (augmentation judged
   only by downstream gain on held-out real test — Pass 4 territory).

### Batch B — SECOM / fab

15. **McCann & Johnston 2008** (SECOM origin). Pass 1 cited exact counts
    (1,567 runs, 104 fails) and named no sensors. Matches the paper. No gap.

16. **Park et al. 2024** (split before preprocessing; geometric mean as a
    headline candidate).
    Pass 1 did: split-first pipeline everywhere (verified by audit tests).
    Gap: geometric mean was never reported for SECOM — PR-AUC + recall at
    achieved FAR carried the claim instead (defensible under Saito &
    Rehmsmeier), but the reread notes the paper's GM headline was not
    adopted or explicitly rejected. Pass 2 threshold sweep reports recall /
    FAR / PR-AUC; GM can be added to the sweep output at no extra cost.

17. **van Kollenburg et al. 2024** (cost-based predictive discarding;
    threshold chosen by cost ratio, sensitivity over ratios).
    Pass 1 did: threshold set on train for a fixed 5% FAR — and it did NOT
    transfer (achieved test FAR ~18.6% random / ~8.2% time; FAILURES.md).
    Pass 1 error analysis: 35 of 42 time-split RF errors are borderline
    (within 0.10 of the threshold), 0 confident — the operating point, not
    the model, is the lever.
    Gap = workstream (c): sweep the threshold on TRAIN under explicit cost
    ratios (missed fail : false alarm = 10:1 headline, 5:1 also reported),
    evaluate ONCE on the time-split test, report achieved FAR.

18. **Alharbi 2026 / 19. Beikmohammadi et al. 2026** — stacked cleverness on
    1,567 rows overfits; add one component at a time.
    Pass 1 did: logreg + RF only. Pass 2 changes ONLY the threshold rule —
    consistent with the one-change rule. No gap.

20. **Di, Jia & Lee 2017** (CMP; lag features strictly from earlier runs).
    Pass 1 C-MAPSS windows are strictly backward-looking (audit-tested).
    No gap.

21. **Lim & Dutta 2025** (slice evaluation; report unreproducible numbers).
    Pass 1 did: SECOM drift quarters as slices; C-MAPSS per-engine errors.
    Gap: WM-811K errors were never sliced (by map size / shape) — that is
    workstream (a).

### Batch C — C-MAPSS / evaluation

8. **Saxena et al. 2008** (C-MAPSS origin; NASA asymmetric score punishes
   late predictions more than early ones).
   Pass 1 did: reported NASA score alongside RMSE, but SELECTED and ranked
   models by RMSE. Error analysis: 63/100 test engines predicted late (the
   dangerous direction); GRU NASA score (1339.5 mean) was far worse than RF
   (702.1 single-seed) while its RMSE gap looked modest.
   Gap = workstream (d): re-rank RF vs GRU vs ridge BY the NASA score,
   report both metrics, 3 seeds, protocol unchanged (engine-disjoint,
   cap 125).

9. **Ramasso & Saxena 2014** (C-MAPSS results are only comparable under the
   same protocol — subset, cap, split).
   Pass 1 did: FD001 only, cap 125, official test — stated everywhere.
   Gap: the same comparability rule applies INTERNALLY, and Pass 1 broke it
   on WM-811K: the CNN was evaluated on a capped subsample test set
   (1,000/class, n=5,211) while classical used the FULL test set. The
   0.692 vs 0.599 comparison is indicative only.
   Gap = workstream (b): same split (lot-disjoint, split seed 0), same
   train set, same FULL test set, only the model differs, 3 seeds each.

10. **Babu et al. 2016 / 11. Zheng et al. 2017** (CNN / LSTM for RUL; same
    pipeline, only the model changes; split by engine, never by window).
    Pass 1 did: GRU under exactly the RF's clipping/cap protocol.
    Gap: none in protocol; the open question is purely the selection metric
    (workstream d).

12. **Wu & Keogh 2023** (anomaly benchmarks flatter). Pass 1 SKAB chapter
    already reports per-episode (2/10 detected). Not a Pass 2 workstream.

13. **Pineau et al. 2021** (reproducibility checklist: commit | data version
    | split | config | seeds | mean±std).
    Pass 1 did: ledger with all fields; git from commit cb05861 onward.
    Gap found in reread: scripts/run_cnn_wm811k.py still hardcodes
    commit="local-staging" in its ledger row (the other runners were moved
    to src/gitinfo.py in the audit fixes; this one was not). Any Pass 2
    WM-811K runner must stamp the CURRENT git short hash via gitinfo.

14. **Saito & Rehmsmeier 2015** (PR over ROC on imbalanced data).
    Pass 1 did: PR-AUC headline for SECOM with the no-skill floor stated.
    Pass 2 sweep keeps PR-AUC and adds the cost-threshold operating point.
    No gap.

## The specific gaps Pass 2 will close (in workstream order)

(a) WM-811K error analysis: Loc + Scratch failures read by hand —
    confusion pairs, example maps, size/shape concentration, and the
    resize-destruction hypothesis for thin scratches (32 vs 48/64,
    one change at a time, same split + seeds) if the evidence points there.
(b) Identical-protocol head-to-head: classical vs CNN, same lot-disjoint
    split (seed 0), same train set, same FULL test set, 3 seeds each.
(c) SECOM cost-based threshold sweep (van Kollenburg): train-only sweep,
    10:1 headline ratio + 5:1 reported, one evaluation on the time-split
    test, achieved FAR printed next to every number.
(d) C-MAPSS selection by NASA score (Saxena): RF vs GRU vs ridge, both
    metrics reported, 3 seeds, cap-125 engine-disjoint protocol unchanged.
Plus the traceability fix: no Pass 2 ledger row may carry a hardcoded
commit — all rows stamped via src/gitinfo.py.
