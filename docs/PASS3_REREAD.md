# Pass 3 reread — all 21 papers vs what is built (2026-12-09)

The 7-pass rule: reread the library, compare against the build, improve.
Status per paper (REFERENCES.md numbering), then the actions taken.

## Already embodied
- **Wu 2015** — feature family = classical baseline; dedupe before split. ✔
- **Tsai & Wang 2025** — the huge None class is capped like every class
  (3,000/class cap); F1 (macro) is the headline, not accuracy. ✔
- **McCann & Johnston 2008** — SECOM counts cited exactly; no invented
  sensor stories. ✔
- **Park et al. 2024** — split before preprocessing is a hard gate;
  geometric mean reported in both SECOM sweeps. ✔
- **van Kollenburg 2024** — cost ratios swept in Pass 2; hypothesis
  honestly killed on the time split. ✔
- **Saxena 2008 / Ramasso & Saxena 2014** — NASA-score selection done in
  Pass 2; FD001 + cap 125 named in every C-MAPSS row. ✔
- **Zheng 2017** — sequence model (GRU) compared on the identical
  pipeline; normalisation fit on train engines only. ✔
- **Pineau 2021** — the ledger IS the checklist (commit | data | split |
  config | seeds | metric | mean±std | hardware). ✔
- **Saito & Rehmsmeier 2015** — PR-AUC headlines SECOM with the no-skill
  floor (0.067) printed next to it. ✔

## Gaps found by this reread — and what was done
1. **Alawieh 2020 (reject option)** — never implemented anywhere.
   ACTION (done): `src/selective.py` coverage–risk curve + tests. The
   Pass 3/4 CNN runners must also SAVE probabilities (today they save
   argmax predictions only) so the curve can be drawn on real runs.
2. **Beikmohammadi 2026 (cost in the loss vs in the threshold)** — only
   the threshold side had been tested. ACTION (done):
   `scripts/run_pass3_secom_costloss.py` on the identical time split,
   5 seeds. Result: logreg test cost 166.0 → 161.0 but recall fell
   0.294 → 0.235 and PR-AUC fell 0.148 → 0.124; RF caught nothing either
   way (cost 170 = miss everything). **Cost in the loss does not rescue
   SECOM either** — with both placements failing, the Pass 2 conclusion
   hardens: under drift, the problem is the changed fail process, not
   where the cost sits. (Detail: the base logreg already used
   class_weight="balanced"; the 10x weight stacks on top.)
3. **Wu & Keogh 2023 (four-flaw check)** — SKAB scores were reported
   without running their check. ACTION (done): check appended to
   docs/DATA_CARD_SKAB.md — density flaw (27.9% anomalous) and
   unverifiable labels are now printed next to any SKAB score.
4. **Babu 2016 (window-CNN for RUL)** — C-MAPSS has ridge / RF / GRU but
   no window-CNN, the paper's clean deep baseline. ACTION (queued,
   Pass 3 C-MAPSS lane): implement on the identical engine-disjoint
   protocol, window length + cap stated in the config string.
5. **Nakazawa 2018 / Wang 2019 / Alam 2024 (synthetic & augmentation)**
   — untouched. ACTION (queued, Pass 4 data pass): targeted augmentation
   for the failing classes (Scratch/Loc), judged ONLY by downstream gain
   on the held-out real test (Alam's rule), adaptive to the worst class
   (Wang's principle, no GAN first).
6. **Wang 2020 (multi-label)** — MixedWM38 adoption stays queued for
   Pass 4 with its own data card; numbers never mixed with WM-811K. ✔ plan
7. **Di/Jia/Lee 2017 + Lim & Dutta 2025 (regime slices, wear features)**
   — ACTION (queued): C-MAPSS error slices by true-RUL band (the
   analogue of wear regimes) in the next C-MAPSS analysis; PHM CMP
   itself remains a stretch dataset in DATASETS.md.
8. **Alharbi 2026** — no synthetic data exists yet to quality-filter;
   the rule is armed for Pass 4 (any synthetic sample set gets a quality
   check and must survive the time/grouped hold-out or be reported as a
   negative result).

## Library change
Guo et al. 2017 (calibration) is promoted from "verified candidate" to
paper #22 in REFERENCES.md — Pass 5 will need it: a triage model whose
confidence is wrong is dangerous exactly where the reject option
(Alawieh) trusts that confidence.
