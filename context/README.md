# Context — Read This Before Any Work in This Project

This folder is the discipline for the project. Development must refer to it
before making decisions, not after.

## (a) Papers before modelling decisions

Before any modelling, data, or evaluation decision, consult the project's
paper library: `REFERENCES.md` in the project root (21 vetted papers —
Batch A: WM-811K wafer maps; Batch B: SECOM / fab sensors / PHM CMP;
Batch C: C-MAPSS RUL, anomaly-benchmark critique, reproducibility).

- Name the paper(s) that support the decision, in the commit message or the
  experiment ledger's conclusion field.
- If a decision goes *against* a paper's finding, write down why in
  `FAILURES.md` or the ledger. Disagreement is allowed; silent disagreement is not.

## (b) Two-book rule

Before any system decision, consult the two governing books and log the
chapter / concept used:

1. **Designing Data-Intensive Applications — Kleppmann (DDIA)**
   for data decisions: storage, data flow, partitioning, consistency, batch/stream.
2. **Designing Machine Learning Systems — Chip Huyen (DMLS)**
   for system-around-the-model decisions: data development, training, evaluation,
   deployment, monitoring, feedback loops.

Decision log (append one row per decision):

| Date | Decision | Source (paper / DDIA ch. / DMLS ch.) | Concept used |
|---|---|---|---|
| 2026-12-08 | Foundation only, no training in Pass 1 v0 | PLAN.md Pass 1; Pineau et al. 2021 (Batch C #13) | Reproducibility checklist before results |
| 2026-12-08 | Pipeline proven on synthetic data before touching the real dataset; fitted preprocessing (scaling) lives inside the sklearn Pipeline, fit on train only | Park et al. 2024 (Batch B #16) split-before-preprocessing; Huyen DMLS — evaluation/data discipline before model novelty; Pineau et al. 2021 ledger fields | Smoke-test the whole path on fake data; every number traceable and labelled SYNTHETIC until the real run |
| 2026-12-08 | C-MAPSS FD001 adapter added as an aero-engine ANALOGUE (never semiconductor data): engine is the group/split unit, RUL capped at 125 on every result, split by engine never by window, window features strictly backward-looking | Saxena et al. 2008 (Batch C #8) RUL definition; Ramasso & Saxena 2014 (Batch C #9) protocol/cap discipline; Zheng et al. 2017 (Batch C #11) split-by-engine not by window; Di, Jia & Lee 2017 (Batch B #20) lag-feature leakage warning; Huyen DMLS — evaluation discipline before model novelty | Analogue proves the equipment-health method (window features + engine-disjoint RUL regression) while WM-811K remains the semiconductor headline |
| 2026-12-08 | SECOM enters through an adapter to one common shape (run_id, timestamp, time_order, group, sensors, y) with a counted data-quality report; evaluation on random AND time-based splits; operating point = threshold set on train for 5% FAR, achieved test FAR always reported | Park et al. 2024 (Batch B #16); Saito & Rehmsmeier 2015 (Batch C #14) PR over ROC/accuracy; van Kollenburg et al. 2024 (Batch B #17) cost operating point; Huyen DMLS — slice/drift evaluation | Real-world data arrives in any shape, so adapters normalise shape and the evaluation harness stays fixed; drift quarters are a slice, and a threshold is a train decision whose test behaviour must be measured, not assumed |
| 2026-12-08 | SKAB enters through an adapter (series = group/split unit); headline scoring is PER-EPISODE (detected segments + false-alarm episodes), per-point F1 demoted to secondary and labelled flattering; baseline = robust median/MAD z-score fit on train series only, threshold = train q99 | Wu & Keogh 2023 (Batch C #12) anomaly benchmarks flatter — episode scoring over point scoring; Pineau et al. 2021 (Batch C #13) ledger fields; Huyen DMLS — evaluation defined by the decision the alert triggers | An alert is an episode-level decision (someone goes and looks), so the score must be episode-level; SKAB's ~28% anomaly share makes per-point numbers look better than the detector is |
| 2026-12-08 | TEP (Rieth 2017) enters through an adapter that reduces raw .RData frames file-by-file to per-run summaries; split is by composite run (fault, simulationRun), never by row; binary headline = macro-F1 (normal runs are 500 of 10,500), per-fault recall always printed (faults 3/9/15 are the known-hard cases for detection) | Ramasso & Saxena 2014 (Batch C #9) protocol discipline — state the exact evaluation setup; Saito & Rehmsmeier 2015 (Batch C #14) imbalance-aware metrics; Kleppmann DDIA — data flow: reduce at the source, one file in memory at a time | A run is one trajectory: row splits leak it, and run-level summaries keep the 5M-row file tractable without holding raw frames together; imbalance direction is reversed here (faults are the majority), so macro-F1, not accuracy, carries the claim |
| 2026-12-08 | WM-811K real file obtained from the ORIGINAL MIR Lab source (no login), not a mirror and not Kaggle; pickle opcode-scanned before any load; load itself is gated on Ishaan's explicit approval after the environment's execution-risk flag | Wu et al. 2015 (Batch A #1) dataset provenance; Pineau et al. 2021 (Batch C #13) traceability (file + SHA-256 recorded in docs/DATA_CARD_WM811K.md); Kleppmann DDIA — data provenance/lineage before processing | Provenance is part of the result: which file, from where, with which hash is recorded before any number is produced from it; a scan informs the approval decision but does not replace it |
| 2026-12-08 | Serious-audit fixes: sample std (ddof=1) standardised across all runners and records (deep-model stds corrected: GRU ±1.05→±1.28, CNN ±0.0469→±0.0574 / ±0.0261→±0.0320); the two synthetic lot-disjoint classical protocols annotated in the ledger (fixed-split 0.8664 = reference; per-seed re-drawn 0.945 mixes split variance); local git initialised in staging so ledger rows carry a real commit hash from now on (pre-git rows keep commit=local-staging, marked pre-git in docs/TRACEABILITY.md) | AUDIT_SERIOUS.md (project root) findings 1–3; Pineau et al. 2021 (Batch C #13) traceability | A spread, a protocol, and a commit are part of the result — a number without all three is not comparable or traceable |
| 2026-12-08 | First deep models: SmallWaferCNN trained on SYNTHETIC data (3 seeds, both splits); C-MAPSS RUL sequence model = GRU, not LSTM — Zheng et al. 2017 (Batch C #11) establish the recurrent family, GRU chosen for ~25% fewer parameters on 100 training engines; normalisation fit on train engines only, RUL cap 125, predictions clipped exactly as the RF runner for comparability (Ramasso & Saxena 2014, Batch C #9) | Zheng et al. 2017 (Batch C #11); Babu et al. 2016 (Batch C #10); Pineau et al. 2021 (Batch C #13) multi-seed reporting; Park et al. 2024 split-before-preprocessing | Deep models are evaluated under the same gates as baselines — multi-seed mean ± std, same splits, same clipping — and a deep model losing to a classical baseline is a recorded result (both did; see FAILURES.md), not a reason to quietly re-tune until it wins |

## (c) 7-pass reread / rebuild rule

From PLAN.md (Ishaan's rule, 2026-12-08):

Read papers → build → reread papers → compare against what was built → re-improve.
**7 passes total, then stop.** Any pass may uproot the project from scratch and
rebuild if the evidence says that gives the best solution. Discarding prior work
is allowed and expected. Each pass ends with a dated snapshot in the README:
what changed, what score moved, what was killed and why.

## (d) Hard gates — every pass, no exceptions

1. **Split before preprocessing.** Split first; fit imputation, scaling, feature
   selection, and any oversampling on train only; apply unchanged to test.
2. **No single-seed claims.** Headline numbers are mean ± std over 3–5 seeds.
   **Std convention (audit fix, 2026-12-08): sample std, ddof=1, everywhere** —
   every runner, ledger row, and document. Population std (ddof=0) understates
   seed variance and is not used for any reported spread in this project.
3. **No accuracy-only claims on imbalanced data.** WM-811K is ~85% "None";
   macro-F1 and per-class recall are the headline, accuracy is secondary.
4. **Every number is traceable:** commit + config + data version + seed,
   recorded in `experiments/ledger.csv`. A number without those four is not a result.
5. **FAILURES.md is kept, not hidden.** Every failed idea gets: hypothesis,
   what was tried, result, why it likely failed, what it ruled out, next decision.
6. **No data in the repo.** Datasets, pickle files, and checkpoints are never
   committed (see `.gitignore`). Download scripts / instructions only.
| 2026-12-08 | WM-811K real run executed after Ishaan's explicit approval of the specific MIR file (hash re-verified before load): data-quality pass first, then classical baseline on the FULL deduped set, both splits, 3 seeds; CNN as a documented subsampled lot-disjoint run | Wu et al. 2015 (Batch A #1); Pineau et al. 2021 (Batch C #13) multi-seed + traceability; Park et al. 2024 split-before-preprocessing (scaling inside the pipeline) | Provenance + approval gate honoured; headline = macro-F1 mean ± std; the lot-disjoint vs random comparison is reported as measured, even where it shows no gap for hand-made features |
