# Semiconductor Equipment Health — Deep Learning Rebuild

[![CI](https://github.com/guptaishaan03/semiconductor-equipment-health/actions/workflows/ci.yml/badge.svg)](https://github.com/guptaishaan03/semiconductor-equipment-health/actions/workflows/ci.yml)

**One line:** classify wafer-map defect patterns (WM-811K, 9 classes) with a
small deep learning model — evaluated honestly, with a lot-disjoint split that
none of the standard papers use.

> Status: **Pass 2 in progress (2026-12-09) — the evaluation-fix pass.**
> Pass 1 (v1.0–v1.2, snapshot log below) built the foundation on five real
> datasets. Pass 2 reread the papers and fixed how results are judged
> (`docs/PASS2_REREAD.md`); interim record in `docs/PASS2_PROGRESS.md`.
> Landed so far, all on strict identical protocols (lot-disjoint split,
> full test set, 3 seeds): WM-811K classical macro-F1 **0.6079** vs CNN
> 32×32 **0.6426 ± 0.0862** — the CNN's mean wins, its weak class rotates
> by seed (diagnosed as training instability, now a Pass 3 target);
> SECOM cost-based threshold sweep **killed** (train-chosen alarm points
> do not transfer under drift); C-MAPSS (aero-engine analogue) model
> ranking **flips with the metric** — random forest wins both, GRU vs
> ridge swap places between RMSE and the NASA score. Still running:
> the 64×64 resize ablation + WM-811K error analysis. Pass 3 is planned
> and pre-built (`docs/PASS3_PLAN.md`). Proposal and metrics were
> fixed before training: see `docs/PROPOSAL.md`.

## Why this project exists

A wafer map's failure pattern (Center, Donut, Edge-Ring, Scratch, …) tells a
fab engineer what went wrong in the process. This project builds the triage
model that surfaces problem wafers first — and proves its score the hard way:
macro-F1 and per-class recall as the headline (the data is ~85% "None"),
baselines first, and results reported on **both** a random split and a
lot-disjoint split, side by side.

## How this project is run

- **7-pass loop:** read the papers → build → reread → compare → re-improve.
  7 passes, then stop. Any pass may rebuild from scratch. See `PLAN.md`
  (project root) and `context/README.md`.
- **Papers first:** every modelling decision cites the 21-paper library
  (`REFERENCES.md`, project root) or a two-book source (Kleppmann DDIA /
  Chip Huyen, Designing ML Systems) — logged in `context/README.md`.
- **Hard gates:** split before preprocessing · no single-seed claims ·
  no accuracy-only claims on imbalanced data · every number traceable to
  commit + config + data version + seed in `experiments/ledger.csv` ·
  failures kept in `FAILURES.md`.

## Layout

```
context/       the discipline: papers-first, two-book rule, 7-pass rule, hard gates
docs/          PROPOSAL.md — problem, users, costs, metrics, splits, baselines
src/           data_loading.py (safe pickle loader + dedupe) · preprocess.py
               (nearest-neighbour resize) · features.py (Wu-2015-style) ·
               models.py (classical baselines + small CNN) · metrics.py ·
               splits.py (random-stratified + lot-disjoint, tested) ·
               deep_models.py (GRU for C-MAPSS RUL)
               adapters/secom.py — SECOM -> common shape + data-quality report
               adapters/cmapss.py — C-MAPSS (aero-engine ANALOGUE) -> common shape
               adapters/skab.py — SKAB -> common shape (series = group) + quality report
               adapters/tep.py — TEP (Rieth 2017) -> per-run summaries + quality report
scripts/       make_synthetic.py (SYNTHETIC smoke data) · run_pass1.py (end-to-end)
               run_secom.py (SECOM chapter: both splits, baselines, ledger)
               run_cmapss.py (C-MAPSS analogue: engine-disjoint RUL baselines)
               run_skab.py (SKAB chapter: series-disjoint, per-episode scoring)
               run_tep.py (TEP chapter: run-disjoint, binary + 21-class baselines)
               run_cnn_synthetic.py (CNN on SYNTHETIC data, 3 seeds, both splits)
               run_cmapss_gru.py (C-MAPSS analogue: GRU sequence model vs RF)
configs/       pass1_baseline.json · secom_baseline.json · skab_baseline.json · tep_baseline.json
experiments/   ledger.csv — one row per run, Pineau et al. checklist fields
tests/         python3 -m unittest discover -s tests -v  (104 tests, all passing)
FAILURES.md    failure log — kept, not hidden
```

## Data

WM-811K / LSWMD (~2.1 GB pickle) is **not** in this repo and is never
committed. Download instructions, the pickle-safety warning, and the
loader (labelled-only, dedupe with counts, conflicting labels dropped)
are in `src/data_loading.py`. The MIR Lab original has been downloaded
to `data/raw/WM811K.pkl` (provenance, hashes, and the pickle opcode
scan: `docs/DATA_CARD_WM811K.md`). Ishaan approved loading it on
2026-12-08; the SHA-256 was re-verified immediately before the load
and the real run (v1.0) was
`venv/bin/python scripts/run_pass1.py --source data/raw/WM811K.pkl --seeds 0,1,2`.
(`run_pass1.py` now supports `--seeds 0,1,2`: one aggregated ledger row
per split × model with macro-F1 mean ± std over seeds.)

## Visual report

All charts are generated by `scripts/make_visual_report.py` from the
recorded experiment JSONs — no hand-typed numbers.

![One real wafer map per class](docs/assets/wafer_gallery.png)

![WM-811K head-to-head](docs/assets/head_to_head.png)

![Worst-class recall per seed](docs/assets/worst_class.png)

![Per-class recall](docs/assets/per_class.png)

![Selective prediction: coverage vs risk](docs/assets/coverage_risk.png)

![C-MAPSS ranking flip](docs/assets/cmapss_ranking.png)

![SECOM drift](docs/assets/secom_drift.png)

## Decision log — every approach tried, and what the evidence said

| # | Approach | Hypothesis | Verdict | Evidence |
|---|----------|------------|---------|----------|
| 1 | Random split evaluation | Standard practice is fine | **Killed** | Lot-disjoint split is the honest protocol; every headline since uses it (Pass 1) |
| 2 | Hand features (Wu et al.) + logistic regression | Strong classical baseline | **Kept as the baseline** | 0.6079 macro-F1 on the strict protocol; no lot leakage for hand features |
| 3 | SmallWaferCNN, Pass 1 recipe (fixed 10 epochs, no validation) | Deep model beats classical | **Won on mean, failed on trust** | 0.6426 ± 0.0862, but each seed sacrificed a different class (worst class 0.139–0.253) |
| 4 | Bigger input, 64×64 | The 32×32 resize destroys thin Scratch/Loc evidence | **Killed** | 0.5400 ± 0.1971 — worse and wilder; Loc recall fell (0.239 vs 0.369) |
| 5 | Failed-die-preserving maxpool resize (Branch A) | Preserving every failed die fixes Scratch/Loc | **Killed as a lever** | Under the stabilized recipe: 0.6493 ± 0.0559 vs 0.6592 ± 0.0255 for plain resize; seed 2 still dipped (Scratch 0.259) |
| 6 | Stabilized training (Branch B): inner validation split + cosine LR + early stop on val macro-F1 | The disease is training instability, not capacity or input | **Confirmed — now the standard recipe** | 0.6592 ± 0.0255; worst class 0.4943 ± 0.0414 (was ~0.20); no sacrificed class in any seed |
| 7 | SECOM: cost-based threshold sweep on train | A cost-chosen operating point beats fixed rules | **Killed** | Test cost no better than the 5%-FAR rule; RF collapsed to predicting all-pass at swept thresholds |
| 8 | SECOM: cost inside the loss (class weights) | Moving cost into training rescues it | **Killed** | Cost 161.0 vs 166.0 plain for logreg, worse recall/GM; RF still all-pass. Both placements fail under drift |
| 9 | C-MAPSS: pick the model by RMSE | RMSE is the natural RUL metric | **Replaced** | By NASA's asymmetric score the 2nd place flips (ridge beats GRU); RF wins both. Metric choice is model choice |
| 10 | C-MAPSS: GRU (sequence model) | Recurrence beats window features | **Not on 100 engines** | RMSE 17.76 ± 1.28, NASA 1339.5 ± 705.4 — unstable; window-CNN matched its RMSE (17.73 ± 0.42) with 3× tighter spread |
| 11 | Selective prediction (reject option) | Abstaining on low-confidence maps cuts risk | **Confirmed** | Branch B seed 0: risk 22.7% at full coverage → 5.6% at 50% coverage (coverage–risk chart above) |
| 12 | Fixed alarm threshold under drift (SECOM time split) | A threshold chosen on train holds | **Killed** | Target 5% train FAR became ~8–19% on test; the fail process itself changed (13.5% → 3.3% by quarter) |

## Snapshot log

Dated evidence, newest last. Each entry: what changed, what score moved,
what was killed and why — linked to the commit/config that produced it.

| Version | Date | What changed | Score change | Killed / decided |
|---|---|---|---|---|
| v0 | 2026-12-08 | Foundation: proposal, context discipline, split helper + tests, ledger, failure log, config skeleton. No data, no training. | — (no runs yet) | Old repo's clustering/dashboards pipeline discarded — see AUDIT.md in project root |
| v0.5 | 2026-12-08 | Pass 1 pipeline built: safe WM-811K loader with dedupe/conflict counts, nearest-neighbour resize, Wu-2015-style classical features, metrics module, classical baseline, `scripts/run_pass1.py`, synthetic smoke data. 21 tests, all passing. | **SYNTHETIC only:** classical logreg macro-F1 1.0000 (random split) vs 0.8664 (lot-disjoint) — the leakage gap is measurable, exactly as designed. Always-None: macro-F1 0.0762 / 0.0706 vs accuracy 0.5214 / 0.4661 (secondary). Real-data run pending. | CPU torch install failed (download timeout) — CNN defined but UNTESTED here, marked as such in `src/models.py`; see FAILURES.md |
| v0.6 | 2026-12-08 | **C-MAPSS analogue added:** `src/adapters/cmapss.py` + `scripts/run_cmapss.py`, data card `docs/DATA_CARD_CMAPSS.md`, 13 new tests (full tree: 42 tests, all passing). C-MAPSS is aero-engine analogue data — NOT semiconductor data; it proves the equipment-health method only. FD001 downloaded from NASA (data.nasa.gov). Engine-disjoint evaluation only; RUL capped at 125 everywhere. | **C-MAPSS FD001, single-seed smoke (seed 0), NOT a headline result:** official test (last cycle, 100 engines) — constant RMSE(cap125) 41.57, ridge 18.48, random forest 16.84 (uncapped 17.99, NASA score 702.1). Held-out train engines — constant 33.18, ridge 22.90, random forest 20.25. In the known honest FD001 range (simple baselines ~19–22, good sequence models ~13–17) for the window-feature baselines. | First NASA S3 mirror returned 403 (data.nasa.gov source used instead); 6 of 21 FD001 sensors are constant (s1, s5, s10, s16, s18, s19) — no feature story may be told about them; see FAILURES.md |
| v0.6 | 2026-12-08 | SECOM chapter added: `src/adapters/secom.py` (common shape: run_id, timestamp, time_order, group = chronological quarter, 590 sensors, y) + data-quality report, `scripts/run_secom.py`, `docs/DATA_CARD_SECOM.md`, 8 new tests (42 total in tree, all passing). Real SECOM data downloaded from UCI (CC BY 4.0), never committed. | **REAL SECOM, single-seed baseline smoke (not headline):** PR-AUC (no-skill floor in brackets) — random split: always-pass 0.067 [0.067], logreg 0.110, random forest **0.264**; time split: always-pass 0.054 [0.054], logreg **0.148**, random forest 0.101. The ranking flips between splits. Always-pass has the highest time-split accuracy (0.946) with recall 0. Data quality: 41,951 missing cells (4.5%), 116 constant sensors, 0 duplicates, fail-rate drift Q1 13.5% → Q3 3.3% → Q4 6.1%. | Train-set 5%-FAR threshold did not transfer (RF test FAR 20.1% random / 9.8% time) — logged in FAILURES.md; achieved FAR is now always reported next to the target |
| v0.7 | 2026-12-08 | **First deep models.** Torch unblocked: PyPI install failed on /tmp space (512 MB tmpfs vs 539 MB CUDA wheel), CPU index + TMPDIR on home filesystem installed **torch 2.15.0+cpu** — documented in requirements.txt / FAILURES.md. Added `scripts/run_cnn_synthetic.py` (SmallWaferCNN, 3 seeds, both splits), `src/deep_models.py` + `scripts/run_cmapss_gru.py` (GRU for C-MAPSS RUL — GRU over LSTM for ~25% fewer parameters on 100 engines), forward-shape smoke tests (full tree: 57 tests, all passing). | **SYNTHETIC only:** CNN macro-F1 0.9389 ± 0.0574 (random) / 0.7984 ± 0.0320 (lot-disjoint) (sample std, ddof=1 — corrected from population std 0.0469 / 0.0261, audit fix 2026-12-08) — **loses to classical logreg on both splits** (1.0000 / 0.8664, single seed); Near-Full recall 0.0 on lot-disjoint in all seeds. **C-MAPSS FD001 analogue (NOT semiconductor data), official test, 3 seeds:** GRU RMSE(cap125) **17.76 ± 1.28** (sample std, ddof=1 — corrected from population std ± 1.05, audit fix 2026-12-08), uncapped 18.73, NASA 1339.5 — **does not beat the RF baseline** (16.84 / 17.99 / 702.1, single seed); seed 1 alone (16.35) would have faked a win, which is why multi-seed reporting is a gate. | Both deep models lost to their classical baselines at this scale/budget — kept as recorded Pass 1 results in FAILURES.md, not re-tuned into wins. Killed: plain PyPI torch install on this VM; "sequence model by default beats window features" assumption |
| v0.8 | 2026-12-08 | **WM-811K real data obtained — load pending approval.** Downloaded the original MIR Lab zip with no login (`mirlab.org/dataset/public/MIR-WM811K.zip`, 344,542,743 bytes, zip SHA-256 `81431a81…53eef`, integrity test passed); extracted `WM811K.pkl` → `data/raw/WM811K.pkl` (2,022,961,642 bytes, SHA-256 `72060522…72ad`). Pickle safety: size matches the zip directory; `pickletools` opcode scan (30.3M opcodes, executes nothing) found only the 11 standard pandas/numpy reconstruction globals, no os/sys/subprocess/eval/exec. Full record: `docs/DATA_CARD_WM811K.md`. Also: `run_pass1.py` gained `--seeds` (aggregated mean ± std ledger rows) + `--cache-features`, verified on synthetic data (3 seeds). | — (no real-data run yet — no numbers claimed) | **Blocked, not killed:** the environment's execution-risk check flagged the pickle (unpickling can run code). It has NOT been loaded; the data-quality pass and the 3-seed both-splits baseline run wait for Ishaan's explicit approval of this specific file. Kaggle route not used (login required, no account created). See FAILURES.md |
| v0.9 | 2026-12-08 | **SKAB chapter added:** `src/adapters/skab.py` (series = group/split unit) + data-quality report, `scripts/run_skab.py`, `docs/DATA_CARD_SKAB.md`, `configs/skab_baseline.json`, 8 new tests. Real SKAB data downloaded from the official GitHub repo (GPL-3.0, noted in the card), never committed. Headline scoring is PER-EPISODE; per-point F1 is secondary and labelled flattering. | **REAL SKAB, single-seed baseline smoke (not headline):** series-disjoint split (25 train / 10 test series) — robust z-score baseline detected **2/10 episodes**, 0 false-alarm episodes, per-point F1 0.136 (precision 1.000, recall 0.073, secondary/flattering). Data quality: 35 series, 46,806 rows, 0 missing cells, 0 constant sensors, anomaly share 27.9% overall (0–49.2% per series), 34 episodes; the anomaly-free file ships without label columns (adapter flags it). | The simple z-score baseline is a floor, not a detector — misses most episodes at a train-q99 threshold; kept as the recorded floor in FAILURES.md, threshold ablation + learned detector are later-pass candidates |
| v0.9 | 2026-12-08 | **TEP chapter added:** `src/adapters/tep.py` (raw .RData reduced file-by-file to per-run summaries; split unit = composite run) + data-quality report, `scripts/run_tep.py`, `docs/DATA_CARD_TEP.md`, `configs/tep_baseline.json`, 5 new tests (full tree: 71 tests, all passing). All four files downloaded from Harvard Dataverse (CC0), sizes verified byte-exact; evaluation uses the two training files. | **REAL TEP (simulated plant), single-seed baseline smoke (not headline):** run-disjoint split (7,350 train / 3,150 test runs) — binary macro-F1: always-normal 0.046, logreg 0.659, random forest 0.673 (fault F1 0.963 but balanced accuracy only 0.704 — normal runs get called faulty); multiclass RF macro-F1 **0.899** with per-fault recall: fault 0 (normal) **0.16**, fault 9 **0.15**, fault 15 0.76, most others 0.89–1.00. Data quality (training files, counted): 5,250,000 rows, exactly 500 runs per fault 0–20, 0 missing, 0 constant variables, 0 duplicates. | Full in-memory read of TEP_Faulty_Testing.RData (~10.1M rows) was OOM-killed in this environment — its card counts are labelled documented shape, not counted; see FAILURES.md. Killed: whole-file reads for TEP-scale .RData here |
| v1.0 | 2026-12-08 | **WM-811K REAL RUN — Pass 1 headline.** Ishaan explicitly approved loading the MIR file ("Yes, load the MIR Lab file and run"); SHA-256 re-verified before load (matched `72060522…72ad` exactly). Data-quality pass completed into `docs/DATA_CARD_WM811K.md` (script `scripts/data_quality_wm811k.py`): 811,457 maps; 172,950 labelled; 638,507 unlabelled (MIR stores them as uint64 `[0, 0]` placeholders — 0 genuine multi-label rows); dedupe removed 3,238 exact duplicates and dropped 14 conflicting-label maps (28 rows) → **169,684 kept** across **10,762 lots**; 346 distinct labelled map shapes. Classical baseline ran on the FULL deduped set (`scripts/run_pass1.py --seeds 0,1,2`, feature cache `data/features_wm811k.npz`). SmallWaferCNN ran lot-disjoint only on a documented class-stratified subsample (`scripts/run_cnn_wm811k.py`: train cap 3,000/class → 16,930; test cap 1,000/class → 5,211; 10 epochs, resize 32×32). | **REAL WM-811K, 3 seeds, macro-F1 mean ± std (headline):** classical logreg — random stratified **0.5958 ± 0.0047**, lot-disjoint **0.5991 ± 0.0082** (accuracy 0.711 / 0.713, secondary; always-None macro-F1 0.102 at accuracy 0.850 / 0.855). Lot-disjoint per-class recall (classical): Loc 0.445 and Scratch 0.474 are the weak classes in BOTH splits; Near-Full 0.955 on tiny support (141 maps total — noisy); None 0.701 (balanced weighting trades it for minority recall). **CNN (subsampled test set — not the identical protocol as the full-set classical run):** lot-disjoint macro-F1 **0.6920 ± 0.0215**, accuracy 0.7159; per-class recall mean — Loc 0.369, Scratch 0.382 with extreme seed variance (0.14 / 0.21 / 0.80), Near-Full 0.909, None 0.802. | Killed: the assumption that the lot-disjoint score must drop below random for every model family — for hand-made features it did not (0.599 vs 0.596); the leakage-gap claim now rests on the CNN/full-protocol comparison, still to be run identically. Loader quirk found: `load_wm811k`'s report mislabels the 638,507 unlabelled MIR rows as "multilabel" (exclusions correct, bucket name wrong) — see FAILURES.md; `scripts/data_quality_wm811k.py` counts are the source of truth for this file. Random-split CNN deferred (classical covers random; lot-disjoint is the honest headline). |
| v1.1 | 2026-12-08 | **Multi-seed hardening:** SECOM re-run with 5 seeds on both splits and C-MAPSS classical baselines with 3 seeds (`scripts/run_multiseed.py`, full record `docs/MULTISEED_RESULTS.md`, per-seed raw values in `experiments/multiseed_results.json`). Single-seed smoke numbers are no longer the best available evidence for these two chapters. | **SECOM (5 seeds, mean ± sample std):** random split — logreg PR-AUC 0.1616 ± 0.0514, RF **0.2439 ± 0.1082**; time split — logreg **0.1482 ± 0.0000**, RF 0.0929 ± 0.0128. The ranking flip (RF wins random, loses time) holds in 4/5 seeds on PR-AUC; RF's time-split loss is consistent in all 5. The train-set 5%-FAR target still does not transfer (RF achieved test FAR 18.6% ± 2.8% random / 8.2% ± 1.3% time). **C-MAPSS FD001 analogue (3 seeds, official test):** RF RMSE(cap125) **16.8944 ± 0.0726** (seed-0 value 16.84 reproduces the smoke run exactly); ridge 18.4825 ± 0.0000 (deterministic). | Killed: any doubt that the SECOM flip was a one-seed artefact — it was not. Also killed: treating the single-seed C-MAPSS RF number as unrepresentative — its seed variance is small |
| v1.1 | 2026-12-08 | **Pass 2 error analysis:** `scripts/error_analysis.py` groups and counts the failures of the two existing real results (SECOM time-split models; C-MAPSS RF per-engine errors) — full record `docs/ERROR_ANALYSIS.md`. Re-run on 2026-12-08 after the audit fixes so the raw artifact `experiments/error_analysis_raw.json` now backs the counts. | **SECOM (time split):** RF misclassifies 42 test runs (29 false alarms / 13 missed fails); the biggest group is **borderline_score — 35 of 42** on the re-run (34 as originally recorded; the +1 is the audit's `threshold_at_far` off-by-one fix shifting the train threshold slightly — total failures unchanged). Logreg makes fewer errors (21) but 16 are missed fails and 13 are confident errors — the more dangerous mode. **C-MAPSS FD001 analogue:** **63 of 100 test engines are predicted late** (predicted RUL > true RUL — the direction the NASA score punishes hardest); worst engine 79 (+53.3). Life length and the constant sensors were checked and ruled out as explanations. | Decided (hypotheses for Pass 2 experiments, not applied): SECOM — cost-based threshold sweep on train scores instead of the fixed 5%-FAR point; C-MAPSS — select model/clip by the NASA asymmetric score instead of plain RMSE |
| v1.2 | 2026-12-08 | **Serious independent audit + fixes + local git.** Adversarial audit of every headline claim, the leakage discipline in code, the ledger, and FAILURES.md (`AUDIT_SERIOUS.md`, project root): verdict **PASS WITH FINDINGS — CRITICAL 0 · MAJOR 3 · MINOR 5**. Fixes applied the same day; staging then became a local git repo (Ishaan approved) — first commit `cb05861`, traceability record in `docs/TRACEABILITY.md`. `scripts/run_pass1.py` is now git-aware like the other runners (its ledger commit field uses `src/gitinfo.current_commit()`), and its conclusion template no longer mislabels 3-seed runs. | No result number changed except the corrected spreads: GRU cap125 **17.76 ± 1.28** and CNN synthetic ± **0.0574 / 0.0320** (sample std, ddof=1 — the deep runners had used population std, understating variance ~18%; means unchanged). The two synthetic classical lot-disjoint numbers (0.8664 fixed-split vs 0.945 ± 0.0682 per-seed re-drawn splits) are annotated in the ledger with their exact protocols; fixed-split is the declared reference protocol. The audit's blocked checks were closed by execution: **82 tests, all passing**, and the WM-811K SHA-256 recomputed — matches the data card. | Found by a new test and fixed: `threshold_at_far` off-by-one (a 5% train FAR target actually delivered ~6% on 100 negatives) — historical SECOM rows stand as recorded (they report achieved FAR). Killed: `commit=local-staging` as a going-forward value — pre-git rows keep it honestly; new rows carry the real short hash |
| v1.3 | 2026-12-10 | **Pass 2 close-out — reread fixes, all four workstreams complete.** (a) WM-811K error analysis of CNN32 seed 0 (`docs/PASS2_ERROR_ANALYSIS_WM811K.md`): Loc/Scratch errors are dominated by predicting None (Loc 253/386 errors, Scratch 169/229), not Loc↔Scratch confusion; error rate rises with map area (4.45% at 500–1000 dies → 12.08% at 2000+). (b) Strict head-to-head on the identical protocol (split seed 0, train cap 16,930, FULL lot-disjoint test 33,949): classical 0.6079, CNN32, CNN64 — full numbers in the Score change column. Resize ablation + destruction measurement: 0% of Scratch/Loc maps lose all failed dies at either size, but 32×32 thins survival to <1 die on average (Scratch 0.72, Loc 0.89 vs 2.90 / 3.56 at 64×64). (c) SECOM cost-threshold sweep (`experiments/pass2_secom_sweep.json`, 5 seeds, time split). (d) C-MAPSS model selection by NASA score vs RMSE (`experiments/pass2_cmapss_nasa.json`, 3 seeds). CNN64 stage OOM root-caused and fixed en route (`prep_split` resizes only split indices in float32; FAILURES.md). | **WM-811K strict head-to-head macro-F1 (mean ± sample std, 3 seeds):** classical **0.6079 ± 0.0**, CNN32 **0.6426 ± 0.0862**, CNN64 **0.5400 ± 0.1971** (seed 2 collapsed, 0.3124). Loc recall: classical 0.460 / CNN32 0.369 / CNN64 0.239. Scratch recall: classical 0.526 / CNN32 0.382 / CNN64 0.419. **SECOM:** cost-chosen thresholds did not beat the old rules — RF train-optimal threshold caught 0/17 test fails. **C-MAPSS (analogue):** RF wins both metrics (RMSE cap125 16.89 ± 0.07; NASA 733.6 ± 27.5); second place flips by metric — RMSE: GRU 17.76 ± 1.28 > ridge 18.48; NASA: ridge 819.0 > GRU 1339.5 ± 705.4. | Killed: (1) "64×64 input fixes Loc/Scratch" — more surviving dies, worse and less stable scores; the weak-class problem is training instability + a None-sink failure mode, not resolution. (2) "32×32 resize destroys the scratches" as stated — annihilation is 0%; thinning to a sub-one-die trace is the measured effect. (3) SECOM cost-chosen operating points — train-chosen thresholds don't transfer under drift; alarm lines must be re-set from recent data. (4) C-MAPSS model selection by RMSE alone — the metric chooses the model; NASA score is the selection metric. All four in FAILURES.md |
