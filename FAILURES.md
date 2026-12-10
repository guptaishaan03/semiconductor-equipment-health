# Failures Log — Kept, Not Hidden

Hard gate (context/README.md): every failed idea is recorded here.
A project where nothing ever failed is a project nobody should trust.

One entry per failure. Copy the template:

---

## Template — YYYY-MM-DD — [short title]

- **Hypothesis:** what we expected to happen, and why
- **What was tried:** config, split, seeds, data version, commit
- **Result:** the numbers (mean ± std), or the exact error / behaviour
- **Why it likely failed:** best current explanation, labelled as explanation, not fact
- **What it ruled out:** what we will not try again in this form, and why
- **Next decision:** keep / kill / change — and what happens next

---

<!-- Entries start below this line. -->

---

## 2026-12-08 — SKAB: simple robust z-score baseline detects only 2 of 10 test episodes

- **Hypothesis:** a deliberately simple baseline — per-sensor robust median/MAD fit on train series only, score = max |robust z|, threshold at the 99th percentile of train scores — would detect most anomalous episodes on held-out SKAB series, setting a respectable floor for the anomaly chapter.
- **What was tried:** `scripts/run_skab.py`, SKAB real data (waico/SkAB, GPL-3.0), series-disjoint split (25 train / 10 test series, seed 0), per-episode scoring as headline.
- **Result:** episodes detected **2/10**; false-alarm episodes 0; per-point precision 1.000 / recall 0.073 / F1 0.136 (secondary). A first loader bug in the same session (scalar assignment on an empty DataFrame made series_id NaN) was caught by the run itself and fixed before any number was recorded.
- **Why it likely failed:** the q99 threshold on max-z is extremely conservative, and train series themselves contain anomalies (~28% of points), which inflates the train score distribution the threshold is taken from. When it fires it is right — it just almost never fires. (Explanation, consistent with precision 1.0 at recall 0.073.)
- **What it ruled out:** max-z + a high train quantile as a serious SKAB detector. It stays in the ledger as the floor, not as a method.
- **Next decision:** keep as baseline; a learned / reconstruction detector is a later-pass candidate, judged per-episode against this floor. Threshold choice (lower quantile, or threshold on anomaly-free series only) is a named ablation candidate.

---

## 2026-12-08 — TEP: full in-memory read of TEP_Faulty_Testing.RData is OOM-killed

- **Hypothesis:** pyreadr could read all four TEP .RData files in this environment the way it read the training files, so the data card could carry counted (not documented) values for the testing files too.
- **What was tried:** one pass reading `TEP_Faulty_Testing.RData` (837 MB on disk, ~10.1M rows) with pyreadr to compute its data-quality report; fault-free testing (480,000 rows) was counted successfully in the same session.
- **Result:** the process was **OOM-killed** (exit after ~37 s, memory exhausted at the 6 GB shared limit). The file itself is intact: its download was verified byte-exact (836,882,037 bytes) against the Dataverse record.
- **Why it likely failed:** 10.1M rows × 55 float64 columns is ~4.4 GB as a bare frame, and pyreadr's R-object conversion needs substantially more than the frame's final size on top of that (explanation, consistent with the 5M-row training file reading fine in the same environment).
- **What it ruled out:** whole-file in-memory reads for TEP-scale .RData in this environment. The card therefore labels faulty-testing counts as *documented shape*, not counted values.
- **Next decision:** the split evaluation uses the training files only (already the design), so no result is blocked. If the testing files are ever needed, read them with a streaming/chunked path (e.g. convert once on a bigger machine, or an R-based row-chunked export) — do not retry the same whole-file read here.

---

## 2026-12-08 — C-MAPSS download: first NASA mirror returned 403

- **Hypothesis:** the NASA PCoE dataset hosted on the phm-datasets S3 bucket (`phm-datasets.s3.amazonaws.com/NASA/6.+Turbofan+Engine+Degradation+Simulation+Data+Set.zip`) would download directly.
- **What was tried:** one HEAD request against that S3 URL while setting up the C-MAPSS adapter (aero-engine ANALOGUE data — not semiconductor data).
- **Result:** HTTP 403 Forbidden from AmazonS3.
- **Why it likely failed:** that bucket no longer allows anonymous direct access to that object (explanation, not verified fact).
- **What it ruled out:** nothing about the dataset. The official NASA legacy source at data.nasa.gov (`https://data.nasa.gov/docs/legacy/CMAPSSData.zip`, 12 MB) downloaded fine on the next attempt and was used; no third-party mirror was needed. Source named in `docs/DATA_CARD_CMAPSS.md`.
- **Next decision:** keep the data.nasa.gov source as the documented download path for C-MAPSS in this project.

---

## 2026-12-08 — C-MAPSS FD001: 6 of 21 sensors are constant and carry no signal

- **Hypothesis:** all 21 sensor channels would vary and contribute features for RUL regression on FD001.
- **What was tried:** data-quality pass in `src/adapters/cmapss.py` (constant-column check, globally and per operating condition) before modelling, per the standing data-quality rule.
- **Result:** op3 (= 100) and sensors s1, s5, s10, s16, s18, s19 are constant across the whole FD001 train and test frames; the same six sensors are constant in every checked operating condition. Their window mean/std features are therefore near-useless (std = 0).
- **Why it likely failed:** FD001 is a single operating condition (sea level) — those channels only vary across operating conditions, which FD001 does not have (documented in the dataset readme; a known FD001 property).
- **What it ruled out:** expecting 21 useful sensors on FD001. The baselines in `scripts/run_cmapss.py` were still run with all channels (scaling handles constant columns safely), but no feature-importance story may be told about the constant six.
- **Next decision:** keep all channels for FD001 comparability with the literature; revisit dropping constant sensors as a Pass 2 ablation, and expect them to matter only on FD002/FD004 (six conditions).

---

## 2026-12-08 — SECOM: train-set 5% false-alarm threshold does not transfer to test

- **Hypothesis:** a score threshold chosen on train to give a 5% false-alarm rate (FAR) on train passes would give roughly 5% FAR on test, so "recall at 5% FAR" could be reported as one clean number (operating-point idea from van Kollenburg et al. 2024, Batch B #17).
- **What was tried:** `scripts/run_secom.py`, SECOM real data (UCI doi:10.24432/C54305), seed 0, threshold set on train scores only, applied unchanged to test, for logistic regression and random forest on both splits.
- **Result:** random forest — target 5% train FAR became **20.1% test FAR** (random split) and **9.8% test FAR** (time split). Logistic regression transferred better (6.5% / 1.7%) but not exactly. Recall at those thresholds: RF 0.619 / 0.235.
- **Why it likely failed:** score distributions shift between train and test — SECOM's fail rate itself drifts ~4× across the timeline (data card: Q1 13.5% → Q3 3.3%), and the random forest's probability scores are poorly calibrated, so a train quantile is not a test quantile. (Explanation, consistent with the drift counts; calibration not yet measured directly.)
- **What it ruled out:** reporting "recall at 5% FAR" without the *achieved* test FAR next to it. Any operating-point claim in this project must print target FAR, achieved FAR, and the split it was measured on.
- **Next decision:** keep the train-set threshold rule (it is the honest, leakage-free way to choose an operating point), always report achieved FAR, and add a calibration check (Guo et al. 2017, noted in REFERENCES.md) in a later pass before any threshold is trusted for a cost claim.

---

## 2026-12-08 — CPU torch install failed in the staging venv

- **Hypothesis:** `pip install torch --index-url https://download.pytorch.org/whl/cpu` in `staging/venv/` would install CPU torch so the small CNN in `src/models.py` could be smoke-tested here.
- **What was tried:** one install attempt in the venv (numpy/pandas/scikit-learn installed fine in the same run: numpy 2.5.5, pandas 3.1.2, scikit-learn 1.9.1, scipy 1.18.1, python 3.12.3).
- **Result:** install exited 1 — repeated `ReadTimeoutError` against download.pytorch.org; the ~174.6 MB wheel download stalled at ~103 MB.
- **Why it likely failed:** slow/flaky connection to the PyTorch wheel index from this VM (explanation, not verified fact). Not a code problem: sklearn stack installed from PyPI without issue.
- **What it ruled out:** nothing about the CNN design. `SmallWaferCNN` is defined in `src/models.py` but is **UNTESTED here** — with torch absent, the module sets `TORCH_AVAILABLE = False` and the placeholder class raises `ImportError` on construction (verified). No CNN number will be reported until torch actually installs and it runs.
- **Next decision:** retry the torch install on the training machine / a better connection when the real WM-811K run is set up. Do not block the classical-baseline pipeline on it.

---

## 2026-12-08 — Synthetic smoke run: classical baseline is perfect on the random split (SYNTHETIC)

- **Hypothesis:** the synthetic generator's lot signature (per-lot pattern angle + noise rate) would make the random split measurably easier than the lot-disjoint split.
- **What was tried:** `scripts/make_synthetic.py` (615 rows incl. 10 injected exact + 5 injected conflicting duplicates) → `scripts/run_pass1.py --source synthetic`, classical logreg on Wu-style features, seed 0. All numbers SYNTHETIC.
- **Result:** random split macro-F1 **1.0000** vs lot-disjoint macro-F1 **0.8664** (Near-Full recall 0.0, Loc recall 0.8333 on lot-disjoint). Dedupe: 23 exact duplicates removed (10 injected + 13 natural collisions between simple synthetic patterns), 5 conflicting maps / 10 conflicting rows dropped — the conflict counts match the injection exactly.
- **Why it likely failed (as a realism check):** synthetic patterns are far cleaner and more separable than real wafer maps; a perfect random-split score says the fake data is easy, not that the model is good.
- **What it ruled out:** using synthetic scores for any claim about WM-811K. Synthetic data is pipeline proof only, labelled SYNTHETIC in the ledger and README.
- **Next decision:** keep the generator as a smoke test; the first real claim waits for the real LSWMD run with 3–5 seeds.

---

## 2026-12-08 — Torch install: PyPI attempt failed on /tmp space; CPU index + TMPDIR workaround succeeded (RESOLVED)

- **Hypothesis:** a plain PyPI install (`pip install torch --index-url https://pypi.org/simple`) in `staging/venv/` would succeed where the PyTorch CPU index had timed out.
- **What was tried:** attempt 1 — plain PyPI install. Attempt 2 — PyTorch CPU index (`https://download.pytorch.org/whl/cpu`) with `TMPDIR=~/pytorch-tmp` (home filesystem).
- **Result:** attempt 1 exited 1 — `OSError: [Errno 28] No space left on device`. Root cause found, not guessed: `/tmp` is a 512 MB tmpfs (61 MB free at the time) and pip unpacks wheels there; the PyPI torch wheel is 539 MB and additionally pulls multi-GB CUDA packages this CPU-only project does not need. The home filesystem had 231 GB free throughout. Attempt 2 **succeeded: torch 2.15.0+cpu** installed and imports cleanly.
- **Why it likely failed:** disk-space failure was in the temp filesystem, not the target filesystem — an environment trap, not a network or code problem (this supersedes the earlier entry's framing, which had only seen the network-timeout version of the failure).
- **What it ruled out:** the plain PyPI torch install on this VM. The documented path is now: CPU index + TMPDIR on the home filesystem (recorded in requirements.txt).
- **Next decision:** CNN/GRU work is unblocked. `SmallWaferCNN` is no longer "UNTESTED here" — forward-shape test added (`tests/test_deep_models.py`, skips cleanly without torch) and a synthetic training run completed (next entry).

---

## 2026-12-08 — Synthetic CNN run: SmallWaferCNN loses to the classical baseline on SYNTHETIC data

- **Hypothesis:** the small CNN, seeing raw wafer-map pixels, would at least match the Wu-style-features + logreg classical baseline on the synthetic smoke data.
- **What was tried:** `scripts/run_cnn_synthetic.py` — SYNTHETIC-v1 data, both splits (split seed 0), 3 training seeds (0, 1, 2), 15 epochs, balanced class weights fit on train only, macro-F1 mean ± std.
- **Result:** **SYNTHETIC only.** Random split: CNN macro-F1 **0.9389 ± 0.0574** (sample std, ddof=1; originally reported as ± 0.0469 population std — corrected 2026-12-08 per audit) vs classical logreg 1.0000 (single seed). Lot-disjoint: CNN **0.7984 ± 0.0320** (sample std, ddof=1; originally ± 0.0261 population std) vs classical 0.8664 (single seed). CNN Near-Full recall was 0.0 on the lot-disjoint split in all 3 seeds (the classical baseline also scored 0.0 there in its seed-0 run). The lot-disjoint gap (~0.14 macro-F1 below the random split) appears for the CNN too — the split, not the model family, is doing that.
- **Why it likely failed:** the synthetic patterns are simple geometric shapes, almost perfectly summarised by the hand-made density/geometry features the classical baseline uses, while the CNN must learn those features from only ~460 training maps — a data-starved regime where a good feature baseline is hard to beat (explanation, consistent with the synthetic generator's design; not a finding about real wafer maps).
- **What it ruled out:** any assumption that "deep" automatically beats "classical" in this project. On the real WM-811K run the CNN-vs-classical comparison must be run and reported either way — if the CNN loses there too, that is the Pass 1 result, and the failure log + error analysis (not a bigger model by default) decide the next step.
- **Next decision:** keep both model families in the real run; do not tune the CNN on synthetic data (that would be optimising for the smoke test, not the problem).

---

## 2026-12-08 — C-MAPSS GRU sequence model does NOT beat the random-forest baseline (analogue data)

- **Hypothesis:** a GRU over raw 30-cycle sensor windows (Zheng et al. 2017, Batch C #11 — the recurrent family beats window-feature models for RUL) would beat the window-feature random forest on FD001's official test set.
- **What was tried:** `scripts/run_cmapss_gru.py` — C-MAPSS FD001 (aero-engine ANALOGUE, not semiconductor data), GRU hidden 64 / 1 layer, seq_len 30, anchors every 5 cycles (4,248 train windows), 30 epochs, Adam lr 1e-3, MSE loss, normalisation fit on train engines only, RUL cap 125, predictions clipped to [0,125] exactly as the RF runner, official test last-cycle, 3 seeds (0, 1, 2).
- **Result:** GRU RMSE(cap125) **17.76 ± 1.28** (sample std, ddof=1; originally reported as ± 1.05 population std — corrected 2026-12-08 per audit) (per-seed 18.85 / 16.35 / 18.08), uncapped mean 18.73, NASA score mean 1339.5. Random forest (single seed): cap125 **16.84**, uncapped 17.99, NASA 702.1. **The GRU loses on all three measures on average.** Seed 1 alone (16.35) beat the RF on capped RMSE — which is exactly why single-seed claims are banned here: picking seed 1 would have manufactured a win.
- **Why it likely failed:** the RF gets hand-built window statistics (last value + 30-cycle mean/std per channel) that already summarise the window well, on a small training set (100 engines); the GRU must learn equivalent features from the same small data with a plain MSE objective, and its seed variance (±1.28, sample std) plus a much worse NASA score suggest occasional badly-late predictions on individual engines, which the asymmetric score punishes hard (explanation, consistent with per-seed NASA scores 2122.8 / 754.3 / 1141.3; per-engine error analysis not yet done).
- **What it ruled out:** "sequence model by default beats window features" for this project at this data scale and training budget. It did NOT rule out sequence models generally — the published 13–17 band comes from tuned LSTM/CNN setups (Babu et al. 2016; Zheng et al. 2017) with more training and, in some papers, different protocols (Ramasso & Saxena 2014 warning).
- **Next decision:** keep the result as the Pass 1 deep-model outcome — reported, not hidden. Any Pass 3 revisit must start from per-engine error analysis of where the GRU predicts late, not from blindly enlarging the model; the RF remains the C-MAPSS baseline to beat.

---

## 2026-12-08 — WM-811K real data: downloaded from MIR Lab, load BLOCKED on approval (pickle execution-risk)

- **Hypothesis:** the real WM-811K pickle could be obtained without any login (original MIR Lab source first) and loaded for the Pass 1 classical-baseline run (both splits, 3 seeds).
- **What was tried:** sources in order — (a) MIR Lab original: `http://mirlab.org/dataset/public/MIR-WM811K.zip` (344,542,743 bytes, HTTP 200, no login) downloaded and integrity-tested OK; extracted `MIR-WM811K/Python/WM811K.pkl` → `data/raw/WM811K.pkl` (2,022,961,642 bytes, SHA-256 `72060522b054d74b102308482b4c2e491d7cc79086d4d942c8d5b645ee9372ad`; zip SHA-256 in `docs/DATA_CARD_WM811K.md`). (b) Zenodo: no record hosts the full pickle — not used. (c) HF/GitHub mirrors exist (HF `lslattery/wafer-defect-detection`) but were not downloaded — the original source is better provenance. Kaggle not used (login required; no account created). Safety checks before any load: size matched the zip directory exactly; a `pickletools` opcode scan (30,312,696 opcodes, executes nothing) found only the 11 standard pandas/numpy reconstruction globals and no os/sys/subprocess/eval/exec globals.
- **Result:** the extracted pickle was then flagged by this environment's execution-risk check (pickle files can run code during ordinary processing). The file has NOT been unpickled and no WM-811K run, data-quality count, or ledger row exists yet. The multi-seed runner work was completed and verified on synthetic data instead (`scripts/run_pass1.py --seeds 0,1,2`, aggregated mean ± std ledger rows, SYNTHETIC).
- **Why it likely failed:** not a data or code failure — a safeguard doing its job. A clean opcode scan reduces risk but cannot prove a pickle safe, and the MIR file's hash cannot be matched against the Kaggle copy's published hash (different serialisation of the same dataset).
- **What it ruled out:** loading any WM-811K pickle in this environment without Ishaan's explicit approval of that specific file, and treating mirror copies as interchangeable without recording which file and hash were used.
- **Next decision:** WAIT for Ishaan's explicit go-ahead to unpickle `data/raw/WM811K.pkl` (MIR Lab original, SHA-256 above, scan results in `docs/DATA_CARD_WM811K.md`). On approval, the run is one command: data-quality pass → `venv/bin/python scripts/run_pass1.py --source data/raw/WM811K.pkl --seeds 0,1,2 --cache-features data/features_wm811k.npz`. Fallback if he prefers: he downloads `LSWMD.pkl` himself from Kaggle dataset `qingyi/wm811k-wafer-map` and places it at `staging/data/raw/LSWMD.pkl` — same command with that path.

---

## 2026-12-08 — RESOLVED: WM-811K load approval given; loader label-bucket quirk found for the MIR serialization

- **Hypothesis:** after Ishaan's explicit approval ("Yes, load the MIR Lab file and run", 2026-12-08), the file would load and the loader's exclusion buckets would describe the MIR serialization correctly.
- **What was tried:** SHA-256 re-verified before loading (matched `72060522…72ad` exactly); file loaded; data-quality pass in `scripts/data_quality_wm811k.py`.
- **Result:** load and run succeeded (results in `docs/DATA_CARD_WM811K.md` and the ledger). BUT the MIR serialization stores unlabelled rows as a uint64 `array([0, 0])` placeholder in `failureType`, and the generic `_label_count` helper counts that as 2 label tokens — so `load_wm811k`'s report calls 638,507 unlabelled rows "multilabel_excluded" and reports 0 unlabelled. The exclusions themselves are correct (those rows are not single-label data either way); only the bucket name is wrong. True counts: 638,507 unlabelled, 0 multi-label.
- **Why it likely failed:** the helper was written against the Kaggle serialization (labels as nested string arrays); the MIR original uses a different placeholder for unlabelled rows — a serialization difference, exactly the kind of thing the data-quality pass exists to catch.
- **What it ruled out:** trusting loader report bucket names across serializations without inspecting raw label values first.
- **Next decision:** `scripts/data_quality_wm811k.py` classifies numeric-ndarray placeholders as unlabelled and is the source of truth for this file's counts; a future pass should fix `_label_count`/`load_wm811k` the same way (with tests) before any other serialization is loaded.

## Pass 2 — CNN64 stage OOM (root-caused 2026-12-10)
The 64x64 stage died on every attempt while 32x32 always completed. Cause was NOT the model: the prep line `(resize_batch(all 169,684 maps) / 2.0).astype(np.float32)` divided a uint8 array, which numpy promotes to float64 — a ~5.6 GB temporary at 64x64 (~1.4 GB at 32x32, survivable). Fix: `src/preprocess.py::prep_split` resizes only the split's indices, converts to float32 first, divides in place. Same fix applied to both Pass 3 runners before their first run. Observed effect: stage RSS ~3.7 GB → ~2.0 GB. Lesson: check dtype promotion on every whole-dataset arithmetic line; resize only what the split uses.

---

## 2026-12-10 — SECOM: cost-chosen thresholds do NOT beat the old rules on the time split (Pass 2, KILLED)

- **Hypothesis:** choosing the SECOM alarm threshold on TRAIN by cost (a missed fail costing 10× or 5× a false alarm) would beat the Pass 1 rules (default 0.5, train-set 5%-FAR point) on the time split, where 35 of 42 RF errors were borderline scores.
- **What was tried:** `scripts/run_pass2_secom_sweep.py` — same pipelines and time split as Pass 1, threshold swept over TRAIN scores only, evaluated once on test; logreg + random forest × {cost_10to1, cost_5to1, default_0.5, far5_train}, 5 seeds. Full numbers: `experiments/pass2_secom_sweep.json`.
- **Result:** cost-chosen thresholds did **not** beat the old rules for either model. For random forest the train-optimal cost threshold caught **zero of the 17 test fails** (recall 0.0 at both cost ratios; test cost 170.0 — the all-missed-fails cost). Logreg cost_10to1: recall 0.2941, test cost 171.0 vs default_0.5 cost 166.0; cost_5to1 was worse still (recall 0.1176, cost 163.0 only because it fired less). PR-AUC is unchanged by threshold choice (logreg 0.1482, RF 0.0929 ± 0.0128) — the ranking survives, the operating point does not.
- **Why it likely failed:** SECOM's fail rate drifts ~4× across the timeline (Q1 13.5% → Q3 3.3%), so a threshold that is cost-optimal on old train scores is calibrated to a process that no longer exists by test time. Train-chosen operating points don't transfer under drift. (Explanation, consistent with the Pass 1 finding that the train-set 5%-FAR point also failed to transfer.)
- **What it ruled out:** any fixed operating point chosen once on historical data — by cost, by FAR target, or by default — as a deployable SECOM alarm line.
- **Next decision:** KILLED as a method. Standing rule: an alarm threshold must be re-checked/re-set from recent data as the process drifts, and every operating-point claim prints target, achieved FAR, and split (already the rule from the Pass 1 entry above).

---

## 2026-12-10 — WM-811K: 64×64 input does NOT fix Loc/Scratch — resize hypothesis KILLED (Pass 2)

- **Hypothesis:** the CNN misses thin Scratch and small Loc patterns because resizing wafer maps to 32×32 destroys them; training at 64×64 would preserve the failed dies and lift Loc/Scratch recall and overall macro-F1.
- **What was tried:** `scripts/run_pass2_wm811k.py` strict head-to-head — identical lot-disjoint split (seed 0), identical train cap (16,930), FULL test set (33,949 maps), SmallWaferCNN at 32×32 vs 64×64, 3 seeds each, plus a direct resize-destruction measurement (failed-die survival through each resize). Full record: `experiments/pass2_wm811k.json`, analysis in `docs/PASS2_ERROR_ANALYSIS_WM811K.md`.
- **Result:** CNN32 macro-F1 **0.6426 ± 0.0862** vs CNN64 **0.5400 ± 0.1971** — 64×64 is *worse on mean and far less stable* (seed 2 collapsed to 0.3124, None recall 0.0004). Loc recall fell 0.3689 → 0.2391; Scratch rose only slightly, 0.3822 → 0.4185. The destruction measurement also refutes the premise as stated: **0% of Scratch/Loc maps lose all failed dies at either size** — but at 32×32 the surviving signal thins to under one die on average (Scratch 0.72, Loc 0.89 surviving dies vs 2.90 / 3.56 at 64×64). More surviving signal at 64×64 did not convert into recall.
- **Why it likely failed:** the binding constraint is training instability, not input resolution — the weak class rotates by seed at 32×32 (seed 0 sacrifices Scratch, seed 1 Loc, seed 2 None), and at 64×64 one seed collapses outright. Separately, the seed-0 error analysis shows Loc/Scratch errors are dominated by predicting **None** (Loc: 253 of 386 errors; Scratch: 169 of 229), i.e. missed defects, not Loc↔Scratch confusion.
- **What it ruled out:** raising input resolution as the fix for the weak classes, and "resize destroys the scratches" as the explanation for low Scratch recall.
- **Next decision:** KILLED. Pass 3 direction (already in the plan): stabilise training (validation anchor) and report per-seed worst-class recall; attack the None-sink failure mode directly rather than via resolution.

---

## 2026-12-10 — C-MAPSS: model ranking by RMSE picks the wrong second place — NASA-score selection CONFIRMED (Pass 2)

- **Hypothesis:** selecting the C-MAPSS model by capped RMSE and by the official NASA asymmetric score would rank the same models, so RMSE selection was safe.
- **What was tried:** `scripts/run_pass2_cmapss_nasa.py` — Pass 1 models unchanged (ridge / random forest / GRU, RUL cap 125, 3 seeds, official FD001 test), ranked by both metrics. Full record: `experiments/pass2_cmapss_nasa.json`. (Aero-engine ANALOGUE data, not semiconductor data.)
- **Result:** ranking **changes with the metric** (`ranking_changes: true`). By capped RMSE: random forest (16.89 ± 0.07) > GRU (17.76 ± 1.28) > ridge (18.48 ± 0.0). By NASA score: random forest (733.6 ± 27.5) > ridge (819.0 ± 0.0) > GRU (1339.5 ± 705.4). Random forest wins both; second place flips — the GRU's occasional badly-late predictions, which RMSE tolerates, are exactly what the NASA score punishes, and its ±705 spread shows the instability.
- **Why it likely failed (the RMSE-selection assumption):** RMSE is symmetric; the operational cost of a late RUL prediction is not. A symmetric metric cannot see the failure mode the deployment metric punishes.
- **What it ruled out:** model selection on C-MAPSS by RMSE alone.
- **Next decision:** CONFIRMED — select by the NASA asymmetric score (the metric that matches the cost), report RMSE beside it. Choosing the metric is choosing the model.
