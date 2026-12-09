# Pass 1 Proposal — WM-811K Wafer Map Defect Classification

Written before any training, in plain language. Metrics below were chosen
*before* seeing any model result, and do not change quietly afterwards —
any change is logged in the experiment ledger with a reason.

## The problem

A wafer map is a picture of one wafer: each die marked good or failed.
The pattern of failures tells an engineer what went wrong in the process —
a ring at the edge, a cluster in one spot, a scratch, a donut, and so on.

**Task:** given a wafer map from the WM-811K dataset (Wu et al. 2015,
REFERENCES.md Batch A #1), predict which of the 9 classes it is:
Center, Donut, Edge-Loc, Edge-Ring, Loc, Random, Scratch, Near-Full, or None
(no defect pattern).

## Who uses it, and what decision it drives

A fab / equipment engineer reviewing lots. The model's job is triage:
surface the wafers and lots whose pattern looks like a real process problem,
so the engineer inspects those first instead of reading maps by hand.

## What mistakes cost

- **Missed fault (false negative):** a real defect pattern called "None".
  The process problem keeps running — more bad wafers, possible scrap and
  downtime. This is the expensive mistake.
- **False alarm (false positive):** a good wafer flagged as defective.
  Costs an engineer's inspection time. Annoying, not dangerous.

Because a missed fault costs much more than a false alarm, we optimise for
**recall on the defect classes**, and in Pass 5 we will choose thresholds by
explicit cost ratios (missed fault = 5× / 10× / 20× a false alarm), following
van Kollenburg et al. 2024 (Batch B #17). We do not invent precise dollar costs.

## Metrics — chosen before training

- **Headline: macro-F1.** WM-811K labelled data is ~85% "None" and the rarest
  class (Near-Full) has ~149 examples — a ~989:1 imbalance. A model that always
  says "None" scores ~85% accuracy and finds nothing. Macro-F1 weights every
  class equally, so rare defects count. (Saito & Rehmsmeier 2015, Batch C #14,
  is the same argument for precision–recall on imbalanced data.)
- **Also headline: per-class recall**, printed for every class, every run.
- **Secondary only: accuracy.** Reported, never led with.
- Every headline number is **mean ± std over 3–5 seeds**. No single-seed claims.

## The two splits — reported side by side, always

1. **Random split** (stratified by class): the standard practice in the
   Batch A papers — e.g. Tsai & Wang 2025 use a random 70/30 split.
2. **Lot-disjoint split:** whole lots go to train *or* test, never both.
   Wafers from the same lot are near-duplicates; a random split leaks them
   across the boundary and inflates the score. None of the 7 Batch A papers
   does this split — it is this project's differentiator.

The gap between the two numbers is itself a result, and it will be reported,
not hidden.

## Baselines — built before any deep model

1. **Always-None:** predict the majority class for everything. Sets the floor
   (~85% accuracy, near-zero macro-F1 on defect classes) and proves why
   accuracy alone is meaningless here.
2. **Classical features (Wu et al. 2015 style):** hand-made density / geometry
   features in the spirit of the WM-811K origin paper, with a simple
   classifier (logistic regression or random forest) on top.
3. **Simple model:** the same classical features with one properly tuned
   standard model — tuned fairly, not weakened to make the deep model look good.

## First deep model

A **small custom CNN**, written for this project: a few convolutional blocks
on nearest-neighbour-resized wafer maps (resizing must not invent values
between the 0 / 1 / 2 die states). No pretrained model, no GAN, no synthetic
augmentation in Pass 1 — those are later-pass questions, and only if the
Pass 2 error analysis says the model, not the data or evaluation, is the ceiling.

## Data notes (Pass 1, before download)

- WM-811K / LSWMD: 811,457 maps from 46,393 lots; 172,950 labelled in 9 classes.
- Known data work before any training: remove duplicate maps and conflicting
  labels, document what was excluded and why (data card, Pass 1).
- No clear licence is stated for the Kaggle mirror — research use only,
  **the dataset is never committed to this repo**; only download instructions.
- Mixed-type wafers (several patterns at once) are mostly excluded from the
  clean 9-class version — a stated limitation; the multi-label framing is
  Wang et al. 2020 (Batch A #5), for a later pass.
