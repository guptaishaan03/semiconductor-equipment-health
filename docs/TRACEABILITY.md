# Traceability — git history of this staging tree

Staging became a **local** git repository on 2026-12-09 (Ishaan's
explicit approval, 2026-12-08 PT: "Make the local get in it as well.").
Local only: no remote, no push — the GitHub repo on guptaishaan03 does
not exist yet.

## Commits

| # | Full hash | Short | Date (UTC) | Subject |
|---|---|---|---|---|
| 1 | `cb058613e10f8d7c70b9efd190d1e6538f25d09f` | `cb05861` | 2026-12-09 | Pass 1: multi-dataset deep learning foundation (WM-811K/SECOM/C-MAPSS/SKAB/TEP, audit-fixed) |
| 2 | `bdca0ec3ec3ce433ac9a35f79f70e11368c66cb5` | `bdca0ec` | 2026-12-09 | Audit follow-ups: git-aware ledger, README snapshots, error-analysis raw artifact |

**Pass 2 close-out commit (2026-12-10):** following the same pattern as
commit 2's note below — a commit cannot contain its own hash, so the
Pass 2 close-out commit's hash is recorded here by the small commit that
follows it:

- Pass 2 close-out full hash: `f065245ef76fef36ac60fc8a9119a55f301c1e6a`
- Pass 2 close-out short hash: `f065245`
- Subject: "Pass 2: reread fixes — strict head-to-head, resize ablation, SECOM cost sweep, C-MAPSS NASA selection" — contains `experiments/pass2_wm811k.json` (the final CNN64 + error-analysis results), `docs/PASS2_ERROR_ANALYSIS_WM811K.md`, the Pass 2 FAILURES.md entries, the README v1.3 snapshot, and the ledger rows the runners appended. (Intermediate Pass 2 / Pass 3 workstream commits between commit 2 and this one are in `git log`; this file records the milestone commits.)

**Note on commit 2's hash:** a commit cannot contain its own hash, so
commit 2's full/short hash is recorded in this file by the small third
commit that follows it, and is also stated in the session report. The
hash written here by that third commit is:

- Commit 2 full hash: `bdca0ec3ec3ce433ac9a35f79f70e11368c66cb5`
- Commit 2 short hash: `bdca0ec`

## What the first commit contains

All Pass 1 code, docs, configs, tests, and the experiment ledger as of
the audit-fix session: the WM-811K pipeline (loader, features, classical
baselines, CNN runners), the SECOM / C-MAPSS / SKAB / TEP adapters and
runners, the deep-model runners (synthetic CNN, C-MAPSS GRU), the
multi-seed driver, the error-analysis script, all data cards, the
multi-seed results doc, FAILURES.md, README.md, context/README.md, and
`experiments/ledger.csv` (plus the per-seed JSON artifacts).

Before committing, the staged set was listed and verified file by
file: **60 files staged — no files under `data/`, no `*.pkl`/`*.pickle`,
no `venv/` files, no `*.RData`/`*.zip` data files, no model
checkpoints, no `__pycache__`, no secrets or credentials.** The
`.gitignore` (data/, venv/, *.pkl, *.zip, *.RData, checkpoints/,
__pycache__, with `experiments/ledger.csv` and `requirements.txt`
excepted from the blanket csv/txt rules) was confirmed to cover all of
these before `git init`.

## Pre-git ledger rows — honest statement

Every ledger row written before commit 1 carries
`commit = local-staging`. That was **honest at the time**: no git repo
existed, the code state that produced those rows cannot be recovered
as a commit, and the rows' conclusions say so. They stand as recorded
and are **not** retroactively re-labelled.

From commit 1 on, every runner's ledger commit field uses
`src/gitinfo.current_commit()` (the real git short hash of HEAD,
falling back to `local-staging` only outside a repo) — including
`scripts/run_pass1.py`, which was the last runner converted (audit
follow-up, in commit 2). **Any new ledger row must carry the real
short hash of the code that produced it.**
