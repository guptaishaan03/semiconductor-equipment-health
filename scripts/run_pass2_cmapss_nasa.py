"""Pass 2 C-MAPSS: model selection by the NASA asymmetric score.

C-MAPSS is an aero-engine ANALOGUE — NOT semiconductor data.

Pass 1 ranked models by RMSE while the NASA score (Saxena et al. 2008),
which punishes LATE predictions (the dangerous direction — 63/100 test
engines were predicted late by the RF), was only reported. Pass 2 changes
ONLY the selection metric: same FD001 protocol (engine-disjoint official
test, RUL cap 125), same models, 3 seeds.

  - ridge + random forest: run_multiseed.run_cmapss_multiseed() (unchanged
    Pass 1 pipeline; returns per-seed cap/uncapped RMSE + NASA).
  - GRU: scripts/run_cmapss_gru.py run as a subprocess (unchanged; writes
    its own ledger row + experiments/cmapss_gru_per_seed.json).
  - This script then ranks all three by BOTH metrics and writes
    experiments/pass2_cmapss_nasa.json + one summary ledger row.
"""
from __future__ import annotations

import csv
import json
import platform
import subprocess
import sys
from datetime import date
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import run_multiseed  # noqa: E402
from src.gitinfo import current_commit  # noqa: E402

LEDGER = ROOT / "experiments" / "ledger.csv"
LEDGER_FIELDS = ["date", "commit", "data_version", "split", "config", "seed",
                 "runs", "metric_definition", "mean", "std", "hardware",
                 "conclusion"]
ANALOGUE = "C-MAPSS aero-engine ANALOGUE (not semiconductor data)"
HARDWARE = (f"{platform.system()} {platform.machine()}, "
            f"python {platform.python_version()}, CPU torch")


def ms(vals, nd=2):
    a = np.asarray(vals, dtype=float)
    return (round(float(a.mean()), nd),
            round(float(a.std(ddof=1)), nd) if len(a) > 1 else 0.0)


def main() -> None:
    out = run_multiseed.run_cmapss_multiseed()
    print("[P2-CMAPSS] ridge/RF done", flush=True)

    gru_json = ROOT / "experiments" / "cmapss_gru_per_seed.json"
    if gru_json.exists():
        print("[P2-CMAPSS] GRU per-seed json already present, skipping subprocess", flush=True)
        gru = json.loads(gru_json.read_text())
        r = None
    else:
        r = subprocess.run([sys.executable, str(ROOT / "scripts" / "run_cmapss_gru.py")],
                       capture_output=True, text=True)
    if r is not None:
        print(r.stdout[-2000:], flush=True)
        if r.returncode != 0:
            print(r.stderr[-2000:], flush=True)
            raise SystemExit("GRU subprocess failed")
        gru = json.loads(gru_json.read_text())

    models = {
        "ridge": {"rmse_cap125": ms(out["ridge"]["cap"]),
                  "rmse_uncapped": ms(out["ridge"]["uncapped"]),
                  "nasa": ms(out["ridge"]["nasa"], nd=1),
                  "nasa_per_seed": out["ridge"]["nasa"]},
        "random_forest": {"rmse_cap125": ms(out["random_forest"]["cap"]),
                          "rmse_uncapped": ms(out["random_forest"]["uncapped"]),
                          "nasa": ms(out["random_forest"]["nasa"], nd=1),
                          "nasa_per_seed": out["random_forest"]["nasa"]},
        "gru": {"rmse_cap125": ms(gru["rmse_cap125_per_seed"]),
                "rmse_uncapped": ms(gru["rmse_uncapped_per_seed"]),
                "nasa": ms(gru["nasa_per_seed"], nd=1),
                "nasa_per_seed": gru["nasa_per_seed"]},
        "constant": {"rmse_cap125": out["constant"]["cap"],
                     "rmse_uncapped": out["constant"]["uncapped"],
                     "nasa": out["constant"]["nasa"]},
    }
    by_rmse = sorted(("ridge", "random_forest", "gru"),
                     key=lambda k: models[k]["rmse_cap125"][0])
    by_nasa = sorted(("ridge", "random_forest", "gru"),
                     key=lambda k: models[k]["nasa"][0])
    ranking = {"by_rmse_cap125": by_rmse, "by_nasa_score": by_nasa,
               "ranking_changes": by_rmse != by_nasa}
    (ROOT / "experiments" / "pass2_cmapss_nasa.json").write_text(json.dumps(
        {"analogue": ANALOGUE, "models": models, "ranking": ranking},
        indent=2, default=str))
    print(f"[P2-CMAPSS] by RMSE: {by_rmse}; by NASA: {by_nasa}; "
          f"changes={ranking['ranking_changes']}", flush=True)

    m, s = models["random_forest"]["nasa"]
    row = {"date": str(date.today()), "commit": current_commit(),
           "data_version": ("C-MAPSS FD001 (NASA PCoE via data.nasa.gov "
                            "legacy, CMAPSSData.zip)"),
           "split": "engine_disjoint (official_test)",
           "config": ("scripts/run_pass2_cmapss_nasa.py; selection metric = "
                      "NASA asymmetric score vs RMSE; models ridge/RF/GRU "
                      "unchanged from Pass 1; RUL cap 125; 3 seeds"),
           "seed": "0,1,2", "runs": 3,
           "metric_definition": ("NASA asymmetric score (headline here, "
                                 "mean ± sample std over 3 seeds); RMSE "
                                 "cap125 + uncapped reported beside it in "
                                 "experiments/pass2_cmapss_nasa.json"),
           "mean": m, "std": s, "hardware": HARDWARE,
           "conclusion": (f"PASS 2 {ANALOGUE}: ranking by RMSE = "
                          f"{' > '.join(by_rmse)}; ranking by NASA score = "
                          f"{' > '.join(by_nasa)}; ranking "
                          f"{'CHANGES' if ranking['ranking_changes'] else 'does NOT change'} "
                          "under NASA selection. RF NASA "
                          f"{m} ± {s}. Full table in experiments/"
                          "pass2_cmapss_nasa.json.")}
    write_header = not LEDGER.exists() or LEDGER.stat().st_size == 0
    with open(LEDGER, "a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=LEDGER_FIELDS)
        if write_header:
            w.writeheader()
        w.writerow(row)
    print("[P2-CMAPSS] ledger row appended", flush=True)


if __name__ == "__main__":
    main()
