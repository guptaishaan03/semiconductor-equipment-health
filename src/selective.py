"""Selective prediction — coverage vs risk (Alawieh, Boning & Pan 2020).

A fab triage model may ABSTAIN on its least-confident wafers and route
them to a human. The honest report is the whole curve — accuracy (or
error) at every coverage level — never a selective accuracy quoted
without its coverage (the pitfall named in REFERENCES.md #3).
"""
from __future__ import annotations

import numpy as np


def coverage_risk_curve(y_true, proba) -> dict:
    """Error rate among accepted examples at coverage levels 1.0..0.1.

    ``proba`` is an (n, n_classes) array. Confidence = max class
    probability. Examples are accepted most-confident-first; risk at
    coverage c is the error rate among the accepted top-c fraction.
    Returns {coverage: risk} plus the full-coverage risk.
    """
    y_true = np.asarray(y_true)
    proba = np.asarray(proba, dtype=float)
    conf = proba.max(axis=1)
    pred = proba.argmax(axis=1)
    order = np.argsort(-conf, kind="stable")
    errors = (pred[order] != y_true[order]).astype(float)
    n = len(y_true)
    curve = {}
    for cov in (1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1):
        k = max(1, int(round(cov * n)))
        curve[cov] = float(errors[:k].mean())
    return {"curve": curve, "risk_at_full_coverage": float(errors.mean()),
            "n": int(n)}


def accuracy_at_coverage(y_true, proba, coverage: float) -> float:
    """Selective accuracy at one coverage — ALWAYS report it paired with
    its coverage (see module docstring)."""
    curve = coverage_risk_curve(y_true, proba)["curve"]
    key = min(curve, key=lambda c: abs(c - coverage))
    return 1.0 - curve[key]
