"""Models for Pass 1.

(a) Classical baseline: Wu et al. 2015-style features (src/features.py)
    + logistic regression or random forest. Scaling is fit *inside* the
    sklearn Pipeline, so it is fit on train only (hard gate).

(b) Small custom CNN (PyTorch): a few conv blocks on resized wafer maps.
    Defined when torch is importable; if torch is not installed in the
    current environment the class is a clearly-marked placeholder that
    raises on use. Torch 2.15.0+cpu was installed in the staging venv on
    2026-12-08, so the CNN is TESTED there (forward-shape test in
    tests/test_deep_models.py; synthetic training run in
    scripts/run_cnn_synthetic.py — SYNTHETIC numbers only).
"""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def classical_logreg() -> Pipeline:
    """Features + standardised logistic regression (balanced classes)."""
    return Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(max_iter=1000, class_weight="balanced")),
    ])


def classical_random_forest(seed: int = 0) -> Pipeline:
    """Features + random forest (no scaling needed, kept pipeline-shaped)."""
    return Pipeline([
        ("clf", RandomForestClassifier(
            n_estimators=300, class_weight="balanced", random_state=seed,
            n_jobs=-1)),
    ])


def train_classical(X_train, y_train, kind: str = "logreg", seed: int = 0):
    """Fit a classical baseline on a feature matrix. Returns the pipeline."""
    if kind == "logreg":
        model = classical_logreg()
    elif kind == "random_forest":
        model = classical_random_forest(seed=seed)
    else:
        raise ValueError(f"unknown classical model kind: {kind!r}")
    model.fit(np.asarray(X_train), np.asarray(y_train))
    return model


# ----------------------------------------------------------------------
# Small custom CNN — PyTorch
# ----------------------------------------------------------------------
try:
    import torch
    from torch import nn

    TORCH_AVAILABLE = True

    class SmallWaferCNN(nn.Module):
        """Small CNN for wafer maps: input (N, 1, H, W) float in [0, 1].

        Feed it ``resize_batch(maps) / 2.0`` (die states 0/1/2 -> 0/0.5/1).
        Three conv blocks (16/32/64 channels), global average pool, one
        linear head. Deliberately small — Pass 1 is about an honest
        pipeline, not a big model.
        """

        def __init__(self, n_classes: int = 9):
            super().__init__()
            self.blocks = nn.Sequential(
                nn.Conv2d(1, 16, 3, padding=1), nn.BatchNorm2d(16), nn.ReLU(),
                nn.MaxPool2d(2),
                nn.Conv2d(16, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
                nn.MaxPool2d(2),
                nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
                nn.AdaptiveAvgPool2d(1),
            )
            self.head = nn.Linear(64, n_classes)

        def forward(self, x):
            return self.head(self.blocks(x).flatten(1))

except ImportError:  # pragma: no cover — depends on environment
    TORCH_AVAILABLE = False

    class SmallWaferCNN:  # type: ignore[no-redef]
        """UNTESTED HERE — torch is not installed in this environment.

        The real definition (above) activates automatically once torch
        is installed. This placeholder exists so imports never lie:
        constructing it raises instead of silently doing nothing.
        """

        def __init__(self, *args, **kwargs):
            raise ImportError(
                "SmallWaferCNN is UNTESTED in this environment: torch is "
                "not installed. Install CPU torch (requirements.txt) to "
                "use the real definition in src/models.py."
            )
