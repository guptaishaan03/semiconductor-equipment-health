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

    class _ResBlock(nn.Module):
        """Residual block: two 3x3 convs with a skip connection."""

        def __init__(self, ch: int):
            super().__init__()
            self.body = nn.Sequential(
                nn.Conv2d(ch, ch, 3, padding=1), nn.BatchNorm2d(ch), nn.ReLU(),
                nn.Conv2d(ch, ch, 3, padding=1), nn.BatchNorm2d(ch),
            )
            self.act = nn.ReLU()

        def forward(self, x):
            return self.act(self.body(x) + x)

    class DeepWaferCNN(nn.Module):
        """Deeper residual CNN (Pass 3 Branch B architecture candidate).

        Research basis: residual connections (He et al. 2016) let depth
        grow without the degradation plain stacked convs hit; the wafer
        papers in REFERENCES.md (Nakazawa & Kulkarni 2018; Wang et al.
        2020 DC-Net) all gain from depth + multi-scale features over
        shallow CNNs. Three stages (32/64/128 channels, two residual
        blocks each, stride-2 downsample between stages), global average
        pool, dropout, linear head. Same input contract as SmallWaferCNN
        so it drops into the identical strict protocol — it is screened
        AFTER training stabilization (Branch B order in PASS3_PLAN.md):
        depth is not the first suspect when the weak class rotates by
        seed.
        """

        def __init__(self, n_classes: int = 9):
            super().__init__()
            self.stem = nn.Sequential(
                nn.Conv2d(1, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU())
            self.stage1 = nn.Sequential(_ResBlock(32), _ResBlock(32))
            self.down1 = nn.Sequential(
                nn.Conv2d(32, 64, 3, stride=2, padding=1),
                nn.BatchNorm2d(64), nn.ReLU())
            self.stage2 = nn.Sequential(_ResBlock(64), _ResBlock(64))
            self.down2 = nn.Sequential(
                nn.Conv2d(64, 128, 3, stride=2, padding=1),
                nn.BatchNorm2d(128), nn.ReLU())
            self.stage3 = nn.Sequential(_ResBlock(128), _ResBlock(128))
            self.pool = nn.AdaptiveAvgPool2d(1)
            self.drop = nn.Dropout(0.1)
            self.head = nn.Linear(128, n_classes)

        def forward(self, x):
            x = self.stage1(self.stem(x))
            x = self.stage2(self.down1(x))
            x = self.stage3(self.down2(x))
            return self.head(self.drop(self.pool(x).flatten(1)))

except ImportError:  # pragma: no cover — depends on environment
    TORCH_AVAILABLE = False

    class DeepWaferCNN:  # type: ignore[no-redef]
        """UNTESTED HERE — torch is not installed (see SmallWaferCNN)."""

        def __init__(self, *args, **kwargs):
            raise ImportError(
                "DeepWaferCNN is UNTESTED in this environment: torch is "
                "not installed. Install CPU torch (requirements.txt).")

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
