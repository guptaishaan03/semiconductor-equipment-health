"""Deep sequence model for C-MAPSS RUL — GRU (not LSTM).

Model-family choice (one line): Zheng et al. 2017 (Batch C #11) show a
recurrent sequence model is the right family for RUL; we use a GRU
because it has ~25% fewer parameters than an LSTM of the same width,
which matters on only 100 training engines (less overfit, faster CPU
training) — the leaner member of the same family.

Defined only when torch is importable, mirroring src/models.py: if torch
is absent, TORCH_AVAILABLE is False and the placeholder raises.
"""

from __future__ import annotations

try:
    import torch
    from torch import nn

    TORCH_AVAILABLE = True

    class GRURulModel(nn.Module):
        """GRU over backward-looking sensor windows -> one RUL value.

        Input: (N, T, F) float — T cycles, F = op settings + sensors,
        already normalised with TRAIN-engine statistics only.
        Output: (N,) predicted RUL (capped scale, clip applied by caller).
        """

        def __init__(self, n_features: int = 24, hidden: int = 64,
                     n_layers: int = 1, dropout: float = 0.2):
            super().__init__()
            self.gru = nn.GRU(
                input_size=n_features, hidden_size=hidden,
                num_layers=n_layers, batch_first=True,
                dropout=dropout if n_layers > 1 else 0.0,
            )
            self.head = nn.Sequential(
                nn.Dropout(dropout),
                nn.Linear(hidden, 32), nn.ReLU(),
                nn.Linear(32, 1),
            )

        def forward(self, x):
            out, _ = self.gru(x)
            return self.head(out[:, -1, :]).squeeze(-1)

    class WindowCNNRulModel(nn.Module):
        """Window-CNN for RUL (Babu, Zhao & Li 2016 — REFERENCES #10).

        Convolutions over TIME on the same backward-looking windows the
        GRU consumes: the clean deep baseline Babu proposed before
        sequence models, run here on the identical protocol so the
        CNN-vs-GRU comparison is fair (Zheng 2017's ablation shape).
        Input: (N, T, F) normalised with TRAIN-engine statistics only.
        Output: (N,) predicted RUL (caller clips to the cap).
        """

        def __init__(self, n_features: int = 24, channels: int = 64,
                     dropout: float = 0.2):
            super().__init__()
            self.body = nn.Sequential(
                nn.Conv1d(n_features, channels, 5, padding=2),
                nn.BatchNorm1d(channels), nn.ReLU(),
                nn.Conv1d(channels, channels, 5, padding=2),
                nn.BatchNorm1d(channels), nn.ReLU(),
                nn.AdaptiveAvgPool1d(1),
            )
            self.head = nn.Sequential(
                nn.Dropout(dropout),
                nn.Linear(channels, 32), nn.ReLU(),
                nn.Linear(32, 1),
            )

        def forward(self, x):
            h = self.body(x.transpose(1, 2)).squeeze(-1)
            return self.head(h).squeeze(-1)

except ImportError:  # pragma: no cover — depends on environment
    TORCH_AVAILABLE = False

    class WindowCNNRulModel:  # type: ignore[no-redef]
        """UNTESTED HERE — torch is not installed (see GRURulModel)."""

        def __init__(self, *args, **kwargs):
            raise ImportError(
                "WindowCNNRulModel is UNTESTED in this environment: "
                "torch is not installed. Install CPU torch to use it.")

    class GRURulModel:  # type: ignore[no-redef]
        """UNTESTED HERE — torch is not installed in this environment."""

        def __init__(self, *args, **kwargs):
            raise ImportError(
                "GRURulModel is UNTESTED in this environment: torch is "
                "not installed. Install CPU torch to use it."
            )
