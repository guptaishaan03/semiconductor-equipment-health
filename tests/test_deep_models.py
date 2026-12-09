"""Smoke tests for the deep models — shape only, no training.

Skipped cleanly (whole module) when torch is not installed, mirroring
the TORCH_AVAILABLE flags in src/models.py and src/deep_models.py.
"""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

try:
    import torch

    from src.deep_models import GRURulModel
    from src.models import SmallWaferCNN

    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


@unittest.skipUnless(HAS_TORCH, "torch not installed — deep models untested here")
class TestDeepModelShapes(unittest.TestCase):
    def test_cnn_forward_shape(self):
        model = SmallWaferCNN(n_classes=9)
        model.eval()
        x = torch.rand(2, 1, 32, 32)
        with torch.no_grad():
            out = model(x)
        self.assertEqual(tuple(out.shape), (2, 9))

    def test_gru_forward_shape(self):
        model = GRURulModel(n_features=24)
        model.eval()
        x = torch.rand(3, 30, 24)
        with torch.no_grad():
            out = model(x)
        self.assertEqual(tuple(out.shape), (3,))


if __name__ == "__main__":
    unittest.main()
