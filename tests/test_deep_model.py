"""DeepWaferCNN (Pass 3 Branch B candidate): shape + capacity smoke tests."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.models import TORCH_AVAILABLE, DeepWaferCNN, SmallWaferCNN  # noqa: E402


@unittest.skipUnless(TORCH_AVAILABLE, "torch not installed in this environment")
class TestDeepWaferCNN(unittest.TestCase):
    def test_forward_shape_32_and_64(self):
        import torch
        m = DeepWaferCNN(n_classes=9).eval()
        for size in (32, 64):
            with torch.no_grad():
                out = m(torch.zeros(2, 1, size, size))
            self.assertEqual(tuple(out.shape), (2, 9))

    def test_more_capacity_than_small(self):
        def n_params(model):
            return sum(p.numel() for p in model.parameters())
        self.assertGreater(n_params(DeepWaferCNN()), n_params(SmallWaferCNN()))


if __name__ == "__main__":
    unittest.main()


@unittest.skipUnless(TORCH_AVAILABLE, "torch not installed in this environment")
class TestWindowCNNRul(unittest.TestCase):
    def test_forward_shape(self):
        import torch
        from src.deep_models import WindowCNNRulModel
        m = WindowCNNRulModel(n_features=24).eval()
        with torch.no_grad():
            out = m(torch.zeros(3, 30, 24))
        self.assertEqual(tuple(out.shape), (3,))
