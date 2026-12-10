"""Pass 3 Branch A: the failed-die-preserving resize, pinned by tests."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.preprocess import resize_wafer_map, resize_wafer_map_maxpool  # noqa: E402


class TestMaxpoolResize(unittest.TestCase):
    def test_lone_failed_die_survives(self):
        m = np.ones((64, 64), dtype=np.uint8)
        m[37, 41] = 2                      # one failed die, off the NN grid
        out = resize_wafer_map_maxpool(m, (32, 32))
        self.assertEqual(int((out == 2).sum()), 1)

    def test_nearest_neighbour_can_drop_it(self):
        # documents WHY Branch A exists: NN samples rows/cols 0,2,4,...
        m = np.ones((64, 64), dtype=np.uint8)
        m[37, 41] = 2                      # odd row and col -> never sampled
        out = resize_wafer_map(m, (32, 32))
        self.assertEqual(int((out == 2).sum()), 0)

    def test_values_stay_die_states(self):
        rng = np.random.default_rng(0)
        m = rng.integers(0, 3, size=(50, 70)).astype(np.uint8)
        out = resize_wafer_map_maxpool(m, (32, 32))
        self.assertTrue(set(np.unique(out)) <= {0, 1, 2})
        self.assertEqual(out.shape, (32, 32))

    def test_failed_beats_good_beats_outside(self):
        m = np.zeros((4, 4), dtype=np.uint8)
        m[0, 0] = 1
        m[3, 3] = 2
        out = resize_wafer_map_maxpool(m, (2, 2))
        self.assertEqual(int(out[0, 0]), 1)
        self.assertEqual(int(out[1, 1]), 2)


if __name__ == "__main__":
    unittest.main()
