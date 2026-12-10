"""Tests for nearest-neighbour resize in src/preprocess.py."""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.preprocess import resize_batch, resize_wafer_map  # noqa: E402


class TestResize(unittest.TestCase):
    def test_output_shape_and_values_only_0_1_2(self):
        rng = np.random.default_rng(0)
        m = rng.integers(0, 3, size=(17, 23)).astype(np.uint8)
        out = resize_wafer_map(m, (32, 32))
        self.assertEqual(out.shape, (32, 32))
        self.assertLessEqual(set(np.unique(out)), {0, 1, 2})

    def test_identity_when_same_size(self):
        m = np.array([[0, 1, 2], [1, 2, 0], [2, 0, 1]], dtype=np.uint8)
        np.testing.assert_array_equal(resize_wafer_map(m, (3, 3)), m)

    def test_downscale_picks_nearest_source_pixels(self):
        # 4x4 -> 2x2 nearest neighbour must pick rows/cols 0 and 2.
        m = np.arange(16, dtype=np.uint8).reshape(4, 4) % 3
        out = resize_wafer_map(m, (2, 2))
        np.testing.assert_array_equal(out, m[np.ix_([0, 2], [0, 2])])

    def test_upscale_repeats_pixels_no_new_values(self):
        m = np.array([[2, 0], [0, 1]], dtype=np.uint8)
        out = resize_wafer_map(m, (4, 4))
        self.assertEqual(out[0, 0], 2)
        self.assertEqual(out[0, 3], 0)
        self.assertEqual(out[3, 0], 0)
        self.assertEqual(out[3, 3], 1)
        self.assertLessEqual(set(np.unique(out)), {0, 1, 2})

    def test_batch_stacks(self):
        maps = [np.ones((10, 10), np.uint8), np.zeros((20, 8), np.uint8)]
        out = resize_batch(maps, (32, 32))
        self.assertEqual(out.shape, (2, 32, 32))


if __name__ == "__main__":
    unittest.main()


class TestPrepSplit(unittest.TestCase):
    def test_matches_old_pattern_on_given_indices(self):
        from src.preprocess import prep_split, resize_batch
        rng = np.random.default_rng(0)
        maps = [rng.integers(0, 3, size=(h, w)).astype(np.uint8)
                for h, w in [(25, 27), (33, 33), (40, 31), (29, 29)]]
        idxs = [2, 0]
        got = prep_split(maps, idxs, size=(32, 32))
        want = (resize_batch([maps[i] for i in idxs], size=(32, 32))
                .astype(np.float32) / 2.0)[:, None, :, :]
        self.assertEqual(got.dtype, np.float32)
        np.testing.assert_array_equal(got, want)
        self.assertEqual(got.shape, (2, 1, 32, 32))
