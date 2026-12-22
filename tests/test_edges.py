import random
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image

import solver
import train


class EdgeTests(unittest.TestCase):
    def test_no_positive_pair_is_labeled_negative(self):
        pixels = np.arange(15, dtype=np.uint8).reshape(3, 5)
        image = Image.fromarray(pixels.repeat(120, 0).repeat(120, 1))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "grid.png"
            image.save(path)
            with patch.object(train.random, "sample", random.Random(42).sample):
                pairs = train.extract_edges_from_image(path)
        self.assertEqual(sum(label for _, _, _, label in pairs), 22)
        self.assertEqual(len(pairs), 44)
        for kind, left, right, label in pairs:
            self.assertEqual(left.shape, (120, 8, 3))
            self.assertEqual(right.shape, left.shape)
            a, b = (round(edge[0, 0, 0] * 255) for edge in (left, right))
            if kind == "B-T":
                self.assertEqual(b, a + 5)
            else:
                self.assertEqual(bool(label), b == a + 1 and a // 5 == b // 5)

    def test_solver_rotates_horizontal_strips_like_training(self):
        tile = np.arange(120 * 120 * 3).reshape(120, 120, 3)
        with patch.object(solver, "DEVICE", "cpu", create=True),                 patch.object(solver, "model", create=True) as model:
            model.return_value = torch.ones(1, 128)
            for side, strip in (("top", tile[:8]), ("bottom", tile[-8:])):
                solver.edge_descriptor_for_side(tile, side)
                actual = model.call_args.args[0][0].numpy()
                np.testing.assert_array_equal(actual, np.rot90(strip).transpose(2, 0, 1))

    def test_empty_training_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError, "No .jpg"):
                train.train_model(tmp, epochs=1)
