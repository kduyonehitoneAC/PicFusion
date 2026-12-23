import unittest

import numpy as np

from edge_strips import edge_strip


class StripTests(unittest.TestCase):
    def test_pixel_order_on_rectangular_patch(self):
        tile = np.arange(12 * 19 * 3).reshape(12, 19, 3)
        expected = {
            "left": tile[:, :8],
            "right": tile[:, -8:],
            "top": tile[:8, ::-1].transpose(1, 0, 2),
            "bottom": tile[-8:, ::-1].transpose(1, 0, 2),
        }
        for side, pixels in expected.items():
            with self.subTest(side=side):
                np.testing.assert_array_equal(edge_strip(tile, side), pixels)

    def test_invalid_side(self):
        with self.assertRaises(ValueError):
            edge_strip(np.zeros((12, 19, 3)), "middle")
