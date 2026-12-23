"""Extract edge pixels in the same orientation for training and inference."""

import numpy as np

EDGE_STRIP = 8


def edge_strip(patch, side):
    """Return an RGB strip with the short axis along the width."""
    if side == 'left':
        strip = patch[:, :EDGE_STRIP, :]
    elif side == 'right':
        strip = patch[:, -EDGE_STRIP:, :]
    elif side == 'top':
        strip = patch[:EDGE_STRIP, :, :]
    elif side == 'bottom':
        strip = patch[-EDGE_STRIP:, :, :]
    else:
        raise ValueError(side)
    if side in ("top", "bottom"):
        strip = np.rot90(strip, k=1, axes=(0, 1))
    return strip
