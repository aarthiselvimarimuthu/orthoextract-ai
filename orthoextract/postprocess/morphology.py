"""Raster-level mask cleaning (pure NumPy / SciPy)."""

from __future__ import annotations

import numpy as np
from scipy import ndimage


def disk(radius: int) -> np.ndarray:
    """Boolean disk structuring element of the given radius in pixels."""
    radius = int(max(radius, 0))
    if radius == 0:
        return np.ones((1, 1), bool)
    y, x = np.ogrid[-radius : radius + 1, -radius : radius + 1]
    return (x * x + y * y) <= radius * radius


def remove_small_components(mask: np.ndarray, min_pixels: int, connectivity: int = 2) -> np.ndarray:
    """Drop connected components smaller than `min_pixels`."""
    if min_pixels <= 1 or not mask.any():
        return mask.copy()
    structure = ndimage.generate_binary_structure(2, connectivity)
    labels, n = ndimage.label(mask, structure=structure)
    if n == 0:
        return mask.copy()
    sizes = np.bincount(labels.ravel())
    keep = sizes >= min_pixels
    keep[0] = False
    return keep[labels]


def fill_small_holes(mask: np.ndarray, max_hole_pixels: int) -> np.ndarray:
    """Fill holes (background components not touching the border) up to a size."""
    if max_hole_pixels <= 0 or not mask.any():
        return mask.copy()
    holes = ~mask
    labels, n = ndimage.label(holes)
    if n == 0:
        return mask.copy()
    sizes = np.bincount(labels.ravel())
    border = np.unique(np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]]))
    fill = sizes <= max_hole_pixels
    fill[0] = False
    fill[border] = False
    return mask | fill[labels]


def clean_mask(
    prob: np.ndarray,
    threshold: float,
    open_px: int = 0,
    close_px: int = 0,
    fill_holes_px: int = 0,
    min_pixels: int = 0,
    median_px: int = 0,
) -> np.ndarray:
    """Threshold a probability map and apply morphological filtering.

    Order: median filter (on probabilities) -> threshold -> opening (removes
    speckle / thin false positives) -> closing (bridges small gaps) -> hole filling
    -> minimum mapping unit.
    """
    if median_px and median_px >= 3:
        size = int(median_px) | 1
        prob = ndimage.median_filter(prob, size=size)
    mask = prob >= threshold
    if open_px > 0:
        mask = ndimage.binary_opening(mask, structure=disk(open_px))
    if close_px > 0:
        # pad so closing does not erode at the array border
        pad = close_px + 1
        m = np.pad(mask, pad, mode="edge")
        m = ndimage.binary_closing(m, structure=disk(close_px))
        mask = m[pad:-pad, pad:-pad]
    if fill_holes_px > 0:
        mask = fill_small_holes(mask, fill_holes_px)
    if min_pixels > 1:
        mask = remove_small_components(mask, min_pixels)
    return mask
