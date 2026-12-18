"""Instance separation of touching objects (buildings, tree crowns).

Semantic models output one blob for a row of terraced houses or a continuous
canopy. A marker-controlled watershed on the distance transform splits blobs at
"necks": each sufficiently deep maximum of the distance-to-background (h-maxima)
becomes one instance.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage


def label_components(mask: np.ndarray) -> tuple[np.ndarray, int]:
    labels, n = ndimage.label(mask, structure=np.ones((3, 3), bool))
    return labels.astype(np.int32), int(n)


def separate_instances(
    mask: np.ndarray,
    min_separation_px: float,
    smoothing_px: float = 1.0,
    intensity: np.ndarray | None = None,
) -> tuple[np.ndarray, int]:
    """Split a binary mask into instance labels with a watershed.

    Parameters
    ----------
    mask : bool array
    min_separation_px : h-maxima depth in pixels. Two objects are separated only
        if each is at least this much "thicker" (in half-width) than the neck
        joining them. Larger values -> fewer splits.
    smoothing_px : Gaussian sigma applied to the distance map (suppresses noise maxima).
    intensity : optional height-like surface (e.g. smoothed probability) blended
        into the distance map, useful for tree crowns.
    """
    from skimage.morphology import h_maxima
    from skimage.segmentation import watershed

    if not mask.any():
        return np.zeros(mask.shape, np.int32), 0
    dist = ndimage.distance_transform_edt(mask).astype(np.float32)
    if smoothing_px > 0:
        dist = ndimage.gaussian_filter(dist, smoothing_px)
    if intensity is not None:
        dist = dist * (0.5 + 0.5 * np.clip(intensity, 0, 1))
    dist[~mask] = 0
    h = max(float(min_separation_px), 0.5)
    markers_mask = h_maxima(dist, h).astype(bool) & mask
    # h_maxima on float maps can return a plateau as several nearby pixels; merge
    # marker fragments closer than ~h/2 so one object never gets two seeds
    r = max(1, int(round(h / 2)))
    yy, xx = np.ogrid[-r : r + 1, -r : r + 1]
    markers_mask = ndimage.binary_dilation(markers_mask, structure=(xx * xx + yy * yy) <= r * r) & mask
    markers, _ = ndimage.label(markers_mask, structure=np.ones((3, 3), bool))
    labels = watershed(-dist, markers, mask=mask)
    # components too thin to produce an h-maximum still become instances
    missing = mask & (labels == 0)
    if missing.any():
        extra, n_extra = ndimage.label(missing, structure=np.ones((3, 3), bool))
        labels = np.where(extra > 0, extra + labels.max(), labels)
    labels, n = _relabel_sequential(labels)
    return labels, n


def _relabel_sequential(labels: np.ndarray) -> tuple[np.ndarray, int]:
    ids = np.unique(labels)
    ids = ids[ids > 0]
    lut = np.zeros(int(labels.max()) + 1, np.int32)
    lut[ids] = np.arange(1, len(ids) + 1, dtype=np.int32)
    return lut[labels], len(ids)


def instance_stats(labels: np.ndarray, prob: np.ndarray, n: int) -> dict[int, dict]:
    """Mean/max probability and pixel count per label (vectorised)."""
    if n == 0:
        return {}
    idx = np.arange(1, n + 1)
    mean = ndimage.mean(prob, labels, idx)
    count = ndimage.sum(np.ones_like(prob, dtype=np.float32), labels, idx)
    return {int(i): {"confidence": float(m), "pixels": int(c)} for i, m, c in zip(idx, mean, count)}
