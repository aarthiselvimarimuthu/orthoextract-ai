"""Radiometric preprocessing: band selection, dtype scaling, contrast stretch."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class StretchParams:
    """Per-band linear stretch to [0, 1]: (value - low) / (high - low)."""

    low: np.ndarray
    high: np.ndarray
    method: str = "linear"
    meta: dict = field(default_factory=dict)

    def apply(self, data: np.ndarray) -> np.ndarray:
        data = data.astype(np.float32, copy=False)
        low = self.low.reshape(-1, 1, 1).astype(np.float32)
        span = np.maximum((self.high - self.low).reshape(-1, 1, 1).astype(np.float32), 1e-6)
        return np.clip((data - low) / span, 0.0, 1.0)

    def to_dict(self) -> dict:
        return {"low": self.low.tolist(), "high": self.high.tolist(), "method": self.method}


def compute_stretch(
    sample: np.ndarray,
    dtype: str,
    mode: str = "auto",
    percentiles: tuple[float, float] = (2.0, 98.0),
    valid_mask: np.ndarray | None = None,
) -> StretchParams:
    """Derive stretch parameters from a (bands, H, W) sample (e.g. an overview).

    * ``none``: scale by the dtype range (uint8 -> /255, uint16 -> /65535, floats as-is).
    * ``percentile``: per-band percentile clip.
    * ``auto``: uint8 imagery is used as-is (/255) because pretrained models expect
      natural-looking colours; anything else (uint16, float, 12-bit) gets a
      percentile stretch.
    """
    bands = sample.shape[0]
    if mode == "auto":
        mode = "none" if dtype == "uint8" else "percentile"

    if mode == "none":
        if np.issubdtype(np.dtype(dtype), np.integer):
            hi = float(np.iinfo(np.dtype(dtype)).max)
        else:
            hi = 1.0
        return StretchParams(np.zeros(bands), np.full(bands, hi), "dtype")

    lows, highs = [], []
    for b in range(bands):
        vals = sample[b]
        if valid_mask is not None:
            vals = vals[valid_mask]
        vals = vals[np.isfinite(vals)] if vals.dtype.kind == "f" else vals.ravel()
        if vals.size == 0:
            lows.append(0.0)
            highs.append(1.0)
            continue
        lo, hi = np.percentile(vals, percentiles)
        if hi <= lo:
            hi = lo + 1.0
        lows.append(float(lo))
        highs.append(float(hi))
    return StretchParams(np.array(lows), np.array(highs), "percentile", {"percentiles": list(percentiles)})


IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def normalize(batch: np.ndarray, mean=None, std=None) -> np.ndarray:
    """Standardise a (B, C, H, W) batch in [0, 1] with per-channel mean/std."""
    mean = IMAGENET_MEAN if mean is None else np.asarray(mean, dtype=np.float32)
    std = IMAGENET_STD if std is None else np.asarray(std, dtype=np.float32)
    c = batch.shape[1]
    if mean.shape[0] != c:  # extra bands (e.g. NIR): reuse 0.5/0.25
        mean = np.concatenate([mean, np.full(c - mean.shape[0], 0.5, np.float32)])[:c]
        std = np.concatenate([std, np.full(c - std.shape[0], 0.25, np.float32)])[:c]
    return (batch - mean.reshape(1, -1, 1, 1)) / std.reshape(1, -1, 1, 1)


def to_uint8_rgb(chw: np.ndarray) -> np.ndarray:
    """(C>=3, H, W) float [0,1] -> (H, W, 3) uint8, for SAM and previews."""
    rgb = np.clip(chw[:3], 0, 1).transpose(1, 2, 0)
    return (rgb * 255 + 0.5).astype(np.uint8)
