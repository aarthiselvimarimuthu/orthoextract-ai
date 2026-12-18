"""Training-free spectral/texture baseline (NumPy + SciPy only).

Purpose
-------
* Runs on any machine without PyTorch or downloaded weights, so the whole
  pipeline (tiling -> vectorisation -> export) can be exercised immediately.
* Gives a reasonable first pass for *vegetation, tree canopy vs grass, water,
  swimming pools and shadow* on true-colour or RGB+NIR imagery.

Limitations (be explicit)
-------------------------
* It does NOT detect buildings or roads reliably: roofs and pavement share
  spectral signatures. Use a trained deep-learning model for those classes.
* Thresholds assume reasonably colour-balanced, sunlit imagery. Hazy, seasonal
  (leaf-off), or strongly toned mosaics need tuning through ``params`` or, better,
  a trained model.
* With NIR available, NDVI / NDWI are used and results are considerably more robust.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage
from scipy.special import expit

from .base import Segmenter

DEFAULTS = {
    "exg_threshold": 0.06,  # chromatic excess-green threshold (RGB only)
    "ndvi_threshold": 0.25,
    "ndwi_threshold": 0.10,
    "texture_window_m": 1.5,
    "median_window_m": 1.25,
    "tree_texture": 0.009,  # mean |brightness - median| separating tree crowns from lawn/shadow
    "tree_darkness": 0.38,
    "water_max_brightness": 0.45,
    "shadow_max_brightness": 0.12,
}

CLASSES = ["vegetation", "tree_canopy", "grass", "water", "swimming_pool", "shadow", "bare_impervious"]


def _local_std(x: np.ndarray, size: int) -> np.ndarray:
    m = ndimage.uniform_filter(x, size, mode="reflect")
    m2 = ndimage.uniform_filter(x * x, size, mode="reflect")
    return np.sqrt(np.maximum(m2 - m * m, 0.0))


def fine_texture(x: np.ndarray, median_size: int, window: int) -> np.ndarray:
    """Edge-robust texture: local mean of |x - median(x)|.

    A median filter preserves step edges (roof/shadow boundaries) but removes
    fine clumpy structure (leaves), so the residual responds to foliage texture
    and hardly to object outlines - unlike a plain local standard deviation.
    """
    resid = np.abs(x - ndimage.median_filter(x, size=median_size, mode="reflect"))
    return ndimage.uniform_filter(resid, window, mode="reflect")


def spectral_probabilities(img: np.ndarray, gsd_m: float = 0.3, params: dict | None = None) -> dict[str, np.ndarray]:
    """Compute class probability maps for one (C, H, W) image in [0, 1]."""
    p = {**DEFAULTS, **(params or {})}
    img = img.astype(np.float32, copy=False)
    r, g, b = img[0], img[1], img[2]
    nir = img[3] if img.shape[0] > 3 else None
    eps = 1e-6
    bright = (r + g + b) / 3.0
    total = r + g + b + eps

    win = max(3, int(round(p["texture_window_m"] / max(gsd_m, 1e-3))) | 1)
    med = max(3, int(round(p["median_window_m"] / max(gsd_m, 1e-3))) | 1)
    texture = fine_texture(bright, med, win)

    if nir is not None:
        ndvi = (nir - r) / (nir + r + eps)
        veg = expit((ndvi - p["ndvi_threshold"]) / 0.05)
    else:
        exg = (2 * g - r - b) / total  # chromatic excess green, brightness-invariant
        # vegetation: excess green AND green > blue (separates algae-green water)
        veg = (expit((exg - p["exg_threshold"]) / 0.02) * expit((g - b - 0.02) / 0.015)
               * expit((bright - 0.03) / 0.01))

    tex_score = expit((texture - p["tree_texture"]) / (0.3 * p["tree_texture"]))
    dark_score = expit((p["tree_darkness"] - bright) / 0.05)
    tree_like = np.clip(0.85 * tex_score + 0.15 * dark_score, 0, 1)
    tree_like = ndimage.uniform_filter(tree_like, win, mode="reflect")
    tree = veg * expit((tree_like - 0.5) / 0.08)
    grass = veg * (1.0 - expit((tree_like - 0.5) / 0.08))

    pool = (
        expit(((b - r) - 0.15) / 0.04)
        * expit(((g - r) - 0.05) / 0.04)
        * expit((bright - 0.35) / 0.06)
    )
    if nir is not None:
        ndwi = (g - nir) / (g + nir + eps)
        water = expit((ndwi - p["ndwi_threshold"]) / 0.05)
    else:
        water = (
            expit(((b - r) - 0.03) / 0.02)
            * expit((p["water_max_brightness"] - bright) / 0.06)
            * expit((p["tree_texture"] * 0.5 - texture) / (0.15 * p["tree_texture"]))
        )
    water = water * (1.0 - pool) * (1.0 - veg)

    shadow = expit((p["shadow_max_brightness"] - bright) / 0.025) * (1.0 - veg) * (1.0 - water)
    bare = np.clip((1 - veg) * (1 - water) * (1 - pool) * (1 - shadow), 0, 1)

    out = {
        "vegetation": veg,
        "tree_canopy": tree,
        "grass": grass,
        "water": water,
        "swimming_pool": pool,
        "shadow": shadow,
        "bare_impervious": bare,
    }
    return {k: v.astype(np.float32) for k, v in out.items()}


class SpectralSegmenter(Segmenter):
    backend = "spectral"
    supports_nir = True

    @property
    def class_names(self) -> list[str]:
        return list(CLASSES)

    @property
    def description(self) -> str:
        return "spectral-baseline"

    def predict(self, batch: np.ndarray) -> dict[str, np.ndarray]:
        gsd = self.gsd_m or 0.3
        per_image = [spectral_probabilities(img, gsd, self.cfg.params) for img in batch]
        return {k: np.stack([d[k] for d in per_image]) for k in CLASSES}
