"""Common interface implemented by every model backend."""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from ..config import ModelConfig


class Segmenter(ABC):
    """A model that turns an image batch into per-class probability maps.

    ``predict`` receives a float32 batch of shape (B, C, H, W) with values in
    [0, 1] (C = 3 for RGB, 4 when an NIR band is configured) and returns a dict
    ``{class_name: float32 array (B, H, W) in [0, 1]}``.
    """

    backend: str = "base"
    #: True if the backend can use a 4th (NIR) channel
    supports_nir: bool = False

    def __init__(self, name: str, cfg: ModelConfig, device: str = "cpu", precision: str = "fp32"):
        self.name = name
        self.cfg = cfg
        self.device = device
        self.precision = precision
        self.gsd_m: float | None = None

    # -- lifecycle ---------------------------------------------------------
    def prepare(self, gsd_m: float) -> None:
        """Called once per raster with the working ground sample distance (m/px)."""
        self.gsd_m = gsd_m

    def close(self) -> None:  # free GPU memory etc.
        pass

    # -- metadata ----------------------------------------------------------
    @property
    @abstractmethod
    def class_names(self) -> list[str]:
        """Names of the probability maps this model can produce."""

    @property
    def description(self) -> str:
        return f"{self.backend}:{self.cfg.weights or 'builtin'}"

    @property
    def expected_gsd(self) -> float | None:
        """GSD (m/px) the weights were trained at, if known."""
        return None

    # -- inference ---------------------------------------------------------
    @abstractmethod
    def predict(self, batch: np.ndarray) -> dict[str, np.ndarray]:
        ...

    def predict_tta(self, batch: np.ndarray) -> dict[str, np.ndarray]:
        """Test-time augmentation (identity + flips) if ``params.tta`` is true."""
        if not self.cfg.params.get("tta", False):
            return self.predict(batch)
        outs = [self.predict(batch)]
        outs.append({k: v[:, :, ::-1] for k, v in self.predict(batch[:, :, :, ::-1].copy()).items()})
        outs.append({k: v[:, ::-1, :] for k, v in self.predict(batch[:, :, ::-1, :].copy()).items()})
        return {k: np.mean([o[k] for o in outs], axis=0).astype(np.float32) for k in outs[0]}


def pad_to_multiple(batch: np.ndarray, multiple: int) -> tuple[np.ndarray, tuple[int, int]]:
    """Reflect-pad (B, C, H, W) so H and W are multiples of `multiple`."""
    h, w = batch.shape[-2:]
    ph = (multiple - h % multiple) % multiple
    pw = (multiple - w % multiple) % multiple
    if ph == 0 and pw == 0:
        return batch, (h, w)
    mode = "reflect" if (ph < h and pw < w) else "edge"
    return np.pad(batch, ((0, 0), (0, 0), (0, ph), (0, pw)), mode=mode), (h, w)
