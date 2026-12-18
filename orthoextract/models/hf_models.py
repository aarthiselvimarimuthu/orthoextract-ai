"""Hugging Face transformers backends: SegFormer and Mask2Former.

Any semantic-segmentation checkpoint on the Hub (or a local folder produced by
``save_pretrained``) can be used. Output classes are selected *by label name*
from ``model.config.id2label``, e.g.::

    classes:
      building: [building, house]
      tree_canopy: [tree]
      water: [water, sea, river, lake]

Important limitation: generic checkpoints (ADE20K, Cityscapes) are trained on
street-level / indoor photos. On nadir orthophotos they work as a rough zero-shot
baseline at best. Fine-tune on aerial data (e.g. LoveDA, OpenEarthMap, your own
labels) for production use.
"""

from __future__ import annotations

import numpy as np

from ..exceptions import ModelError, require
from ..logging_utils import get_logger
from ..raster.preprocessing import normalize
from .base import Segmenter, pad_to_multiple

log = get_logger(__name__)


def _labels_to_indices(id2label: dict, selection: dict) -> dict[str, list[int]]:
    labels = {int(k): str(v).lower() for k, v in id2label.items()}

    def matches(label: str, wanted: str) -> bool:
        wanted = wanted.lower().strip()
        if label == wanted:
            return True
        parts = [p.strip() for p in label.replace(";", ",").split(",")]
        return wanted in parts

    if not selection:
        return {v.replace(" ", "_"): [k] for k, v in labels.items()}
    out = {}
    for name, wanted in selection.items():
        wanted = wanted if isinstance(wanted, (list, tuple)) else [wanted]
        idx = sorted({k for w in wanted for k, lab in labels.items() if (isinstance(w, int) and k == w) or (isinstance(w, str) and matches(lab, w))})
        if not idx:
            sample = ", ".join(sorted(set(labels.values()))[:40])
            raise ModelError(f"None of {wanted} found in model labels. Available (first 40): {sample}")
        out[name] = idx
    return out


class _HFSegmenter(Segmenter):
    pad_multiple = 32

    def __init__(self, name, cfg, device="cpu", precision="fp32"):
        super().__init__(name, cfg, device, precision)
        self.torch = require("torch", "transformer segmentation models")
        self.transformers = require("transformers", "SegFormer / Mask2Former models")
        if not cfg.weights:
            raise ModelError(f"Model '{name}' needs `weights` (a Hugging Face id or local folder).")
        try:
            proc = self.transformers.AutoImageProcessor.from_pretrained(cfg.weights)
            self.mean = getattr(proc, "image_mean", None)
            self.std = getattr(proc, "image_std", None)
        except Exception:
            self.mean = self.std = None
        self.model = self._load_model().to(device).eval()
        self.class_map = _labels_to_indices(self.model.config.id2label, cfg.classes)
        log.info("Loaded %s (%s) -> classes %s", self.backend, cfg.weights, list(self.class_map))

    @property
    def class_names(self):
        return list(self.class_map)

    def _probs(self, x):  # (B, K, H, W) probabilities
        raise NotImplementedError

    def predict(self, batch: np.ndarray) -> dict[str, np.ndarray]:
        from ..device import autocast_dtype

        torch = self.torch
        x = normalize(batch[:, :3], self.mean, self.std)
        x, (h, w) = pad_to_multiple(x, self.pad_multiple)
        xt = torch.from_numpy(np.ascontiguousarray(x)).to(self.device)
        dtype = autocast_dtype(self.device, self.precision)
        with torch.inference_mode():
            if dtype is not None:
                with torch.autocast(device_type="cuda" if self.device == "cuda" else self.device, dtype=dtype):
                    probs = self._probs(xt)
            else:
                probs = self._probs(xt)
            probs = probs.float()[:, :, :h, :w].cpu().numpy()
        return {n: np.clip(probs[:, idx].sum(1), 0, 1).astype(np.float32) for n, idx in self.class_map.items()}

    def close(self):
        self.model = None
        if self.device == "cuda":
            self.torch.cuda.empty_cache()


class SegFormerSegmenter(_HFSegmenter):
    backend = "segformer"

    def _load_model(self):
        try:
            return self.transformers.AutoModelForSemanticSegmentation.from_pretrained(self.cfg.weights)
        except Exception as exc:
            raise ModelError(f"Cannot load SegFormer '{self.cfg.weights}': {exc}") from exc

    def _probs(self, x):
        F = self.torch.nn.functional
        logits = self.model(pixel_values=x).logits  # (B, K, H/4, W/4)
        logits = F.interpolate(logits, size=x.shape[-2:], mode="bilinear", align_corners=False)
        return self.torch.softmax(logits, dim=1)


class Mask2FormerSegmenter(_HFSegmenter):
    backend = "mask2former"

    def _load_model(self):
        try:
            return self.transformers.Mask2FormerForUniversalSegmentation.from_pretrained(self.cfg.weights)
        except Exception as exc:
            raise ModelError(f"Cannot load Mask2Former '{self.cfg.weights}': {exc}") from exc

    def _probs(self, x):
        """Semantic probabilities = sum_q p(class|q) * sigmoid(mask_q) (as in the paper's inference)."""
        torch = self.torch
        F = torch.nn.functional
        out = self.model(pixel_values=x)
        cls = out.class_queries_logits.softmax(-1)[..., :-1]  # drop "no object"
        masks = out.masks_queries_logits.sigmoid()
        masks = F.interpolate(masks, size=x.shape[-2:], mode="bilinear", align_corners=False)
        sem = torch.einsum("bqc,bqhw->bchw", cls, masks)
        return sem / sem.sum(1, keepdim=True).clamp_min(1e-6)
