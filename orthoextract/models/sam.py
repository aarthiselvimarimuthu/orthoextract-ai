"""Segment Anything (SAM v1 / SAM 2) for boundary refinement and prompt-assisted mapping.

Two uses:

1. **Refinement** (``features.<name>.sam_refine: true``): every connected
   component of a predicted mask is converted to a bounding-box prompt; SAM's
   mask replaces the component if they agree (IoU >= ``sam.min_iou_with_prediction``).
   This sharpens building / pool outlines produced by coarser semantic models.
2. **Assisted segmentation** (``orthoextract sam-assist``): the user supplies point
   or box prompts in map coordinates (e.g. clicked in QGIS); SAM outlines the
   objects and the result is exported as polygons.

SAM is class-agnostic: it never decides *what* something is, only *where its
boundary lies*. It is also heavy (ViT-H ~2.4 GB); use a GPU.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage

from ..config import SamConfig
from ..exceptions import ModelError, require
from ..logging_utils import get_logger

log = get_logger(__name__)


class SamPredictorWrapper:
    """Uniform `set_image` / `predict_box` / `predict_points` API over SAM and SAM 2."""

    def __init__(self, cfg: SamConfig, device: str):
        self.cfg = cfg
        self.device = device
        torch = require("torch", "Segment Anything")
        self.torch = torch
        if cfg.variant == "sam2":
            mod = require("sam2.sam2_image_predictor", "SAM 2", "pip install 'git+https://github.com/facebookresearch/sam2.git'")
            model_id = cfg.checkpoint or "facebook/sam2-hiera-large"
            try:
                self.predictor = mod.SAM2ImagePredictor.from_pretrained(model_id, device=device)
            except TypeError:  # older sam2 versions have no device kwarg
                self.predictor = mod.SAM2ImagePredictor.from_pretrained(model_id)
                self.predictor.model.to(device)
            except Exception as exc:
                raise ModelError(f"Cannot load SAM 2 '{model_id}': {exc}") from exc
        else:
            sa = require("segment_anything", "SAM", "pip install 'git+https://github.com/facebookresearch/segment-anything.git'")
            if not cfg.checkpoint:
                raise ModelError("sam.checkpoint must point to a SAM .pth file (e.g. sam_vit_h_4b8939.pth)")
            try:
                sam = sa.sam_model_registry[cfg.model_type](checkpoint=cfg.checkpoint).to(device)
            except Exception as exc:
                raise ModelError(f"Cannot load SAM checkpoint '{cfg.checkpoint}': {exc}") from exc
            self.predictor = sa.SamPredictor(sam)

    def set_image(self, rgb_uint8: np.ndarray) -> None:
        with self.torch.inference_mode():
            self.predictor.set_image(rgb_uint8)

    def predict_box(self, box_xyxy) -> tuple[np.ndarray, float]:
        with self.torch.inference_mode():
            masks, scores, _ = self.predictor.predict(box=np.asarray(box_xyxy, dtype=np.float32), multimask_output=False)
        return np.asarray(masks[0]).astype(bool), float(np.asarray(scores).ravel()[0])

    def predict_points(self, points_xy, labels) -> tuple[np.ndarray, float]:
        with self.torch.inference_mode():
            masks, scores, _ = self.predictor.predict(
                point_coords=np.asarray(points_xy, np.float32),
                point_labels=np.asarray(labels, np.int32),
                multimask_output=True,
            )
        best = int(np.argmax(scores))
        return np.asarray(masks[best]).astype(bool), float(scores[best])


def refine_with_sam(
    predictor: SamPredictorWrapper,
    rgb_uint8: np.ndarray,
    prob: np.ndarray,
    threshold: float,
    min_iou: float,
    max_instances: int,
    pad_px: int = 4,
) -> np.ndarray:
    """Return a refined probability map for one tile (see module docstring)."""
    binary = prob >= threshold
    labels, n = ndimage.label(binary)
    if n == 0:
        return prob
    sizes = ndimage.sum(binary, labels, index=np.arange(1, n + 1))
    order = np.argsort(sizes)[::-1][:max_instances] + 1
    objects = ndimage.find_objects(labels)
    predictor.set_image(rgb_uint8)
    out = prob.copy()
    h, w = prob.shape
    accepted = 0
    for lab in order:
        sl = objects[lab - 1]
        if sl is None:
            continue
        r0, r1 = max(sl[0].start - pad_px, 0), min(sl[0].stop + pad_px, h)
        c0, c1 = max(sl[1].start - pad_px, 0), min(sl[1].stop + pad_px, w)
        comp = labels[r0:r1, c0:c1] == lab
        mask, _ = predictor.predict_box([c0, r0, c1, r1])
        sub = mask[r0:r1, c0:c1]
        inter = np.logical_and(sub, comp).sum()
        union = np.logical_or(sub, comp).sum()
        if union == 0 or inter / union < min_iou:
            continue
        conf = float(prob[r0:r1, c0:c1][comp].mean())
        region = out[r0:r1, c0:c1]
        region[sub] = np.maximum(region[sub], conf)
        region[comp & ~sub] = np.minimum(region[comp & ~sub], threshold * 0.99)
        accepted += 1
    log.debug("SAM refined %d/%d components", accepted, len(order))
    return out
