"""Ultralytics YOLO instance-segmentation backend (YOLOv8-seg / YOLO11-seg).

Instance polygons predicted per tile are rasterised into a per-class
"probability" map whose value is the detection confidence. Overlapping tiles are
then blended like any other model, and instances are re-derived later by the
vectorisation stage.

COCO-pretrained YOLO weights do not know aerial classes - you need weights
fine-tuned on aerial imagery (``yolo segment train data=your.yaml``). Map the
model's class names to output names via ``classes``.
"""

from __future__ import annotations

import numpy as np

from ..exceptions import ModelError, require
from ..logging_utils import get_logger
from ..raster.preprocessing import to_uint8_rgb
from .base import Segmenter

log = get_logger(__name__)


class YoloSegmenter(Segmenter):
    backend = "yolo"

    def __init__(self, name, cfg, device="cpu", precision="fp32"):
        super().__init__(name, cfg, device, precision)
        ultralytics = require("ultralytics", "YOLO segmentation models")
        self.cv2 = require("cv2", "rasterising YOLO masks", "pip install opencv-python-headless")
        if not cfg.weights:
            raise ModelError(f"Model '{name}' (yolo) needs `weights`, e.g. a fine-tuned best.pt")
        try:
            self.model = ultralytics.YOLO(cfg.weights)
        except Exception as exc:
            raise ModelError(f"Cannot load YOLO weights '{cfg.weights}': {exc}") from exc
        names = {int(k): str(v) for k, v in self.model.names.items()}
        lower = {v.lower(): k for k, v in names.items()}
        if cfg.classes:
            self.class_map = {}
            for out_name, sel in cfg.classes.items():
                sel = sel if isinstance(sel, (list, tuple)) else [sel]
                ids = []
                for s in sel:
                    if isinstance(s, int):
                        ids.append(s)
                    elif str(s).lower() in lower:
                        ids.append(lower[str(s).lower()])
                    else:
                        raise ModelError(f"YOLO class '{s}' not in model names {list(names.values())}")
                self.class_map[out_name] = ids
        else:
            self.class_map = {v.replace(" ", "_"): [k] for k, v in names.items()}
        self.conf = float(cfg.params.get("conf", 0.25))
        self.iou = float(cfg.params.get("iou", 0.6))

    @property
    def class_names(self):
        return list(self.class_map)

    def predict(self, batch: np.ndarray) -> dict[str, np.ndarray]:
        cv2 = self.cv2
        b, _, h, w = batch.shape
        out = {k: np.zeros((b, h, w), np.float32) for k in self.class_map}
        imgs = [cv2.cvtColor(to_uint8_rgb(img), cv2.COLOR_RGB2BGR) for img in batch]
        dev = 0 if self.device == "cuda" else self.device
        results = self.model.predict(
            imgs, conf=self.conf, iou=self.iou, imgsz=max(h, w), device=dev,
            half=self.device == "cuda" and self.precision == "fp16", verbose=False, retina_masks=True,
        )
        for i, res in enumerate(results):
            if res.masks is None or res.boxes is None:
                continue
            cls = res.boxes.cls.cpu().numpy().astype(int)
            conf = res.boxes.conf.cpu().numpy()
            for poly, c, s in zip(res.masks.xy, cls, conf):
                if len(poly) < 3:
                    continue
                for name, ids in self.class_map.items():
                    if c in ids:
                        layer = np.zeros((h, w), np.uint8)
                        cv2.fillPoly(layer, [np.round(poly).astype(np.int32)], 1)
                        np.maximum(out[name][i], layer * float(s), out=out[name][i])
        return out
