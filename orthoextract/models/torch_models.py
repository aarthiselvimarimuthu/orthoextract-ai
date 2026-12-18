"""PyTorch backends trained with this project: segmentation_models_pytorch and DINOv2.

Checkpoint format (written by ``orthoextract train``)::

    {
      "arch": "Unet" | "UnetPlusPlus" | "DeepLabV3Plus" | "Segformer" | ... | "dinov2",
      "encoder": "resnet34" | "efficientnet-b4" | "mit_b2" | ...,   # smp only
      "backbone": "facebook/dinov2-small",                         # dinov2 only
      "in_channels": 3,
      "classes": ["background", "building", "road", ...],
      "mean": [...], "std": [...],
      "gsd": 0.3,                       # training ground sample distance (m/px)
      "state_dict": {...},
      "metrics": {...}
    }

Single-label (softmax) multi-class models are the default; a checkpoint with
``"activation": "sigmoid"`` is treated as multi-label.
"""

from __future__ import annotations

import numpy as np

from ..exceptions import ModelError, require
from ..logging_utils import get_logger
from ..raster.preprocessing import normalize
from .base import Segmenter, pad_to_multiple

log = get_logger(__name__)


def _resolve_class_map(cfg_classes: dict, ckpt_classes: list[str]) -> dict[str, list[int]]:
    """Map output names to channel indices.

    ``cfg_classes`` values may be an int, a class name, or a list of either.
    Empty config -> every non-background class under its own name.
    """
    if not cfg_classes:
        return {c: [i] for i, c in enumerate(ckpt_classes) if c.lower() not in ("background", "bg", "other")}
    out = {}
    lower = [c.lower() for c in ckpt_classes]
    for name, sel in cfg_classes.items():
        items = sel if isinstance(sel, (list, tuple)) else [sel]
        idx = []
        for it in items:
            if isinstance(it, int):
                if not 0 <= it < len(ckpt_classes):
                    raise ModelError(f"Class index {it} out of range for model with {len(ckpt_classes)} classes")
                idx.append(it)
            elif str(it).lower() in lower:
                idx.append(lower.index(str(it).lower()))
            else:
                raise ModelError(f"Class '{it}' not in model classes {ckpt_classes}")
        out[name] = idx
    return out


class _TorchSegmenter(Segmenter):
    pad_multiple = 32

    def _load_checkpoint(self):
        torch = require("torch", "deep-learning inference", "see README: GPU/CPU installation")
        if not self.cfg.weights:
            raise ModelError(
                f"Model '{self.name}' ({self.backend}) needs a trained checkpoint in `weights`. "
                "Train one with `orthoextract train` or point to an existing .pt file."
            )
        try:
            ckpt = torch.load(self.cfg.weights, map_location="cpu", weights_only=False)
        except FileNotFoundError as exc:
            raise ModelError(f"Checkpoint not found: {self.cfg.weights}") from exc
        for key in ("classes", "state_dict"):
            if key not in ckpt:
                raise ModelError(f"Checkpoint {self.cfg.weights} lacks '{key}' - not an OrthoExtract checkpoint")
        return torch, ckpt

    def _finish_init(self, torch, ckpt, model):
        self.torch = torch
        self.ckpt_classes = list(ckpt["classes"])
        self.class_map = _resolve_class_map(self.cfg.classes, self.ckpt_classes)
        self.activation = ckpt.get("activation", "softmax")
        self.mean = ckpt.get("mean")
        self.std = ckpt.get("std")
        self.in_channels = int(ckpt.get("in_channels", 3))
        self._gsd = ckpt.get("gsd")
        self.model = model.to(self.device).eval()
        log.info("Loaded %s checkpoint %s with classes %s", self.backend, self.cfg.weights, self.ckpt_classes)

    @property
    def class_names(self) -> list[str]:
        return list(self.class_map)

    @property
    def expected_gsd(self):
        return self._gsd

    def prepare(self, gsd_m: float) -> None:
        super().prepare(gsd_m)
        if self._gsd and abs(gsd_m - self._gsd) / self._gsd > 0.25:
            log.warning(
                "Model '%s' was trained at %.2f m GSD but imagery is processed at %.2f m. "
                "Set raster.target_gsd: %.2f for best results.", self.name, self._gsd, gsd_m, self._gsd
            )

    def _forward(self, x):  # returns logits (B, K, H, W)
        return self.model(x)

    def predict(self, batch: np.ndarray) -> dict[str, np.ndarray]:
        from ..device import autocast_dtype

        torch = self.torch
        batch = batch[:, : self.in_channels]
        if batch.shape[1] < self.in_channels:
            raise ModelError(f"Model '{self.name}' expects {self.in_channels} bands, got {batch.shape[1]}")
        x = normalize(batch, self.mean, self.std)
        x, (h, w) = pad_to_multiple(x, self.pad_multiple)
        xt = torch.from_numpy(np.ascontiguousarray(x)).to(self.device)
        dtype = autocast_dtype(self.device, self.precision)
        with torch.inference_mode():
            if dtype is not None:
                with torch.autocast(device_type="cuda" if self.device == "cuda" else self.device, dtype=dtype):
                    logits = self._forward(xt)
            else:
                logits = self._forward(xt)
            logits = logits.float()[:, :, :h, :w]
            probs = torch.softmax(logits, 1) if self.activation == "softmax" else torch.sigmoid(logits)
            probs = probs.cpu().numpy()
        return {
            name: np.clip(probs[:, idx].sum(axis=1), 0, 1).astype(np.float32) for name, idx in self.class_map.items()
        }

    def close(self):
        self.model = None
        if getattr(self, "torch", None) is not None and self.device == "cuda":
            self.torch.cuda.empty_cache()


class SMPSegmenter(_TorchSegmenter):
    """U-Net, U-Net++, DeepLabV3+, FPN, PSPNet, Segformer, UPerNet... via segmentation_models_pytorch."""

    backend = "smp"
    supports_nir = True

    def __init__(self, name, cfg, device="cpu", precision="fp32"):
        super().__init__(name, cfg, device, precision)
        torch, ckpt = self._load_checkpoint()
        smp = require("segmentation_models_pytorch", "U-Net/DeepLabV3+ models")
        try:
            model = smp.create_model(
                ckpt["arch"],
                encoder_name=ckpt["encoder"],
                encoder_weights=None,
                in_channels=int(ckpt.get("in_channels", 3)),
                classes=len(ckpt["classes"]),
            )
            model.load_state_dict(ckpt["state_dict"])
        except Exception as exc:
            raise ModelError(f"Could not build smp model from {cfg.weights}: {exc}") from exc
        self._finish_init(torch, ckpt, model)

    @property
    def description(self):
        return f"smp-{self.cfg.params.get('label') or 'model'}:{self.cfg.weights}"


def build_dinov2_segmenter_module(backbone_id: str, num_classes: int, freeze: bool = True):
    """Frozen DINOv2 ViT backbone + light convolutional head (linear-probe style)."""
    torch = require("torch", "DINOv2 models")
    transformers = require("transformers", "DINOv2 backbone")
    nn = torch.nn
    F = torch.nn.functional

    class DinoV2Seg(nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone = transformers.AutoModel.from_pretrained(backbone_id)
            if freeze:
                for p in self.backbone.parameters():
                    p.requires_grad = False
            dim = self.backbone.config.hidden_size
            self.patch = self.backbone.config.patch_size
            self.head = nn.Sequential(
                nn.Conv2d(dim, 256, 3, padding=1),
                nn.BatchNorm2d(256),
                nn.ReLU(inplace=True),
                nn.Conv2d(256, num_classes, 1),
            )

        def forward(self, x):
            h, w = x.shape[-2:]
            out = self.backbone(pixel_values=x).last_hidden_state
            n_reg = getattr(self.backbone.config, "num_register_tokens", 0) or 0
            tokens = out[:, 1 + n_reg :, :]
            gh, gw = h // self.patch, w // self.patch
            feat = tokens.transpose(1, 2).reshape(x.shape[0], -1, gh, gw)
            return F.interpolate(self.head(feat), size=(h, w), mode="bilinear", align_corners=False)

    return DinoV2Seg()


class DinoV2Segmenter(_TorchSegmenter):
    """Frozen DINOv2 / DINOv3 ViT backbone + trained head (``orthoextract train --arch dinov2``)."""

    backend = "dinov2"
    pad_multiple = 14

    def __init__(self, name, cfg, device="cpu", precision="fp32"):
        super().__init__(name, cfg, device, precision)
        torch, ckpt = self._load_checkpoint()
        model = build_dinov2_segmenter_module(ckpt.get("backbone", "facebook/dinov2-small"), len(ckpt["classes"]))
        self.pad_multiple = model.patch  # 14 for DINOv2, 16 for DINOv3
        missing, unexpected = model.load_state_dict(ckpt["state_dict"], strict=False)
        if unexpected or any(not k.startswith("backbone.") for k in missing):
            raise ModelError(f"DINOv2 checkpoint mismatch: missing={missing[:5]} unexpected={unexpected[:5]}")
        self._finish_init(torch, ckpt, model)
