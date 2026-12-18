"""Model backends (spectral baseline, smp, DINOv2, SegFormer, Mask2Former, YOLO, SAM)."""

from .base import Segmenter
from .registry import available_backends, build_model, register_backend

__all__ = ["Segmenter", "available_backends", "build_model", "register_backend"]
