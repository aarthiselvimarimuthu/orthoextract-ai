"""Backend registry. New model families plug in with ``@register_backend``."""

from __future__ import annotations

from typing import Callable

from ..config import ModelConfig
from ..exceptions import ConfigError
from .base import Segmenter

_REGISTRY: dict[str, Callable[..., Segmenter]] = {}


def register_backend(name: str):
    """Decorator registering a Segmenter subclass (or factory) under `name`."""

    def deco(factory):
        _REGISTRY[name] = factory
        return factory

    return deco


def _lazy(module: str, cls: str):
    def factory(*args, **kwargs):
        import importlib

        mod = importlib.import_module(f"orthoextract.models.{module}")
        return getattr(mod, cls)(*args, **kwargs)

    return factory


_REGISTRY.update(
    {
        "spectral": _lazy("spectral", "SpectralSegmenter"),
        "smp": _lazy("torch_models", "SMPSegmenter"),
        "dinov2": _lazy("torch_models", "DinoV2Segmenter"),
        "dino": _lazy("torch_models", "DinoV2Segmenter"),  # DINOv2 or DINOv3 backbones
        "segformer": _lazy("hf_models", "SegFormerSegmenter"),
        "mask2former": _lazy("hf_models", "Mask2FormerSegmenter"),
        "yolo": _lazy("yolo_model", "YoloSegmenter"),
    }
)


def available_backends() -> list[str]:
    return sorted(_REGISTRY)


def build_model(name: str, cfg: ModelConfig, device: str = "cpu", precision: str = "fp32") -> Segmenter:
    if cfg.backend not in _REGISTRY:
        raise ConfigError(f"Unknown model backend '{cfg.backend}'. Available: {available_backends()}")
    model = _REGISTRY[cfg.backend](name, cfg, device, precision)
    return model
