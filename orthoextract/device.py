"""Compute-device selection with graceful CPU fallback."""

from __future__ import annotations

from .logging_utils import get_logger

log = get_logger(__name__)


def resolve_device(requested: str = "auto") -> str:
    """Return 'cuda', 'mps' or 'cpu'. Falls back to CPU (with a warning) if needed."""
    try:
        import torch
    except ImportError:
        if requested not in ("auto", "cpu"):
            log.warning("PyTorch is not installed; '%s' unavailable, using CPU-only backends.", requested)
        return "cpu"

    if requested in ("auto", "cuda") and torch.cuda.is_available():
        name = torch.cuda.get_device_name(0)
        mem = torch.cuda.get_device_properties(0).total_memory / 1024**3
        log.info("Using CUDA device: %s (%.1f GB)", name, mem)
        return "cuda"
    if requested in ("auto", "mps") and getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        log.info("Using Apple MPS device")
        return "mps"
    if requested in ("cuda", "mps"):
        log.warning("Requested device '%s' is not available - falling back to CPU.", requested)
    else:
        log.info("Using CPU (no GPU detected). Inference will be slower.")
    return "cpu"


def autocast_dtype(device: str, precision: str):
    """Return the torch dtype for autocast, or None for full precision."""
    import torch

    if device == "cpu":
        return torch.bfloat16 if precision == "bf16" else None
    if precision == "fp16":
        return torch.float16
    if precision == "bf16":
        return torch.bfloat16
    return None
