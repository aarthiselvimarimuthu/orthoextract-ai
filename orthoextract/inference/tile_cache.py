"""On-disk per-tile prediction cache - the basis of resume/recovery.

Each processed tile is written atomically (temp file + rename) as a compressed
``.npz`` holding uint8-quantised probabilities. If processing is interrupted,
re-running the same command skips every tile already in the cache. A manifest
stores a fingerprint of the raster and the inference-relevant configuration; a
mismatch invalidates the cache automatically.
"""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import numpy as np

from ..logging_utils import get_logger

log = get_logger(__name__)


class TileCache:
    def __init__(self, root: str | Path, model_name: str):
        self.dir = Path(root) / "tiles" / model_name
        self.dir.mkdir(parents=True, exist_ok=True)

    def path(self, idx: int) -> Path:
        return self.dir / f"{idx:07d}.npz"

    def has(self, idx: int) -> bool:
        return self.path(idx).exists()

    def put(self, idx: int, probs: dict[str, np.ndarray], valid: np.ndarray) -> None:
        tmp = self.dir / f".{idx:07d}.tmp"
        arrays = {f"p_{k}": np.clip(v * 255.0 + 0.5, 0, 255).astype(np.uint8) for k, v in probs.items()}
        arrays["valid"] = valid.astype(np.uint8)
        with open(tmp, "wb") as fh:
            np.savez_compressed(fh, **arrays)
        os.replace(tmp, self.path(idx))

    def put_empty(self, idx: int) -> None:
        tmp = self.dir / f".{idx:07d}.tmp"
        with open(tmp, "wb") as fh:
            np.savez_compressed(fh, empty=np.array([1], np.uint8))
        os.replace(tmp, self.path(idx))

    def get(self, idx: int) -> tuple[dict[str, np.ndarray], np.ndarray] | None:
        """Return ({class: float32 prob}, valid) or None for an empty (all-nodata) tile."""
        with np.load(self.path(idx)) as z:
            if "empty" in z.files:
                return None
            probs = {k[2:]: z[k].astype(np.float32) / 255.0 for k in z.files if k.startswith("p_")}
            valid = z["valid"].astype(bool)
        return probs, valid

    def count(self) -> int:
        return sum(1 for _ in self.dir.glob("*.npz"))


def prepare_work_dir(work_dir: Path, manifest: dict, resume: bool) -> bool:
    """Create/validate the work dir. Returns True if an existing cache is reused."""
    work_dir.mkdir(parents=True, exist_ok=True)
    mpath = work_dir / "manifest.json"
    if mpath.exists():
        try:
            old = json.loads(mpath.read_text())
        except json.JSONDecodeError:
            old = {}
        if resume and old == manifest:
            log.info("Resuming from existing tile cache in %s", work_dir)
            return True
        reason = "resume disabled" if not resume else "raster or inference settings changed"
        log.info("Discarding previous tile cache (%s)", reason)
        shutil.rmtree(work_dir / "tiles", ignore_errors=True)
    mpath.write_text(json.dumps(manifest, indent=2))
    return False
