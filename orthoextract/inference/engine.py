"""Tiled inference with prefetching, batching, resume and seamless blending.

Stage 1 (``run_tiles``): read overlapping tiles in background threads, run each
model batch-wise on GPU/CPU, optionally refine with SAM, and store results in
the tile cache.

Stage 2 (``merge_to_rasters``): stream horizontal strips of the output grid,
blend all tiles touching the strip with a cosine window, and write one
probability GeoTIFF (uint8, 0-255) per model output class. Memory use is bounded
by ``strip height x image width`` regardless of raster size.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from ..config import AppConfig
from ..logging_utils import get_logger
from ..models.base import Segmenter
from ..raster.io import RasterSource
from ..raster.preprocessing import to_uint8_rgb
from ..raster.tiling import Tile, blend_window, generate_tiles, tiles_in_rows
from .tile_cache import TileCache

log = get_logger(__name__)
ProgressFn = Callable[[str, float, str], None]


def _noop(stage: str, frac: float, msg: str = "") -> None:
    pass


def _prefetch(source: RasterSource, tiles: list[Tile], workers: int) -> Iterator[tuple[Tile, np.ndarray, np.ndarray]]:
    """Yield (tile, data, valid) in order, reading ahead in a thread pool."""
    if workers <= 0:
        for t in tiles:
            d, v = source.read_tile(t)
            yield t, d, v
        return
    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="tile-read") as pool:
        window = workers * 4
        futures = [pool.submit(source.read_tile, t) for t in tiles[:window]]
        nxt = len(futures)
        for i, t in enumerate(tiles):
            d, v = futures[i].result()
            futures[i] = None  # release memory
            if nxt < len(tiles):
                futures.append(pool.submit(source.read_tile, tiles[nxt]))
                nxt += 1
            yield t, d, v


def run_tiles(
    source: RasterSource,
    cfg: AppConfig,
    model_name: str,
    model: Segmenter,
    classes: list[str],
    work_dir: Path,
    sam=None,
    sam_targets: dict[str, float] | None = None,
    progress: ProgressFn = _noop,
) -> list[Tile]:
    """Run one model over all tiles (skipping cached ones). Returns the tile list."""
    tsize = cfg.models[model_name].tile_size or cfg.tiling.tile_size
    tiles = generate_tiles(source.height, source.width, tsize, cfg.tiling.overlap)
    cache = TileCache(work_dir, model_name)
    todo = [t for t in tiles if not cache.has(t.index)]
    log.info("Model '%s': %d tiles (%d cached, %d to process)", model_name, len(tiles), len(tiles) - len(todo), len(todo))
    if not todo:
        progress(f"inference:{model_name}", 1.0, "all tiles cached")
        return tiles

    missing = [c for c in classes if c not in model.class_names]
    if missing:
        from ..exceptions import ConfigError

        raise ConfigError(f"Model '{model_name}' cannot produce {missing}; it provides {model.class_names}")

    bs = cfg.tiling.batch_size
    t0 = time.time()
    done = 0
    batch_tiles, batch_data, batch_valid = [], [], []

    def flush():
        nonlocal done
        if not batch_tiles:
            return
        x = np.stack(batch_data)
        preds = model.predict_tta(x)
        for i, t in enumerate(batch_tiles):
            probs = {c: preds[c][i] * batch_valid[i] for c in classes}
            if sam is not None and sam_targets:
                rgb = to_uint8_rgb(batch_data[i])
                for c, thr in sam_targets.items():
                    if c in probs:
                        from ..models.sam import refine_with_sam

                        probs[c] = refine_with_sam(
                            sam, rgb, probs[c], thr, cfg.sam.min_iou_with_prediction, cfg.sam.max_instances_per_tile
                        ) * batch_valid[i]
            cache.put(t.index, probs, batch_valid[i])
        done += len(batch_tiles)
        batch_tiles.clear()
        batch_data.clear()
        batch_valid.clear()
        rate = done / max(time.time() - t0, 1e-6)
        eta = (len(todo) - done) / max(rate, 1e-6)
        progress(f"inference:{model_name}", done / len(todo), f"{done}/{len(todo)} tiles, {rate:.2f} tiles/s, ETA {eta:.0f}s")

    for t, data, valid in _prefetch(source, todo, cfg.tiling.read_workers):
        if cfg.tiling.skip_empty_tiles and not valid.any():
            cache.put_empty(t.index)
            done += 1
            continue
        batch_tiles.append(t)
        batch_data.append(data)
        batch_valid.append(valid.astype(np.float32))
        if len(batch_tiles) >= bs:
            try:
                flush()
            except RuntimeError as exc:  # CUDA OOM -> retry one tile at a time
                if "out of memory" not in str(exc).lower() or bs == 1:
                    raise
                log.warning("GPU out of memory with batch_size=%d; retrying with batch size 1", bs)
                _empty_cuda()
                bs = 1
                _flush_individually(flush, batch_tiles, batch_data, batch_valid)
    try:
        flush()
    except RuntimeError as exc:
        if "out of memory" not in str(exc).lower():
            raise
        _empty_cuda()
        _flush_individually(flush, batch_tiles, batch_data, batch_valid)
    log.info("Model '%s' finished %d tiles in %.1fs", model_name, len(todo), time.time() - t0)
    return tiles


def _empty_cuda():
    try:
        import torch

        torch.cuda.empty_cache()
    except Exception:
        pass


def _flush_individually(flush, tiles, data, valid):
    items = list(zip(tiles, data, valid))
    tiles.clear(), data.clear(), valid.clear()
    for t, d, v in items:
        tiles.append(t), data.append(d), valid.append(v)
        flush()


def merge_to_rasters(
    source: RasterSource,
    cfg: AppConfig,
    model_name: str,
    tiles: list[Tile],
    classes: list[str],
    work_dir: Path,
    out_dir: Path,
    progress: ProgressFn = _noop,
) -> dict[str, Path]:
    """Blend cached tiles into one uint8 probability GeoTIFF per class.

    Pixels outside the raster's valid-data mask are written as 0.
    """
    import rasterio
    from rasterio.windows import Window

    out_dir.mkdir(parents=True, exist_ok=True)
    cache = TileCache(work_dir, model_name)
    tsize = tiles[0].size
    weight = blend_window(tsize, cfg.tiling.overlap, cfg.tiling.blend)
    H, W = source.height, source.width
    strip = max(tsize, 256)
    profile = source.profile_for_masks(1)
    paths = {c: out_dir / f"prob_{model_name}_{c}.tif" for c in classes}
    handles = {c: rasterio.open(p, "w", **profile) for c, p in paths.items()}
    loaded: dict[int, tuple | None] = {}
    try:
        for r0 in range(0, H, strip):
            r1 = min(r0 + strip, H)
            acc = np.zeros((len(classes), r1 - r0, W), np.float32)
            wsum = np.zeros((r1 - r0, W), np.float32)
            vmax = np.zeros((r1 - r0, W), bool)
            relevant = tiles_in_rows(tiles, r0, r1)
            for t in relevant:
                if t.index not in loaded:
                    loaded[t.index] = cache.get(t.index) if cache.has(t.index) else None
                item = loaded[t.index]
                if item is None:
                    continue
                probs, valid = item
                tr0, tr1, tc0, tc1 = t.clipped(H, W)
                tr0, tr1 = max(tr0, r0), min(tr1, r1)
                if tr1 <= tr0:
                    continue
                sl = (slice(tr0 - t.row, tr1 - t.row), slice(tc0 - t.col, tc1 - t.col))
                w = weight[sl]
                dst = (slice(tr0 - r0, tr1 - r0), slice(tc0, tc1))
                for k, c in enumerate(classes):
                    acc[k][dst] += probs[c][sl] * w
                wsum[dst] += w
                vmax[dst] |= valid[sl]
            out = acc / np.maximum(wsum, 1e-6)
            out[:, ~vmax] = 0.0
            win = Window(0, r0, W, r1 - r0)
            for k, c in enumerate(classes):
                handles[c].write(np.clip(out[k] * 255 + 0.5, 0, 255).astype(np.uint8), 1, window=win)
            # drop tiles that end above the next strip
            for idx in [i for i in loaded if tiles[i].row_end <= r1]:
                del loaded[idx]
            progress(f"merge:{model_name}", r1 / H, f"rows {r1}/{H}")
    finally:
        for h in handles.values():
            h.close()
    return paths
