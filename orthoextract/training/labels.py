"""Build training tiles from an orthophoto and vector labels (e.g. digitised in QGIS).

Output folder layout::

    out_dir/
      dataset.json            # classes, gsd, tile size, stretch, split
      train/000123.npz        # image uint8 (C,H,W), mask uint8 (H,W) with 0=background
      val/000456.npz

Validation tiles are a *spatial hold-out* (a contiguous band of the image) rather
than a random subset, because overlapping neighbouring tiles would otherwise leak
into validation and inflate scores.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ..config import RasterConfig
from ..exceptions import ConfigError, require
from ..logging_utils import get_logger
from ..raster.io import RasterSource
from ..raster.tiling import generate_tiles

log = get_logger(__name__)


def make_training_tiles(
    image: str,
    labels: str,
    classes: list[str],
    out_dir: str,
    class_field: str = "class",
    label_layer: str | None = None,
    tile_size: int = 512,
    overlap: int = 64,
    raster_cfg: RasterConfig | None = None,
    line_width_m: float = 6.0,
    val_fraction: float = 0.15,
    min_labeled_fraction: float = 0.0,
) -> dict:
    gpd = require("geopandas", "reading vector labels")
    from rasterio.features import rasterize
    from rasterio.windows import Window
    from rasterio.windows import bounds as win_bounds
    from rasterio.windows import transform as wtf

    raster_cfg = raster_cfg or RasterConfig()
    out = Path(out_dir)
    (out / "train").mkdir(parents=True, exist_ok=True)
    (out / "val").mkdir(parents=True, exist_ok=True)

    src = RasterSource(image, raster_cfg)
    gdf = gpd.read_file(labels, layer=label_layer) if label_layer else gpd.read_file(labels)
    if class_field not in gdf.columns:
        raise ConfigError(f"Label file has no field '{class_field}'. Fields: {list(gdf.columns)}")
    if src.crs is not None and gdf.crs is not None:
        gdf = gdf.to_crs(src.crs)
    lookup = {c.lower(): i + 1 for i, c in enumerate(classes)}
    gdf["_cls"] = gdf[class_field].astype(str).str.lower().map(lookup)
    unknown = sorted(gdf.loc[gdf["_cls"].isna(), class_field].astype(str).unique())
    if unknown:
        log.warning("Ignoring labels with classes not in %s: %s", classes, unknown[:10])
    gdf = gdf[gdf["_cls"].notna()].copy()
    if gdf.crs is not None and gdf.crs.is_geographic:
        metric = gdf.estimate_utm_crs()
        lines = gdf.geom_type.str.contains("Line")
        gdf.loc[lines, "geometry"] = gdf[lines].to_crs(metric).buffer(line_width_m / 2).to_crs(gdf.crs).values
    else:
        lines = gdf.geom_type.str.contains("Line")
        gdf.loc[lines, "geometry"] = gdf[lines].buffer(line_width_m / 2).values
    # burn in class order: later classes overwrite earlier ones
    gdf = gdf.sort_values("_cls")
    shapes_all = list(zip(gdf.geometry, gdf["_cls"].astype(int)))
    sindex = gdf.sindex

    tiles = generate_tiles(src.height, src.width, tile_size, overlap)
    val_row_start = int(src.height * (1 - val_fraction))
    counts = {"train": 0, "val": 0, "skipped": 0}
    class_pixels = np.zeros(len(classes) + 1, np.int64)
    for t in tiles:
        data, valid = src.read_tile(t)
        if valid.mean() < 0.5:
            counts["skipped"] += 1
            continue
        tf = wtf(Window(t.col, t.row, t.size, t.size), src.transform)
        idx = list(sindex.intersection(win_bounds(Window(t.col, t.row, t.size, t.size), src.transform)))
        if idx:
            mask = rasterize([shapes_all[i] for i in sorted(idx, key=lambda i: shapes_all[i][1])],
                             out_shape=(t.size, t.size), transform=tf, fill=0, dtype="uint8")
        else:
            mask = np.zeros((t.size, t.size), np.uint8)
        if (mask > 0).mean() < min_labeled_fraction:
            counts["skipped"] += 1
            continue
        mask[~valid] = 255  # ignore index
        split = "val" if t.row >= val_row_start else "train"
        if split == "train" and t.row_end > val_row_start:
            counts["skipped"] += 1  # straddles the hold-out boundary
            continue
        img = (np.clip(data, 0, 1) * 255 + 0.5).astype(np.uint8)
        np.savez_compressed(out / split / f"{t.index:06d}.npz", image=img, mask=mask)
        class_pixels += np.bincount(mask[mask != 255].ravel(), minlength=len(classes) + 1)[: len(classes) + 1]
        counts[split] += 1
    src.close()
    meta = {
        "classes": ["background"] + list(classes),
        "gsd": src.gsd_m,
        "tile_size": tile_size,
        "in_channels": len(src.band_indexes),
        "source_image": str(image),
        "counts": counts,
        "class_pixel_fraction": (class_pixels / max(class_pixels.sum(), 1)).round(5).tolist(),
        "ignore_index": 255,
    }
    (out / "dataset.json").write_text(json.dumps(meta, indent=2))
    log.info("Training tiles: %s", counts)
    return meta
