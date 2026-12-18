"""Prompt-assisted mapping with SAM / SAM 2 (used for manual correction / gap filling).

Workflow: in QGIS, create a point or polygon layer of prompts over objects the
model missed (points = "click on the object", polygons = rough boxes). Optional
fields: ``label`` (1 = foreground, 0 = background point), ``group`` (points with
the same group form one prompt), ``feature_class`` (stored on the output).
Then run::

    orthoextract sam-assist --image ortho.tif --prompts prompts.gpkg --out sam.gpkg

and merge the resulting polygons into your layers after review.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .config import AppConfig
from .exceptions import ConfigError, require
from .logging_utils import get_logger
from .raster.io import RasterSource
from .raster.preprocessing import to_uint8_rgb
from .raster.tiling import Tile

log = get_logger(__name__)


def sam_assist(image: str, prompts: str, out_path: str, cfg: AppConfig, crop_px: int = 1024,
               prompt_layer: str | None = None, min_area_m2: float = 1.0) -> int:
    gpd = require("geopandas", "SAM assisted segmentation")
    from rasterio.features import shapes
    from rasterio.windows import Window
    from rasterio.windows import transform as wtf
    from shapely.geometry import shape
    from shapely.ops import unary_union

    from .device import resolve_device
    from .models.sam import SamPredictorWrapper

    device = resolve_device(cfg.runtime.device)
    raster_cfg = cfg.raster.model_copy(update={"target_gsd": None})
    src = RasterSource(image, raster_cfg)
    pr = gpd.read_file(prompts, layer=prompt_layer) if prompt_layer else gpd.read_file(prompts)
    if len(pr) == 0:
        raise ConfigError("Prompt layer is empty")
    if src.crs is not None and pr.crs is not None:
        pr = pr.to_crs(src.crs)
    if "label" not in pr:
        pr["label"] = 1
    if "group" not in pr:
        pr["group"] = np.arange(len(pr))
    if "feature_class" not in pr:
        pr["feature_class"] = "sam_object"
    inv = ~src.transform
    predictor = SamPredictorWrapper(cfg.sam.model_copy(update={"enabled": True}), device)

    out_geoms, out_attrs = [], []
    for gid, grp in pr.groupby("group"):
        cx, cy = grp.geometry.union_all().centroid.coords[0] if hasattr(grp.geometry, "union_all") \
            else grp.geometry.unary_union.centroid.coords[0]
        col, row = inv * (cx, cy)
        tile = Tile(0, int(row) - crop_px // 2, int(col) - crop_px // 2, crop_px)
        data, valid = src.read_tile(tile)
        if not valid.any():
            log.warning("Prompt group %s lies outside the image", gid)
            continue
        predictor.set_image(to_uint8_rgb(data))
        polys = grp[grp.geom_type.isin(["Polygon", "MultiPolygon"])]
        if len(polys):
            minx, miny, maxx, maxy = polys.total_bounds
            c0, r0 = inv * (minx, maxy)
            c1, r1 = inv * (maxx, miny)
            box = [c0 - tile.col, r0 - tile.row, c1 - tile.col, r1 - tile.row]
            mask, score = predictor.predict_box(box)
        else:
            pts = [inv * g.coords[0] for g in grp.geometry]
            pts = [(c - tile.col, r - tile.row) for c, r in pts]
            mask, score = predictor.predict_points(pts, grp["label"].astype(int).tolist())
        mask &= valid
        tf = wtf(Window(tile.col, tile.row, crop_px, crop_px), src.transform)
        geoms = [shape(g) for g, v in shapes(mask.astype(np.uint8), mask=mask, transform=tf) if v == 1]
        if not geoms:
            continue
        g = unary_union(geoms)
        out_geoms.append(g)
        out_attrs.append({"feature_class": str(grp["feature_class"].iloc[0]), "sam_score": round(score, 4),
                          "prompt_group": str(gid), "review_status": "needs_review"})
    src.close()
    if not out_geoms:
        log.warning("SAM produced no polygons")
        return 0
    gdf = gpd.GeoDataFrame(out_attrs, geometry=out_geoms, crs=src.crs)
    metric = gdf.estimate_utm_crs() if gdf.crs and gdf.crs.is_geographic else gdf.crs
    gdf["area_m2"] = gdf.to_crs(metric).area.round(2) if metric else gdf.area
    gdf = gdf[gdf["area_m2"] >= min_area_m2]
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    gdf.to_file(out_path, layer="sam_features", driver="GPKG")
    log.info("Wrote %d SAM polygons to %s", len(gdf), out_path)
    return len(gdf)
