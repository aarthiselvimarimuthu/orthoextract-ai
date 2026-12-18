"""Compare extracted vector layers with reference (ground-truth) vectors on the image grid."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ..exceptions import require
from ..logging_utils import get_logger
from .metrics import line_metrics, object_metrics, pixel_metrics

log = get_logger(__name__)


def _rasterize_instances(gdf, shape, transform):
    from rasterio.features import rasterize

    if gdf is None or len(gdf) == 0:
        return np.zeros(shape, np.int32)
    items = ((geom, i + 1) for i, geom in enumerate(gdf.geometry) if geom is not None and not geom.is_empty)
    return rasterize(items, out_shape=shape, transform=transform, fill=0, dtype="int32")


def evaluate_layers(
    pred_path: str,
    pred_layer: str | None,
    truth_path: str,
    truth_layer: str | None,
    image_path: str,
    iou_threshold: float = 0.5,
    line_buffer_m: float = 2.0,
    out_json: str | None = None,
) -> dict:
    """Evaluate one predicted layer against one reference layer.

    Polygons -> pixel + object metrics on the orthophoto grid.
    Lines -> buffer-based completeness/correctness in a metric CRS.
    """
    gpd = require("geopandas", "evaluation")
    rasterio = require("rasterio", "evaluation")

    pred = gpd.read_file(pred_path, layer=pred_layer) if pred_layer else gpd.read_file(pred_path)
    truth = gpd.read_file(truth_path, layer=truth_layer) if truth_layer else gpd.read_file(truth_path)
    with rasterio.open(image_path) as src:
        crs, transform, shape = src.crs, src.transform, (src.height, src.width)
        valid = src.dataset_mask() > 0
        bounds = src.bounds
    if crs is not None:
        pred = pred.to_crs(crs)
        truth = truth.to_crs(crs)
    from shapely.geometry import box

    aoi = box(*bounds)
    truth = truth[truth.intersects(aoi)]

    kinds = set(pred.geom_type.unique()) | set(truth.geom_type.unique())
    report: dict = {"pred": f"{pred_path}:{pred_layer or ''}", "truth": f"{truth_path}:{truth_layer or ''}",
                    "n_pred": int(len(pred)), "n_truth": int(len(truth))}
    if kinds & {"LineString", "MultiLineString"}:
        metric = pred.estimate_utm_crs() if (pred.crs and pred.crs.is_geographic) else pred.crs
        report["line"] = line_metrics(list(pred.to_crs(metric).geometry), list(truth.to_crs(metric).geometry),
                                      line_buffer_m)
    else:
        p_lab = _rasterize_instances(pred, shape, transform)
        t_lab = _rasterize_instances(truth, shape, transform)
        report["pixel"] = pixel_metrics(p_lab > 0, t_lab > 0, valid)
        report["object"] = object_metrics(p_lab * valid, t_lab * valid, iou_threshold)
        report["object"]["iou_threshold"] = iou_threshold
    if out_json:
        Path(out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(out_json).write_text(json.dumps(report, indent=2, default=float))
    return report
