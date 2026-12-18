"""Assemble cleaned, attributed GeoDataFrames from raw vectorisation results."""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import numpy as np

from ..config import AppConfig, FeatureConfig
from ..exceptions import require
from ..logging_utils import get_logger
from ..postprocess.centerlines import bridge_gaps, network_stats
from ..postprocess.geometry import (
    chaikin_smooth,
    polygonal_part,
    regularize_building,
    remove_duplicates,
    remove_small_holes,
    topology_report,
)
from .vectorize import VectorResult

log = get_logger(__name__)


def metric_context(crs):
    """Return (work_crs, metres_per_unit). Geographic CRSs are processed in local UTM."""
    if crs is None:
        return None, 1.0
    from pyproj import CRS

    crs = CRS.from_user_input(crs)
    if crs.is_geographic:
        return None, 1.0  # caller will estimate UTM from data
    try:
        factor = crs.axis_info[0].unit_conversion_factor or 1.0
    except Exception:
        factor = 1.0
    return crs, factor


def build_layers(
    result: VectorResult,
    fcfg: FeatureConfig,
    cfg: AppConfig,
    crs,
    model_desc: str,
    source_image: str,
) -> dict[str, object]:
    """Return {layer_name: GeoDataFrame} (polygons and/or centerlines) for one feature."""
    gpd = require("geopandas", "building vector layers")
    from shapely.geometry import LineString
    from shapely.ops import unary_union

    now = dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat()
    layers: dict[str, object] = {}
    base_name = fcfg.layer_name or result.name
    q = cfg.quality

    def to_work(gdf):
        if gdf.crs is None:
            return gdf, 1.0
        if gdf.crs.is_geographic:
            utm = gdf.estimate_utm_crs()
            return gdf.to_crs(utm), 1.0
        _, f = metric_context(gdf.crs)
        return gdf, f

    # ------------------------------------------------------------------ polygons
    if result.polygons:
        gdf = gpd.GeoDataFrame(result.poly_attrs, geometry=result.polygons, crs=crs)
        gdf, mpu = to_work(gdf)  # mpu = metres per CRS unit
        m2u = 1.0 / mpu  # metres -> CRS units
        geoms, confs = [], []
        for g, c in zip(gdf.geometry, gdf["confidence"]):
            g = polygonal_part(g) if q.fix_invalid else g
            if g is None:
                continue
            g = remove_small_holes(g, fcfg.morphology.fill_holes_max_m2 * m2u * m2u)
            if fcfg.regularize.enabled:
                parts = list(getattr(g, "geoms", [g]))
                parts = [regularize_building(p, fcfg.regularize.rectangularity_threshold,
                                             fcfg.regularize.orthogonalize, fcfg.regularize.angle_tolerance_deg,
                                             max(fcfg.simplify_tolerance_m, 0.3) * m2u) for p in parts]
                g = polygonal_part(unary_union(parts))
            elif fcfg.smooth:
                g = chaikin_smooth(g)
            if g is not None and fcfg.simplify_tolerance_m > 0 and not fcfg.regularize.enabled:
                g = polygonal_part(g.simplify(fcfg.simplify_tolerance_m * m2u, preserve_topology=True))
            if g is None or g.is_empty:
                continue
            if g.area * mpu * mpu < fcfg.min_area_m2:
                continue
            geoms.append(g)
            confs.append(float(c))
        if geoms and q.remove_duplicates:
            keep = remove_duplicates(geoms, confs, q.duplicate_iou)
            removed = len(geoms) - len(keep)
            if removed:
                log.info("%s: removed %d duplicate polygons", result.name, removed)
            geoms = [geoms[i] for i in keep]
            confs = [confs[i] for i in keep]
        work = gdf.crs
        out = gpd.GeoDataFrame({"confidence": np.round(confs, 4)}, geometry=geoms, crs=work)
        out["area_m2"] = np.round(out.geometry.area * mpu * mpu, 2)
        out["perimeter_m"] = np.round(out.geometry.length * mpu, 2)
        if result.name.startswith("road") or (fcfg.road is not None):
            out["est_width_m"] = np.round(2 * out["area_m2"] / out["perimeter_m"].clip(lower=1e-6), 2)
        if fcfg.canopy is not None:
            out["crown_diam_m"] = np.round(2 * np.sqrt(out["area_m2"] / np.pi), 2)
        out = _common_attrs(out, result.name, model_desc, now, source_image, q.low_confidence_review)
        if crs is not None and out.crs != crs:
            out = out.to_crs(crs)
        layers[base_name] = out

    # ------------------------------------------------------------------ centerlines
    if result.lines:
        rc = fcfg.road
        gl = gpd.GeoDataFrame(result.line_attrs, geometry=result.lines, crs=crs)
        gl, mpu = to_work(gl)
        m2u = 1.0 / mpu
        lines = [np.asarray(g.coords) for g in gl.geometry]
        snap = 0.05 * m2u
        connectors = []
        if rc.max_gap_m > 0:
            connectors = bridge_gaps(lines, rc.max_gap_m * m2u, rc.max_gap_angle_deg, snap)
            log.info("%s: bridged %d gaps in the centerline network", result.name, len(connectors))
        geoms = list(gl.geometry) + [LineString(c) for c in connectors]
        attrs = gl.drop(columns="geometry").to_dict("records")
        for c in connectors:
            attrs.append({"width_m": np.nan, "road_class": "connector", "connector": True})
        if fcfg.simplify_tolerance_m > 0:
            geoms = [g.simplify(fcfg.simplify_tolerance_m * m2u) for g in geoms]
        lg = gpd.GeoDataFrame(attrs, geometry=geoms, crs=gl.crs)
        lg = lg[(lg.geometry.length * mpu >= rc.min_centerline_length_m) | lg["connector"]].copy()
        lg["length_m"] = np.round(lg.geometry.length * mpu, 2)
        lg["confidence"] = np.nan
        stats = network_stats([np.asarray(g.coords) for g in lg.geometry], snap * 20)
        result.stats["network"] = stats
        lg = _common_attrs(lg, f"{result.name}_centerline", model_desc, now, source_image, None)
        if crs is not None and lg.crs != crs:
            lg = lg.to_crs(crs)
        layers[f"{base_name}_centerlines"] = lg
    return layers


def _common_attrs(gdf, feature_class, model_desc, now, source_image, review_thr):
    gdf = gdf.reset_index(drop=True)
    gdf.insert(0, "feature_id", np.arange(1, len(gdf) + 1, dtype=np.int64))
    gdf.insert(1, "feature_class", feature_class)
    gdf["extraction_model"] = model_desc
    gdf["processing_date"] = now
    gdf["source_image"] = Path(source_image).name
    if review_thr is not None and "confidence" in gdf:
        gdf["review_status"] = np.where(gdf["confidence"] < review_thr, "needs_review", "unreviewed")
    else:
        gdf["review_status"] = "unreviewed"
    return gdf


def layer_qa(name: str, gdf) -> dict:
    kind = "line" if len(gdf) and gdf.geometry.iloc[0].geom_type.endswith("LineString") else "polygon"
    rep = topology_report(list(gdf.geometry), kind)
    rep["layer"] = name
    if "area_m2" in gdf:
        rep["total_area_m2"] = float(gdf["area_m2"].sum())
    if "length_m" in gdf:
        rep["total_length_m"] = float(gdf["length_m"].sum())
    if "confidence" in gdf and gdf["confidence"].notna().any():
        rep["mean_confidence"] = float(gdf["confidence"].mean())
        rep["needs_review"] = int((gdf["review_status"] == "needs_review").sum())
    return rep
