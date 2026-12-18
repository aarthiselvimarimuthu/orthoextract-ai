"""Raster probability map -> clean, attributed vector features (chunked, georeferenced).

For each feature class the probability GeoTIFF is processed in square chunks
(``runtime.chunk_size``) with a halo so that morphology, watershed and skeletons
behave identically at chunk borders. Polygons are created with
``rasterio.features.shapes`` using each chunk's affine transform, so output
coordinates are exactly in the orthophoto's CRS. Objects cut by a chunk border are
re-joined afterwards (only pieces from *different* chunks that share an edge are
merged, so separated neighbouring buildings stay separate).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..config import FeatureConfig
from ..logging_utils import get_logger
from ..postprocess.centerlines import classify_width, extract_centerlines, path_width
from ..postprocess.instances import instance_stats, label_components, separate_instances
from ..postprocess.morphology import clean_mask

log = get_logger(__name__)


@dataclass
class VectorResult:
    name: str
    polygons: list = field(default_factory=list)  # shapely geometries
    poly_attrs: list = field(default_factory=list)  # dicts
    lines: list = field(default_factory=list)
    line_attrs: list = field(default_factory=list)
    stats: dict = field(default_factory=dict)


def _px(meters: float, gsd: float) -> int:
    return int(round(meters / gsd)) if meters > 0 else 0


def _px2(m2: float, gsd: float) -> int:
    return int(math.ceil(m2 / (gsd * gsd))) if m2 > 0 else 0


def _read(ds, r0, r1, c0, c1):
    from rasterio.windows import Window

    return ds.read(1, window=Window(c0, r0, c1 - c0, r1 - r0)).astype(np.float32) / 255.0


def vectorize_feature(
    name: str,
    fcfg: FeatureConfig,
    prob_path: str | Path,
    gsd_m: float,
    chunk_size: int = 4096,
    subtract: list[tuple[str, float]] | None = None,
) -> VectorResult:
    """Convert one feature's probability raster into polygons (and centerlines)."""
    import rasterio
    from rasterio.features import shapes
    from rasterio.windows import Window
    from rasterio.windows import transform as win_transform
    from shapely.geometry import box, shape
    from shapely.ops import unary_union

    res = VectorResult(name)
    m = fcfg.morphology
    open_px, close_px = _px(m.open_radius_m, gsd_m), _px(m.close_radius_m, gsd_m)
    hole_px = _px2(m.fill_holes_max_m2, gsd_m)  # MMU is applied after chunk re-joining
    median_px = _px(m.median_filter_m, gsd_m)
    want_lines = fcfg.geometry == "line" or (fcfg.road is not None and fcfg.road.centerlines)
    want_polys = fcfg.geometry == "polygon"

    sep_px = 0.0
    if fcfg.instances.method == "watershed":
        sep_px = fcfg.instances.min_separation_m / gsd_m
    crowns = fcfg.canopy is not None and fcfg.canopy.individual_crowns
    if crowns:
        sep_px = fcfg.canopy.min_crown_radius_m / gsd_m

    with rasterio.open(prob_path) as ds:
        H, W = ds.height, ds.width
        transform = ds.transform
        others = [(rasterio.open(p), thr) for p, thr in (subtract or [])]
        halo = int(max(open_px, close_px) * 2 + max(sep_px, 0) * 4 + 16)
        if want_lines and fcfg.road:
            halo = max(halo, _px(fcfg.road.spur_length_m, gsd_m) + 16)
        pieces = []  # (geom, label_stats, chunk_id, touches_border)
        tol = abs(transform.a) * 0.01
        positive_pixels = 0
        try:
            chunk_id = 0
            for r0 in range(0, H, chunk_size):
                for c0 in range(0, W, chunk_size):
                    r1, c1 = min(r0 + chunk_size, H), min(c0 + chunk_size, W)
                    hr0, hc0 = max(r0 - halo, 0), max(c0 - halo, 0)
                    hr1, hc1 = min(r1 + halo, H), min(c1 + halo, W)
                    prob = _read(ds, hr0, hr1, hc0, hc1)
                    for ods, thr in others:
                        prob[_read(ods, hr0, hr1, hc0, hc1) >= thr] = 0.0
                    if prob.max() < fcfg.threshold:
                        chunk_id += 1
                        continue
                    mask = clean_mask(prob, fcfg.threshold, open_px, close_px, hole_px, 0, median_px)
                    core = (slice(r0 - hr0, r1 - hr0), slice(c0 - hc0, c1 - hc0))
                    core_tf = win_transform(Window(c0, r0, c1 - c0, r1 - r0), transform)
                    positive_pixels += int(mask[core].sum())

                    if want_polys:
                        if sep_px > 0:
                            smooth = fcfg.instances.smoothing_px
                            if crowns:
                                smooth = max(smooth, (fcfg.canopy.smoothing_m / gsd_m))
                            # the probability surface helps split objects along low-confidence walls
                            labels, _ = separate_instances(mask, sep_px, smooth, intensity=prob)
                        else:
                            labels, _ = label_components(mask)
                        lab_core = labels[core]
                        ids = np.unique(lab_core)
                        ids = ids[ids > 0]
                        if len(ids):
                            # relabel core sequentially for stats
                            lut = np.zeros(int(lab_core.max()) + 1, np.int32)
                            lut[ids] = np.arange(1, len(ids) + 1)
                            lab_core = lut[lab_core]
                            st = instance_stats(lab_core, prob[core], len(ids))
                            core_box = box(*rasterio.windows.bounds(Window(c0, r0, c1 - c0, r1 - r0), transform))
                            inner_edges = _inner_edges(core_box, r0, c0, r1, c1, H, W)
                            groups: dict[int, list] = {}
                            for geom, val in shapes(lab_core, mask=lab_core > 0, connectivity=4, transform=core_tf):
                                groups.setdefault(int(val), []).append(shape(geom))
                            for val, parts in groups.items():
                                g = parts[0] if len(parts) == 1 else unary_union(parts)
                                touches = any(g.distance(e) <= tol for e in inner_edges)
                                pieces.append((g, st[val], chunk_id, touches))

                    if want_lines:
                        _centerlines_for_chunk(mask, core, hr0, hc0, transform, gsd_m, fcfg, res,
                                               box(*rasterio.windows.bounds(Window(c0, r0, c1 - c0, r1 - r0), transform)))
                    chunk_id += 1
        finally:
            for ods, _ in others:
                ods.close()

    res.stats["positive_area_m2"] = positive_pixels * gsd_m * gsd_m
    if want_polys:
        merged = _merge_border_pieces(pieces)
        for g, st in merged:
            res.polygons.append(g)
            res.poly_attrs.append({"confidence": round(st["confidence"], 4), "_pixels": st["pixels"]})
    return res


def _inner_edges(core_box, r0, c0, r1, c1, H, W):
    """Chunk edges that are internal to the raster (where objects may be cut)."""
    from shapely.geometry import LineString

    minx, miny, maxx, maxy = core_box.bounds
    edges = []
    if r0 > 0:
        edges.append(LineString([(minx, maxy), (maxx, maxy)]))
    if r1 < H:
        edges.append(LineString([(minx, miny), (maxx, miny)]))
    if c0 > 0:
        edges.append(LineString([(minx, miny), (minx, maxy)]))
    if c1 < W:
        edges.append(LineString([(maxx, miny), (maxx, maxy)]))
    return edges


def _merge_border_pieces(pieces):
    """Union pieces from different chunks that share an edge; keep others as-is."""
    from shapely.ops import unary_union
    from shapely.strtree import STRtree

    out = [(g, st) for g, st, _, touch in pieces if not touch]
    border = [(g, st, cid) for g, st, cid, touch in pieces if touch]
    if not border:
        return out
    geoms = [b[0] for b in border]
    parent = list(range(len(border)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    tree = STRtree(geoms)
    left, right = tree.query(geoms, predicate="intersects")
    for i, j in zip(left, right):
        if i < j and border[i][2] != border[j][2]:
            inter = geoms[i].intersection(geoms[j])
            if inter.length > 0 or inter.area > 0:
                a, b = find(i), find(j)
                if a != b:
                    parent[a] = b
    groups: dict[int, list[int]] = {}
    for i in range(len(border)):
        groups.setdefault(find(i), []).append(i)
    for members in groups.values():
        if len(members) == 1:
            g, st, _ = border[members[0]]
            out.append((g, st))
            continue
        g = unary_union([geoms[k] for k in members])
        px = sum(border[k][1]["pixels"] for k in members)
        conf = sum(border[k][1]["confidence"] * border[k][1]["pixels"] for k in members) / max(px, 1)
        out.append((g, {"confidence": conf, "pixels": px}))
    return out


def _centerlines_for_chunk(mask, core, hr0, hc0, transform, gsd_m, fcfg, res: VectorResult, core_box):
    from shapely.geometry import LineString

    rc = fcfg.road
    paths, edt = extract_centerlines(mask, rc.spur_length_m / gsd_m)
    for p in paths:
        if len(p.pixels) < 2:
            continue
        rows = p.pixels[:, 0] + hr0 + 0.5
        cols = p.pixels[:, 1] + hc0 + 0.5
        xs = transform.a * cols + transform.b * rows + transform.c
        ys = transform.d * cols + transform.e * rows + transform.f
        line = LineString(np.column_stack([xs, ys]))
        clipped = line.intersection(core_box)
        if clipped.is_empty:
            continue
        width_m = path_width(p, edt) * gsd_m
        for part in getattr(clipped, "geoms", [clipped]):
            if part.geom_type == "LineString" and part.length > 0:
                res.lines.append(part)
                res.line_attrs.append({"width_m": round(width_m, 2),
                                       "road_class": classify_width(width_m, rc.width_classes),
                                       "connector": False})
