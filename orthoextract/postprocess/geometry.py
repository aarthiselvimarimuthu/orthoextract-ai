"""Vector geometry cleaning, regularisation, de-duplication and topology checks (Shapely 2)."""

from __future__ import annotations

import math

import numpy as np

from ..exceptions import require
from ..logging_utils import get_logger

log = get_logger(__name__)


def _shapely():
    return require("shapely", "vector geometry processing")


# --------------------------------------------------------------------------- validity
def polygonal_part(geom):
    """make_valid() and keep only (Multi)Polygon parts; None if nothing remains."""
    shapely = _shapely()
    from shapely.geometry import MultiPolygon, Polygon

    if geom is None or geom.is_empty:
        return None
    if not geom.is_valid:
        geom = shapely.make_valid(geom)
    if isinstance(geom, (Polygon, MultiPolygon)):
        return geom
    polys = [g for g in getattr(geom, "geoms", []) if isinstance(g, (Polygon, MultiPolygon))]
    if not polys:
        return None
    return shapely.unary_union(polys)


def remove_small_holes(geom, min_hole_area: float):
    from shapely.geometry import MultiPolygon, Polygon

    if min_hole_area <= 0 or geom is None:
        return geom

    def fix(p: Polygon) -> Polygon:
        holes = [r for r in p.interiors if Polygon(r).area >= min_hole_area]
        return Polygon(p.exterior, holes)

    if isinstance(geom, Polygon):
        return fix(geom)
    if isinstance(geom, MultiPolygon):
        return MultiPolygon([fix(p) for p in geom.geoms])
    return geom


def chaikin_smooth(geom, iterations: int = 2):
    """Corner-cutting smoothing for natural features (canopy, water)."""
    from shapely.geometry import MultiPolygon, Polygon

    def ring(coords):
        pts = np.asarray(coords)[:-1]
        if len(pts) < 4:
            return np.asarray(coords)
        for _ in range(iterations):
            nxt = np.roll(pts, -1, axis=0)
            q = 0.75 * pts + 0.25 * nxt
            r = 0.25 * pts + 0.75 * nxt
            pts = np.empty((len(q) * 2, 2))
            pts[0::2], pts[1::2] = q, r
        return np.vstack([pts, pts[:1]])

    def poly(p):
        return Polygon(ring(p.exterior.coords), [ring(i.coords) for i in p.interiors])

    if isinstance(geom, Polygon):
        out = poly(geom)
    elif isinstance(geom, MultiPolygon):
        out = MultiPolygon([poly(p) for p in geom.geoms])
    else:
        return geom
    return out if out.is_valid else polygonal_part(out)


# --------------------------------------------------------------------------- building regularisation
def _dominant_angle(poly) -> float:
    """Orientation (radians) of the minimum rotated rectangle's long side."""
    mrr = poly.minimum_rotated_rectangle
    c = np.asarray(mrr.exterior.coords)
    edges = np.diff(c[:3], axis=0)
    lengths = np.hypot(edges[:, 0], edges[:, 1])
    e = edges[int(np.argmax(lengths))]
    return math.atan2(e[1], e[0])


def regularize_building(poly, rectangularity: float = 0.85, orthogonalize: bool = True,
                        angle_tol_deg: float = 15.0, simplify_tol: float = 0.5):
    """Make a building outline rectilinear.

    1. If the polygon fills >= ``rectangularity`` of its minimum rotated rectangle,
       return that rectangle.
    2. Otherwise (``orthogonalize``) rotate to the dominant orientation, simplify,
       snap near-axis-parallel edges to exact 0/90 degrees and rotate back.
    Falls back to the input if the result is invalid or changes the area by >20 %.
    """
    from shapely import affinity
    from shapely.geometry import Polygon

    if poly is None or poly.is_empty or poly.geom_type != "Polygon":
        return poly
    mrr = poly.minimum_rotated_rectangle
    if mrr.area > 0 and poly.area / mrr.area >= rectangularity:
        return mrr
    if not orthogonalize:
        return poly
    ang = math.degrees(_dominant_angle(poly))
    origin = poly.centroid
    rot = affinity.rotate(poly, -ang, origin=origin).simplify(simplify_tol, preserve_topology=True)
    if rot.geom_type != "Polygon":
        return poly
    pts = np.asarray(rot.exterior.coords)[:-1].copy()
    tol = math.tan(math.radians(angle_tol_deg))
    n = len(pts)
    for i in range(n):
        j = (i + 1) % n
        dx, dy = pts[j] - pts[i]
        if abs(dx) > 1e-9 and abs(dy / dx) <= tol:  # ~horizontal
            y = (pts[i, 1] + pts[j, 1]) / 2
            pts[i, 1] = pts[j, 1] = y
        elif abs(dy) > 1e-9 and abs(dx / dy) <= tol:  # ~vertical
            x = (pts[i, 0] + pts[j, 0]) / 2
            pts[i, 0] = pts[j, 0] = x
    cand = Polygon(pts)
    if not cand.is_valid or cand.is_empty:
        return poly
    out = affinity.rotate(cand, ang, origin=origin)
    if abs(out.area - poly.area) > 0.2 * poly.area:
        return poly
    return out


# --------------------------------------------------------------------------- duplicates & topology
def remove_duplicates(geoms: list, confidences: list[float], iou_threshold: float) -> list[int]:
    """Indices to keep: among pairs with IoU >= threshold the lower-confidence one is dropped."""
    from shapely.strtree import STRtree

    if len(geoms) < 2:
        return list(range(len(geoms)))
    tree = STRtree(geoms)
    left, right = tree.query(geoms, predicate="intersects")
    drop = set()
    for i, j in zip(left, right):
        if i >= j or i in drop or j in drop:
            continue
        a, b = geoms[i], geoms[j]
        inter = a.intersection(b).area
        if inter <= 0:
            continue
        iou = inter / a.union(b).area
        if iou >= iou_threshold:
            drop.add(i if confidences[i] < confidences[j] else j)
    return [k for k in range(len(geoms)) if k not in drop]


def topology_report(geoms: list, kind: str = "polygon", overlap_tol: float = 0.01) -> dict:
    """Validity and (for polygons) mutual-overlap statistics for a layer."""
    import shapely
    from shapely.strtree import STRtree

    report = {"features": len(geoms), "invalid": 0, "empty": 0, "overlapping_pairs": 0}
    if not geoms:
        return report
    arr = np.array(geoms, dtype=object)
    report["empty"] = int(np.sum(shapely.is_empty(arr)))
    valid = shapely.is_valid(arr)
    report["invalid"] = int(np.sum(~valid))
    if report["invalid"]:
        report["invalid_reasons"] = sorted({shapely.is_valid_reason(g) for g in arr[~valid]})[:10]
    if kind == "polygon" and len(geoms) > 1:
        tree = STRtree(geoms)
        left, right = tree.query(geoms, predicate="overlaps")
        n = 0
        for i, j in zip(left, right):
            if i < j and geoms[i].intersection(geoms[j]).area > overlap_tol:
                n += 1
        report["overlapping_pairs"] = n
    if kind == "line":
        report["zero_length"] = int(sum(1 for g in geoms if g.length == 0))
    return report
