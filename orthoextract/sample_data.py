"""Synthetic sample orthophoto with exact ground truth, for demos and tests.

The scene (default 1024 x 1024 px at 0.25 m = 256 m x 256 m, UTM zone 43N near
Bengaluru) contains a road grid with a footpath, rectangular and rotated
buildings with shadows, a terrace of touching houses, textured trees, lawns, bare
soil, a pond, a swimming pool and a parking lot.

It is *synthetic*: good for checking that the pipeline runs and that geometry,
georeferencing and attributes are right; NOT for judging model accuracy on real
imagery. Ground truth is written as vectors so ``orthoextract evaluate`` can be
demonstrated end to end.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

CLASS_IDS = {"background": 0, "building": 1, "road": 2, "tree": 3, "water": 4, "swimming_pool": 5, "parking": 6}
DEFAULT_ORIGIN = (776000.0, 1436000.0)  # UTM 43N (EPSG:32643), upper-left corner
DEFAULT_EPSG = 32643


@dataclass
class Scene:
    rgb: np.ndarray  # (3, H, W) uint8
    nir: np.ndarray  # (H, W) uint8
    labels: np.ndarray  # (H, W) uint8 class ids
    building_instances: np.ndarray  # (H, W) int32
    tree_instances: np.ndarray  # (H, W) int32
    buildings: list = field(default_factory=list)  # pixel polygons (N,2) x,y
    trees: list = field(default_factory=list)  # (cx, cy, r) px
    roads: list = field(default_factory=list)  # (polyline px (N,2) x,y, width_px)
    water: list = field(default_factory=list)  # polygons px
    pools: list = field(default_factory=list)
    gsd: float = 0.25


def _rect(cx, cy, w, h, angle_deg=0.0):
    a = math.radians(angle_deg)
    ca, sa = math.cos(a), math.sin(a)
    pts = np.array([[-w / 2, -h / 2], [w / 2, -h / 2], [w / 2, h / 2], [-w / 2, h / 2]])
    rot = pts @ np.array([[ca, sa], [-sa, ca]])
    return rot + [cx, cy]


def generate_scene(size: int = 1024, gsd: float = 0.25, seed: int = 7) -> Scene:
    import cv2

    rng = np.random.default_rng(seed)
    H = W = size
    m = 1.0 / gsd  # px per metre
    img = np.zeros((H, W, 3), np.float32)
    nir = np.zeros((H, W), np.float32)
    labels = np.zeros((H, W), np.uint8)
    b_inst = np.zeros((H, W), np.int32)
    t_inst = np.zeros((H, W), np.int32)
    scene = Scene(None, None, labels, b_inst, t_inst, gsd=gsd)

    def noise(scale, sigma):
        n = rng.normal(0, 1, (H // scale + 2, W // scale + 2)).astype(np.float32)
        n = cv2.resize(n, (W + scale, H + scale), interpolation=cv2.INTER_CUBIC)[:H, :W]
        return n * sigma

    # ---------------------------------------------------------------- ground: lawn + bare soil
    lawn = np.array([0.36, 0.52, 0.24])
    soil = np.array([0.55, 0.47, 0.36])
    soil_mask = (noise(64, 1.0) > 0.9).astype(np.float32)
    soil_mask = cv2.GaussianBlur(soil_mask, (0, 0), 6)
    img[:] = lawn * (1 - soil_mask[..., None]) + soil * soil_mask[..., None]
    img += noise(8, 0.015)[..., None]
    nir[:] = 0.55 * (1 - soil_mask) + 0.35 * soil_mask

    def paint(mask, color, nir_val, label=None, tex=0.0):
        sel = mask.astype(bool)
        img[sel] = color + (rng.normal(0, tex, (int(sel.sum()), 3)) if tex else 0)
        nir[sel] = nir_val
        if label is not None:
            labels[sel] = label

    # ---------------------------------------------------------------- roads
    road_specs = [
        (np.array([[0, 0.30 * H], [W, 0.30 * H]]), 8.0),
        (np.array([[0, 0.72 * H], [W, 0.70 * H]]), 7.0),
        (np.array([[0.35 * W, 0], [0.35 * W, H]]), 7.0),
        (np.array([[0.78 * W, 0.30 * H], [0.80 * W, H]]), 6.0),
        (np.array([[0.35 * W, 0.50 * H], [0.60 * W, 0.50 * H], [0.62 * W, 0.70 * H]]), 2.5),  # footpath
    ]
    for line, width_m in road_specs:
        wpx = int(round(width_m * m))
        mask = np.zeros((H, W), np.uint8)
        cv2.polylines(mask, [np.round(line).astype(np.int32)], False, 1, wpx)
        color = np.array([0.40, 0.40, 0.42]) if width_m > 3 else np.array([0.62, 0.58, 0.52])
        paint(mask, color, 0.30, CLASS_IDS["road"], tex=0.02)
        scene.roads.append((line, wpx))
        if width_m > 5:  # dashed centre marking
            dash = np.zeros((H, W), np.uint8)
            pts = np.round(line).astype(np.int32)
            for a, b in zip(pts[:-1], pts[1:]):
                n = int(np.hypot(*(b - a)) // (6 * m))
                for k in range(0, n, 2):
                    p0 = a + (b - a) * k / n
                    p1 = a + (b - a) * (k + 1) / n
                    cv2.line(dash, tuple(np.round(p0).astype(int)), tuple(np.round(p1).astype(int)), 1, max(1, int(0.15 * m)))
            img[dash.astype(bool)] = [0.9, 0.9, 0.88]

    # ---------------------------------------------------------------- parking lot
    pk = np.zeros((H, W), np.uint8)
    pk_poly = _rect(0.18 * W, 0.86 * H, 28 * m, 18 * m)
    cv2.fillPoly(pk, [np.round(pk_poly).astype(np.int32)], 1)
    paint(pk, np.array([0.45, 0.45, 0.46]), 0.3, CLASS_IDS["parking"], tex=0.02)
    for k in range(9):
        x = int(0.18 * W - 13 * m + k * 3 * m)
        cv2.line(img, (x, int(0.86 * H - 8 * m)), (x, int(0.86 * H - 3 * m)), (0.92, 0.92, 0.9), 1)

    # ---------------------------------------------------------------- water + pool
    pond = cv2.ellipse2Poly((int(0.88 * W), int(0.12 * H)), (int(14 * m), int(9 * m)), 20, 0, 360, 5)
    wm = np.zeros((H, W), np.uint8)
    cv2.fillPoly(wm, [pond], 1)
    paint(wm, np.array([0.16, 0.26, 0.30]), 0.05, CLASS_IDS["water"], tex=0.008)
    scene.water.append(pond.astype(float))
    pool = _rect(0.62 * W, 0.85 * H, 10 * m, 5 * m, 0)
    pm = np.zeros((H, W), np.uint8)
    cv2.fillPoly(pm, [np.round(pool).astype(np.int32)], 1)
    paint(pm, np.array([0.30, 0.72, 0.85]), 0.08, CLASS_IDS["swimming_pool"], tex=0.01)
    scene.pools.append(pool)

    # ---------------------------------------------------------------- buildings (+ shadows)
    roofs = [np.array(c) for c in ([0.70, 0.38, 0.30], [0.62, 0.62, 0.60], [0.80, 0.78, 0.74],
                                   [0.45, 0.52, 0.60], [0.55, 0.30, 0.25])]
    specs = [
        (0.12, 0.12, 14, 10, 0), (0.22, 0.14, 10, 12, 0), (0.12, 0.47, 16, 11, 0), (0.24, 0.55, 9, 9, 15),
        (0.50, 0.13, 20, 12, 0), (0.62, 0.20, 10, 8, -10), (0.50, 0.85, 13, 9, 0), (0.92, 0.50, 12, 18, 5),
        (0.10, 0.62, 8, 6, 0),
    ]
    # terrace of three touching houses
    for k in range(3):
        specs.append((0.47 + k * 0.03, 0.40, 7.68, 11, 0))
    bid = 0
    for cx, cy, w_m, h_m, ang in specs:
        poly = _rect(cx * W, cy * H, w_m * m, h_m * m, ang)
        sh = np.zeros((H, W), np.uint8)
        cv2.fillPoly(sh, [np.round(poly + [1.2 * m, 1.6 * m]).astype(np.int32)], 1)
        free = sh.astype(bool) & (labels != CLASS_IDS["building"])
        img[free] *= 0.45
        nir[free] *= 0.45
        bm = np.zeros((H, W), np.uint8)
        cv2.fillPoly(bm, [np.round(poly).astype(np.int32)], 1)
        bid += 1
        color = roofs[rng.integers(len(roofs))]
        paint(bm, color, 0.25, CLASS_IDS["building"], tex=0.015)
        b_inst[bm.astype(bool)] = bid
        # roof ridge line for realism
        c = poly.mean(axis=0)
        cv2.line(img, tuple(np.round(c - [w_m * m * 0.35 * math.cos(math.radians(ang)), w_m * m * 0.35 * math.sin(math.radians(ang))]).astype(int)),
                 tuple(np.round(c + [w_m * m * 0.35 * math.cos(math.radians(ang)), w_m * m * 0.35 * math.sin(math.radians(ang))]).astype(int)),
                 tuple(float(v) for v in color * 0.8), 1)
        scene.buildings.append(poly)

    # ---------------------------------------------------------------- trees (+ shadows)
    tid = 0
    attempts = 0
    clump_noise = noise(3, 1.0)
    while len(scene.trees) < 45 and attempts < 2000:
        attempts += 1
        r = rng.uniform(2.0, 4.5) * m
        cx, cy = rng.uniform(r, W - r), rng.uniform(r, H - r)
        y0, y1, x0, x1 = int(cy - r - 2), int(cy + r + 2), int(cx - r - 2), int(cx + r + 2)
        if np.any(np.isin(labels[max(y0, 0):y1, max(x0, 0):x1], [1, 2, 4, 5, 6])):
            continue
        yy, xx = np.ogrid[:H, :W]
        sh = ((xx - cx - 0.8 * r) ** 2 + (yy - cy - 0.9 * r) ** 2) <= r * r
        free = sh & (labels == 0)
        img[free] *= 0.55
        nir[free] *= 0.6
        crown = ((xx - cx) ** 2 + (yy - cy) ** 2) <= r * r
        sel = crown & (labels != CLASS_IDS["tree"])
        n = int(sel.sum())
        # leaf clumps + self-shadowing: sun-lit NW side brighter, clumpy texture
        clumps = clump_noise[sel]
        rows, cols = np.nonzero(sel)
        side = (-(cols - cx) * 0.6 - (rows - cy) * 0.8) / r
        gain = np.clip(0.85 + 0.35 * clumps + 0.2 * side, 0.35, 1.5)
        base = np.array([0.20, 0.34, 0.13])
        img[sel] = np.clip(base[None, :] * gain[:, None], 0, 1)
        nir[sel] = np.clip(0.7 * gain, 0, 1)
        labels[sel] = CLASS_IDS["tree"]
        tid += 1
        t_inst[sel] = tid
        scene.trees.append((cx, cy, r))

    img = cv2.GaussianBlur(img, (0, 0), 0.6)
    scene.rgb = (np.clip(img, 0, 1) * 255 + 0.5).astype(np.uint8).transpose(2, 0, 1)
    scene.nir = (np.clip(nir, 0, 1) * 255 + 0.5).astype(np.uint8)
    return scene


def write_sample(out_dir: str | Path, size: int = 1024, gsd: float = 0.25, seed: int = 7,
                 with_nir: bool = False, epsg: int = DEFAULT_EPSG, origin=DEFAULT_ORIGIN) -> dict:
    """Write sample_orthophoto.tif + sample_truth.gpkg (+ label raster). Returns paths."""
    import geopandas as gpd
    import rasterio
    from rasterio.transform import from_origin
    from shapely.geometry import LineString, Point, Polygon

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    sc = generate_scene(size, gsd, seed)
    tf = from_origin(origin[0], origin[1], gsd, gsd)
    crs = f"EPSG:{epsg}"
    bands = [*sc.rgb] + ([sc.nir] if with_nir else [])
    img_path = out / "sample_orthophoto.tif"
    with rasterio.open(img_path, "w", driver="GTiff", width=size, height=size, count=len(bands), dtype="uint8",
                       crs=crs, transform=tf, tiled=True, blockxsize=256, blockysize=256, compress="deflate",
                       photometric="RGB" if not with_nir else None) as dst:
        for i, b in enumerate(bands, 1):
            dst.write(b, i)
        dst.descriptions = tuple(["red", "green", "blue"] + (["nir"] if with_nir else []))
    lab_path = out / "sample_labels.tif"
    with rasterio.open(lab_path, "w", driver="GTiff", width=size, height=size, count=1, dtype="uint8",
                       crs=crs, transform=tf, compress="deflate") as dst:
        dst.write(sc.labels, 1)

    def px2map(pts):
        pts = np.asarray(pts, float)
        return [tf * (x, y) for x, y in pts]

    truth = out / "sample_truth.gpkg"
    if truth.exists():
        truth.unlink()
    b = gpd.GeoDataFrame({"class": ["building"] * len(sc.buildings)},
                         geometry=[Polygon(px2map(p)) for p in sc.buildings], crs=crs)
    b.to_file(truth, layer="buildings", driver="GPKG")
    r = gpd.GeoDataFrame({"class": ["road"] * len(sc.roads), "width_m": [w * gsd for _, w in sc.roads]},
                         geometry=[LineString(px2map(l)) for l, _ in sc.roads], crs=crs)
    r.to_file(truth, layer="road_centerlines", driver="GPKG")
    r_poly = r.copy()
    r_poly["geometry"] = [g.buffer(w / 2, cap_style="flat") for g, w in zip(r.geometry, r["width_m"])]
    r_poly.to_file(truth, layer="roads", driver="GPKG")
    t = gpd.GeoDataFrame({"class": ["tree"] * len(sc.trees)},
                         geometry=[Point(tf * (cx, cy)).buffer(rad * gsd) for cx, cy, rad in sc.trees], crs=crs)
    t.to_file(truth, layer="tree_canopy", driver="GPKG")
    w = gpd.GeoDataFrame({"class": ["water"] * len(sc.water)}, geometry=[Polygon(px2map(p)) for p in sc.water], crs=crs)
    w.to_file(truth, layer="water", driver="GPKG")
    p = gpd.GeoDataFrame({"class": ["swimming_pool"] * len(sc.pools)},
                         geometry=[Polygon(px2map(q)) for q in sc.pools], crs=crs)
    p.to_file(truth, layer="swimming_pools", driver="GPKG")
    # single training-label layer (polygons with a `class` field) for make-training-tiles
    train = gpd.GeoDataFrame(
        {"class": list(r_poly["class"]) + list(b["class"]) + list(t["class"]) + list(w["class"]) + list(p["class"])},
        geometry=list(r_poly.geometry) + list(b.geometry) + list(t.geometry) + list(w.geometry) + list(p.geometry),
        crs=crs,
    )
    train.to_file(truth, layer="training_labels", driver="GPKG")
    info = {"image": str(img_path), "labels": str(lab_path), "truth": str(truth), "crs": crs, "gsd": gsd,
            "classes": CLASS_IDS}
    (out / "sample_info.json").write_text(json.dumps(info, indent=2))
    return info
