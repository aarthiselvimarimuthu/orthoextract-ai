"""Generate the illustrative figures and preview outputs in examples/preview/.

Needs only NumPy, SciPy, scikit-image, OpenCV and Matplotlib (no GIS stack), so it
can run anywhere. It exercises the package's own raster-level modules:
tiling + blending, the spectral model, morphology, watershed instance separation,
skeleton centerlines, spur pruning, gap bridging and the metrics.

Vector previews here are traced with OpenCV contours purely for illustration. The
real pipeline (scripts/run_example.sh) uses rasterio.features.shapes + Shapely
cleaning and writes GPKG/SHP/GeoJSON/GeoParquet.

    python scripts/make_preview_figures.py [--out examples/preview]
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from orthoextract.evaluation.metrics import object_metrics, pixel_metrics  # noqa: E402
from orthoextract.models.spectral import CLASSES, spectral_probabilities  # noqa: E402
from orthoextract.postprocess.centerlines import (  # noqa: E402
    bridge_gaps,
    classify_width,
    extract_centerlines,
    network_stats,
    path_width,
)
from orthoextract.postprocess.instances import instance_stats, separate_instances  # noqa: E402
from orthoextract.postprocess.morphology import clean_mask  # noqa: E402
from orthoextract.raster.tiling import generate_tiles, merge_tiles_in_memory  # noqa: E402
from orthoextract.sample_data import CLASS_IDS, DEFAULT_EPSG, DEFAULT_ORIGIN, generate_scene  # noqa: E402

GSD = 0.25


def px_to_map(xy):
    x0, y0 = DEFAULT_ORIGIN
    return [[round(x0 + (x + 0.5) * GSD, 3), round(y0 - (y + 0.5) * GSD, 3)] for x, y in xy]


def contours_geojson(labels, n, probs, feature_class, model):
    import cv2

    stats = instance_stats(labels, probs, n)
    now = dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat()
    feats = []
    for lab in range(1, n + 1):
        m = (labels == lab).astype(np.uint8)
        cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cs:
            continue
        c = max(cs, key=cv2.contourArea)
        if len(c) < 3:
            continue
        ring = px_to_map(c[:, 0, :].astype(float))
        ring.append(ring[0])
        area = stats[lab]["pixels"] * GSD * GSD
        feats.append({"type": "Feature", "geometry": {"type": "Polygon", "coordinates": [ring]},
                      "properties": {"feature_id": len(feats) + 1, "feature_class": feature_class,
                                     "confidence": round(stats[lab]["confidence"], 3), "area_m2": round(area, 2),
                                     "perimeter_m": round(cv2.arcLength(c, True) * GSD, 2),
                                     "extraction_model": model, "processing_date": now,
                                     "review_status": "unreviewed"}})
    return {"type": "FeatureCollection", "name": feature_class,
            "crs": {"type": "name", "properties": {"name": f"urn:ogc:def:crs:EPSG::{DEFAULT_EPSG}"}},
            "features": feats}


def main(out: Path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap

    out.mkdir(parents=True, exist_ok=True)
    sc = generate_scene(1024, GSD, seed=7)
    rgb = sc.rgb.transpose(1, 2, 0)
    img = sc.rgb.astype(np.float32) / 255

    # ---------------------------------------------------------------- spectral model on overlapping tiles
    tiles = generate_tiles(1024, 1024, 512, 128)
    preds = {}
    for t in tiles:
        p = spectral_probabilities(img[:, t.row:t.row_end, t.col:t.col_end], GSD)
        preds[t.index] = np.stack([p[c] for c in CLASSES])
    P = dict(zip(CLASSES, merge_tiles_in_memory(preds, tiles, 1024, 1024, 128)))

    tree = clean_mask(P["tree_canopy"], 0.5, 1, 2, 32, 48)
    water = clean_mask(P["water"], 0.5, 2, 2, 80, 160, median_px=3)
    pool = clean_mask(P["swimming_pool"], 0.5, 1, 1, 0, 96)
    crowns, n_crowns = separate_instances(tree, 1.5 / GSD, 2.0, intensity=P["tree_canopy"])
    from scipy import ndimage

    wl, nw = ndimage.label(water)
    pl, npool = ndimage.label(pool)

    metrics = {
        "note": "Synthetic scene - verifies the pipeline mechanics, NOT accuracy on real orthophotos.",
        "tree_canopy_pixel": pixel_metrics(tree, sc.labels == CLASS_IDS["tree"]),
        "tree_crowns_object_iou50": object_metrics(crowns, sc.tree_instances, 0.5),
        "water_pixel": pixel_metrics(water, sc.labels == CLASS_IDS["water"]),
        "swimming_pool_pixel": pixel_metrics(pool, sc.labels == CLASS_IDS["swimming_pool"]),
        "canopy_coverage_pct": round(100 * tree.mean(), 2),
    }

    for lab, n, prob, name in [(crowns, n_crowns, P["tree_canopy"], "tree_canopy"),
                               (wl, nw, P["water"], "water"), (pl, npool, P["swimming_pool"], "swimming_pools")]:
        gj = contours_geojson(lab, n, prob, name, "spectral-baseline")
        (out / f"preview_{name}.geojson").write_text(json.dumps(gj))

    # ---------------------------------------------------------------- figure 1: before / after
    fig, axes = plt.subplots(1, 2, figsize=(14, 7))
    axes[0].imshow(rgb)
    axes[0].set_title("Input: synthetic orthophoto (0.25 m GSD)")
    axes[1].imshow(rgb)
    import cv2

    for lab, n, color in [(crowns, n_crowns, "#ffe119"), (wl, nw, "#42d4f4"), (pl, npool, "#f032e6")]:
        for k in range(1, n + 1):
            cs, _ = cv2.findContours((lab == k).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for c in cs:
                c = np.vstack([c[:, 0, :], c[:1, 0, :]])
                axes[1].plot(c[:, 0], c[:, 1], color=color, lw=1)
    axes[1].set_title(f"Spectral baseline: {n_crowns} tree crowns, {nw} water body, {npool} pool")
    for a in axes:
        a.set_axis_off()
    fig.tight_layout()
    fig.savefig(out / "01_before_after_spectral.png", dpi=110, bbox_inches="tight")
    plt.close(fig)

    # ---------------------------------------------------------------- figure 2: probability maps
    fig, axes = plt.subplots(1, 4, figsize=(18, 4.8))
    for a, name in zip(axes, ["vegetation", "tree_canopy", "water", "swimming_pool"]):
        im = a.imshow(P[name], vmin=0, vmax=1, cmap="viridis")
        a.set_title(f"P({name})")
        a.set_axis_off()
    fig.colorbar(im, ax=axes, fraction=0.015)
    fig.savefig(out / "02_probability_maps.png", dpi=90, bbox_inches="tight")
    plt.close(fig)

    # ---------------------------------------------------------------- figure 3: road post-processing on a simulated noisy prediction
    rng = np.random.default_rng(1)
    road_truth = sc.labels == CLASS_IDS["road"]
    prob = ndimage.gaussian_filter(road_truth.astype(np.float32), 3) * 0.85 + rng.normal(0, 0.12, road_truth.shape)
    prob = np.clip(prob, 0, 1)
    for _ in range(7):  # occlusions (tree shadows / cars) -> gaps
        r, c = rng.integers(60, 960, 2)
        near = np.argwhere(road_truth[r - 60:r + 60, c - 60:c + 60])
        if len(near):
            rr, cc = near[len(near) // 2] + [r - 60, c - 60]
            prob[rr - 14:rr + 14, cc - 14:cc + 14] *= 0.2
    for _ in range(25):  # false-positive blobs
        r, c = rng.integers(20, 1000, 2)
        prob[r - 4:r + 4, c - 4:c + 4] = 0.9
    raw = prob >= 0.45
    clean = clean_mask(prob, 0.45, open_px=2, close_px=6, fill_holes_px=400, min_pixels=400)
    paths, edt = extract_centerlines(clean, spur_length_px=8 / GSD)
    lines = [np.c_[p.pixels[:, 1], p.pixels[:, 0]] for p in paths if len(p.pixels) > 1]
    connectors = bridge_gaps(lines, max_gap=60, max_angle_deg=35, snap_tol=0.5)
    widths = [path_width(p, edt) * GSD for p in paths if len(p.pixels) > 1]
    classes = [classify_width(w, {"footpath": 3.0, "local_road": 7.0, "collector_road": 12.0}) for w in widths]
    metrics["road_demo"] = {
        "raw_pixel": pixel_metrics(raw, road_truth),
        "cleaned_pixel": pixel_metrics(clean, road_truth),
        "segments": len(lines), "bridged_gaps": len(connectors),
        "network_before_bridging": network_stats(lines, 3.0),
        "network_after_bridging": network_stats(lines + connectors, 3.0),
        "width_classes": {c: classes.count(c) for c in set(classes)},
    }
    fig, axes = plt.subplots(1, 3, figsize=(18, 6.3))
    axes[0].imshow(raw, cmap="gray")
    axes[0].set_title("Simulated noisy road prediction (thresholded)")
    axes[1].imshow(clean, cmap="gray")
    axes[1].set_title("After opening / closing / MMU")
    axes[2].imshow(rgb, alpha=0.6)
    cmap = {"footpath": "#f58231", "local_road": "#4363d8", "collector_road": "#e6194b"}
    for ln, cl in zip(lines, classes):
        axes[2].plot(ln[:, 0], ln[:, 1], color=cmap.get(cl, "k"), lw=2)
    for c in connectors:
        axes[2].plot(c[:, 0], c[:, 1], color="#00c000", lw=3, ls="--")
    axes[2].set_title("Centerlines by width class; green dashed = bridged gaps")
    for a in axes:
        a.set_axis_off()
    fig.tight_layout()
    fig.savefig(out / "03_road_postprocessing_demo.png", dpi=100, bbox_inches="tight")
    plt.close(fig)

    # ---------------------------------------------------------------- figure 4: building separation
    # simulate a semantic prediction: soft edges, and lower (but still > threshold)
    # confidence along party walls between houses - typical of real model output
    bi = sc.building_instances
    bprob = ndimage.gaussian_filter((bi > 0).astype(np.float32), 1.5)
    walls = (ndimage.maximum_filter(bi, 3) != ndimage.minimum_filter(np.where(bi > 0, bi, 10**6), 3)) & (bi > 0)
    walls &= ndimage.minimum_filter(np.where(bi > 0, 1, 0), 3) > 0  # interior walls only
    bprob[ndimage.binary_dilation(walls, iterations=2)] *= 0.6
    blurred = bprob > 0.5
    merged_lab, n_merged = ndimage.label(blurred)
    inst, n_inst = separate_instances(blurred, 1.0 / GSD, 1.0, intensity=bprob)
    metrics["building_separation_demo"] = {
        "true_buildings": int(sc.building_instances.max()),
        "connected_components": int(n_merged),
        "after_watershed": int(n_inst),
        "object_metrics_before": object_metrics(merged_lab, sc.building_instances, 0.5),
        "object_metrics_after": object_metrics(inst, sc.building_instances, 0.5),
    }
    r0, r1, c0, c1 = 360, 460, 440, 600
    cm = ListedColormap(np.vstack([[0, 0, 0, 1], plt.cm.tab20(np.linspace(0, 1, 20))]))
    fig, axes = plt.subplots(1, 3, figsize=(15, 3.8))
    axes[0].imshow(rgb[r0:r1, c0:c1])
    axes[0].set_title("Terrace of 3 houses")
    axes[1].imshow(merged_lab[r0:r1, c0:c1] % 20, cmap=cm, interpolation="nearest")
    axes[1].set_title("Simulated prediction: connected components")
    axes[2].imshow(inst[r0:r1, c0:c1] % 20, cmap=cm, interpolation="nearest")
    axes[2].set_title("Distance + confidence watershed")
    for a in axes:
        a.set_axis_off()
    fig.tight_layout()
    fig.savefig(out / "04_building_separation_demo.png", dpi=100, bbox_inches="tight")
    plt.close(fig)

    (out / "preview_metrics.json").write_text(json.dumps(metrics, indent=2, default=float))
    print(json.dumps({k: v for k, v in metrics.items() if k != "note"}, indent=1, default=float)[:3000])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="examples/preview")
    main(Path(ap.parse_args().out))
