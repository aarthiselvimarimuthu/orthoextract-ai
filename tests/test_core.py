"""Unit tests for dependency-light core modules (NumPy / SciPy / scikit-image only)."""

import numpy as np
import pytest

from orthoextract.evaluation.metrics import object_metrics, pixel_metrics
from orthoextract.postprocess.centerlines import (
    bridge_gaps,
    classify_width,
    extract_centerlines,
    network_stats,
    path_width,
)
from orthoextract.postprocess.instances import separate_instances
from orthoextract.postprocess.morphology import clean_mask, fill_small_holes, remove_small_components
from orthoextract.raster.tiling import blend_window, generate_tiles, merge_tiles_in_memory


# ----------------------------------------------------------------------------- tiling
@pytest.mark.parametrize("h,w", [(1000, 1300), (512, 512), (300, 200), (513, 2048)])
def test_tiles_cover_image(h, w):
    tiles = generate_tiles(h, w, 512, 128)
    cover = np.zeros((h, w), int)
    for t in tiles:
        r0, r1, c0, c1 = t.clipped(h, w)
        cover[r0:r1, c0:c1] += 1
    assert cover.min() >= 1
    if h >= 512 and w >= 512:  # tiles stay inside the image
        assert all(t.row >= 0 and t.col >= 0 and t.row_end <= h and t.col_end <= w for t in tiles)


def test_overlap_validation():
    with pytest.raises(ValueError):
        generate_tiles(100, 100, 64, 32)


def test_blend_window_positive_and_peaked():
    w = blend_window(256, 64)
    assert w.min() > 0 and np.isclose(w.max(), 1.0)
    assert w[128, 128] > w[0, 0]


def test_merge_reconstructs_smooth_field_without_seams():
    h, w = 700, 900
    yy, xx = np.mgrid[:h, :w]
    field = (np.sin(xx / 50.0) * np.cos(yy / 70.0)).astype(np.float32)[None]
    tiles = generate_tiles(h, w, 256, 64)
    preds = {t.index: field[:, t.row:t.row_end, t.col:t.col_end] for t in tiles}
    merged = merge_tiles_in_memory(preds, tiles, h, w, 64)
    assert np.allclose(merged, field, atol=1e-5)


# ----------------------------------------------------------------------------- morphology
def test_clean_mask_removes_speckle_and_fills_holes():
    prob = np.zeros((100, 100), np.float32)
    prob[20:60, 20:60] = 0.9
    prob[38:41, 38:41] = 0.1  # hole
    prob[80, 80] = 0.9  # speckle
    m = clean_mask(prob, 0.5, open_px=1, fill_holes_px=20, min_pixels=10)
    assert m[39, 39] and not m[80, 80]


def test_remove_small_and_fill_holes():
    m = np.zeros((50, 50), bool)
    m[5:8, 5:8] = True
    m[20:40, 20:40] = True
    m[29, 29] = False
    out = remove_small_components(m, 20)
    assert not out[6, 6] and out[25, 25]
    assert fill_small_holes(out, 4)[29, 29]


# ----------------------------------------------------------------------------- instances
def test_watershed_separates_terraced_houses():
    m = np.zeros((80, 140), bool)
    m[20:60, 10:45] = True
    m[20:60, 45:80] = True
    m[20:60, 80:115] = True
    # pinch the joints so there is a neck (typical of predicted masks)
    m[20:26, 43:47] = m[54:60, 43:47] = False
    m[20:26, 78:82] = m[54:60, 78:82] = False
    labels, n = separate_instances(m, min_separation_px=2.0, smoothing_px=1.0)
    assert n == 3
    assert (labels > 0).sum() == m.sum()


def test_watershed_keeps_single_object():
    m = np.zeros((60, 60), bool)
    m[10:50, 10:50] = True
    _, n = separate_instances(m, 3.0)
    assert n == 1


# ----------------------------------------------------------------------------- centerlines
def _cross(width=9):
    m = np.zeros((201, 201), bool)
    m[100 - width // 2:100 + width // 2 + 1, 10:191] = True
    m[10:191, 100 - width // 2:100 + width // 2 + 1] = True
    return m


def test_centerline_of_cross_has_four_arms():
    paths, edt = extract_centerlines(_cross(), spur_length_px=8)
    long_paths = [p for p in paths if p.length > 50]
    assert len(long_paths) == 4
    widths = [path_width(p, edt) for p in long_paths]
    assert all(7 <= w <= 11 for w in widths)


def test_spur_pruning_removes_hairs():
    m = _cross()
    m[90:96, 140:142] = True  # small bump -> skeleton spur
    paths, _ = extract_centerlines(m, spur_length_px=12)
    assert all(p.length > 12 or not (p.start_is_end or p.end_is_end) for p in paths)


def test_gap_bridging_connects_collinear_segments():
    a = np.array([[0.0, 0.0], [50.0, 0.0]])
    b = np.array([[58.0, 0.5], [120.0, 0.0]])
    c = np.array([[0.0, 40.0], [0.0, 90.0]])  # unrelated, wrong direction
    conns = bridge_gaps([a, b, c], max_gap=15, max_angle_deg=30, snap_tol=0.01)
    assert len(conns) == 1
    assert np.allclose(conns[0][0], [50, 0]) and np.allclose(conns[0][1], [58, 0.5])
    stats = network_stats([a, b, c] + conns, tol=0.5)
    assert stats["components"] == 2


def test_gap_bridging_respects_angle():
    a = np.array([[0.0, 0.0], [50.0, 0.0]])
    b = np.array([[60.0, 10.0], [60.0, 60.0]])  # offset 45 deg from both ends
    assert bridge_gaps([a, b], max_gap=15, max_angle_deg=20, snap_tol=0.01) == []


def test_width_classes():
    classes = {"footpath": 3.0, "local_road": 7.0, "major_road": 1e9}
    assert classify_width(2.0, classes) == "footpath"
    assert classify_width(6.5, classes) == "local_road"
    assert classify_width(20, classes) == "major_road"


# ----------------------------------------------------------------------------- metrics
def test_pixel_metrics():
    t = np.zeros((10, 10), bool)
    t[:5] = True
    p = np.zeros((10, 10), bool)
    p[:4] = True
    p[9, 9] = True
    m = pixel_metrics(p, t)
    assert m["tp"] == 40 and m["fp"] == 1 and m["fn"] == 10
    assert np.isclose(m["iou"], 40 / 51)


def test_object_metrics_one_to_one():
    t = np.zeros((20, 40), int)
    t[2:10, 2:10] = 1
    t[2:10, 20:30] = 2
    p = np.zeros_like(t)
    p[2:10, 3:10] = 5  # good match
    p[15:18, 15:18] = 7  # false positive
    m = object_metrics(p, t, 0.5)
    assert (m["tp"], m["fp"], m["fn"]) == (1, 1, 1)
