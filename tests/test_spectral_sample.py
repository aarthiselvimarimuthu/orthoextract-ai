"""Regression test: spectral baseline on the synthetic scene (no GIS libraries needed).

These thresholds only guard against regressions on *synthetic* data; they are not
accuracy claims for real orthophotos.
"""

import numpy as np
import pytest

pytest.importorskip("cv2")

from orthoextract.evaluation.metrics import pixel_metrics  # noqa: E402
from orthoextract.models.spectral import spectral_probabilities  # noqa: E402
from orthoextract.postprocess.morphology import clean_mask  # noqa: E402
from orthoextract.raster.tiling import generate_tiles, merge_tiles_in_memory  # noqa: E402
from orthoextract.sample_data import CLASS_IDS, generate_scene  # noqa: E402


@pytest.fixture(scope="module")
def scene_probs():
    sc = generate_scene(size=768, seed=3)
    img = sc.rgb.astype(np.float32) / 255
    tiles = generate_tiles(768, 768, 384, 96)
    names = ["tree_canopy", "water", "swimming_pool"]
    preds = {}
    for t in tiles:
        p = spectral_probabilities(img[:, t.row:t.row_end, t.col:t.col_end], sc.gsd)
        preds[t.index] = np.stack([p[n] for n in names])
    merged = merge_tiles_in_memory(preds, tiles, 768, 768, 96)
    return sc, dict(zip(names, merged))


@pytest.mark.parametrize("name,cls,min_iou", [("tree_canopy", "tree", 0.6), ("water", "water", 0.8),
                                              ("swimming_pool", "swimming_pool", 0.8)])
def test_spectral_iou_on_synthetic(scene_probs, name, cls, min_iou):
    sc, probs = scene_probs
    mask = clean_mask(probs[name], 0.5, open_px=1, close_px=2, fill_holes_px=32, min_pixels=48)
    m = pixel_metrics(mask, sc.labels == CLASS_IDS[cls])
    assert m["iou"] >= min_iou, m
