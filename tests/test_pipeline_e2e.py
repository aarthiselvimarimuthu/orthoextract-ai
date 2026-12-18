"""End-to-end test on the synthetic orthophoto (needs the GIS stack: rasterio, geopandas, shapely, pyogrio)."""

import json

import numpy as np
import pytest

rasterio = pytest.importorskip("rasterio")
gpd = pytest.importorskip("geopandas")
pytest.importorskip("pyogrio")

from orthoextract.config import load_config  # noqa: E402
from orthoextract.pipeline import run_pipeline  # noqa: E402
from orthoextract.sample_data import write_sample  # noqa: E402


@pytest.fixture(scope="module")
def sample(tmp_path_factory):
    d = tmp_path_factory.mktemp("sample")
    return write_sample(d, size=768, seed=5)


@pytest.fixture(scope="module")
def result(sample, tmp_path_factory):
    out = tmp_path_factory.mktemp("out")
    cfg = load_config(None, [
        "models.spectral.backend=spectral",
        "features.tree_canopy={model: spectral, source: tree_canopy, threshold: 0.5, min_area_m2: 3, smooth: true,"
        " canopy: {individual_crowns: true}, morphology: {open_radius_m: 0.3, close_radius_m: 0.5}}",
        "features.water={model: spectral, source: water, min_area_m2: 10}",
        "features.swimming_pools={model: spectral, source: swimming_pool, min_area_m2: 6, regularize: {enabled: true}}",
        "output.formats=[gpkg, geojson, shp, parquet]",
        "tiling.tile_size=256", "tiling.overlap=64", "runtime.chunk_size=300",  # force multi-chunk merging
    ])
    return run_pipeline(sample["image"], cfg, out)


def test_layers_and_crs(result, sample):
    assert {"tree_canopy", "water", "swimming_pools"} <= set(result.layers)
    with rasterio.open(sample["image"]) as src:
        bounds, crs = src.bounds, src.crs
    for name, gdf in result.layers.items():
        assert gdf.crs == crs, name
        minx, miny, maxx, maxy = gdf.total_bounds
        assert minx >= bounds.left - 1 and maxx <= bounds.right + 1
        assert miny >= bounds.bottom - 1 and maxy <= bounds.top + 1
        for col in ["feature_id", "feature_class", "confidence", "area_m2", "perimeter_m",
                    "extraction_model", "processing_date", "review_status"]:
            assert col in gdf.columns
        assert gdf.geometry.is_valid.all()


def test_pool_geometry_matches_truth(result, sample):
    truth = gpd.read_file(sample["truth"], layer="swimming_pools")
    pred = result.layers["swimming_pools"]
    inter = pred.union_all().intersection(truth.union_all()).area
    union = pred.union_all().union(truth.union_all()).area
    assert inter / union > 0.8
    assert np.isclose(pred["area_m2"].sum(), truth.area.sum(), rtol=0.2)


def test_outputs_written(result):
    names = [p.name for p in result.files]
    assert any(n.endswith(".gpkg") for n in names)
    assert any(n.endswith(".parquet") for n in names)
    assert any(n.endswith(".shp") for n in names)
    qa = json.loads((result.output_dir / "qa_report.json").read_text())
    assert qa["layers"]["water"] >= 1


def test_resume_uses_cache(sample, tmp_path):
    cfg = load_config(None, [
        "models.spectral.backend=spectral",
        "features.water={model: spectral, source: water, min_area_m2: 10}",
        "runtime.keep_tile_cache=true", "tiling.tile_size=256", "tiling.overlap=64",
    ])
    r1 = run_pipeline(sample["image"], cfg, tmp_path)
    cached = list((r1.output_dir / "_work" / "tiles" / "spectral").glob("*.npz"))
    assert cached
    mtimes = {p: p.stat().st_mtime_ns for p in cached}
    r2 = run_pipeline(sample["image"], cfg, tmp_path)
    assert all(p.stat().st_mtime_ns == m for p, m in mtimes.items())  # nothing recomputed
    assert len(r2.layers["water"]) == len(r1.layers["water"])


def test_evaluate_against_truth(result, sample):
    from orthoextract.evaluation.evaluate import evaluate_layers

    gpkg = next(p for p in result.files if str(p).endswith(".gpkg"))
    rep = evaluate_layers(str(gpkg), "water", sample["truth"], "water", sample["image"])
    assert rep["pixel"]["iou"] > 0.7
