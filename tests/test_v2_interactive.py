"""Version 2: layer catalogue, selection rules and the interactive wizard (GIS stack mocked)."""

from pathlib import Path
from types import SimpleNamespace

import pytest

from orthoextract import catalog, wizard
from orthoextract.config import load_config

CFG = Path(__file__).resolve().parent.parent / "configs" / "default.yaml"


def test_parse_choice():
    assert wizard.parse_choice("1,3", 5, [1]) == [1, 3]
    assert wizard.parse_choice("2-4", 5, [1]) == [2, 3, 4]
    assert wizard.parse_choice("", 5, [2]) == [2]
    assert wizard.parse_choice("all", 3, [1]) == [1, 2, 3]
    with pytest.raises(ValueError):
        wizard.parse_choice("9", 5, [1])


def test_clean_path_strips_drag_and_drop_quotes():
    assert wizard.clean_path('  "C:\\data\\ortho 1.tif" ') == "C:\\data\\ortho 1.tif"


def test_catalog_lists_all_layers_with_status():
    cfg = load_config(CFG)
    cat = {c.name: c for c in catalog.layer_catalog(cfg)}
    for name in ["buildings", "roads", "tree_canopy", "water", "swimming_pools", "parking_areas", "railways"]:
        assert name in cat
    assert cat["tree_canopy"].ready and cat["water"].ready  # spectral
    assert not cat["buildings"].ready  # needs a trained model
    assert cat["roads"].outputs == ["roads", "roads_centerlines"]
    assert cat["buildings"].group == "Built-up" and cat["tree_canopy"].label == "Trees / tree canopy"


def test_apply_selection_forces_input_crs_and_formats():
    cfg = load_config(CFG, ["output.output_crs=EPSG:4326"])
    out = catalog.apply_selection(cfg, ["water", "tree_canopy"], ["shp", "parquet"])
    assert out.output.output_crs is None
    assert out.output.formats == ["shp", "parquet"]
    assert set(out.enabled_features()) == {"water", "tree_canopy"}
    assert cfg.features["grass"].enabled  # original untouched
    with pytest.raises(ValueError):
        catalog.apply_selection(cfg, ["nope"])


def test_crs_settings():
    assert catalog.crs_settings_for({"crs_source": "GeoTIFF", "wkt": "x", "path": "a.tif"}) == {}
    assert catalog.crs_settings_for({"crs_source": "sidecar a.prj", "wkt": "W", "path": "a.tif"}) == {"assume_crs": "W"}
    assert catalog.crs_settings_for({"crs_source": None, "wkt": None, "path": "a.tif"}, "EPSG:32643") == \
        {"assume_crs": "EPSG:32643"}
    with pytest.raises(ValueError):
        catalog.crs_settings_for({"crs_source": None, "wkt": None, "path": "a.tif"})


def test_wizard_end_to_end(monkeypatch, tmp_path):
    img = tmp_path / "ortho.tif"
    img.write_bytes(b"fake")
    out = tmp_path / "out"
    answers = iter([str(img), str(out), "1,3", "m", "", "99", "", "y", "n"])
    monkeypatch.setattr("builtins.input", lambda prompt="": next(answers))
    monkeypatch.setattr(wizard, "describe_crs", lambda p: {
        "path": str(p), "width": 100, "height": 100, "bands": 3, "pixel_size": [0.25, 0.25], "units": "metre",
        "has_crs": True, "crs_source": "GeoTIFF", "crs_label": "EPSG:32643 - WGS 84 / UTM zone 43N", "wkt": "W"})
    seen = {}

    def fake_run(image, cfg, out_dir, progress):
        seen.update(image=image, cfg=cfg, out_dir=out_dir)
        progress("inference:spectral", 1.0, "")
        return SimpleNamespace(summary={"layers": {"water": 1}}, files=[out_dir / "ortho" / "ortho.gpkg"])

    import orthoextract.pipeline as pl

    monkeypatch.setattr(pl, "run_pipeline", fake_run)
    assert wizard.interactive(str(CFG)) == 0
    cfg = seen["cfg"]
    assert seen["out_dir"] == out
    assert cfg.output.formats == ["gpkg", "geojson"]
    assert cfg.output.output_crs is None
    enabled = set(cfg.enabled_features())
    assert "buildings" not in enabled and {"tree_canopy", "water"} <= enabled  # default = all ready layers
