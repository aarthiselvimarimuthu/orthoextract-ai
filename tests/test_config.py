from pathlib import Path

import pytest

from orthoextract.config import load_config
from orthoextract.exceptions import ConfigError

CONFIGS = Path(__file__).resolve().parent.parent / "configs"


@pytest.mark.parametrize("name", sorted(p.name for p in CONFIGS.glob("*.yaml")))
def test_shipped_configs_validate(name):
    cfg = load_config(CONFIGS / name)
    assert cfg.enabled_features()
    for fname, f in cfg.enabled_features().items():
        assert f.model in cfg.models


def test_overrides_and_extends():
    cfg = load_config(CONFIGS / "urban_deeplearning.yaml", ["tiling.batch_size=2", "features.roads.threshold=0.3"])
    assert cfg.tiling.batch_size == 2
    assert cfg.features["roads"].threshold == 0.3
    assert cfg.raster.target_gsd == 0.3  # from child file
    assert cfg.output.formats  # inherited


def test_bad_reference_rejected(tmp_path):
    p = tmp_path / "bad.yaml"
    p.write_text("models: {a: {backend: spectral}}\nfeatures: {x: {model: missing}}\n")
    with pytest.raises(ConfigError):
        load_config(p)


def test_overlap_must_be_small(tmp_path):
    with pytest.raises(ConfigError):
        load_config(None, ["tiling.tile_size=128", "tiling.overlap=64"])


def test_fingerprint_changes_with_inference_settings():
    a = load_config(CONFIGS / "default.yaml")
    b = load_config(CONFIGS / "default.yaml", ["tiling.batch_size=16"])
    c = load_config(CONFIGS / "default.yaml", ["tiling.overlap=64"])
    assert a.fingerprint() == b.fingerprint()  # batch size does not change results
    assert a.fingerprint() != c.fingerprint()
