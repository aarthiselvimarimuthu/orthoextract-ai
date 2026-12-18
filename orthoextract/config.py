"""Configuration schema (pydantic) and YAML loading/merging.

Every tunable parameter of the pipeline lives here. Distances and areas are
expressed in ground units (metres / square metres) and converted to pixels at
run time using the raster's actual resolution, so a single configuration works
across orthophotos of different GSD and CRS.
"""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .exceptions import ConfigError


class _Base(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_assignment=True)


# --------------------------------------------------------------------------- raster
class RasterConfig(_Base):
    bands: list[int] = Field(default=[1, 2, 3], description="1-based band indices for R, G, B")
    nir_band: int | None = Field(default=None, description="1-based NIR band index, if available")
    target_gsd: float | None = Field(
        default=None,
        gt=0,
        description="Resample input to this ground sample distance (m/px) before inference. "
        "Set it to the GSD the model was trained on. None = native resolution.",
    )
    stretch: Literal["auto", "none", "percentile"] = "auto"
    percentile_clip: tuple[float, float] = (2.0, 98.0)
    allow_missing_crs: bool = Field(
        default=False, description="Process rasters without CRS (outputs will be in pixel space)."
    )
    assume_crs: str | None = Field(
        default=None,
        description="CRS to use ONLY if the raster has none (e.g. 'EPSG:32643'). "
        "A CRS stored in the file always wins.",
    )


# --------------------------------------------------------------------------- tiling
class TilingConfig(_Base):
    tile_size: int = Field(default=512, ge=64)
    overlap: int = Field(default=128, ge=0)
    batch_size: int = Field(default=4, ge=1)
    blend: Literal["cosine", "linear", "none"] = "cosine"
    read_workers: int = Field(default=2, ge=0, description="Threads prefetching tiles from disk")
    skip_empty_tiles: bool = Field(default=True, description="Skip tiles that are entirely nodata")

    @model_validator(mode="after")
    def _check_overlap(self):
        if self.overlap * 2 >= self.tile_size:
            raise ValueError("tiling.overlap must be smaller than half of tiling.tile_size")
        return self


# --------------------------------------------------------------------------- models
Backend = Literal["spectral", "smp", "segformer", "mask2former", "yolo", "dinov2", "dino"]


class ModelConfig(_Base):
    backend: Backend
    weights: str | None = Field(
        default=None, description="Local checkpoint path or Hugging Face model id (backend specific)"
    )
    classes: dict[str, Any] = Field(
        default_factory=dict,
        description="Map of output class name -> backend-specific selector "
        "(channel index for smp/dinov2, list of label names for segformer/mask2former/yolo).",
    )
    params: dict[str, Any] = Field(default_factory=dict, description="Backend-specific options")
    tile_size: int | None = Field(default=None, description="Override tiling.tile_size for this model")


class SamConfig(_Base):
    enabled: bool = False
    variant: Literal["sam", "sam2"] = "sam2"
    checkpoint: str | None = Field(default=None, description="SAM .pth path or SAM2 Hugging Face id")
    model_type: str = Field(default="vit_h", description="SAM v1 registry key (vit_h/vit_l/vit_b)")
    min_iou_with_prediction: float = Field(default=0.5, ge=0, le=1)
    max_instances_per_tile: int = Field(default=200, ge=1)


# --------------------------------------------------------------------------- features
class MorphologyConfig(_Base):
    open_radius_m: float = Field(default=0.0, ge=0)
    close_radius_m: float = Field(default=0.0, ge=0)
    fill_holes_max_m2: float = Field(default=0.0, ge=0, description="Fill interior holes smaller than this")
    median_filter_m: float = Field(default=0.0, ge=0, description="Median filter on the probability map")


class InstanceConfig(_Base):
    method: Literal["none", "watershed"] = "none"
    min_separation_m: float = Field(default=1.5, gt=0, description="h-maxima depth (m) for markers")
    smoothing_px: float = Field(default=1.0, ge=0)


class RoadConfig(_Base):
    centerlines: bool = True
    spur_length_m: float = Field(default=8.0, ge=0, description="Prune dangling skeleton branches shorter than this")
    max_gap_m: float = Field(default=15.0, ge=0, description="Connect dangling ends closer than this")
    max_gap_angle_deg: float = Field(default=35.0, ge=0, le=180)
    min_centerline_length_m: float = Field(default=5.0, ge=0)
    width_classes: dict[str, float] = Field(
        default_factory=lambda: {"footpath": 3.0, "local_road": 7.0, "collector_road": 12.0, "major_road": 1e9},
        description="Upper width bound (m) of each class, evaluated in ascending order",
    )


class CanopyConfig(_Base):
    individual_crowns: bool = True
    min_crown_radius_m: float = Field(default=1.5, gt=0)
    smoothing_m: float = Field(default=0.5, ge=0)


class RegularizeConfig(_Base):
    enabled: bool = False
    rectangularity_threshold: float = Field(
        default=0.85, ge=0, le=1, description="Replace with min. rotated rectangle if area ratio above this"
    )
    orthogonalize: bool = Field(default=True, description="Snap edges to the dominant orientation")
    angle_tolerance_deg: float = Field(default=15.0, ge=0, le=45)


class FeatureConfig(_Base):
    enabled: bool = True
    model: str = Field(description="Key of the model in `models` producing this feature")
    source: str | None = Field(default=None, description="Model output class; defaults to the feature name")
    geometry: Literal["polygon", "line"] = "polygon"
    threshold: float = Field(default=0.5, ge=0, le=1)
    min_area_m2: float = Field(default=0.0, ge=0, description="Minimum mapping unit")
    simplify_tolerance_m: float = Field(default=0.0, ge=0)
    smooth: bool = Field(default=False, description="Chaikin-like buffer smoothing (vegetation, water)")
    morphology: MorphologyConfig = Field(default_factory=MorphologyConfig)
    instances: InstanceConfig = Field(default_factory=InstanceConfig)
    regularize: RegularizeConfig = Field(default_factory=RegularizeConfig)
    road: RoadConfig | None = None
    canopy: CanopyConfig | None = None
    sam_refine: bool = False
    subtract: list[str] = Field(
        default_factory=list, description="Remove pixels claimed by these features (e.g. canopy over roads)"
    )
    layer_name: str | None = None
    label: str | None = Field(default=None, description="Display name in the layers panel")
    group: str = Field(default="Other", description="Group in the layers panel")


# --------------------------------------------------------------------------- QC / output / runtime
class QualityConfig(_Base):
    remove_duplicates: bool = True
    duplicate_iou: float = Field(default=0.9, ge=0, le=1)
    fix_invalid: bool = True
    validate_topology: bool = True
    check_road_connectivity: bool = True
    low_confidence_review: float = Field(
        default=0.6, ge=0, le=1, description="Features below this confidence get review_status='needs_review'"
    )


class OutputConfig(_Base):
    directory: str = "outputs"
    formats: list[Literal["gpkg", "shp", "geojson", "parquet"]] = Field(default_factory=lambda: ["gpkg"])
    output_crs: str | None = Field(default=None, description="e.g. 'EPSG:4326'. None keeps the source CRS")
    geojson_rfc7946: bool = Field(
        default=False, description="Write GeoJSON in WGS84 (RFC 7946). False keeps the source CRS."
    )
    write_probability_rasters: bool = True
    write_qa_report: bool = True


class RuntimeConfig(_Base):
    device: Literal["auto", "cuda", "cpu", "mps"] = "auto"
    precision: Literal["fp32", "fp16", "bf16"] = "fp16"
    work_dir: str | None = Field(default=None, description="Tile cache / resume folder; default <output>/_work")
    resume: bool = True
    keep_tile_cache: bool = False
    num_workers: int = Field(default=1, ge=1, description="Processes for per-feature post-processing")
    chunk_size: int = Field(default=4096, ge=256, description="Raster chunk (px) for vectorization")
    log_level: str = "INFO"


class AppConfig(_Base):
    raster: RasterConfig = Field(default_factory=RasterConfig)
    tiling: TilingConfig = Field(default_factory=TilingConfig)
    models: dict[str, ModelConfig] = Field(default_factory=dict)
    sam: SamConfig = Field(default_factory=SamConfig)
    features: dict[str, FeatureConfig] = Field(default_factory=dict)
    quality: QualityConfig = Field(default_factory=QualityConfig)
    output: OutputConfig = Field(default_factory=OutputConfig)
    runtime: RuntimeConfig = Field(default_factory=RuntimeConfig)

    @field_validator("features")
    @classmethod
    def _names(cls, v: dict[str, FeatureConfig]):
        for name in v:
            if not name.replace("_", "").isalnum():
                raise ValueError(f"Feature name '{name}' must be alphanumeric/underscore")
        return v

    @model_validator(mode="after")
    def _check_refs(self):
        names = set(self.features)
        for fname, f in self.features.items():
            if f.model not in self.models:
                raise ValueError(f"Feature '{fname}' references unknown model '{f.model}'")
            for other in f.subtract:
                if other not in names:
                    raise ValueError(f"Feature '{fname}' subtracts unknown feature '{other}'")
            if f.geometry == "line" and f.road is None:
                # line features are skeleton-derived; give them road defaults
                object.__setattr__(f, "road", RoadConfig())
        return self

    # ------------------------------------------------------------------ helpers
    def enabled_features(self) -> dict[str, FeatureConfig]:
        return {k: v for k, v in self.features.items() if v.enabled}

    def source_of(self, feature_name: str) -> str:
        f = self.features[feature_name]
        return f.source or feature_name

    def fingerprint(self) -> str:
        """Hash of everything that influences model inference (used for resume)."""
        relevant = {
            "raster": self.raster.model_dump(),
            "tiling": self.tiling.model_dump(exclude={"batch_size", "read_workers"}),
            "models": {k: v.model_dump() for k, v in self.models.items()},
            "sam": self.sam.model_dump(),
            "sam_features": sorted(k for k, f in self.features.items() if f.sam_refine),
        }
        blob = json.dumps(relevant, sort_keys=True, default=str).encode()
        return hashlib.sha256(blob).hexdigest()[:16]


# --------------------------------------------------------------------------- loading
def deep_merge(base: dict, override: dict) -> dict:
    """Recursively merge `override` into a copy of `base`."""
    out = copy.deepcopy(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def _parse_override(item: str) -> dict:
    """Turn 'a.b.c=value' into {'a': {'b': {'c': value}}} (value parsed as YAML)."""
    if "=" not in item:
        raise ConfigError(f"Override '{item}' must look like key.path=value")
    key, raw = item.split("=", 1)
    value = yaml.safe_load(raw)
    node: dict = {}
    cur = node
    parts = key.strip().split(".")
    for p in parts[:-1]:
        cur[p] = {}
        cur = cur[p]
    cur[parts[-1]] = value
    return node


def load_config(
    path: str | Path | None = None,
    overrides: list[str] | None = None,
    base: dict | None = None,
) -> AppConfig:
    """Load a YAML configuration, optionally on top of `base`, then apply CLI overrides.

    A config file may contain ``extends: other.yaml`` (relative to itself) to inherit
    from another file.
    """
    data: dict = copy.deepcopy(base) if base else {}
    if path is not None:
        data = deep_merge(data, _read_yaml_with_extends(Path(path)))
    for item in overrides or []:
        data = deep_merge(data, _parse_override(item))
    try:
        return AppConfig.model_validate(data)
    except Exception as exc:  # pydantic.ValidationError -> readable message
        raise ConfigError(f"Invalid configuration: {exc}") from exc


def _read_yaml_with_extends(path: Path, _seen: set | None = None) -> dict:
    _seen = _seen or set()
    path = path.resolve()
    if path in _seen:
        raise ConfigError(f"Circular 'extends' in {path}")
    _seen.add(path)
    if not path.exists():
        raise ConfigError(f"Config file not found: {path}")
    with open(path, encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    parent = data.pop("extends", None)
    if parent:
        parent_data = _read_yaml_with_extends((path.parent / parent), _seen)
        data = deep_merge(parent_data, data)
    return data


def save_config(cfg: AppConfig, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        yaml.safe_dump(json.loads(cfg.model_dump_json()), fh, sort_keys=False)
