"""Layer catalogue: which feature layers can be extracted, and are they ready to run?

Used by the desktop GUI, the interactive wizard and the Streamlit app to build the
"Layers" panel. A layer is *ready* when its model can run on this machine now:

* ``spectral`` layers are always ready (no weights, no PyTorch);
* deep-learning layers need PyTorch and a weights file (or a Hugging Face id).
"""

from __future__ import annotations

import importlib.util
from dataclasses import dataclass
from pathlib import Path

from .config import AppConfig

READY = "ready"
NEEDS_MODEL = "needs_model"
NEEDS_TORCH = "needs_torch"

STATUS_TEXT = {
    READY: "Ready",
    NEEDS_MODEL: "Needs a trained model",
    NEEDS_TORCH: "Needs PyTorch (install.bat dl)",
}

FORMATS = {
    "gpkg": "GeoPackage (.gpkg)",
    "shp": "ESRI Shapefile (.shp)",
    "geojson": "GeoJSON (.geojson)",
    "parquet": "GeoParquet (.parquet)",
}

_TORCH_BACKENDS = {"smp", "dino", "dinov2", "segformer", "mask2former", "yolo"}


@dataclass
class LayerInfo:
    name: str
    label: str
    group: str
    model: str
    backend: str
    status: str
    detail: str
    outputs: list[str]

    @property
    def ready(self) -> bool:
        return self.status == READY


def _has(module: str) -> bool:
    try:
        return importlib.util.find_spec(module) is not None
    except (ImportError, ValueError):
        return False


def resolve_path(path: str | None, base: Path | None = None) -> Path | None:
    """Resolve a weights path relative to the project root if not absolute."""
    if not path:
        return None
    p = Path(path).expanduser()
    if p.is_absolute() or p.exists():
        return p
    root = base or Path(__file__).resolve().parent.parent
    return root / p


def model_status(cfg: AppConfig, model_name: str) -> tuple[str, str]:
    m = cfg.models[model_name]
    if m.backend == "spectral":
        return READY, "Built-in spectral method (no model needed)"
    needs = {"yolo": "ultralytics", "smp": "segmentation_models_pytorch"}.get(m.backend, "transformers")
    if m.backend in ("dino", "dinov2"):
        needs = "transformers"
    if not _has("torch") or not _has(needs):
        return NEEDS_TORCH, f"{m.backend} backend needs '{needs}'"
    if not m.weights:
        return NEEDS_MODEL, f"No weights set for model '{model_name}'"
    p = resolve_path(m.weights)
    if p is not None and p.exists():
        return READY, f"{m.backend}: {p.name}"
    if m.backend in ("segformer", "mask2former", "dino", "dinov2") and "/" in m.weights and not m.weights.endswith(".pt"):
        return READY, f"{m.backend}: {m.weights} (downloads on first run)"
    return NEEDS_MODEL, f"Weights file not found: {m.weights}"


def layer_catalog(cfg: AppConfig) -> list[LayerInfo]:
    """All configured feature layers with their readiness, in config order."""
    out = []
    for name, f in cfg.features.items():
        status, detail = model_status(cfg, f.model)
        outputs = []
        if f.geometry == "polygon":
            outputs.append(f.layer_name or name)
        if f.geometry == "line" or (f.road is not None and f.road.centerlines):
            outputs.append(f"{f.layer_name or name}_centerlines")
        out.append(LayerInfo(name, f.label or name.replace("_", " ").title(), f.group, f.model,
                             cfg.models[f.model].backend, status, detail, outputs))
    return out


def apply_selection(cfg: AppConfig, layers: list[str], formats: list[str] | None = None,
                    weights: dict[str, str] | None = None) -> AppConfig:
    """Return a copy of cfg with exactly `layers` enabled, the chosen formats, and the
    output CRS forced to the input CRS."""
    cfg = cfg.model_copy(deep=True)
    unknown = set(layers) - set(cfg.features)
    if unknown:
        raise ValueError(f"Unknown layer(s): {sorted(unknown)}")
    for mname, w in (weights or {}).items():
        if mname in cfg.models and w:
            cfg.models[mname].weights = w
    for m in cfg.models.values():  # make relative weight paths independent of the working folder
        p = resolve_path(m.weights)
        if p is not None and p.exists():
            m.weights = str(p)
    for name, f in cfg.features.items():
        f.enabled = name in layers
    if formats:
        bad = set(formats) - set(FORMATS)
        if bad:
            raise ValueError(f"Unknown format(s): {sorted(bad)}")
        cfg.output.formats = list(formats)
    cfg.output.output_crs = None  # output always in the orthophoto's own CRS
    cfg.output.geojson_rfc7946 = False
    return cfg


def describe_crs(path: str | Path) -> dict:
    """Detect the CRS of a raster automatically.

    Order: CRS stored in the GeoTIFF (incl. GDAL .aux.xml) -> ``<name>.prj`` sidecar.
    Returns a dict with ``has_crs``, ``crs_source``, ``epsg``, ``name``, ``wkt``,
    ``crs_label`` plus size / pixel-size / bounds information.
    """
    import rasterio
    from rasterio.crs import CRS

    path = Path(path)
    with rasterio.open(path) as src:
        crs, source = src.crs, "GeoTIFF" if src.crs is not None else None
        info = {
            "path": str(path),
            "width": src.width,
            "height": src.height,
            "bands": src.count,
            "dtype": src.dtypes[0],
            "pixel_size": [abs(src.res[0]), abs(src.res[1])],
            "bounds": list(src.bounds),
            "georeferenced": not src.transform.is_identity,
        }
    if crs is None:
        for prj in (path.with_suffix(".prj"), Path(str(path) + ".prj")):
            if prj.exists():
                try:
                    crs, source = CRS.from_wkt(prj.read_text(errors="ignore").strip()), f"sidecar {prj.name}"
                    break
                except Exception:
                    pass
    info.update({"has_crs": crs is not None, "crs_source": source, "epsg": None, "name": None,
                 "units": None, "wkt": crs.to_wkt() if crs is not None else None})
    if crs is not None:
        info["epsg"] = crs.to_epsg()
        try:
            from pyproj import CRS as PCRS

            pc = PCRS.from_wkt(crs.to_wkt())
            info["name"] = pc.name
            info["units"] = pc.axis_info[0].unit_name if pc.axis_info else None
        except Exception:
            info["name"] = crs.to_string()
    if info["epsg"]:
        info["crs_label"] = f"EPSG:{info['epsg']} - {info['name']}"
    else:
        info["crs_label"] = info["name"] or "NOT FOUND"
    return info


def crs_settings_for(info: dict, manual_crs: str | None = None) -> dict:
    """Config overrides so outputs use the detected (or, if missing, manually given) CRS."""
    if info.get("crs_source") == "GeoTIFF":
        return {}
    if info.get("wkt"):
        return {"assume_crs": info["wkt"]}
    if manual_crs:
        return {"assume_crs": manual_crs}
    raise ValueError(
        f"No CRS found for {Path(info['path']).name}. Enter the CRS (e.g. EPSG:32643) to continue."
    )
