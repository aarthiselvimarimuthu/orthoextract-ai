"""Vector export: GeoPackage, ESRI Shapefile, GeoJSON, GeoParquet.

* All layers keep the orthophoto's CRS unless ``output.output_crs`` is set.
* GeoPackage: one file, one table per layer.
* Shapefile: one .shp per layer; attribute names are shortened to the 10-character
  DBF limit with a fixed, documented mapping.
* GeoJSON: by default written in the source CRS (GDAL adds a ``crs`` member) so
  coordinates match the imagery; set ``output.geojson_rfc7946: true`` for strict
  RFC 7946 output in WGS84.
* GeoParquet: one .parquet per layer (requires pyarrow).
"""

from __future__ import annotations

from pathlib import Path

from ..config import OutputConfig
from ..logging_utils import get_logger

log = get_logger(__name__)

SHP_FIELD_MAP = {
    "feature_id": "feat_id",
    "feature_class": "feat_class",
    "confidence": "confidence",
    "area_m2": "area_m2",
    "perimeter_m": "perim_m",
    "extraction_model": "model",
    "processing_date": "proc_date",
    "source_image": "src_image",
    "review_status": "review",
    "est_width_m": "width_m",
    "crown_diam_m": "crown_d_m",
    "road_class": "road_class",
    "length_m": "length_m",
    "connector": "connector",
    "width_m": "width_m",
}


def _prepare(gdf, crs):
    if crs is not None and gdf.crs is not None and gdf.crs != crs:
        gdf = gdf.to_crs(crs)
    return gdf


def export_layers(layers: dict, out_cfg: OutputConfig, out_dir: Path, stem: str) -> list[Path]:
    """Write every non-empty layer in every requested format. Returns written paths."""
    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    target = out_cfg.output_crs
    layers = {k: _prepare(v, target) for k, v in layers.items() if v is not None and len(v)}
    if not layers:
        log.warning("No features extracted - nothing to export.")
        return written

    for fmt in out_cfg.formats:
        if fmt == "gpkg":
            path = out_dir / f"{stem}.gpkg"
            if path.exists():
                path.unlink()
            for name, gdf in layers.items():
                gdf.to_file(path, layer=name, driver="GPKG", engine="pyogrio")
            written.append(path)
        elif fmt == "shp":
            shp_dir = out_dir / f"{stem}_shapefiles"
            shp_dir.mkdir(exist_ok=True)
            for name, gdf in layers.items():
                g = gdf.rename(columns={k: v for k, v in SHP_FIELD_MAP.items() if k in gdf.columns})
                g = g.loc[:, ~g.columns.duplicated()]
                path = shp_dir / f"{name}.shp"
                g.to_file(path, driver="ESRI Shapefile", engine="pyogrio", encoding="UTF-8")
                written.append(path)
        elif fmt == "geojson":
            for name, gdf in layers.items():
                path = out_dir / f"{stem}_{name}.geojson"
                if out_cfg.geojson_rfc7946:
                    gdf.to_crs("EPSG:4326").to_file(path, driver="GeoJSON", engine="pyogrio",
                                                    layer_options={"RFC7946": "YES"})
                else:
                    gdf.to_file(path, driver="GeoJSON", engine="pyogrio")
                written.append(path)
        elif fmt == "parquet":
            for name, gdf in layers.items():
                path = out_dir / f"{stem}_{name}.parquet"
                gdf.to_parquet(path)
                written.append(path)
        else:  # pragma: no cover - validated by config
            raise ValueError(f"Unsupported format {fmt}")
    for p in written:
        log.info("Wrote %s", p)
    return written
