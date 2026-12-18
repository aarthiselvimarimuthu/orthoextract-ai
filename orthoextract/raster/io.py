"""Raster input: metadata, validation, working grid and memory-efficient tile reads.

Only windows that are needed are read from disk (never the full orthophoto), so
arbitrarily large GeoTIFFs can be processed. Each thread gets its own rasterio
dataset handle because GDAL handles are not thread-safe.
"""

from __future__ import annotations

import math
import threading
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..config import RasterConfig
from ..exceptions import RasterError, require
from ..logging_utils import get_logger
from .preprocessing import StretchParams, compute_stretch
from .tiling import Tile

log = get_logger(__name__)


@dataclass
class RasterInfo:
    path: str
    width: int
    height: int
    count: int
    dtype: str
    crs_wkt: str | None
    crs_string: str | None
    transform: tuple  # GDAL-ordered affine (a, b, c, d, e, f)
    res: tuple[float, float]
    res_m: tuple[float, float]
    is_geographic: bool
    bounds: tuple[float, float, float, float]
    nodata: float | None
    band_descriptions: list = field(default_factory=list)

    def summary(self) -> dict:
        return {
            "path": self.path,
            "size_px": [self.width, self.height],
            "bands": self.count,
            "dtype": self.dtype,
            "crs": self.crs_string,
            "resolution_crs_units": list(self.res),
            "resolution_m": [round(self.res_m[0], 4), round(self.res_m[1], 4)],
            "geographic_crs": self.is_geographic,
            "bounds": list(self.bounds),
            "nodata": self.nodata,
        }


def _metric_resolution(src) -> tuple[tuple[float, float], bool]:
    """Pixel size in metres, approximated at the image centre for geographic CRSs."""
    rx, ry = abs(src.res[0]), abs(src.res[1])
    if src.crs is None:
        return (rx, ry), False
    if src.crs.is_geographic:
        cy = (src.bounds.top + src.bounds.bottom) / 2.0
        mx = rx * 111_320.0 * math.cos(math.radians(cy))
        my = ry * 110_540.0
        return (mx, my), True
    try:
        factor = src.crs.linear_units_factor[1]  # metres per CRS unit (e.g. US survey foot)
    except Exception:  # pragma: no cover - very old rasterio / exotic CRS
        factor = 1.0
    return (rx * factor, ry * factor), False


def read_raster_info(path: str | Path) -> RasterInfo:
    rasterio = require("rasterio", "reading GeoTIFF orthophotos")
    path = str(path)
    if not Path(path).exists():
        raise RasterError(f"Input raster not found: {path}")
    try:
        with rasterio.open(path) as src:
            res_m, geographic = _metric_resolution(src)
            return RasterInfo(
                path=path,
                width=src.width,
                height=src.height,
                count=src.count,
                dtype=src.dtypes[0],
                crs_wkt=src.crs.to_wkt() if src.crs else None,
                crs_string=src.crs.to_string() if src.crs else None,
                transform=tuple(src.transform)[:6],
                res=(abs(src.res[0]), abs(src.res[1])),
                res_m=res_m,
                is_geographic=geographic,
                bounds=tuple(src.bounds),
                nodata=src.nodata,
                band_descriptions=list(src.descriptions),
            )
    except rasterio.errors.RasterioIOError as exc:
        raise RasterError(f"Cannot open raster '{path}': {exc}") from exc


class RasterSource:
    """Reads normalised tiles from an orthophoto on a (possibly resampled) working grid."""

    def __init__(self, path: str | Path, cfg: RasterConfig):
        self.rasterio = require("rasterio", "reading GeoTIFF orthophotos")
        from affine import Affine  # installed with rasterio

        self.cfg = cfg
        self._handles: list = []
        self._local = threading.local()
        self.info = read_raster_info(path)
        info = self.info

        self._crs_override = None
        if info.crs_wkt is None and cfg.assume_crs:
            from rasterio.crs import CRS

            c = CRS.from_user_input(cfg.assume_crs)
            log.warning("'%s' has no CRS in the file; using raster.assume_crs = %s", path, c.to_string())
            self._crs_override = c
            info.crs_wkt, info.crs_string, info.is_geographic = c.to_wkt(), c.to_string(), c.is_geographic
            if c.is_geographic:
                cy = (info.bounds[1] + info.bounds[3]) / 2.0
                info.res_m = (info.res[0] * 111_320.0 * math.cos(math.radians(cy)), info.res[1] * 110_540.0)
        if info.crs_wkt is None and not cfg.allow_missing_crs:
            raise RasterError(
                f"'{path}' has no coordinate reference system (checked the GeoTIFF tags and any "
                ".aux.xml / .prj sidecar). Enter the CRS manually (raster.assume_crs, e.g. EPSG:32643) "
                "or georeference the file first."
            )
        if tuple(info.transform) == (1.0, 0.0, 0.0, 0.0, 1.0, 0.0) and not cfg.allow_missing_crs:
            raise RasterError(f"'{path}' has an identity geotransform - it is not georeferenced.")

        self.band_indexes = list(cfg.bands)
        if cfg.nir_band:
            self.band_indexes.append(cfg.nir_band)
        bad = [b for b in self.band_indexes if b < 1 or b > info.count]
        if bad:
            raise RasterError(
                f"Band(s) {bad} requested but '{path}' has {info.count} band(s). "
                "Adjust raster.bands / raster.nir_band."
            )
        if len(cfg.bands) < 3:
            raise RasterError("raster.bands must list at least three bands (R, G, B)")

        native_gsd = float(np.mean(info.res_m))
        self.scale = 1.0
        if cfg.target_gsd:
            self.scale = cfg.target_gsd / native_gsd
            if abs(self.scale - 1.0) < 0.02:
                self.scale = 1.0
        self.gsd_m = native_gsd * self.scale
        self.height = max(1, int(round(info.height / self.scale)))
        self.width = max(1, int(round(info.width / self.scale)))
        base = Affine(*info.transform)
        self.transform = base * Affine.scale(info.width / self.width, info.height / self.height)
        if self.scale != 1.0:
            log.info(
                "Resampling %.3f m -> %.3f m GSD (working grid %d x %d px)",
                native_gsd,
                self.gsd_m,
                self.width,
                self.height,
            )

        self.stretch = self._estimate_stretch()

    # ------------------------------------------------------------------ handles
    def _ds(self):
        ds = getattr(self._local, "ds", None)
        if ds is None:
            ds = self.rasterio.open(self.info.path)
            self._local.ds = ds
            self._handles.append(ds)
        return ds

    def close(self):
        for ds in getattr(self, "_handles", []):
            try:
                ds.close()
            except Exception:
                pass
        self._handles = []
        self._local = threading.local()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    # ------------------------------------------------------------------ stats
    def _estimate_stretch(self) -> StretchParams:
        """Compute stretch parameters on a decimated read (<= 1024 px on the long side)."""
        from rasterio.enums import Resampling

        ds = self._ds()
        factor = max(1, int(math.ceil(max(ds.width, ds.height) / 1024)))
        shape = (len(self.band_indexes), max(1, ds.height // factor), max(1, ds.width // factor))
        sample = ds.read(self.band_indexes, out_shape=shape, resampling=Resampling.average)
        mask = ds.dataset_mask(out_shape=shape[1:], resampling=Resampling.nearest) > 0
        params = compute_stretch(
            sample, self.info.dtype, self.cfg.stretch, tuple(self.cfg.percentile_clip), valid_mask=mask
        )
        log.debug("Radiometric stretch: %s", params.to_dict())
        return params

    # ------------------------------------------------------------------ reading
    def read_tile(self, tile: Tile) -> tuple[np.ndarray, np.ndarray]:
        """Return (data float32 (C, S, S) in [0,1], valid bool (S, S)) for a working-grid tile.

        Areas outside the raster are zero-filled and flagged invalid.
        """
        from rasterio.enums import Resampling
        from rasterio.windows import Window

        s = tile.size
        data = np.zeros((len(self.band_indexes), s, s), dtype=np.float32)
        valid = np.zeros((s, s), dtype=bool)
        r0, r1, c0, c1 = tile.clipped(self.height, self.width)
        if r1 <= r0 or c1 <= c0:
            return data, valid

        sy = self.info.height / self.height
        sx = self.info.width / self.width
        window = Window(c0 * sx, r0 * sy, (c1 - c0) * sx, (r1 - r0) * sy)
        out_hw = (r1 - r0, c1 - c0)
        resampling = Resampling.bilinear if self.scale != 1.0 else Resampling.nearest
        ds = self._ds()
        raw = ds.read(self.band_indexes, window=window, out_shape=(len(self.band_indexes),) + out_hw,
                      resampling=resampling)
        m = ds.dataset_mask(window=window, out_shape=out_hw, resampling=Resampling.nearest) > 0
        if raw.dtype.kind == "f":
            m &= np.all(np.isfinite(raw), axis=0)
            raw = np.nan_to_num(raw)

        pr0, pc0 = r0 - tile.row, c0 - tile.col
        data[:, pr0 : pr0 + out_hw[0], pc0 : pc0 + out_hw[1]] = self.stretch.apply(raw)
        valid[pr0 : pr0 + out_hw[0], pc0 : pc0 + out_hw[1]] = m
        data[:, ~valid] = 0.0
        return data, valid

    def read_preview(self, max_size: int = 1024) -> np.ndarray:
        """(H, W, 3) uint8 RGB preview of the whole image."""
        from rasterio.enums import Resampling

        ds = self._ds()
        factor = max(1.0, max(ds.width, ds.height) / max_size)
        shape = (3, max(1, int(ds.height / factor)), max(1, int(ds.width / factor)))
        raw = ds.read(self.cfg.bands[:3], out_shape=shape, resampling=Resampling.average)
        rgb = StretchParams(self.stretch.low[:3], self.stretch.high[:3]).apply(raw)
        return (rgb.transpose(1, 2, 0) * 255).astype(np.uint8)

    @property
    def crs(self):
        return self._crs_override or self._ds().crs

    def profile_for_masks(self, count: int = 1) -> dict:
        return {
            "driver": "GTiff",
            "width": self.width,
            "height": self.height,
            "count": count,
            "dtype": "uint8",
            "crs": self.crs,
            "transform": self.transform,
            "tiled": True,
            "blockxsize": 256,
            "blockysize": 256,
            "compress": "deflate",
            "nodata": None,
            "BIGTIFF": "IF_SAFER",
        }
