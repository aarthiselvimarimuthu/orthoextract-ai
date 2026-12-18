"""End-to-end orchestration: orthophoto in -> cleaned, georeferenced vector layers out.

Steps (matching the project specification):
 1-2  open the GeoTIFF, read CRS / resolution / geotransform, validate
 3    generate overlapping tiles on the (optionally resampled) working grid
 4-5  run every required model per tile -> per-class probability tiles (cached)
 6    blend overlapping tiles into seamless probability rasters
 7    vectorise (polygons via rasterio.features.shapes, centerlines via skeletons)
 8-10 clean: morphology, instance separation, topology fixes, MMU, simplification
 11   attributes (id, class, confidence, area, perimeter, model, date, review status)
 12   reproject if requested
 13   export GPKG / SHP / GeoJSON / GeoParquet + QA report
"""

from __future__ import annotations

import json
import shutil
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .config import AppConfig, save_config
from .device import resolve_device
from .exceptions import ConfigError
from .inference.engine import ProgressFn, merge_to_rasters, run_tiles
from .inference.tile_cache import prepare_work_dir
from .logging_utils import get_logger
from .models.registry import build_model
from .raster.io import RasterSource

log = get_logger(__name__)


@dataclass
class PipelineResult:
    image: str
    output_dir: Path
    layers: dict = field(default_factory=dict)
    files: list = field(default_factory=list)
    probability_rasters: dict = field(default_factory=dict)
    summary: dict = field(default_factory=dict)


def _noop(stage, frac, msg=""):
    pass


def _vectorize_job(args):
    from .vector.vectorize import vectorize_feature

    return vectorize_feature(*args)


def run_pipeline(
    image_path: str | Path,
    cfg: AppConfig,
    output_dir: str | Path | None = None,
    progress: ProgressFn | None = None,
) -> PipelineResult:
    progress = progress or _noop
    t_start = time.time()
    timings: dict[str, float] = {}
    image_path = Path(image_path)
    stem = image_path.stem
    out_dir = Path(output_dir or cfg.output.directory) / stem
    out_dir.mkdir(parents=True, exist_ok=True)
    work_dir = Path(cfg.runtime.work_dir) / stem if cfg.runtime.work_dir else out_dir / "_work"

    features = cfg.enabled_features()
    if not features:
        raise ConfigError("No features enabled - enable at least one entry under `features`.")

    # ------------------------------------------------------------------ 1-3 raster + tiles
    progress("prepare", 0.0, f"Reading {image_path.name}")
    source = RasterSource(image_path, cfg.raster)
    info = source.info
    log.info("Raster %s: %dx%d px, %d bands, %s, %.3f m/px, CRS=%s", image_path.name, info.width, info.height,
             info.count, info.dtype, float(np.mean(info.res_m)), info.crs_string)

    needed: dict[str, list[str]] = {}
    for fname, f in features.items():
        needed.setdefault(f.model, [])
        src_cls = cfg.source_of(fname)
        if src_cls not in needed[f.model]:
            needed[f.model].append(src_cls)

    stat = image_path.stat()
    manifest = {
        "image": str(image_path.resolve()),
        "size": stat.st_size,
        "mtime": int(stat.st_mtime),
        "config": cfg.fingerprint(),
        "grid": [source.height, source.width],
        "needed": {k: sorted(v) for k, v in sorted(needed.items())},
    }
    prepare_work_dir(work_dir, manifest, cfg.runtime.resume)
    prob_dir = out_dir / "probabilities" if cfg.output.write_probability_rasters else work_dir / "probabilities"

    # ------------------------------------------------------------------ 4-6 inference + merge
    device = resolve_device(cfg.runtime.device)
    sam = None
    if any(f.sam_refine for f in features.values()):
        if cfg.sam.enabled:
            from .models.sam import SamPredictorWrapper

            sam = SamPredictorWrapper(cfg.sam, device)
        else:
            log.warning("Some features request sam_refine but sam.enabled is false - skipping SAM refinement.")

    prob_paths: dict[tuple[str, str], Path] = {}
    model_desc: dict[str, str] = {}
    t0 = time.time()
    try:
        for mname, classes in needed.items():
            mcfg = cfg.models[mname]
            model = build_model(mname, mcfg, device, cfg.runtime.precision)
            model.prepare(source.gsd_m)
            model_desc[mname] = f"{mname} ({model.description})"
            sam_targets = {cfg.source_of(fn): f.threshold for fn, f in features.items()
                           if f.model == mname and f.sam_refine} if sam else None
            tiles = run_tiles(source, cfg, mname, model, classes, work_dir, sam, sam_targets, progress)
            paths = merge_to_rasters(source, cfg, mname, tiles, classes, work_dir, prob_dir, progress)
            for c, p in paths.items():
                prob_paths[(mname, c)] = p
            model.close()
    finally:
        valid_fraction = _valid_fraction(source)
        source.close()
    timings["inference_s"] = round(time.time() - t0, 1)

    # ------------------------------------------------------------------ 7-10 vectorise + clean
    t0 = time.time()
    jobs = []
    for fname, f in features.items():
        subtract = [(str(prob_paths[(features[o].model, cfg.source_of(o))]), features[o].threshold)
                    for o in f.subtract if o in features]
        jobs.append((fname, f, str(prob_paths[(f.model, cfg.source_of(fname))]), source.gsd_m,
                     cfg.runtime.chunk_size, subtract))
    results = {}
    if cfg.runtime.num_workers > 1 and len(jobs) > 1:
        with ProcessPoolExecutor(max_workers=min(cfg.runtime.num_workers, len(jobs))) as pool:
            for job, res in zip(jobs, pool.map(_vectorize_job, jobs)):
                results[job[0]] = res
                progress("vectorize", len(results) / len(jobs), job[0])
    else:
        for job in jobs:
            progress("vectorize", len(results) / len(jobs), f"vectorising {job[0]}")
            results[job[0]] = _vectorize_job(job)
    progress("vectorize", 1.0, "done")
    timings["vectorize_s"] = round(time.time() - t0, 1)

    # ------------------------------------------------------------------ 11-12 attributes / layers
    from .vector.layers import build_layers, layer_qa

    t0 = time.time()
    crs = info.crs_wkt
    layers = {}
    for fname, res in results.items():
        f = features[fname]
        built = build_layers(res, f, cfg, crs, model_desc[f.model], str(image_path))
        layers.update(built)
        log.info("%s: %s", fname, ", ".join(f"{k}={len(v)}" for k, v in built.items()) or "no features")
    timings["attributes_s"] = round(time.time() - t0, 1)

    # ------------------------------------------------------------------ QA + summary
    aoi_m2 = info.width * info.height * info.res_m[0] * info.res_m[1] * valid_fraction
    qa = {}
    if cfg.quality.validate_topology:
        for name, gdf in layers.items():
            qa[name] = layer_qa(name, gdf)
            if "total_area_m2" in qa[name] and aoi_m2 > 0:
                qa[name]["coverage_pct"] = round(100 * qa[name]["total_area_m2"] / aoi_m2, 3)
    for fname, res in results.items():
        if "network" in res.stats:
            qa.setdefault(f"{features[fname].layer_name or fname}_centerlines", {})["network"] = res.stats["network"]

    # ------------------------------------------------------------------ 13 export
    progress("export", 0.0, "writing outputs")
    t0 = time.time()
    from .export.writers import export_layers

    files = export_layers(layers, cfg.output, out_dir, stem)
    timings["export_s"] = round(time.time() - t0, 1)
    timings["total_s"] = round(time.time() - t_start, 1)

    summary = {
        "image": info.summary(),
        "working_gsd_m": round(source.gsd_m, 4),
        "aoi_valid_area_m2": round(aoi_m2, 1),
        "device": device,
        "models": model_desc,
        "layers": {k: int(len(v)) for k, v in layers.items()},
        "quality": qa,
        "timings": timings,
        "outputs": [str(p) for p in files],
        "note": "Confidence values are model probabilities, not measured accuracy. "
                "Use `orthoextract evaluate` against reference data to measure accuracy.",
    }
    if cfg.output.write_qa_report:
        (out_dir / "qa_report.json").write_text(json.dumps(summary, indent=2, default=_json_default))
    save_config(cfg, out_dir / "config_used.yaml")
    if not cfg.runtime.keep_tile_cache:
        shutil.rmtree(work_dir / "tiles", ignore_errors=True)
    progress("export", 1.0, "finished")
    log.info("Finished %s in %.1fs -> %s", image_path.name, timings["total_s"], out_dir)
    return PipelineResult(str(image_path), out_dir, layers, files,
                          {f"{m}:{c}": p for (m, c), p in prob_paths.items()}, summary)


def _valid_fraction(source: RasterSource) -> float:
    try:
        from rasterio.enums import Resampling

        ds = source._ds()
        f = max(1, max(ds.width, ds.height) // 1024)
        m = ds.dataset_mask(out_shape=(max(1, ds.height // f), max(1, ds.width // f)), resampling=Resampling.nearest)
        return float((m > 0).mean())
    except Exception:
        return 1.0


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, Path):
        return str(o)
    return str(o)


def run_batch(inputs: list[Path], cfg: AppConfig, output_dir: str | Path | None = None,
              progress: ProgressFn | None = None, continue_on_error: bool = True) -> list[PipelineResult]:
    """Process several orthophotos sequentially (models are reloaded per image)."""
    results = []
    for i, path in enumerate(inputs, 1):
        log.info("=== [%d/%d] %s ===", i, len(inputs), path)
        try:
            results.append(run_pipeline(path, cfg, output_dir, progress))
        except Exception:
            log.exception("Failed on %s", path)
            if not continue_on_error:
                raise
    return results
