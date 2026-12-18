"""Command-line interface: ``orthoextract <command> [options]``."""

from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

from . import __version__
from .exceptions import OrthoExtractError
from .logging_utils import get_logger, setup_logging

log = get_logger("cli")
RASTER_EXT = {".tif", ".tiff", ".vrt", ".jp2", ".img"}
PKG_CONFIGS = Path(__file__).resolve().parent.parent / "configs"


def _expand_inputs(items: list[str]) -> list[Path]:
    out: list[Path] = []
    for item in items:
        p = Path(item)
        if p.is_dir():
            out += sorted(q for q in p.iterdir() if q.suffix.lower() in RASTER_EXT)
        elif any(ch in item for ch in "*?["):
            out += sorted(Path(x) for x in glob.glob(item, recursive=True))
        else:
            out.append(p)
    missing = [str(p) for p in out if not p.exists()]
    if missing:
        raise OrthoExtractError(f"Input not found: {', '.join(missing)}")
    if not out:
        raise OrthoExtractError("No input rasters found")
    return out


def _load_cfg(args):
    from .config import load_config

    path = args.config
    if path is None:
        default = PKG_CONFIGS / "default.yaml"
        path = default if default.exists() else None
    overrides = list(args.set or [])
    if getattr(args, "device", None):
        overrides.append(f"runtime.device={args.device}")
    if getattr(args, "formats", None):
        overrides.append(f"output.formats=[{','.join(args.formats)}]")
    cfg = load_config(path, overrides)
    if getattr(args, "features", None):
        wanted = set(args.features)
        unknown = wanted - set(cfg.features)
        if unknown:
            raise OrthoExtractError(f"Unknown feature(s) {sorted(unknown)}; configured: {sorted(cfg.features)}")
        for name, f in cfg.features.items():
            f.enabled = name in wanted
    return cfg


def cmd_run(args):
    from .pipeline import run_batch

    cfg = _load_cfg(args)
    setup_logging(args.log_level or cfg.runtime.log_level, Path(args.output or cfg.output.directory) / "orthoextract.log")
    inputs = _expand_inputs(args.input)
    last = {}

    def progress(stage, frac, msg=""):
        pct = int(frac * 100)
        if last.get(stage) != pct and (pct % 10 == 0 or frac >= 1):
            last[stage] = pct
            log.info("[%s] %3d%% %s", stage, pct, msg)

    results = run_batch(inputs, cfg, args.output, progress, continue_on_error=not args.fail_fast)
    for r in results:
        print(json.dumps({"image": r.image, "layers": r.summary["layers"], "outputs": r.summary["outputs"]}, indent=2))
    return 0 if len(results) == len(inputs) else 1


def cmd_info(args):
    from .raster.io import read_raster_info

    for p in _expand_inputs(args.input):
        print(json.dumps(read_raster_info(p).summary(), indent=2))
    return 0


def cmd_make_sample(args):
    from .sample_data import write_sample

    info = write_sample(args.out, args.size, args.gsd, args.seed, with_nir=args.nir)
    print(json.dumps(info, indent=2))
    return 0


def cmd_tiles(args):
    from .config import RasterConfig
    from .training.labels import make_training_tiles

    rc = RasterConfig(bands=args.bands, nir_band=args.nir_band, target_gsd=args.target_gsd)
    meta = make_training_tiles(args.image, args.labels, args.classes, args.out, args.class_field, args.layer,
                               args.tile_size, args.overlap, rc, args.line_width_m, args.val_fraction,
                               args.min_labeled_fraction)
    print(json.dumps(meta, indent=2))
    return 0


def cmd_train(args):
    from .training.train import train_model

    res = train_model(args.data, args.out, args.arch, args.encoder, args.epochs, args.batch_size, args.lr,
                      num_workers=args.workers, device=args.device or "auto", amp=not args.no_amp,
                      patience=args.patience, dinov2_backbone=args.dinov2_backbone, resume=args.resume)
    print(json.dumps({"best_score": res["best_score"], "checkpoint": res["checkpoint"]}, indent=2))
    return 0


def cmd_evaluate(args):
    from .evaluation.evaluate import evaluate_layers

    rep = evaluate_layers(args.pred, args.pred_layer, args.truth, args.truth_layer, args.image,
                          args.iou, args.buffer_m, args.out)
    print(json.dumps(rep, indent=2, default=float))
    return 0


def cmd_sam(args):
    from .sam_assist import sam_assist

    cfg = _load_cfg(args)
    n = sam_assist(args.image, args.prompts, args.out, cfg, args.crop, args.layer)
    print(f"{n} polygons written to {args.out}")
    return 0


def cmd_backends(args):
    from .models import available_backends

    print("\n".join(available_backends()))
    return 0


def cmd_gui(args):
    from .gui import main as gui_main

    return gui_main(args.config)


def cmd_interactive(args):
    from .wizard import interactive

    return interactive(args.config)


def cmd_ui(args):
    import subprocess

    app = Path(__file__).resolve().parent.parent / "app" / "streamlit_app.py"
    return subprocess.call([sys.executable, "-m", "streamlit", "run", str(app), "--server.port", str(args.port)])


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="orthoextract", description="AI feature extraction from orthophotos")
    p.add_argument("--version", action="version", version=f"orthoextract {__version__}")
    sub = p.add_subparsers(dest="command", required=False,
                           help="Run without a command to start the interactive (question/answer) mode")

    def cfg_args(sp):
        sp.add_argument("-c", "--config", help="YAML config (default: configs/default.yaml)")
        sp.add_argument("--set", action="append", metavar="KEY=VALUE",
                        help="Override config values, e.g. --set tiling.tile_size=1024 (repeatable)")
        sp.add_argument("--device", choices=["auto", "cuda", "cpu", "mps"])

    r = sub.add_parser("run", help="Extract features from one or more orthophotos")
    r.add_argument("-i", "--input", nargs="+", required=True, help="GeoTIFF file(s), folder(s) or glob(s)")
    r.add_argument("-o", "--output", help="Output folder (default: output.directory)")
    r.add_argument("-f", "--features", nargs="+", help="Only extract these configured features")
    r.add_argument("--formats", nargs="+", choices=["gpkg", "shp", "geojson", "parquet"])
    r.add_argument("--log-level")
    r.add_argument("--fail-fast", action="store_true", help="Stop the batch at the first failure")
    cfg_args(r)
    r.set_defaults(func=cmd_run)

    i = sub.add_parser("info", help="Show raster metadata (CRS, resolution, bands)")
    i.add_argument("-i", "--input", nargs="+", required=True)
    i.set_defaults(func=cmd_info)

    s = sub.add_parser("make-sample", help="Write the synthetic sample orthophoto + ground truth")
    s.add_argument("--out", default="examples/sample_data")
    s.add_argument("--size", type=int, default=1024)
    s.add_argument("--gsd", type=float, default=0.25)
    s.add_argument("--seed", type=int, default=7)
    s.add_argument("--nir", action="store_true", help="Add a 4th NIR band")
    s.set_defaults(func=cmd_make_sample)

    t = sub.add_parser("make-training-tiles", help="Cut image + vector labels into training tiles")
    t.add_argument("--image", required=True)
    t.add_argument("--labels", required=True, help="Vector labels (GPKG/SHP/GeoJSON)")
    t.add_argument("--layer")
    t.add_argument("--class-field", default="class")
    t.add_argument("--classes", nargs="+", required=True, help="Class names in priority order")
    t.add_argument("--out", required=True)
    t.add_argument("--tile-size", type=int, default=512)
    t.add_argument("--overlap", type=int, default=64)
    t.add_argument("--bands", type=int, nargs="+", default=[1, 2, 3])
    t.add_argument("--nir-band", type=int)
    t.add_argument("--target-gsd", type=float)
    t.add_argument("--line-width-m", type=float, default=6.0, help="Buffer width for line labels (roads)")
    t.add_argument("--val-fraction", type=float, default=0.15)
    t.add_argument("--min-labeled-fraction", type=float, default=0.0)
    t.set_defaults(func=cmd_tiles)

    tr = sub.add_parser("train", help="Fine-tune a segmentation model")
    tr.add_argument("--data", required=True, help="Folder from make-training-tiles")
    tr.add_argument("--out", required=True, help="Checkpoint path (.pt)")
    tr.add_argument("--arch", default="Unet", help="Unet, UnetPlusPlus, DeepLabV3Plus, FPN, Segformer, dinov2 ...")
    tr.add_argument("--encoder", default="resnet34")
    tr.add_argument("--epochs", type=int, default=50)
    tr.add_argument("--batch-size", type=int, default=8)
    tr.add_argument("--lr", type=float, default=3e-4)
    tr.add_argument("--workers", type=int, default=2)
    tr.add_argument("--device", choices=["auto", "cuda", "cpu", "mps"])
    tr.add_argument("--no-amp", action="store_true")
    tr.add_argument("--patience", type=int, default=10)
    tr.add_argument("--dinov2-backbone", "--dino-backbone", dest="dinov2_backbone", default="facebook/dinov2-small",
                    help="HF id of a DINOv2/DINOv3 ViT, e.g. facebook/dinov3-vitl16-pretrain-sat493m")
    tr.add_argument("--resume")
    tr.set_defaults(func=cmd_train)

    e = sub.add_parser("evaluate", help="Precision / recall / F1 / IoU against reference vectors")
    e.add_argument("--pred", required=True)
    e.add_argument("--pred-layer")
    e.add_argument("--truth", required=True)
    e.add_argument("--truth-layer")
    e.add_argument("--image", required=True, help="Orthophoto defining the evaluation grid")
    e.add_argument("--iou", type=float, default=0.5, help="Object matching IoU threshold")
    e.add_argument("--buffer-m", type=float, default=2.0, help="Tolerance for centerline metrics")
    e.add_argument("--out", help="Write the report as JSON")
    e.set_defaults(func=cmd_evaluate)

    sa = sub.add_parser("sam-assist", help="Outline objects from point/box prompts with SAM")
    sa.add_argument("--image", required=True)
    sa.add_argument("--prompts", required=True)
    sa.add_argument("--layer")
    sa.add_argument("--out", required=True)
    sa.add_argument("--crop", type=int, default=1024)
    cfg_args(sa)
    sa.set_defaults(func=cmd_sam)

    b = sub.add_parser("list-backends", help="List model backends")
    b.set_defaults(func=cmd_backends)

    g = sub.add_parser("gui", help="Desktop application (input/output pickers, layers panel)")
    g.add_argument("-c", "--config", help="YAML config (default: configs/default.yaml)")
    g.set_defaults(func=cmd_gui)

    w = sub.add_parser("interactive", help="Question/answer mode in the terminal")
    w.add_argument("-c", "--config", help="YAML config (default: configs/default.yaml)")
    w.set_defaults(func=cmd_interactive)

    u = sub.add_parser("ui", help="Launch the Streamlit (browser) application")
    u.add_argument("--port", type=int, default=8501)
    u.set_defaults(func=cmd_ui)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command is None:  # no arguments -> ask the user step by step
        args = build_parser().parse_args(["interactive"])
    if args.command not in ("run", "gui", "interactive"):
        setup_logging(getattr(args, "log_level", None) or "INFO")
    try:
        return int(args.func(args) or 0)
    except OrthoExtractError as exc:
        log.error("%s", exc)
        return 2
    except KeyboardInterrupt:
        log.warning("Interrupted - re-run the same command to resume from the tile cache.")
        return 130


if __name__ == "__main__":
    sys.exit(main())
