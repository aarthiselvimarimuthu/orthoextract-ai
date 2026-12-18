"""Interactive terminal mode: asks for input, output, formats and layers.

Start with ``OrthoExtract_Wizard.bat`` (Windows), ``python -m orthoextract`` with no
arguments, or ``python -m orthoextract interactive``.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

from .catalog import FORMATS, STATUS_TEXT, apply_selection, crs_settings_for, describe_crs, layer_catalog
from .config import AppConfig, load_config
from .logging_utils import setup_logging

RASTER_EXT = {".tif", ".tiff", ".vrt", ".jp2", ".img"}
DEFAULT_CONFIG = Path(__file__).resolve().parent.parent / "configs" / "default.yaml"


# ----------------------------------------------------------------------------- parsing helpers (unit-tested)
def clean_path(text: str) -> str:
    """Strip quotes/whitespace that Windows adds when a file is dragged into the console."""
    return text.strip().strip('"').strip("'").strip()


def find_rasters(path: Path) -> list[Path]:
    if path.is_dir():
        return sorted(p for p in path.iterdir() if p.suffix.lower() in RASTER_EXT)
    return [path] if path.suffix.lower() in RASTER_EXT else []


def parse_choice(text: str, n: int, default: list[int]) -> list[int]:
    """Parse '1,3', '1 3', '2-5', 'all' into 1-based indices within 1..n."""
    text = text.strip().lower()
    if not text:
        return list(default)
    if text in ("all", "a", "*"):
        return list(range(1, n + 1))
    out: list[int] = []
    for part in text.replace(",", " ").split():
        if "-" in part:
            a, b = part.split("-", 1)
            rng = range(int(a), int(b) + 1)
        else:
            rng = [int(part)]
        for i in rng:
            if not 1 <= i <= n:
                raise ValueError(f"{i} is not between 1 and {n}")
            if i not in out:
                out.append(i)
    return out


# ----------------------------------------------------------------------------- prompts
def _ask(prompt: str, default: str = "") -> str:
    suffix = f" [{default}]" if default else ""
    try:
        val = input(f"{prompt}{suffix}: ")
    except EOFError:
        val = ""
    return val if val.strip() else default


def _ask_list(prompt, n, default):
    while True:
        try:
            return parse_choice(_ask(prompt, ",".join(map(str, default))), n, default)
        except ValueError as exc:
            print(f"  ! {exc}. Try again (e.g. 1,3 or 2-4 or all).")


def _hr(title=""):
    print("\n" + "=" * 70 + (f"\n {title}\n" + "=" * 70 if title else ""))


def interactive(config_path: str | None = None) -> int:
    setup_logging("WARNING")
    cfg: AppConfig = load_config(config_path or (DEFAULT_CONFIG if DEFAULT_CONFIG.exists() else None))
    from . import __version__

    _hr(f"OrthoExtract {__version__} - interactive mode   (Ctrl+C to quit)")

    # -------------------------------------------------------------- 1 input
    print("\nSTEP 1/4  INPUT")
    print("  Path of an orthophoto GeoTIFF, or a folder of them. (You can drag the file into this window.)")
    while True:
        p = Path(clean_path(_ask("  Input path")))
        if not str(p) or str(p) == ".":
            print("  ! Please enter a path.")
            continue
        if not p.exists():
            print(f"  ! Not found: {p}")
            continue
        inputs = find_rasters(p)
        if not inputs:
            print("  ! No GeoTIFF (.tif/.tiff) found there.")
            continue
        break

    crs_overrides: dict[Path, dict] = {}
    print(f"\n  {len(inputs)} image(s). Detected coordinate reference systems:")
    for img in inputs:
        info = describe_crs(img)
        gsd = info["pixel_size"][0]
        print(f"   - {img.name}: {info['width']} x {info['height']} px, {info['bands']} bands, "
              f"pixel {gsd:.4g} {info['units'] or ''}")
        print(f"       CRS: {info['crs_label']}   (source: {info['crs_source'] or 'none'})")
        manual = None
        while True:
            try:
                crs_overrides[img] = crs_settings_for(info, manual)
                break
            except ValueError as exc:
                print(f"     ! {exc}")
                manual = clean_path(_ask("     CRS for this image (e.g. EPSG:32643)")) or None
                if manual:
                    try:
                        from rasterio.crs import CRS

                        CRS.from_user_input(manual)
                    except Exception:
                        print(f"     ! '{manual}' is not a valid CRS")
                        manual = None
    print("  Output layers will use exactly the same CRS as each input image.")

    # -------------------------------------------------------------- 2 output
    print("\nSTEP 2/4  OUTPUT FOLDER")
    default_out = str((inputs[0].parent / "OrthoExtract_output").resolve())
    out_dir = Path(clean_path(_ask("  Output folder", default_out))).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)

    # -------------------------------------------------------------- 3 formats
    print("\nSTEP 3/4  OUTPUT FORMATS")
    keys = list(FORMATS)
    for i, k in enumerate(keys, 1):
        print(f"   {i}) {FORMATS[k]}")
    fmts = [keys[i - 1] for i in _ask_list("  Choose formats (e.g. 1,3)", len(keys), [1])]

    # -------------------------------------------------------------- 4 layers
    print("\nSTEP 4/4  LAYERS TO EXTRACT")
    weights: dict[str, str] = {}
    while True:
        cat = layer_catalog(apply_selection(cfg, [], None, weights))
        group = None
        for i, lay in enumerate(cat, 1):
            if lay.group != group:
                group = lay.group
                print(f"  {group}")
            mark = "  " if lay.ready else "x "
            print(f"   {mark}{i:2d}) {lay.label:<32} {STATUS_TEXT[lay.status]}")
        ready_idx = [i for i, lay in enumerate(cat, 1) if lay.ready]
        print("  (x = cannot run yet. Type 'm' to load a trained model file for those layers.)")
        ans = _ask("  Choose layers (e.g. 1,4,9 / all)", ",".join(map(str, ready_idx)))
        if ans.strip().lower() == "m":
            models = sorted({lay.model for lay in cat if lay.backend != "spectral"})
            for m in models:
                w = clean_path(_ask(f"   Trained model file (.pt) for '{m}' (Enter to skip)"))
                if w:
                    if Path(w).exists():
                        weights[m] = w
                    else:
                        print(f"   ! File not found: {w}")
            continue
        try:
            chosen = parse_choice(ans, len(cat), ready_idx)
        except ValueError as exc:
            print(f"  ! {exc}")
            continue
        if ans.strip().lower() in ("all", "a", "*"):
            chosen = ready_idx
        blocked = [cat[i - 1] for i in chosen if not cat[i - 1].ready]
        if blocked:
            for lay in blocked:
                print(f"  ! {lay.label}: {lay.detail}")
            print("  Remove those layers, or type 'm' to load a model.")
            continue
        if not chosen:
            print("  ! Choose at least one layer.")
            continue
        layers = [cat[i - 1].name for i in chosen]
        break

    # -------------------------------------------------------------- summary + run
    _hr("SUMMARY")
    print(f"  Input   : {', '.join(p.name for p in inputs)}")
    print(f"  Output  : {out_dir}")
    print(f"  Formats : {', '.join(fmts)}")
    print(f"  Layers  : {', '.join(layers)}")
    print("  CRS     : same as input")
    if _ask("\n  Start processing? (Y/n)", "Y").strip().lower() not in ("y", "yes"):
        print("Cancelled.")
        return 1

    from .pipeline import run_pipeline

    setup_logging("INFO", out_dir / "orthoextract.log")
    ok = 0
    for img in inputs:
        run_cfg = apply_selection(cfg, layers, fmts, weights)
        for k, v in crs_overrides[img].items():
            setattr(run_cfg.raster, k, v)
        _hr(f"Processing {img.name}")
        last = {}

        def progress(stage, frac, msg=""):
            pct = int(frac * 100)
            if last.get(stage) != pct // 10:
                last[stage] = pct // 10
                print(f"  {stage:<22} {pct:3d}%  {msg}", flush=True)

        try:
            res = run_pipeline(img, run_cfg, out_dir, progress)
        except Exception as exc:  # keep going with the next image
            print(f"  ! FAILED: {exc}")
            continue
        ok += 1
        print("\n  Layers written:")
        for name, n in res.summary["layers"].items():
            print(f"   - {name:<28} {n:6d} features")
        print("  Files:")
        for f in res.files:
            print(f"   - {f}")
    _hr(f"Finished: {ok}/{len(inputs)} image(s). Output folder: {out_dir}")
    if ok and sys.platform.startswith("win"):
        if _ask("  Open the output folder? (Y/n)", "Y").strip().lower() in ("y", "yes"):
            os.startfile(out_dir)  # type: ignore[attr-defined]
    return 0 if ok == len(inputs) else 1
