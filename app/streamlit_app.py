"""OrthoExtract - Streamlit user interface.

Run with:  streamlit run app/streamlit_app.py   (or: orthoextract ui)
For orthophotos larger than 200 MB either enter a local file path instead of
uploading, or start with --server.maxUploadSize 4000.
"""

from __future__ import annotations

import io
import json
import sys
import tempfile
import zipfile
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from orthoextract.config import AppConfig, load_config  # noqa: E402
from orthoextract.exceptions import OrthoExtractError  # noqa: E402
from orthoextract.logging_utils import setup_logging  # noqa: E402

st.set_page_config(page_title="OrthoExtract", page_icon="🛰️", layout="wide")
setup_logging("INFO")

CONFIG_DIR = ROOT / "configs"
WORK = Path(tempfile.gettempdir()) / "orthoextract_ui"
WORK.mkdir(exist_ok=True)


# ----------------------------------------------------------------------------- helpers
@st.cache_data(show_spinner=False)
def raster_preview(path: str, bands: tuple, mtime: float):
    from orthoextract.config import RasterConfig
    from orthoextract.raster.io import RasterSource

    with RasterSource(path, RasterConfig(bands=list(bands), allow_missing_crs=True)) as src:
        return src.read_preview(1200), src.info.summary(), tuple(src.info.bounds)


def overlay_figure(preview, bounds, layers: dict, selected: list[str]):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 8))
    left, bottom, right, top = bounds
    ax.imshow(preview, extent=(left, right, bottom, top))
    palette = ["#e6194b", "#ffe119", "#4363d8", "#f58231", "#42d4f4", "#f032e6", "#bfef45", "#fabed4",
               "#469990", "#dcbeff", "#9a6324", "#fffac8"]
    for i, name in enumerate(selected):
        gdf = layers[name]
        if len(gdf) == 0:
            continue
        color = palette[i % len(palette)]
        if gdf.geom_type.iloc[0].endswith("LineString"):
            gdf.plot(ax=ax, color=color, linewidth=1.5, label=name)
        else:
            gdf.boundary.plot(ax=ax, color=color, linewidth=0.9, label=name)
    ax.set_xlim(left, right)
    ax.set_ylim(bottom, top)
    ax.set_axis_off()
    if selected:
        ax.legend(loc="lower right", fontsize=8, framealpha=0.8)
    fig.tight_layout()
    return fig


def zip_dir(folder: Path) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for p in folder.rglob("*"):
            if p.is_file() and "_work" not in p.parts:
                zf.write(p, p.relative_to(folder))
    return buf.getvalue()


# ----------------------------------------------------------------------------- sidebar: config
st.sidebar.title("🛰️ OrthoExtract")
st.sidebar.caption("AI feature extraction from orthophotos")

cfg_files = sorted(p.name for p in CONFIG_DIR.glob("*.yaml"))
cfg_name = st.sidebar.selectbox("Configuration preset", cfg_files,
                                index=cfg_files.index("default.yaml") if "default.yaml" in cfg_files else 0)
custom_cfg = st.sidebar.file_uploader("…or upload a YAML config", type=["yaml", "yml"])
try:
    if custom_cfg is not None:
        p = WORK / custom_cfg.name
        p.write_bytes(custom_cfg.getvalue())
        base_cfg = load_config(p)
    else:
        base_cfg = load_config(CONFIG_DIR / cfg_name)
except OrthoExtractError as exc:
    st.sidebar.error(str(exc))
    st.stop()

with st.sidebar.expander("Processing", expanded=True):
    device = st.selectbox("Device", ["auto", "cuda", "cpu", "mps"], index=0)
    tile = st.select_slider("Tile size (px)", [256, 384, 512, 640, 768, 1024], value=base_cfg.tiling.tile_size)
    overlap = st.slider("Tile overlap (px)", 0, tile // 2 - 1, min(base_cfg.tiling.overlap, tile // 2 - 1), step=16)
    batch = st.number_input("Batch size", 1, 64, base_cfg.tiling.batch_size)
    tgsd = st.number_input("Resample to GSD (m/px, 0 = native)", 0.0, 10.0, float(base_cfg.raster.target_gsd or 0.0),
                           step=0.05)
    bands = st.text_input("RGB bands (1-based)", ",".join(map(str, base_cfg.raster.bands)))
    nir = st.number_input("NIR band (0 = none)", 0, 32, int(base_cfg.raster.nir_band or 0))
    resume = st.checkbox("Resume from tile cache", base_cfg.runtime.resume)

with st.sidebar.expander("Output", expanded=True):
    from orthoextract.catalog import FORMATS

    out_folder = st.text_input("Output folder", str(Path.home() / "OrthoExtract_output"))
    formats = st.multiselect("Formats", list(FORMATS), base_cfg.output.formats, format_func=lambda k: FORMATS[k])
    st.caption("Output CRS: always the same as the input orthophoto (detected automatically).")
    write_prob = st.checkbox("Write probability rasters", base_cfg.output.write_probability_rasters)

# ----------------------------------------------------------------------------- input
st.header("1 · Orthophoto")
c1, c2 = st.columns([2, 1])
with c1:
    up = st.file_uploader("Upload GeoTIFF", type=["tif", "tiff"])
    local = st.text_input("…or local path (recommended for large files)")
image_path = None
if up is not None:
    image_path = WORK / up.name
    if not image_path.exists() or image_path.stat().st_size != up.size:
        image_path.write_bytes(up.getvalue())
elif local:
    image_path = Path(local).expanduser()
    if not image_path.exists():
        st.error(f"File not found: {image_path}")
        image_path = None
with c2:
    if st.button("Generate synthetic sample"):
        from orthoextract.sample_data import write_sample

        info = write_sample(WORK / "sample")
        st.session_state["sample"] = info["image"]
    if "sample" in st.session_state and image_path is None:
        image_path = Path(st.session_state["sample"])
        st.info(f"Using sample: {image_path.name}")

preview = summary = bounds = None
crs_info: dict = {}
manual_crs = None
if image_path is not None:
    try:
        bands_t = tuple(int(b) for b in bands.split(",") if b.strip())
        preview, summary, bounds = raster_preview(str(image_path), bands_t, image_path.stat().st_mtime)
        from orthoextract.catalog import describe_crs

        crs_info = describe_crs(image_path)
        with c2:
            if crs_info["has_crs"]:
                st.success(f"CRS detected: {crs_info['crs_label']} (from {crs_info['crs_source']})")
            else:
                st.error("No CRS found in the file.")
                manual_crs = st.text_input("Enter the CRS (e.g. EPSG:32643)")
            st.json(summary, expanded=False)
    except Exception as exc:  # show any reading error in the UI
        st.error(f"Cannot read raster: {exc}")
        image_path = None

# ----------------------------------------------------------------------------- features & models
st.header("2 · Features and models")
feat_names = list(base_cfg.features)
default_on = [n for n, f in base_cfg.features.items() if f.enabled]
from orthoextract.catalog import STATUS_TEXT, layer_catalog  # noqa: E402

_cat = {lay.name: lay for lay in layer_catalog(base_cfg)}
st.caption("Layers marked ✗ need a trained model (set its weights under 'Model weights').")
chosen = st.multiselect(
    "Layers to extract", feat_names, [n for n in default_on if _cat[n].ready],
    format_func=lambda n: f"{'✓' if _cat[n].ready else '✗'} {_cat[n].label}  ·  {_cat[n].group}"
                          + ("" if _cat[n].ready else f"  ({STATUS_TEXT[_cat[n].status]})"))
model_names = list(base_cfg.models)
feat_over: dict[str, dict] = {}
cols = st.columns(3)
for i, name in enumerate(chosen):
    f = base_cfg.features[name]
    with cols[i % 3].expander(f"⚙️ {name}", expanded=False):
        m = st.selectbox("Model", model_names, model_names.index(f.model), key=f"m_{name}")
        thr = st.slider("Confidence threshold", 0.05, 0.95, float(f.threshold), 0.05, key=f"t_{name}")
        mmu = st.number_input("Min. mapping unit (m²)", 0.0, 1e6, float(f.min_area_m2), key=f"a_{name}")
        simp = st.number_input("Simplify tolerance (m)", 0.0, 10.0, float(f.simplify_tolerance_m), 0.1, key=f"s_{name}")
        sam = st.checkbox("SAM boundary refinement", f.sam_refine, key=f"sam_{name}")
        feat_over[name] = {"model": m, "threshold": thr, "min_area_m2": mmu, "simplify_tolerance_m": simp,
                           "sam_refine": sam}

with st.expander("Model weights", expanded=False):
    model_over = {}
    for mn, mc in base_cfg.models.items():
        if mc.backend == "spectral":
            st.caption(f"**{mn}** – spectral baseline (no weights)")
            continue
        model_over[mn] = st.text_input(f"{mn} ({mc.backend}) weights", mc.weights or "", key=f"w_{mn}")
    sam_on = st.checkbox("Enable SAM", base_cfg.sam.enabled)
    sam_ckpt = st.text_input("SAM checkpoint / HF id", base_cfg.sam.checkpoint or "")

# ----------------------------------------------------------------------------- run
st.header("3 · Run")
run = st.button("🚀 Extract features", type="primary", disabled=image_path is None or not chosen)
if run:
    data = json.loads(base_cfg.model_dump_json())
    data["runtime"].update(device=device, resume=resume)
    data["tiling"].update(tile_size=int(tile), overlap=int(overlap), batch_size=int(batch))
    data["raster"].update(target_gsd=tgsd or None, bands=[int(b) for b in bands.split(",") if b.strip()],
                          nir_band=int(nir) or None)
    data["output"].update(formats=formats or ["gpkg"], output_crs=None, geojson_rfc7946=False,
                          write_probability_rasters=write_prob)
    try:
        from orthoextract.catalog import crs_settings_for

        data["raster"].update(crs_settings_for(crs_info, manual_crs or None))
    except ValueError as exc:
        st.error(str(exc))
        st.stop()
    data["sam"].update(enabled=sam_on, checkpoint=sam_ckpt or None)
    for mn, w in model_over.items():
        data["models"][mn]["weights"] = w or None
    for n in data["features"]:
        data["features"][n]["enabled"] = n in chosen
        if n in feat_over:
            data["features"][n].update(feat_over[n])
    try:
        cfg = AppConfig.model_validate(data)
    except Exception as exc:
        st.error(f"Invalid settings: {exc}")
        st.stop()

    bar = st.progress(0.0, "Starting…")
    status = st.empty()

    def progress(stage, frac, msg=""):
        bar.progress(min(max(frac, 0.0), 1.0), f"{stage}: {int(frac * 100)}%")
        status.caption(f"{stage} – {msg}")

    from orthoextract.pipeline import run_pipeline

    try:
        with st.spinner("Processing…"):
            res = run_pipeline(image_path, cfg, Path(out_folder).expanduser(), progress)
        st.session_state["result"] = res
        st.success(f"Done in {res.summary['timings']['total_s']} s → {res.output_dir}")
    except OrthoExtractError as exc:
        st.error(str(exc))
    except Exception as exc:
        st.exception(exc)

# ----------------------------------------------------------------------------- results
res = st.session_state.get("result")
if res is not None:
    st.header("4 · Results")
    layers = res.layers
    names = list(layers)
    sel = st.multiselect("Layers to display", names, names)
    left, right = st.columns(2)
    if preview is not None and bounds is not None:
        with left:
            st.subheader("Before")
            st.image(preview, use_container_width=True)
        with right:
            st.subheader("After")
            st.pyplot(overlay_figure(preview, bounds, layers, sel))
    st.subheader("Layer summary")
    st.dataframe([{"layer": k, "features": len(v), **({"total_area_m2": round(float(v["area_m2"].sum()), 1)}
                                                       if "area_m2" in v else {})} for k, v in layers.items()])
    pick = st.selectbox("Inspect attributes", names) if names else None
    if pick:
        st.dataframe(layers[pick].drop(columns="geometry").head(500))
    with st.expander("Quality report"):
        st.json(res.summary.get("quality", {}))
    st.subheader("Export")
    st.download_button("⬇️ Download all outputs (ZIP)", zip_dir(res.output_dir),
                       file_name=f"{Path(res.image).stem}_vectors.zip", mime="application/zip")
    for f in res.files:
        f = Path(f)
        if f.suffix in (".gpkg", ".geojson", ".parquet") and f.exists():
            st.download_button(f"⬇️ {f.name}", f.read_bytes(), file_name=f.name, key=str(f))
