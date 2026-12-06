# OrthoExtract 2.0 – AI feature extraction from orthophotos

## Windows quick start (no terminal commands needed)

1. Unzip the project and open the `orthoextract` folder.
2. Double-click **`OrthoExtract.bat`**. The first time, it installs everything into
   a private `.venv` folder (this takes a few minutes). After that, the desktop app opens.
3. In the app:
   1. **Input:** pick a GeoTIFF, several GeoTIFFs, or a folder. The CRS is detected automatically
      from the GeoTIFF, or from a `.prj` sidecar. Outputs are always written in the **same CRS**.
      If a file has no CRS, the app asks you to enter one.
   2. **Output:** choose the output folder and tick the formats you want: GeoPackage, Shapefile, GeoJSON or GeoParquet.
   3. **Layers panel:** this lists every layer the system can extract, grouped into Built-up,
      Transport, Vegetation, and Water & land. Tick the layers you want. Layers marked *Needs a trained model*
      (such as buildings and roads) become available after you click **Load trained model (.pt)**.
   4. Click **Extract selected layers**. A progress bar, a log and a feature count for each layer appear.
      Click **Open output folder** to see the files.

You can also start it in other ways:
* **`OrthoExtract_Wizard.bat`** – the same steps as plain questions in a console window.
* In PowerShell, from this folder: `.\OrthoExtract.bat`, `.\OrthoExtract_Wizard.bat`, or
  `.\orthoextract run ...`. PowerShell needs the `.\` prefix to run files in the current folder,
  and none of these need `.venv` to be activated.
* `.\.venv\Scripts\python.exe -m orthoextract` with no arguments starts the question mode.


OrthoExtract turns high-resolution GeoTIFF orthophotos into **clean, georeferenced,
editable vector layers**: building footprints, road polygons and centerlines, tree
canopy and individual crowns, water bodies, swimming pools, and any other class
your models know about, such as parking, railways, bare land, agriculture,
sports grounds, construction, solar panels and sidewalks.

![before / after](examples/preview/01_before_after_spectral.png)

* **Modular AI.** Each feature picks its own model: a training-free spectral
  baseline, U-Net / U-Net++ / DeepLabV3+ / SegFormer (segmentation_models_pytorch),
  frozen DINOv2 / DINOv3-satellite backbones, Hugging Face SegFormer / Mask2Former,
  Ultralytics YOLO-seg, and SAM / SAM 2 refinement.
* **Full GIS workflow.** The pipeline reads CRS and resolution, cuts overlapping
  tiles, runs GPU/CPU inference, blends the tiles without seams, then vectorises,
  cleans topology, separates instances, regularises, bridges road gaps, computes
  attributes, reprojects and exports to **GPKG, SHP, GeoJSON and GeoParquet**.
* **Production concerns.** It handles large rasters with bounded memory, batch
  processing, resume after interruption, CUDA with CPU fallback, logging, a QA
  report, accuracy evaluation and a QGIS review workflow.
* **Interfaces.** You can use the CLI, the Streamlit app, or the Python API.

> **Honest scope.** Real-world accuracy depends on models trained on imagery like
> yours. Only the spectral baseline works without training, and it handles
> vegetation, water and pools; it does not detect buildings or roads. For buildings and roads, train a model on your
> labels (`make-training-tiles` → `train`) and measure it with `evaluate`. No
> accuracy is claimed for imagery that has not been tested.

---

## 1. Installation

```bash
# Linux / macOS
./install.sh                 # CPU: GIS pipeline + spectral baseline + UI
./install.sh --dl            # + PyTorch (CPU) and deep-learning backends
./install.sh --gpu cu126     # + PyTorch CUDA build (choose your tag at pytorch.org)
./install.sh --gpu cu126 --sam
source .venv/bin/activate

# Windows
install.bat                  &  install.bat dl   &  install.bat gpu cu126
.venv\Scripts\activate

# conda alternative
conda env create -f environment.yml && conda activate orthoextract && pip install -e . --no-deps
```
For GPU and CPU requirements, see [docs/INSTALL_GPU_CPU.md](docs/INSTALL_GPU_CPU.md).

## 2. Quick start (sample data)

```bash
bash scripts/run_example.sh          # Windows: scripts\run_example.bat
```
The script:
1. generates a synthetic 256 m × 256 m orthophoto at 0.25 m GSD in UTM 43N, with exact ground-truth vectors;
2. extracts tree canopy and crowns, grass, green spaces, water and pools with the spectral baseline;
3. evaluates the results against the ground truth (`examples/outputs/evaluation/*.json`);
4. if PyTorch is installed, builds training tiles from the truth, trains a small
   demo U-Net, extracts **buildings and roads with centerlines**, and evaluates them.

The demo model is trained and tested on the same synthetic scene, using a spatial hold-out only.
It shows that the workflow runs end to end; it does not measure real-world accuracy.

`examples/preview/` contains figures and metrics that were generated without the GIS stack
(`python scripts/make_preview_figures.py`). They show tiling and blending, the
spectral model, road cleaning, skeletonisation and gap bridging, and building separation.

## 3. Usage

### Command line
```bash
orthoextract info -i ortho.tif                                  # CRS, GSD, bands
orthoextract run  -i ortho.tif -o outputs                       # default config
orthoextract run  -i tiles/ "more/*.tif" -c configs/urban_deeplearning.yaml \
                  -f buildings roads tree_canopy --formats gpkg shp parquet \
                  --set tiling.batch_size=8 --set output.output_crs=EPSG:4326
orthoextract ui                                                 # Streamlit app
orthoextract list-backends
```
An interrupted run resumes from the tile cache when you rerun the same command.

### Training your own model (needed for buildings, roads and most urban classes)
```bash
# 1. labels: polygons (or road lines) with a 'class' field, digitised in QGIS
orthoextract make-training-tiles --image ortho.tif --labels labels.gpkg --class-field class \
    --classes road building tree water parking --out data/tiles --tile-size 512 --target-gsd 0.3
# 2. train (U-Net++, EfficientNet-B4 encoder, ImageNet-pretrained)
orthoextract train --data data/tiles --out models/urban_unet.pt --arch UnetPlusPlus \
    --encoder efficientnet-b4 --epochs 60 --batch-size 8
#    few labels? frozen satellite foundation backbone + head:
orthoextract train --data data/tiles --out models/urban_dino.pt --arch dino \
    --dino-backbone facebook/dinov3-vitl16-pretrain-sat493m
# 3. run with the model (configs/urban_deeplearning.yaml points to models/urban_unet.pt)
orthoextract run -i ortho.tif -c configs/urban_deeplearning.yaml
```

### Accuracy assessment
```bash
orthoextract evaluate --pred outputs/ortho/ortho.gpkg --pred-layer buildings \
    --truth reference.gpkg --truth-layer buildings --image ortho.tif --iou 0.5 --out eval.json
```
This reports pixel precision, recall, F1 and IoU; object precision, recall and F1 at an IoU threshold; and
centerline completeness and correctness. See [docs/ACCURACY.md](docs/ACCURACY.md).

### Python API
```python
from orthoextract.config import load_config
from orthoextract.pipeline import run_pipeline

cfg = load_config("configs/default.yaml", ["features.water.threshold=0.6"])
res = run_pipeline("ortho.tif", cfg, "outputs", progress=lambda s, f, m: print(s, f, m))
res.layers["tree_canopy"].plot()
```

### Streamlit app
Upload a GeoTIFF or give a local path. Then choose features, a model, a threshold and a
minimum mapping unit for each one, set the tile and batch sizes, GPU or CPU, and the output formats,
and click run. A progress bar tracks the job, and the results show before and after views,
a layer preview with an attribute table, the QA report, and ZIP or per-file downloads.

## 4. Outputs
`outputs/<image>/`
| File | Content |
|---|---|
| `<image>.gpkg` | One layer per feature: `buildings`, `roads`, `roads_centerlines`, `tree_canopy`, `water`, … |
| `<image>_shapefiles/*.shp`, `*_<layer>.geojson`, `*_<layer>.parquet` | The same layers in the other requested formats |
| `probabilities/prob_<model>_<class>.tif` | Blended class probabilities (uint8, 0–255) |
| `qa_report.json` | Counts, areas, coverage %, validity and overlap checks, road-network connectivity, timings |
| `config_used.yaml`, `orthoextract.log` | The resolved configuration and the processing log, for reproducibility |

**Attributes:** `feature_id`, `feature_class`, `confidence` (mean probability),
`area_m2`, `perimeter_m`, `extraction_model`, `processing_date`, `source_image` and
`review_status`. Roads add `est_width_m`, and centerlines add `width_m`, `road_class`,
`length_m` and `connector`. Canopy adds `crown_diam_m`. In shapefiles, field names are
shortened to 10 characters (`orthoextract/export/writers.py: SHP_FIELD_MAP`).
All outputs keep the orthophoto's CRS unless `output.output_crs` is set.

## 5. Configuration
Every parameter lives in YAML ([configs/default.yaml](configs/default.yaml), with comments).
Presets:
| File | Purpose |
|---|---|
| `default.yaml` | Works without weights (spectral classes); buildings and roads are defined but disabled |
| `urban_deeplearning.yaml` | A trained multi-class model for 15 feature classes plus SAM 2 refinement |
| `zero_shot_segformer.yaml` | A public ADE20K SegFormer as a quick zero-shot baseline (weak on nadir imagery) |
| `yolo_instances.yaml` | YOLO-seg instance models for buildings, pools and solar panels |
| `sample_synthetic.yaml` | Used by the example scripts |

Files can inherit from each other (`extends: default.yaml`), and you can override any value from the command line with
`--set a.b.c=value`. Distances are in metres and areas in m².

## 6. Project structure
```
orthoextract/
├── orthoextract/            # Python package
│   ├── config.py            # schema, validation, overrides
│   ├── pipeline.py          # end-to-end orchestration, batch processing
│   ├── cli.py               # command line
│   ├── raster/              # io (metadata, windowed reads), tiling, preprocessing
│   ├── models/              # spectral, smp/dino, segformer/mask2former, yolo, sam, registry
│   ├── inference/           # engine (batching, OOM fallback, merge), tile cache (resume)
│   ├── postprocess/         # morphology, instances, centerlines, geometry QC
│   ├── vector/              # raster→vector, layers + attributes + QA
│   ├── export/              # GPKG / SHP / GeoJSON / GeoParquet writers
│   ├── evaluation/          # metrics + evaluation against reference vectors
│   ├── training/            # label tiling, training loop
│   ├── sam_assist.py        # prompt-assisted mapping with SAM
│   └── sample_data.py       # synthetic orthophoto + ground truth
├── app/streamlit_app.py     # UI
├── configs/                 # YAML presets
├── docs/                    # architecture, models, accuracy, install, review, extending
├── qgis/load_for_review.py  # QGIS review styling + review_status widget
├── scripts/                 # example workflow, preview figure generator
├── tests/                   # pytest suite
├── examples/preview/        # pre-generated figures, metrics, GeoJSON previews
├── install.sh / install.bat / environment.yml
├── requirements.txt / requirements-core.txt / pyproject.toml
```

## 7. Testing
```bash
pytest -q
```
* `test_core.py`, `test_config.py` and `test_spectral_sample.py` need only NumPy, SciPy,
  scikit-image and OpenCV.
* `test_pipeline_e2e.py` needs the GIS stack. It runs the full pipeline on the
  synthetic orthophoto, then checks the CRS and bounds, the attributes, the output formats, resume behaviour and evaluation.
* `test_torch_models.py` needs PyTorch and smp. It runs a tiny training job and then loads the checkpoint for inference.

## 8. Documentation
* [Architecture](docs/ARCHITECTURE.md)
* [AI models: choice and limitations](docs/MODELS.md)
* [Accuracy assessment and improvement](docs/ACCURACY.md)
* [GPU / CPU installation](docs/INSTALL_GPU_CPU.md)
* [Manual review and correction](docs/MANUAL_CORRECTION.md)
* [Adding features and models](docs/EXTENDING.md)

## 9. Troubleshooting
| Symptom | Fix |
|---|---|
| `has no coordinate reference system` | Assign one (`gdal_edit.py -a_srs EPSG:xxxx ortho.tif`), or set `raster.allow_missing_crs: true` |
| `needs a trained checkpoint` | Train a model, or keep buildings and roads disabled (`default.yaml`) |
| CUDA out of memory | Lower `tiling.batch_size` or `tile_size`. The engine also retries automatically with batch size 1 |
| Seams between tiles | Increase `tiling.overlap` (for example to 25 % of the tile size) |
| Terraced houses merged | Lower `instances.min_separation_m`, train with a boundary class, or use YOLO-seg |
| Fragmented roads | Increase `morphology.close_radius_m` and `road.max_gap_m`, then check `network.components` in the QA report |
| Model warns about GSD | Set `raster.target_gsd` to the GSD the model was trained at |

Licence: MIT for this code. Model weights keep their own licences (DINOv3,
SAM and Ultralytics AGPL-3.0 among them). Check them before commercial use.
