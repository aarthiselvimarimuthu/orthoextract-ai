# Adding feature classes and models

## A new feature class (no code)
Any output class of any configured model can become a vector layer:

```yaml
features:
  playgrounds:
    model: urban             # a model whose checkpoint has a "playground" class
    source: playground
    threshold: 0.5
    min_area_m2: 30
    simplify_tolerance_m: 0.3
    regularize: {enabled: true, rectangularity_threshold: 0.75}
```

Options per feature: `geometry` (`polygon` or `line`), `morphology`, `instances`
(watershed separation), `regularize` (rectilinear outlines), `smooth`
(natural shapes), `road` (centerlines, gap bridging, width classes), `canopy`
(individual crowns), `subtract` (remove other features' pixels), `sam_refine`.

To get the class from a trained model, include it in
`make-training-tiles --classes ... playground` and retrain.

## A new model backend (a few lines of code)
```python
import numpy as np
from orthoextract.models import Segmenter, register_backend

@register_backend("my_model")
class MySegmenter(Segmenter):
    backend = "my_model"

    def __init__(self, name, cfg, device="cpu", precision="fp32"):
        super().__init__(name, cfg, device, precision)
        self.net = load_my_network(cfg.weights).to(device).eval()

    @property
    def class_names(self):
        return ["building", "road"]

    def predict(self, batch):            # (B, C, H, W) float32 in [0, 1]
        probs = run_my_network(self.net, batch)  # -> (B, 2, H, W)
        return {"building": probs[:, 0], "road": probs[:, 1]}
```
Import the module before running the pipeline (e.g. in a small wrapper script)
and add `ModelConfig.backend` value `my_model` to the `Backend` literal in
`config.py` (or relax it to `str`).

## Module map
| Module | Responsibility |
|---|---|
| `config.py` | YAML schema, validation, `extends`, overrides, inference fingerprint |
| `raster/io.py` | metadata, CRS checks, working grid / resampling, threaded windowed reads |
| `raster/tiling.py` | overlapping tile grid, blending windows |
| `raster/preprocessing.py` | stretch, normalisation |
| `models/*` | backends + registry, SAM wrapper |
| `inference/engine.py` | batching, prefetch, OOM fallback, SAM refinement, strip-wise merge |
| `inference/tile_cache.py` | atomic per-tile cache and manifest (resume) |
| `postprocess/morphology.py` | thresholding, opening/closing, holes, MMU |
| `postprocess/instances.py` | marker-controlled watershed, per-instance stats |
| `postprocess/centerlines.py` | skeleton graph, spur pruning, widths, gap bridging, network stats |
| `postprocess/geometry.py` | make_valid, holes, smoothing, regularisation, duplicates, topology |
| `vector/vectorize.py` | chunked raster → vector with exact georeferencing |
| `vector/layers.py` | metric conversions, attributes, QA |
| `export/writers.py` | GPKG / SHP / GeoJSON / GeoParquet |
| `evaluation/*` | pixel, object and line metrics; evaluation against reference vectors |
| `training/*` | label rasterisation / tiling, training loop |
| `pipeline.py` | orchestration, QA report, batch processing |
| `cli.py`, `app/streamlit_app.py` | user interfaces |
