# AI models: selection, rationale and limitations

No single model is best for every feature. OrthoExtract therefore lets every
feature class choose its own model (`features.<name>.model`), and every model can
serve several classes. This document explains which backend to use for what, and
what each one cannot do.

> **About accuracy.** None of the numbers in this project are accuracy claims for
> your imagery. Model quality depends on GSD, sensor, season, region, building
> styles and – above all – on training data that resembles your orthophotos.
> Measure it with `orthoextract evaluate` against reference data from your area.

## Recommended model per feature

| Feature | First choice | Why | Alternatives |
|---|---|---|---|
| Buildings | **U-Net++ / U-Net (smp) with EfficientNet-B4 or ResNet-50 encoder**, fine-tuned on local labels; watershed separation + regularisation; optional **SAM 2** refinement | Encoder-decoders with skip connections keep sharp edges at 0.1–0.5 m GSD; this family won or placed highly in SpaceNet building challenges | YOLO-seg / Mask2Former-instance when buildings touch a lot (terraces); DINOv3-SAT + head when labels are scarce |
| Roads (polygons + centerlines) | **DeepLabV3+ or U-Net (smp)** trained with road polygons (or buffered centerlines) | Atrous context (DeepLabV3+) helps bridge occlusions by trees/shadows; thin, long structures | SegFormer-MiT (global context), D-LinkNet-style models (DeepGlobe roads) can be added as smp-compatible checkpoints |
| Tree canopy | **Spectral baseline (NDVI if NIR, else ExG + texture)** for a first pass; **U-Net / SegFormer** fine-tuned for production; crowns by marker watershed | Vegetation is spectrally distinct, especially with NIR; the hard part is tree vs grass and shadowed canopy, which needs a learned model | DINOv3-SAT backbone + head (canopy is a strong use case for satellite-pretrained features) |
| Water, pools | Spectral baseline (NDWI with NIR) → trained U-Net | Water is spectrally simple; pools are small, bright-cyan, rectangular | YOLO-seg for pools |
| Land use / land cover (bare land, agriculture, construction, sports grounds) | **SegFormer-MiT or U-Net++** trained on LoveDA / OpenEarthMap style classes + local labels | These are context/texture classes; transformer context helps | Mask2Former (semantic) |
| Parking, sidewalks, railways, solar panels | Same multi-class smp model with extra classes (needs labels) | They need local examples; solar panels require ≤ 0.15 m GSD | YOLO-seg for solar panels |

## Backends implemented

### `spectral` – training-free baseline (models/spectral.py)
*Vegetation, tree canopy vs grass, water, swimming pools, shadow, bare/impervious.*
Uses NDVI/NDWI when an NIR band is configured, otherwise chromatic excess-green
(with a green > blue check to avoid algae-green water) and an **edge-robust texture
measure** (local mean of |brightness − median|) that responds to foliage clumps
but not to roof or shadow edges.
**Limitations:** cannot find buildings or roads; thresholds assume colour-balanced,
leaf-on imagery; shadowed grass next to trees and very smooth crowns (e.g. some
conifers at coarse GSD) are confused. Tune `models.spectral.params` or train a model.

### `smp` – segmentation_models_pytorch (models/torch_models.py)
U-Net, U-Net++, DeepLabV3+, FPN, PSPNet, LinkNet, MAnet, PAN, UPerNet and
SegFormer (with `mit_b0…b5` encoders), with hundreds of ImageNet-pretrained
encoders. This is the main production path: `orthoextract train` produces
checkpoints that store classes, GSD and normalisation, so inference is consistent
with training. Multi-band (RGB+NIR) input is supported.
**Limitations:** needs labelled data from your domain; semantic output (instances
are derived by watershed afterwards).

### `dino` / `dinov2` – frozen foundation backbone + trainable head
DINOv2 (`facebook/dinov2-small/base/large`) or **DINOv3 ViT** backbones, including
Meta's satellite-pretrained DINOv3 models (e.g. `facebook/dinov3-vitl16-pretrain-sat493m`,
trained on Maxar RGB orthorectified imagery at ~0.6 m; requires accepting the
DINOv3 licence on Hugging Face and `transformers>=4.56`). The backbone is frozen,
only a small convolutional head is trained, so a few hundred labelled tiles can be
enough. The image processor's own normalisation is used automatically.
**Limitations:** patch size 14/16 px limits boundary sharpness (combine with
`sam_refine` for buildings); RGB only; large backbones are slow on CPU.

### `segformer`, `mask2former` – Hugging Face checkpoints (models/hf_models.py)
Any semantic-segmentation checkpoint; classes selected by label name. Public
ADE20K / Cityscapes checkpoints are trained on street-level photos – on nadir
orthophotos they are a **rough zero-shot baseline only** (`configs/zero_shot_segformer.yaml`).
Fine-tuned checkpoints (e.g. on LoveDA/OpenEarthMap) saved with `save_pretrained`
plug in directly. Mask2Former semantic probabilities are computed from the
query class and mask logits.

### `yolo` – Ultralytics YOLO-seg (models/yolo_model.py)
Instance segmentation; good for countable objects (buildings, pools, solar
panels, vehicles in parking lots). COCO weights do **not** contain aerial classes;
fine-tune with `yolo segment train`. Instance polygons are rasterised with their
detection confidence and merged across tiles like any other model.

### SAM / SAM 2 (models/sam.py)
Class-agnostic boundary refinement (`features.<f>.sam_refine: true`) and
prompt-assisted mapping (`orthoextract sam-assist`). SAM decides *where an object's
edge is*, never *what* it is; a refined mask is only accepted when it agrees with the
prediction (IoU ≥ `sam.min_iou_with_prediction`). Heavy – use a GPU.
SAM 3 (Nov 2025) adds open-vocabulary text prompts ("building", "swimming pool");
it is not integrated yet but is a natural next backend for label bootstrapping.

### SpaceNet-trained models
SpaceNet winning solutions were published as code + weights for specific
cities/sensors (mostly 0.3 m WorldView, often 8-band). They are valuable as
*architectural recipes* (U-Net + boundary-aware loss, watershed post-processing –
both used here) but their weights rarely transfer to aerial orthophotos of a
different region/sensor without fine-tuning. Convert any such PyTorch model into
an OrthoExtract checkpoint (state_dict + classes + normalisation) or register a
custom backend (see EXTENDING.md).

### ResNet / EfficientNet
Used as **encoders** inside smp models (`--encoder resnet50`, `efficientnet-b4`,
`timm-regnety_032`, `tu-convnext_small` …), not as stand-alone segmenters.

## Choosing GSD, tile size and context
* Train and infer at the **same GSD** (`raster.target_gsd`); the checkpoint stores
  it and the engine warns on mismatch.
* Tile size × GSD should cover enough context: 512 px × 0.3 m ≈ 150 m works well for
  buildings and roads; use 128–160 px overlap.
* Flip TTA (`params.tta: true`) typically gives a small, consistent gain at ~3× cost.
