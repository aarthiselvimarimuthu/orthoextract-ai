# Installation: GPU (CUDA) and CPU

## 1. Choose your path

| Setup | What works | Install |
|---|---|---|
| **CPU, no deep learning** | Full GIS pipeline, spectral baseline (vegetation, water, pools), vectorisation, export, evaluation, UI | `./install.sh` / `install.bat` |
| **CPU + PyTorch** | Everything, including trained models – slower (roughly 5–50× slower than a GPU, model dependent) | `./install.sh --dl` / `install.bat dl` |
| **NVIDIA GPU (CUDA)** | Everything at full speed, SAM refinement practical | `./install.sh --gpu cu126` / `install.bat gpu cu126` |
| **Apple Silicon (MPS)** | Inference with `runtime.device: mps` (some ops fall back to CPU) | `./install.sh --dl` |

Python 3.10–3.12 is recommended (3.13 works where all wheels exist).

## 2. NVIDIA GPU requirements
* An NVIDIA GPU with ≥ 6 GB VRAM (8–12 GB recommended; 16 GB+ for SAM ViT-H or
  DINOv3 ViT-L at batch size > 4).
* A recent NVIDIA **driver** – you do **not** need to install the CUDA toolkit
  separately; PyTorch wheels bundle the CUDA runtime.
* Pick the wheel tag that your driver supports from the selector at
  https://pytorch.org/get-started/locally/ (e.g. `cu126`, `cu128`). Check the
  driver with `nvidia-smi` (top-right shows the highest CUDA version supported).
* Verify:
  ```bash
  python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
  ```

## 3. CPU fallback
`runtime.device: auto` (default) uses CUDA → MPS → CPU automatically. If a GPU
run fails with "CUDA out of memory" the engine retries the batch one tile at a
time; to avoid it lower `tiling.batch_size` or `tiling.tile_size`. On CPU, use
`precision: fp32` (default behaviour) and smaller encoders (resnet34,
efficientnet-b0) for practical speed.

## 4. GDAL / rasterio notes
* `pip install rasterio` ships wheels with GDAL for Windows, macOS and Linux.
* If you need a system GDAL (e.g. for QGIS interoperability or exotic formats), use
  conda: `conda env create -f environment.yml`.
* Do not mix a pip-installed rasterio with a conda GDAL in the same environment.

## 5. Optional components
* SAM 2: `pip install "git+https://github.com/facebookresearch/sam2.git"`
  (checkpoints download from Hugging Face on first use, e.g. `facebook/sam2-hiera-large`).
* SAM v1: `pip install "git+https://github.com/facebookresearch/segment-anything.git"`
  and download `sam_vit_h_4b8939.pth`; set `sam.variant: sam`, `sam.checkpoint: <path>`.
* DINOv3 backbones are gated on Hugging Face: accept the licence on the model page
  and run `huggingface-cli login` (or set `HF_TOKEN`).
* Offline / air-gapped machines: download Hugging Face models once with
  `huggingface-cli download <id> --local-dir models/<id>` and use the local path as `weights`.
