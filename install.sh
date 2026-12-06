#!/usr/bin/env bash
# OrthoExtract installer for Linux / macOS
#   ./install.sh            -> CPU-only (spectral baseline + full GIS pipeline + UI)
#   ./install.sh --dl       -> + PyTorch (CPU build) and deep-learning backends
#   ./install.sh --gpu cu126  -> + PyTorch CUDA build (pick the tag matching your driver at pytorch.org)
#   ./install.sh --gpu cu126 --sam  -> + Segment Anything 2
set -euo pipefail

PY=${PYTHON:-python3}
VENV=${VENV:-.venv}
DL=0; GPU=""; SAM=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --dl) DL=1 ;;
    --gpu) DL=1; GPU="$2"; shift ;;
    --sam) SAM=1 ;;
    -h|--help) sed -n '2,7p' "$0"; exit 0 ;;
    *) echo "Unknown option $1"; exit 1 ;;
  esac
  shift
done

"$PY" - <<'EOF'
import sys
if sys.version_info < (3, 10):
    sys.exit("Python >= 3.10 is required (found %s)" % sys.version.split()[0])
EOF

echo ">> Creating virtual environment in $VENV"
"$PY" -m venv "$VENV"
# shellcheck disable=SC1091
source "$VENV/bin/activate"
python -m pip install --upgrade pip wheel

echo ">> Installing core GIS stack"
pip install -r requirements-core.txt

if [[ $DL -eq 1 ]]; then
  if [[ -n "$GPU" ]]; then
    echo ">> Installing PyTorch with CUDA ($GPU)"
    pip install torch torchvision --index-url "https://download.pytorch.org/whl/$GPU"
  else
    echo ">> Installing PyTorch (CPU build)"
    pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
  fi
  pip install "segmentation-models-pytorch>=0.3.3" "timm>=0.9" "transformers>=4.40" "ultralytics>=8.2"
fi
if [[ $SAM -eq 1 ]]; then
  echo ">> Installing SAM 2"
  pip install "git+https://github.com/facebookresearch/sam2.git"
fi

pip install -e . --no-deps
echo ">> Verifying"
python - <<'EOF'
import rasterio, geopandas, shapely
print("rasterio", rasterio.__version__, "| GDAL", rasterio.__gdal_version__)
print("geopandas", geopandas.__version__, "| shapely", shapely.__version__)
try:
    import torch
    print("torch", torch.__version__, "| CUDA available:", torch.cuda.is_available())
except ImportError:
    print("torch not installed (CPU spectral baseline only)")
EOF
echo
echo "Done. Activate with:  source $VENV/bin/activate"
echo "Try the sample:       bash scripts/run_example.sh"
echo "Start the UI:         orthoextract ui"
