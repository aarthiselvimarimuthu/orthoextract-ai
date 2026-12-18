#!/usr/bin/env bash
# End-to-end example on the synthetic sample orthophoto.
#   Step 1  create sample GeoTIFF + ground-truth vectors
#   Step 2  extract vegetation / water / pools with the spectral baseline (no weights)
#   Step 3  evaluate against ground truth
#   Step 4  (if PyTorch is installed) train a small demo U-Net for buildings & roads,
#           extract them, and evaluate - demonstrates the full deep-learning workflow.
# NOTE: the demo model is trained and evaluated on the same synthetic scene
# (spatial hold-out only). Its scores show that the workflow works; they are NOT
# an accuracy estimate for real orthophotos.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=python3; [ -x .venv/bin/python ] && PY=.venv/bin/python
orthoextract() { "$PY" -m orthoextract "$@"; }

SAMPLE=examples/sample_data
OUT=examples/outputs
CFG=configs/sample_synthetic.yaml

echo "== 1. Sample data"
orthoextract make-sample --out "$SAMPLE"
orthoextract info -i "$SAMPLE/sample_orthophoto.tif"

echo "== 2. Spectral extraction"
orthoextract run -c "$CFG" -i "$SAMPLE/sample_orthophoto.tif" -o "$OUT"

echo "== 3. Evaluation (spectral baseline)"
mkdir -p "$OUT/evaluation"
GPKG="$OUT/sample_orthophoto/sample_orthophoto.gpkg"
for pair in "tree_canopy:tree_canopy" "water:water" "swimming_pools:swimming_pools"; do
  P=${pair%%:*}; T=${pair##*:}
  orthoextract evaluate --pred "$GPKG" --pred-layer "$P" --truth "$SAMPLE/sample_truth.gpkg" \
      --truth-layer "$T" --image "$SAMPLE/sample_orthophoto.tif" --out "$OUT/evaluation/$P.json" > /dev/null
  echo "   $P -> $OUT/evaluation/$P.json"
done

if "$PY" -c "import torch, segmentation_models_pytorch" 2>/dev/null; then
  echo "== 4a. Training tiles"
  orthoextract make-training-tiles --image "$SAMPLE/sample_orthophoto.tif" \
      --labels "$SAMPLE/sample_truth.gpkg" --layer training_labels --class-field class \
      --classes road building tree water swimming_pool --out examples/demo_tiles \
      --tile-size 256 --overlap 64 --val-fraction 0.25
  echo "== 4b. Train demo U-Net (a few minutes on CPU)"
  orthoextract train --data examples/demo_tiles --out examples/demo_model/demo_unet.pt \
      --arch Unet --encoder resnet18 --epochs 25 --batch-size 4 --patience 8
  echo "== 4c. Extract buildings + roads with the demo model"
  orthoextract run -c "$CFG" -i "$SAMPLE/sample_orthophoto.tif" -o "$OUT/deep" \
      -f buildings roads tree_canopy water \
      --set features.buildings.enabled=true --set features.roads.enabled=true
  DGPKG="$OUT/deep/sample_orthophoto/sample_orthophoto.gpkg"
  orthoextract evaluate --pred "$DGPKG" --pred-layer buildings --truth "$SAMPLE/sample_truth.gpkg" \
      --truth-layer buildings --image "$SAMPLE/sample_orthophoto.tif" --out "$OUT/evaluation/buildings_demo.json"
  orthoextract evaluate --pred "$DGPKG" --pred-layer roads_centerlines --truth "$SAMPLE/sample_truth.gpkg" \
      --truth-layer road_centerlines --image "$SAMPLE/sample_orthophoto.tif" --buffer-m 2 \
      --out "$OUT/evaluation/centerlines_demo.json"
else
  echo "== 4. Skipped (PyTorch / segmentation-models-pytorch not installed: ./install.sh --dl)"
fi
echo "Done. Open $OUT/**/*.gpkg in QGIS (see qgis/load_for_review.py)."
