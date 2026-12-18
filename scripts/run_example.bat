@echo off
REM End-to-end example on the synthetic sample (see run_example.sh for details)
setlocal
cd /d "%~dp0.."
set PY=python
if exist ".venv\Scripts\python.exe" set PY=.venv\Scripts\python.exe
set OE=%PY% -m orthoextract
set SAMPLE=examples\sample_data
set OUT=examples\outputs
set CFG=configs\sample_synthetic.yaml
set GPKG=%OUT%\sample_orthophoto\sample_orthophoto.gpkg

echo == 1. Sample data
%OE% make-sample --out %SAMPLE% || exit /b 1

echo == 2. Spectral extraction
%OE% run -c %CFG% -i %SAMPLE%\sample_orthophoto.tif -o %OUT% || exit /b 1

echo == 3. Evaluation
if not exist %OUT%\evaluation mkdir %OUT%\evaluation
for %%L in (tree_canopy water swimming_pools) do (
  %OE% evaluate --pred %GPKG% --pred-layer %%L --truth %SAMPLE%\sample_truth.gpkg --truth-layer %%L --image %SAMPLE%\sample_orthophoto.tif --out %OUT%\evaluation\%%L.json >nul
)

%PY% -c "import torch, segmentation_models_pytorch" 2>nul
if errorlevel 1 (
  echo == 4. Skipped: install deep-learning extras with  install.bat dl
  goto :done
)
echo == 4a. Training tiles
%OE% make-training-tiles --image %SAMPLE%\sample_orthophoto.tif --labels %SAMPLE%\sample_truth.gpkg --layer training_labels --class-field class --classes road building tree water swimming_pool --out examples\demo_tiles --tile-size 256 --overlap 64 --val-fraction 0.25 || exit /b 1
echo == 4b. Train demo U-Net
%OE% train --data examples\demo_tiles --out examples\demo_model\demo_unet.pt --arch Unet --encoder resnet18 --epochs 25 --batch-size 4 --patience 8 || exit /b 1
echo == 4c. Extract with the demo model
%OE% run -c %CFG% -i %SAMPLE%\sample_orthophoto.tif -o %OUT%\deep -f buildings roads tree_canopy water --set features.buildings.enabled=true --set features.roads.enabled=true || exit /b 1
%OE% evaluate --pred %OUT%\deep\sample_orthophoto\sample_orthophoto.gpkg --pred-layer buildings --truth %SAMPLE%\sample_truth.gpkg --truth-layer buildings --image %SAMPLE%\sample_orthophoto.tif --out %OUT%\evaluation\buildings_demo.json

:done
echo Done. Outputs in %OUT%
endlocal
