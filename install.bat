@echo off
REM OrthoExtract installer for Windows
REM   install.bat              -> CPU-only (spectral baseline + full GIS pipeline + UI)
REM   install.bat dl           -> + PyTorch (CPU build) and deep-learning backends
REM   install.bat gpu cu126    -> + PyTorch CUDA build (pick the tag for your driver at pytorch.org)
setlocal
set MODE=%1
set CUDA=%2
if "%CUDA%"=="" set CUDA=cu126
if "%PYTHON%"=="" set PYTHON=python

%PYTHON% -c "import sys; sys.exit(0 if sys.version_info >= (3,10) else 1)" || (echo Python 3.10+ required & exit /b 1)

echo ^>^> Creating virtual environment .venv
%PYTHON% -m venv .venv || exit /b 1
call .venv\Scripts\activate.bat
python -m pip install --upgrade pip wheel

echo ^>^> Installing core GIS stack
pip install -r requirements-core.txt || exit /b 1

if /I "%MODE%"=="gpu" (
  echo ^>^> Installing PyTorch with CUDA %CUDA%
  pip install torch torchvision --index-url https://download.pytorch.org/whl/%CUDA% || exit /b 1
  pip install "segmentation-models-pytorch>=0.3.3" "timm>=0.9" "transformers>=4.40" "ultralytics>=8.2"
)
if /I "%MODE%"=="dl" (
  echo ^>^> Installing PyTorch CPU build
  pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu || exit /b 1
  pip install "segmentation-models-pytorch>=0.3.3" "timm>=0.9" "transformers>=4.40" "ultralytics>=8.2"
)

pip install -e . --no-deps || echo (editable install skipped - the launchers do not need it)
python -c "import tkinter" 2>nul || echo WARNING: tkinter missing - reinstall Python from python.org with "tcl/tk and IDLE" ticked to use the desktop app.
python -c "import rasterio, geopandas; print('rasterio', rasterio.__version__, 'GDAL', rasterio.__gdal_version__)"
python -c "import torch; print('torch', torch.__version__, 'CUDA:', torch.cuda.is_available())" 2>nul || echo torch not installed (CPU spectral baseline only)

echo.
echo Done.
echo   Desktop app:     double-click OrthoExtract.bat      (or: .\OrthoExtract.bat in PowerShell)
echo   Question mode:   double-click OrthoExtract_Wizard.bat
echo   Sample workflow: .\scripts\run_example.bat
endlocal
