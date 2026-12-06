# Changelog

## 2.0.0
* **Desktop app** (`OrthoExtract.bat`, `python -m orthoextract gui`):
  * file and folder pickers for the input and the output folder;
  * format checkboxes (GPKG, SHP, GeoJSON, GeoParquet);
  * the detected CRS is displayed, and output always uses the input CRS;
  * a **Layers panel** that groups every extractable layer with its readiness status;
  * a "Load trained model" button that unlocks the deep-learning layers;
  * progress bar, live log, results table and an "Open output folder" button.
* **Interactive mode** (`OrthoExtract_Wizard.bat`, or `orthoextract` with no arguments): the same
  four steps as questions in the terminal. Dragged-in paths, `1,3` / `2-5` / `all` selections and
  several images are all supported.
* **Automatic CRS detection:** the CRS is read from the GeoTIFF or `.aux.xml`, with a `.prj` sidecar
  as fallback, or entered manually (`raster.assume_crs`). A CRS stored in the file always wins.
* **Output CRS is the input CRS:** the app and the wizard force `output.output_crs = null`.
* All 15 layer types are now listed in `configs/default.yaml`, with `label` and `group` fields.
* Windows launchers no longer need `.venv` activation (they call `.venv\Scripts\python.exe -m orthoextract`).
  `orthoextract.cmd` makes `.\orthoextract ...` work in PowerShell.
* `run_example.bat` and `run_example.sh` work without activation.
* The Streamlit app gains an output-folder field, CRS detection and layer status.
* New tests: `tests/test_v2_interactive.py`.

## 1.0.0
* First release: tiled inference pipeline, model backends, vectorisation, QC, export, training,
  evaluation, Streamlit UI.
