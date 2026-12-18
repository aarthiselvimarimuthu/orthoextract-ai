# Manual review and correction workflow

AI output always needs review before it becomes authoritative GIS data. The
outputs are designed for that:

* every feature has `confidence` and `review_status`
  (`needs_review` below `quality.low_confidence_review`, otherwise `unreviewed`);
* `qa_report.json` lists invalid geometries, overlapping polygons, road-network
  components and dangling ends per layer;
* probability rasters (`probabilities/*.tif`) show where the model was unsure.

## Step by step (QGIS 3.28+)
1. Open `qgis/load_for_review.py` in the QGIS Python console, set the orthophoto
   and GeoPackage paths, run it. Layers are styled by review status and
   `review_status` becomes a drop-down (unreviewed / accepted / corrected / rejected).
2. Work the **review queue** first: filter `"review_status" = 'needs_review'`,
   sort by `confidence`.
3. Fix geometry with the standard tools: *Vertex tool*, *Reshape features*,
   *Split features* (merged buildings), *Merge selected features* (split ones),
   *Delete* (false positives), *Add polygon* (misses). Enable snapping and
   *Avoid overlap* for buildings.
4. For missed objects, put points or rough boxes in a prompt layer and run
   ```bash
   orthoextract sam-assist --image ortho.tif --prompts prompts.gpkg --out sam.gpkg
   ```
   then copy the accepted polygons into the target layer.
5. Set `review_status` to `accepted` / `corrected` as you go.
6. Validate: *Vector › Geometry Tools › Check Validity* and the *Topology Checker*
   plugin (must not overlap, must not have gaps for road networks).
7. Measure the remaining error on a reference area with `orthoextract evaluate`.
8. Close the loop: corrected layers are excellent training data –
   `orthoextract make-training-tiles --labels corrected.gpkg ...` then `orthoextract train --resume`.

## Tips
* Don't edit the probability rasters; adjust `threshold` and rerun only the
  vectorisation (re-running `orthoextract run` reuses cached tiles when
  `runtime.keep_tile_cache: true`).
* Keep the original AI layer read-only and edit a copy so you can measure how much
  was corrected (a useful KPI for model improvement).
