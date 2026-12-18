# Accuracy assessment and how to improve extraction quality

## Measuring accuracy (do this before trusting any output)
1. Digitise reference data for a few representative areas **not used for
   training** (different neighbourhoods, roof types, seasons).
2. Run extraction on those areas.
3. Evaluate:
   ```bash
   orthoextract evaluate --pred out.gpkg --pred-layer buildings \
       --truth reference.gpkg --truth-layer buildings --image ortho.tif --iou 0.5 --out eval.json
   orthoextract evaluate --pred out.gpkg --pred-layer roads_centerlines \
       --truth reference.gpkg --truth-layer centerlines --image ortho.tif --buffer-m 2
   ```
4. Report per feature:
   * **Pixel level** – precision, recall, F1, IoU.
   * **Object level** – one-to-one matching at IoU ≥ 0.5 (SpaceNet convention):
     object precision / recall / F1 and mean IoU of matched objects. This is what
     matters for building counts.
   * **Centerlines** – completeness, correctness and quality within a buffer
     (Wiedemann et al.): use 1–3 m depending on GSD and how roads were digitised.

`confidence` in the outputs is the model's mean probability inside a feature, not
a measured accuracy. Calibrate `quality.low_confidence_review` on your evaluation
set (e.g. choose the value below which most false positives fall).

## Recommendations for better results (roughly in order of impact)

**Data**
1. **Fine-tune on local labels.** 300–1,000 well-labelled 512 px tiles from your own
   orthophotos usually matter more than the choice of architecture. Correct AI
   output in QGIS and feed it back (`make-training-tiles --labels corrected.gpkg`).
2. **Label consistently**: one convention for roof overhangs, building parts,
   road edges (kerb vs carriageway), tree crowns vs hedges.
3. **Cover the variation**: roof materials, shadows, dense vs sparse areas,
   leaf-on/off, different flight dates.
4. **Use NIR when available** (`raster.nir_band`) – it strongly helps vegetation and water.
5. Add a **building-boundary class** (a 2–3 px ring around each footprint) when
   training; then subtract it before vectorising. This is the most effective fix for
   merged terraced houses.

**Model & inference**
6. Match `raster.target_gsd` to the training GSD.
7. Use 25 % tile overlap with cosine blending (default) to remove seams.
8. Enable flip TTA (`models.<m>.params.tta: true`).
9. Try U-Net++ with EfficientNet-B4/B5 for buildings, DeepLabV3+ for roads,
   DINOv3-SAT + head when labels are scarce.
10. Enable `sam_refine` for buildings and pools when boundaries look blobby.

**Post-processing**
11. Tune per-feature `threshold` on the evaluation set (precision/recall trade-off).
12. Set the minimum mapping unit (`min_area_m2`) to your mapping specification.
13. Buildings: `instances.min_separation_m` (lower → more splits), `regularize`
    rectangularity (higher → fewer rectangles).
14. Roads: `morphology.close_radius_m` and `road.max_gap_m` bridge occlusions;
    `spur_length_m` removes skeleton hairs; check `network.components` in
    `qa_report.json` – a well-connected network should have few components.
15. Vegetation: `subtract` water/pools from canopy, use `smooth: true`.

**Process**
16. Review low-confidence features first (`review_status = needs_review`).
17. Re-evaluate after every retraining round and keep the evaluation set fixed.
