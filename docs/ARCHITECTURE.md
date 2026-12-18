# Architecture

![architecture](architecture.png)

(`architecture.svg` is the editable vector version.)

```mermaid
flowchart TD
    A[Orthophoto GeoTIFF] --> B[Raster input<br/>CRS, geotransform, nodata, stretch, resample]
    B --> C[Overlapping tiles<br/>threaded windowed reads]
    C --> D[Inference engine<br/>GPU/CPU, batches, TTA, SAM refine]
    M[(Model registry<br/>spectral, smp, dino, segformer,<br/>mask2former, yolo)] -.-> D
    D --> E[(Tile cache<br/>resume)]
    E --> F[Cosine-blended merge<br/>probability GeoTIFF per class]
    F --> G[Chunked vectorisation<br/>morphology, watershed, polygons, skeletons]
    G --> H[Geometry QC + attributes<br/>make_valid, MMU, regularise, gap bridging]
    H --> I[Export<br/>GPKG, SHP, GeoJSON, GeoParquet, QA report]
    I --> J[QGIS review / sam-assist]
    J -.corrections as labels.-> K[make-training-tiles + train]
    K -.checkpoint.-> M
    I --> L[evaluate: P/R/F1/IoU]
```

## Design decisions
* **Georeferencing is never re-derived.** Polygons are produced by
  `rasterio.features.shapes` with each chunk's exact affine transform, so output
  coordinates are in the orthophoto CRS by construction. Reprojection happens only
  at export, only if `output.output_crs` is set.
* **Ground units everywhere.** Thresholds are given in metres/m² and converted with
  the image's GSD (geographic CRSs are measured in a local UTM zone).
* **Bounded memory.** Tiles are read on demand; merging streams horizontal strips;
  vectorisation works in chunks with a halo and re-joins objects cut at chunk
  borders (only pieces from different chunks that share an edge).
* **Resumable.** Each tile result is cached atomically; a manifest fingerprint
  (image size/mtime + inference settings) decides whether the cache is reused.
* **Modular.** Features are configuration, models are plug-ins
  (`@register_backend`), and each feature chooses its own model.
