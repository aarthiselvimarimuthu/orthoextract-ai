"""OrthoExtract - AI-powered automatic feature extraction from orthophoto imagery.

Converts high-resolution GeoTIFF orthophotos into georeferenced, editable vector
layers (buildings, roads, road centerlines, tree canopy, water, and any other
configured feature class).

Heavy optional dependencies (torch, rasterio, geopandas, transformers, ...) are
imported lazily inside the modules that need them, so lightweight parts of the
package (tiling, morphology, metrics) can be used and tested on their own.
"""

__version__ = "2.0.0"

__all__ = ["__version__"]
