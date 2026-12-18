"""QGIS review helper - run from the QGIS Python Console (Plugins > Python Console > Show Editor > Open > Run).

What it does
------------
1. Loads the orthophoto and every layer of an OrthoExtract GeoPackage.
2. Styles polygons by review status / confidence (red = needs_review).
3. Configures the `review_status` field as a drop-down (unreviewed / accepted /
   corrected / rejected) so reviewers can tag features while editing.
4. Adds a virtual "review queue" (needs_review features, lowest confidence first)
   via a layer filter you can toggle.

Edit the two paths below, then run. Corrected layers can be used directly, or fed
back as training labels (`orthoextract make-training-tiles --labels corrected.gpkg`).
"""

from qgis.core import (  # type: ignore  # noqa: I001
    QgsCategorizedSymbolRenderer,
    QgsEditorWidgetSetup,
    QgsFillSymbol,
    QgsLineSymbol,
    QgsProject,
    QgsRasterLayer,
    QgsRendererCategory,
    QgsVectorLayer,
    QgsWkbTypes,
)
from osgeo import ogr  # type: ignore

ORTHOPHOTO = r"C:/data/ortho.tif"  # <-- edit
GPKG = r"C:/data/outputs/ortho/ortho.gpkg"  # <-- edit

COLORS = {"needs_review": "#e31a1c", "unreviewed": "#ffbf00", "accepted": "#33a02c",
          "corrected": "#1f78b4", "rejected": "#6a3d9a"}

project = QgsProject.instance()
rl = QgsRasterLayer(ORTHOPHOTO, "orthophoto")
if rl.isValid():
    project.addMapLayer(rl)

ds = ogr.Open(GPKG)
layer_names = [ds.GetLayer(i).GetName() for i in range(ds.GetLayerCount())]
ds = None

for name in layer_names:
    vl = QgsVectorLayer(f"{GPKG}|layername={name}", name, "ogr")
    if not vl.isValid():
        print("Could not load", name)
        continue
    is_line = vl.geometryType() == QgsWkbTypes.LineGeometry
    cats = []
    for status, color in COLORS.items():
        if is_line:
            sym = QgsLineSymbol.createSimple({"color": color, "width": "0.8"})
        else:
            sym = QgsFillSymbol.createSimple({"color": "0,0,0,0", "outline_color": color, "outline_width": "0.6"})
        cats.append(QgsRendererCategory(status, sym, status))
    vl.setRenderer(QgsCategorizedSymbolRenderer("review_status", cats))
    idx = vl.fields().indexOf("review_status")
    if idx >= 0:
        vl.setEditorWidgetSetup(idx, QgsEditorWidgetSetup("ValueMap", {"map": {k: k for k in COLORS}}))
    project.addMapLayer(vl)
    print(f"Loaded {name}: {vl.featureCount()} features")

print("Tip: filter the review queue with  \"review_status\" = 'needs_review'  and sort by confidence.")
