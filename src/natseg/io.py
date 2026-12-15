"""Reading input layers and writing outputs (spec Sections 4 and 5.8).

M1 writes the `natseg blocks` GeoPackage, M2 the `natseg occupancy` one, and
M3 the `natseg run` one (layers `psus`, `blocks`, `excluded`). The full
output set and the run manifest come in M5.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import geopandas as gpd
import pyogrio
import pyproj

OUTPUT_GPKG = "natseg_output.gpkg"


class InputError(Exception):
    """A problem with the user's input data (missing file, no CRS, unavailable source).

    The CLI turns it into an ``Error: ...`` message and exit code 1.
    """


def read_layer(
    path: Path,
    bounds: tuple[float, float, float, float] | None = None,
    bounds_crs: pyproj.CRS | None = None,
) -> gpd.GeoDataFrame:
    """Read a vector layer from GeoParquet, GeoPackage, Shapefile, or GeoJSON.

    A multi-layer GeoPackage gives its first layer (pyogrio's default). With
    ``bounds`` (in ``bounds_crs``, or the layer's CRS if that is None), only
    rows intersecting them are returned, so a country-wide buildings file can
    be read for one study area.
    """
    path = Path(path)
    if not path.exists():
        raise InputError(f"input file not found: {path}")
    parquet = path.suffix.lower() in {".parquet", ".geoparquet"}
    if bounds is None:
        return gpd.read_parquet(path) if parquet else gpd.read_file(path, engine="pyogrio")

    # Parquet has no spatial filter on read here, so it is read whole and
    # filtered; OGR formats filter while reading.
    gdf = gpd.read_parquet(path) if parquet else None
    layer_crs = gdf.crs if gdf is not None else pyogrio.read_info(path)["crs"]
    if layer_crs is None:
        raise InputError(f"{path} has no CRS")
    if bounds_crs is not None:
        bounds = pyproj.Transformer.from_crs(
            bounds_crs, layer_crs, always_xy=True
        ).transform_bounds(*bounds, densify_pts=21)
    minx, miny, maxx, maxy = bounds
    if gdf is not None:
        return gdf.cx[minx:maxx, miny:maxy]
    return gpd.read_file(path, engine="pyogrio", bbox=(minx, miny, maxx, maxy))


def write_layers(path: Path, layers: Mapping[str, gpd.GeoDataFrame]) -> None:
    """Write each GeoDataFrame as a named layer of one GeoPackage.

    Any existing file is deleted first, so layers from an earlier run with a
    different configuration cannot survive next to the new ones.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    path.unlink(missing_ok=True)
    for name, gdf in layers.items():
        gdf.to_file(path, layer=name, driver="GPKG", engine="pyogrio")
