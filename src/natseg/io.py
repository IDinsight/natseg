"""Reading input layers and writing outputs (spec Sections 4 and 5.8).

M1 writes the `natseg blocks` GeoPackage. The full output set and the run
manifest come in M5.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import geopandas as gpd

OUTPUT_GPKG = "natseg_output.gpkg"


class InputError(Exception):
    """A problem with the user's input data (missing file, no CRS, unavailable source).

    The CLI turns it into an ``Error: ...`` message and exit code 1.
    """


def read_layer(path: Path) -> gpd.GeoDataFrame:
    """Read a vector layer from GeoParquet, GeoPackage, Shapefile, or GeoJSON.

    A multi-layer GeoPackage gives its first layer (pyogrio's default).
    """
    path = Path(path)
    if not path.exists():
        raise InputError(f"input file not found: {path}")
    if path.suffix.lower() in {".parquet", ".geoparquet"}:
        return gpd.read_parquet(path)
    return gpd.read_file(path, engine="pyogrio")


def write_layers(path: Path, layers: Mapping[str, gpd.GeoDataFrame]) -> None:
    """Write each GeoDataFrame as a named layer of one GeoPackage.

    Any existing file is deleted first, so layers from an earlier run with a
    different configuration cannot survive next to the new ones.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    path.unlink(missing_ok=True)
    for name, gdf in layers.items():
        gdf.to_file(path, layer=name, driver="GPKG", engine="pyogrio")
