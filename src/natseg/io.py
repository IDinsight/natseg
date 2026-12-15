"""Reading input layers and writing outputs (spec Sections 4, 5.8, and 10).

Layer reading and GeoPackage writing (M1-M3), plus the M5 outputs: the
``psu_attributes.csv`` writer and the run manifest (input hashes, data
sources and licences).
"""

from __future__ import annotations

import glob
import hashlib
from collections.abc import Mapping
from importlib.metadata import version
from pathlib import Path
from typing import TYPE_CHECKING, Any

import geopandas as gpd
import pandas as pd
import pyogrio
import pyproj

if TYPE_CHECKING:
    from natseg.config import NatsegConfig

OUTPUT_GPKG = "natseg_output.gpkg"
ATTRIBUTES_CSV = "psu_attributes.csv"
SUMMARY_MD = "run_summary.md"
MANIFEST_JSON = "run_manifest.json"

# Licence of each data source (spec 10), keyed by (kind, config source).
LICENSES: dict[tuple[str, str], str] = {
    ("buildings", "google"): "CC BY 4.0",
    ("buildings", "microsoft"): "ODbL",
    # ASSUMPTION: Overture is not in spec 10's list; its buildings theme is
    # distributed under the ODbL.
    ("buildings", "overture"): "ODbL",
    ("buildings", "ecopia"): (
        "Ecopia restricted humanitarian licence (user supplies the files and is "
        "responsible for compliance)"
    ),
    ("features", "osm"): "ODbL",
    ("population", "worldpop"): "CC BY 4.0",
}
# Display names for the ODbL note in run_summary.md.
SOURCE_NAMES = {
    "osm": "OpenStreetMap",
    "microsoft": "Microsoft building footprints",
    "overture": "Overture building footprints",
}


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


def write_csv(psus: pd.DataFrame, path: Path) -> None:
    """Write the PSU attribute table without geometry (spec 5.8), for Stata or R.

    Booleans become 0/1, as GeoPackage stores them, so both tools read them
    as numeric; the nullable ``flag_sensitive`` keeps missing values. Missing
    values are empty cells.
    """
    # Imported here: attributes imports this module.
    from natseg.attributes import PSU_ATTRIBUTE_COLUMNS

    df = pd.DataFrame(psus[PSU_ATTRIBUTE_COLUMNS])
    for col in df.columns:
        if pd.api.types.is_bool_dtype(df[col]):
            nullable = isinstance(df[col].dtype, pd.BooleanDtype)
            df[col] = df[col].astype("Int64" if nullable else "int64")
    df.to_csv(path, index=False, lineterminator="\n", encoding="utf-8")


# --------------------------------------------------------------------------
# manifest
# --------------------------------------------------------------------------


def sha256(path: Path) -> str:
    """Hex SHA-256 of a file, streamed (buildings files can be gigabytes)."""
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def input_files(path: Path) -> list[Path]:
    """The files behind one input path, absolute and sorted.

    A directory (FileGDB, partitioned Parquet) gives every file under it; a
    Shapefile gives every ``<stem>.*`` sidecar next to it; a missing path
    (e.g. ``inputs.calibration``, which nothing reads yet) gives none.
    """
    p = Path(path).resolve()
    if p.is_dir():
        files = [f for f in p.rglob("*") if f.is_file()]
    elif p.suffix.lower() == ".shp":
        files = [f for f in p.parent.glob(glob.escape(p.stem) + ".*") if f.is_file()]
    elif p.is_file():
        files = [p]
    else:
        files = []
    return sorted((f.resolve() for f in files), key=str)


def data_sources(cfg: NatsegConfig) -> dict[str, dict[str, str | None]]:
    """Source, version, and licence of each data source (spec 4.3, 10).

    ``version`` is None: every input is a local file until the fetchers
    exist, and the SHA-256 in the manifest identifies it. A ``file`` source
    is the user's own data, so its licence is unknown (None).
    """
    out: dict[str, dict[str, str | None]] = {}
    for kind, source in (
        ("buildings", cfg.inputs.buildings.source),
        ("features", cfg.inputs.features.source),
    ):
        out[kind] = {"source": source, "version": None, "license": LICENSES.get((kind, source))}
    if cfg.inputs.population_raster is not None:
        # ASSUMPTION: no config key says which product the raster is; record
        # spec 10's default, WorldPop.
        out["population"] = {
            "source": "worldpop",
            "version": None,
            "license": LICENSES[("population", "worldpop")],
        }
    return out


def build_manifest(
    cfg: NatsegConfig, crs: pyproj.CRS, started_at: str, finished_at: str
) -> dict[str, Any]:
    """The content of run_manifest.json (spec 5.8), JSON-ready.

    Everything except the two timestamps depends only on the config and the
    input bytes.
    """
    inputs = {
        key: {
            "path": str(Path(p).resolve()),
            "files": [{"path": str(f), "sha256": sha256(f)} for f in input_files(p)],
        }
        for key, p in cfg.local_input_paths().items()
    }
    return {
        # Not natseg.__version__: natseg/__init__ imports pipeline, which imports io.
        "natseg_version": version("natseg"),
        "started_at": started_at,
        "finished_at": finished_at,
        "seed": cfg.run.seed,
        "working_crs": crs.to_string(),
        "config": cfg.model_dump(mode="json"),
        "inputs": inputs,
        "data_sources": data_sources(cfg),
    }
