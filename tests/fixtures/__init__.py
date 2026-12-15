"""Synthetic fixtures generated in code (spec Section 11). No binary files.

All fixtures are in EPSG:32632 with local coordinates offset to near
(500000, 830000), so ``run.crs: auto`` picks the same UTM zone and
reprojection is a no-op.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, NamedTuple

import geopandas as gpd
import numpy as np
import rasterio
import yaml
from rasterio.transform import Affine
from shapely import affinity
from shapely.geometry.base import BaseGeometry

CRS = "EPSG:32632"
X0, Y0 = 500_000.0, 830_000.0

# OSM tag columns every fixture features layer carries.
TAG_COLUMNS = ("highway", "railway", "waterway", "natural", "tunnel", "covered", "amenity")


class Population(NamedTuple):
    """A one-band population raster, written by :func:`write_raster`."""

    values: np.ndarray
    transform: Affine
    crs: str
    nodata: float


class Fixture(NamedTuple):
    study_area: gpd.GeoDataFrame
    constraint_units: gpd.GeoDataFrame | None
    features: gpd.GeoDataFrame
    buildings: gpd.GeoDataFrame | None = None
    population: Population | None = None
    # Config sections the fixture needs, merged into write_fixture's default config.
    config: dict[str, dict[str, Any]] | None = None


def write_raster(path: Path, population: Population) -> Path:
    """Write a population raster as a float32 GeoTIFF and return its path."""
    values = np.asarray(population.values, dtype="float32")
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=values.shape[0],
        width=values.shape[1],
        count=1,
        dtype="float32",
        crs=population.crs,
        transform=population.transform,
        nodata=population.nodata,
    ) as dst:
        dst.write(values, 1)
    return path


def shift(geom: BaseGeometry) -> BaseGeometry:
    """Move a geometry from local coordinates to the fixture's UTM position."""
    return affinity.translate(geom, X0, Y0)


def polygons(geoms: Sequence[BaseGeometry], **columns: Sequence[Any]) -> gpd.GeoDataFrame:
    """A GeoDataFrame from local-coordinate geometries, shifted into place."""
    return gpd.GeoDataFrame(dict(columns), geometry=[shift(g) for g in geoms], crs=CRS)


def features_frame(rows: Sequence[tuple[BaseGeometry, dict[str, str]]]) -> gpd.GeoDataFrame:
    """A features layer from (local geometry, tags) rows; missing tags are null."""
    data = {col: [tags.get(col) for _, tags in rows] for col in TAG_COLUMNS}
    return gpd.GeoDataFrame(data, geometry=[shift(g) for g, _ in rows], crs=CRS)


def _builders() -> dict[str, Callable[[], Fixture]]:
    # Imported here to avoid a circular import (the modules import Fixture).
    from fixtures.barriers import barrier_end, island
    from fixtures.dirty_topology import clean_topology, dirty_topology
    from fixtures.grid_town import grid_town
    from fixtures.mixed_footprints import mixed_footprints
    from fixtures.splitting import footpath_settlement, roadless_rural

    return {
        "grid_town": grid_town,
        "dirty_topology": dirty_topology,
        "clean_topology": clean_topology,
        "mixed_footprints": mixed_footprints,
        "island": island,
        "barrier_end": barrier_end,
        "roadless_rural": roadless_rural,
        "footpath_settlement": footpath_settlement,
    }


def write_fixture(
    name: str,
    directory: Path,
    config: Mapping[str, Mapping[str, Any]] | None = None,
) -> Path:
    """Write a fixture's layers as GeoPackages plus a config.yaml; return the config path.

    Each section of the default config is updated with the fixture's own
    ``config``, then with ``config``; a section the default lacks is created.
    """
    fixture = _builders()[name]()
    directory.mkdir(parents=True, exist_ok=True)
    inputs: dict[str, Any] = {}

    study_area = directory / "study_area.gpkg"
    fixture.study_area.to_file(study_area, engine="pyogrio")
    inputs["study_area"] = str(study_area)
    if fixture.constraint_units is not None:
        units = directory / "constraint_units.gpkg"
        fixture.constraint_units.to_file(units, engine="pyogrio")
        inputs["constraint_units"] = str(units)
    features = directory / "features.gpkg"
    fixture.features.to_file(features, engine="pyogrio")
    inputs["features"] = {"source": "file", "path": str(features)}
    if fixture.buildings is not None:
        buildings = directory / "buildings.gpkg"
        fixture.buildings.to_file(buildings, engine="pyogrio")
        inputs["buildings"] = {"source": "file", "path": str(buildings)}
    if fixture.population is not None:
        raster = write_raster(directory / "population.tif", fixture.population)
        inputs["population_raster"] = str(raster)

    data: dict[str, dict[str, Any]] = {
        "run": {"name": name, "output_dir": str(directory / "out")},
        "inputs": inputs,
        "occupancy": {"persons_per_household": 5},
    }
    for edits in (fixture.config or {}, config or {}):
        for section, values in edits.items():
            data.setdefault(section, {}).update(values)
    path = directory / "config.yaml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    return path
