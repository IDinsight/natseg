"""Helpers shared by the occupancy filters and models.

Everything here takes plain arguments (GeoDataFrames, paths, numbers), never a
natseg config, so the subpackage stays self-contained (spec Section 6.1).
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import numpy.typing as npt
import pandas as pd
import pyproj
import rasterio
import rasterio.errors
import rasterio.features
import rasterio.warp
from rasterio.windows import Window

# A value given either once for every building or per settlement type.
ByType = float | Mapping[str, float]


class OccupancyInputError(ValueError):
    """Bad input to the occupancy module (unreadable raster, unprojected buildings, ...).

    natseg's CLI reports it like its own ``InputError``, which this subpackage
    cannot import.
    """


def representative_points(gdf: gpd.GeoDataFrame | gpd.GeoSeries) -> gpd.GeoSeries:
    """One point per building, guaranteed to lie inside its footprint.

    This is the only way a building is located anywhere in natseg (raster
    cell, settlement polygon, water, study area, block; spec Section 5.3), so
    a building on a border is always counted on exactly one side.
    """
    return gdf.representative_point()


def values_by_type(values: ByType, types: pd.Series) -> npt.NDArray[np.float64]:
    """Per-building values from a single number or a mapping by settlement type."""
    if isinstance(values, Mapping):
        missing = sorted(set(types.unique()) - set(values))
        if missing:
            raise OccupancyInputError(
                f"no value for settlement types {missing}; the mapping has {sorted(values)}"
            )
        return np.asarray(types.map(values), dtype=np.float64)
    return np.full(len(types), float(values), dtype=np.float64)


# --------------------------------------------------------------------------
# Rasters. Always band 1, always in the raster's own CRS: rasters are never
# resampled, because resampling a population count does not keep its totals
# (spec Section 4). Points are reprojected to the raster instead.
# --------------------------------------------------------------------------


@contextmanager
def _open_raster(path: Path) -> Iterator[Any]:
    """Open a raster, failing clearly if it cannot be read or has no CRS."""
    try:
        src = rasterio.open(path)
    except rasterio.errors.RasterioIOError as e:
        raise OccupancyInputError(f"cannot open raster {path}: {e}") from e
    with src:
        if src.crs is None:
            raise OccupancyInputError(f"raster {path} has no CRS")
        yield src


def _raster_crs(src: Any) -> pyproj.CRS:
    return pyproj.CRS.from_user_input(src.crs.to_wkt())


def _to_raster_crs(geoms: gpd.GeoSeries, src: Any) -> gpd.GeoSeries:
    crs = _raster_crs(src)
    return geoms if geoms.crs == crs else geoms.to_crs(crs)


@dataclass(frozen=True)
class CellSample:
    """Raster cell of each point. ``value`` is NaN for nodata or outside the raster.

    ``row`` and ``col`` are -1 for points outside the raster. ``width`` is the
    raster's width, so ``row * width + col`` is a cell key matching
    :func:`touching_cells`.
    """

    row: npt.NDArray[np.int64]
    col: npt.NDArray[np.int64]
    value: npt.NDArray[np.float64]
    width: int

    @property
    def key(self) -> npt.NDArray[np.int64]:
        """``row * width + col``, or -1 outside the raster."""
        return np.where(self.row >= 0, self.row * self.width + self.col, -1)


def sample_cells(path: Path, points: gpd.GeoSeries) -> CellSample:
    """The cell each point falls in, and that cell's band-1 value."""
    n = len(points)
    row = np.full(n, -1, dtype=np.int64)
    col = np.full(n, -1, dtype=np.int64)
    value = np.full(n, np.nan, dtype=np.float64)
    with _open_raster(path) as src:
        pts = _to_raster_crs(points, src)
        x = pts.x.to_numpy(dtype=np.float64)
        y = pts.y.to_numpy(dtype=np.float64)
        col_f, row_f = ~src.transform @ (x, y)
        with np.errstate(invalid="ignore"):
            r = np.floor(row_f)
            c = np.floor(col_f)
            inside = (r >= 0) & (r < src.height) & (c >= 0) & (c < src.width)
        if not inside.any():
            return CellSample(row, col, value, int(src.width))
        row[inside] = r[inside].astype(np.int64)
        col[inside] = c[inside].astype(np.int64)
        # Read only the window spanning the points, not the whole raster,
        # which for a country-wide product would not fit in memory.
        r0, r1 = int(row[inside].min()), int(row[inside].max())
        c0, c1 = int(col[inside].min()), int(col[inside].max())
        window = Window(c0, r0, c1 - c0 + 1, r1 - r0 + 1)
        # masked=True so both the nodata value and internal masks count as nodata.
        data = src.read(1, window=window, masked=True).astype(np.float64)
        cells = np.ma.filled(data, np.nan)
        value[inside] = cells[row[inside] - r0, col[inside] - c0]
        return CellSample(row, col, value, int(src.width))


def _cell_range(src: Any, area: gpd.GeoSeries) -> tuple[int, int, int, int]:
    """Inclusive (row_min, row_max, col_min, col_max) of the whole cells touching
    ``area``'s bounding box. Not clipped to the raster."""
    left, bottom, right, top = rasterio.warp.transform_bounds(
        area.crs, src.crs, *area.total_bounds, densify_pts=21
    )
    cols, rows = ~src.transform @ (
        np.array([left, right, left, right]),
        np.array([bottom, bottom, top, top]),
    )
    r = np.floor(rows).astype(np.int64)
    c = np.floor(cols).astype(np.int64)
    return int(r.min()), int(r.max()), int(c.min()), int(c.max())


def cell_bounds(
    path: Path, area: gpd.GeoSeries
) -> tuple[tuple[float, float, float, float], pyproj.CRS]:
    """Outer bounds, in the raster's CRS, of the whole cells touching ``area``'s
    bounding box, and that CRS. Used to load buildings with a buffer of whole
    cells (spec Section 6.5)."""
    with _open_raster(path) as src:
        r0, r1, c0, c1 = _cell_range(src, area)
        xs, ys = src.transform @ (np.array([c0, c1 + 1]), np.array([r0, r1 + 1]))
        bounds = (float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max()))
        return bounds, _raster_crs(src)


def touching_cells(
    path: Path, area: gpd.GeoSeries
) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.float64]]:
    """Keys (``row * width + col``) and values of the cells touching ``area``.

    Nodata counts as 0, as for population (spec Section 4).
    """
    empty = (np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.float64))
    with _open_raster(path) as src:
        r0, r1, c0, c1 = _cell_range(src, area)
        r0, c0 = max(r0, 0), max(c0, 0)
        r1, c1 = min(r1, src.height - 1), min(c1, src.width - 1)
        if r0 > r1 or c0 > c1:
            return empty
        window = Window(c0, r0, c1 - c0 + 1, r1 - r0 + 1)
        data = src.read(1, window=window, masked=True).astype(np.float64)
        geoms = _to_raster_crs(area, src)
        touched = rasterio.features.geometry_mask(
            list(geoms),
            out_shape=data.shape,
            transform=src.window_transform(window),
            all_touched=True,
            invert=True,
        )
        rr, cc = np.nonzero(touched)
        values = np.nan_to_num(np.ma.filled(data, np.nan)[rr, cc], nan=0.0)
        keys = (rr + r0).astype(np.int64) * src.width + (cc + c0)
        return keys, values
