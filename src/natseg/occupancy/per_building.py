"""Households-per-building models and settlement types (spec Sections 6.3, 6.5).

A model returns y_i, the expected households in building i if it is a home.
Input buildings carry ``footprint_area_m2``, ``settlement_type``, and
``p_residential`` (residential filters run first). In compound mode the
"buildings" are compounds, located by their largest building.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import geopandas as gpd
import numpy as np
import pandas as pd
import pyproj
from scipy.spatial import cKDTree

from natseg.occupancy.common import (
    ByType,
    OccupancyInputError,
    cell_bounds,
    representative_points,
    sample_cells,
    touching_cells,
    values_by_type,
)

# Type given to every building when no settlement-type source is configured.
SINGLE_SETTLEMENT_TYPE = "all"
# Type for buildings outside every polygon of a settlement-type layer.
OTHER_SETTLEMENT_TYPE = "other"
# Density rule (docs/decisions.md, M2). Placeholders, like rho and per_bin.
DENSITY_RADIUS_M = 250.0
URBAN_MIN_BUILDINGS_PER_HA = 20.0


class HouseholdsPerBuildingModel(Protocol):
    """Returns expected households per building (y_i >= 0), indexed like the input.

    Input buildings carry `footprint_area_m2`, `settlement_type`, and
    `p_residential` columns (residential filters run first).
    """

    def households(self, buildings: gpd.GeoDataFrame) -> pd.Series: ...


@dataclass(frozen=True)
class ConstantHouseholds:
    """y = 1 / rho for the building's settlement type, ignoring area."""

    rho: ByType

    def households(self, buildings: gpd.GeoDataFrame) -> pd.Series:
        rho = values_by_type(self.rho, buildings["settlement_type"])
        return pd.Series(1.0 / rho, index=buildings.index)


@dataclass(frozen=True)
class AreaBinHouseholds:
    """y from the footprint-area bin, per settlement type; 0 below the first edge.

    ``edges`` are lower bin edges, the last bin open-ended. ``per_bin`` is one
    sequence for every type, or a mapping from type to sequence.
    """

    # ASSUMPTION: edges are ascending (spec: "lower bin edges"); not checked.
    edges: Sequence[float]
    per_bin: Sequence[float] | Mapping[str, Sequence[float]]

    def households(self, buildings: gpd.GeoDataFrame) -> pd.Series:
        area = buildings["footprint_area_m2"].to_numpy(dtype=np.float64)
        k = np.searchsorted(np.asarray(self.edges, dtype=np.float64), area, side="right") - 1
        in_bin = k >= 0
        y = np.zeros(len(buildings), dtype=np.float64)
        if isinstance(self.per_bin, Mapping):
            types = buildings["settlement_type"]
            missing = sorted(set(types.unique()) - set(self.per_bin))
            if missing:
                raise OccupancyInputError(
                    f"no per_bin values for settlement types {missing}; "
                    f"the mapping has {sorted(self.per_bin)}"
                )
            type_arr = types.to_numpy()
            for name, values in self.per_bin.items():
                rows = in_bin & (type_arr == name)
                y[rows] = np.asarray(values, dtype=np.float64)[k[rows]]
        else:
            y[in_bin] = np.asarray(self.per_bin, dtype=np.float64)[k[in_bin]]
        return pd.Series(y, index=buildings.index)


@dataclass(frozen=True)
class PopulationReport:
    """Mismatches between buildings and the population raster (spec Section 6.5).

    ``population_total``: population of the whole cells touching the study
    area (nodata = 0). ``population_unallocated``: the part of it in cells
    with no residential building. ``zero_population`` and ``nodata`` are bool
    per input row; nodata and outside the raster count as zero population.
    """

    population_total: float
    population_unallocated: float
    zero_population: pd.Series
    nodata: pd.Series


class PopulationRasterHouseholds:
    """Spreads each cell's population over its residential buildings by footprint
    area, then converts people to households (spec Section 6.5):

        y_i = P_c / m_s * a_i / sum_{j in c} p_j a_j

    Run once over every building given (the study area plus a buffer of whole
    cells), never per constraint unit. ``area`` is the study area: it fixes
    which cells the report covers and the extent buildings are loaded from.
    """

    def __init__(self, raster: Path, persons_per_household: ByType, area: gpd.GeoSeries) -> None:
        self.raster = Path(raster)
        self.persons_per_household = persons_per_household
        self.area = area
        self.report: PopulationReport | None = None

    def cell_bounds(self) -> tuple[tuple[float, float, float, float], pyproj.CRS]:
        """Bounds of the whole cells touching the study area, in the raster's CRS."""
        return cell_bounds(self.raster, self.area)

    def households(self, buildings: gpd.GeoDataFrame) -> pd.Series:
        sample = sample_cells(self.raster, representative_points(buildings))
        key = sample.key  # -1 outside the raster
        # Each building's cell population; nodata and outside count as 0 (spec 4).
        pop = np.nan_to_num(sample.value, nan=0.0)
        area = buildings["footprint_area_m2"].to_numpy(dtype=np.float64)
        weight = buildings["p_residential"].to_numpy(dtype=np.float64) * area
        # D_c = sum_{j in c} p_j a_j, broadcast back to each building in c.
        denom = np.array(pd.Series(weight).groupby(key).transform("sum"), dtype=np.float64)
        denom[key < 0] = 0.0
        m = values_by_type(self.persons_per_household, buildings["settlement_type"])
        # Dividing by m_i per building (not per cell) keeps sum p_i y_i m_i = P_c
        # even in cells that mix settlement types. Cells with no residential
        # building (D = 0) give y = 0; their population is reported instead.
        has_res = denom > 0
        y = np.zeros(len(buildings), dtype=np.float64)
        y[has_res] = pop[has_res] / m[has_res] * area[has_res] / denom[has_res]

        keys_t, pop_t = touching_cells(self.raster, self.area)
        unallocated = ~np.isin(keys_t, np.unique(key[has_res]))
        self.report = PopulationReport(
            population_total=float(pop_t.sum()),
            population_unallocated=float(pop_t[unallocated].sum()),
            zero_population=pd.Series(pop == 0, index=buildings.index),
            nodata=pd.Series(np.isnan(sample.value), index=buildings.index),
        )
        return pd.Series(y, index=buildings.index)


# --------------------------------------------------------------------------
# Settlement types
# --------------------------------------------------------------------------


def layer_settlement_types(buildings: gpd.GeoDataFrame, layer: gpd.GeoDataFrame) -> pd.Series:
    """``settlement_type`` of the layer polygon containing each representative point.

    The first layer row wins where polygons overlap; buildings in no polygon
    get ``"other"``.
    """
    if "settlement_type" not in layer.columns:
        raise OccupancyInputError("the settlement-type layer has no 'settlement_type' column")
    if layer.crs != buildings.crs:
        layer = layer.to_crs(buildings.crs)
    points = representative_points(buildings)
    pt, row = layer.sindex.query(points, predicate="intersects")
    first = pd.Series(row).groupby(pt).min()
    out = np.full(len(buildings), OTHER_SETTLEMENT_TYPE, dtype=object)
    types = layer["settlement_type"].astype(str).to_numpy()
    out[first.index.to_numpy()] = types[first.to_numpy()]
    return pd.Series(out, index=buildings.index)


def density_settlement_types(buildings: gpd.GeoDataFrame) -> pd.Series:
    """``"urban"`` where buildings within ``DENSITY_RADIUS_M`` of a building's
    representative point (itself included) reach ``URBAN_MIN_BUILDINGS_PER_HA``
    per hectare of the search circle; else ``"rural"``."""
    points = representative_points(buildings)
    coords = np.column_stack([points.x.to_numpy(), points.y.to_numpy()])
    if len(coords) == 0:
        return pd.Series([], index=buildings.index, dtype=object)
    counts = cKDTree(coords).query_ball_point(coords, r=DENSITY_RADIUS_M, return_length=True)
    circle_ha = math.pi * DENSITY_RADIUS_M**2 / 10_000
    urban = np.asarray(counts) / circle_ha >= URBAN_MIN_BUILDINGS_PER_HA
    return pd.Series(np.where(urban, "urban", "rural").astype(object), index=buildings.index)
