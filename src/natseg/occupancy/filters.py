"""Residential filters returning P(residential) per building (spec Sections 6.3, 6.4).

Each filter returns its own probability; ``estimate_occupancy`` multiplies
them, so each one can only lower ``p_residential`` (see docs/decisions.md, M2).
Input buildings carry ``footprint_area_m2`` and ``geometry``, in a projected CRS.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import geopandas as gpd
import numpy as np
import pandas as pd

from natseg.occupancy.common import representative_points, sample_cells

logger = logging.getLogger(__name__)


class ResidentialFilter(Protocol):
    """Returns P(residential) in [0, 1] for each building, indexed like the input."""

    def residential_probability(self, buildings: gpd.GeoDataFrame) -> pd.Series: ...


@dataclass(frozen=True)
class AreaFilter:
    """0 below ``min_area_m2`` and, if set, above ``max_area_m2``; else 1."""

    min_area_m2: float = 12
    max_area_m2: float | None = None

    def residential_probability(self, buildings: gpd.GeoDataFrame) -> pd.Series:
        area = buildings["footprint_area_m2"].to_numpy(dtype=np.float64)
        drop = area < self.min_area_m2
        if self.max_area_m2 is not None:
            drop |= area > self.max_area_m2
        return pd.Series(np.where(drop, 0.0, 1.0), index=buildings.index)


@dataclass(frozen=True)
class ConfidenceFilter:
    """0 where Google Open Buildings' ``confidence`` is below ``min_confidence``.

    A NaN confidence is no information and keeps the building. A layer with no
    ``confidence`` column (other sources) keeps every building, with a warning,
    so the default filter list works for any source.
    """

    min_confidence: float = 0.70

    def residential_probability(self, buildings: gpd.GeoDataFrame) -> pd.Series:
        if "confidence" not in buildings.columns:
            logger.warning(
                "Buildings have no 'confidence' column; the confidence filter keeps every building"
            )
            return pd.Series(1.0, index=buildings.index)
        conf = pd.to_numeric(buildings["confidence"], errors="coerce").to_numpy(dtype=np.float64)
        # NaN < x is False, so a missing confidence keeps the building.
        return pd.Series(np.where(conf < self.min_confidence, 0.0, 1.0), index=buildings.index)


@dataclass(frozen=True)
class KnownSitesFilter:
    """0 for buildings intersecting a known non-residential site (points or polygons)."""

    sites: gpd.GeoDataFrame

    def residential_probability(self, buildings: gpd.GeoDataFrame) -> pd.Series:
        hit = np.zeros(len(buildings), dtype=bool)
        sites = self.sites
        if len(sites):
            if sites.crs != buildings.crs:
                sites = sites.to_crs(buildings.crs)
            # Row 1 of the query result holds the positions of matched buildings.
            pairs = buildings.sindex.query(sites.geometry, predicate="intersects")
            hit[pairs[1]] = True
        return pd.Series(np.where(hit, 0.0, 1.0), index=buildings.index)


class RasterFilter:
    """Residential share from a raster, sampled at each building's representative point.

    Nodata cells and points outside the raster give 1 (no information, spec
    Section 4). Each call records which buildings fell in nodata in ``nodata``.
    Spec 6.4 says "centroid"; the representative point is used instead so a
    building is located the same way everywhere (spec 5.3).
    """

    def __init__(self, raster: Path) -> None:
        self.raster = Path(raster)
        self.nodata: pd.Series | None = None

    def residential_probability(self, buildings: gpd.GeoDataFrame) -> pd.Series:
        share = sample_cells(self.raster, representative_points(buildings)).value
        missing = np.isnan(share)
        self.nodata = pd.Series(missing, index=buildings.index)
        return pd.Series(np.where(missing, 1.0, share), index=buildings.index)


@dataclass(frozen=True)
class KeepAllFilter:
    """1 for every building."""

    def residential_probability(self, buildings: gpd.GeoDataFrame) -> pd.Series:
        return pd.Series(1.0, index=buildings.index)
