"""Projected CRS selection (spec Section 4).

All geometry work happens in a projected CRS in meters, so lengths and areas
compare directly with the config's thresholds. By default that is the UTM zone
of the study-area centroid; ``run.crs`` can name an EPSG code instead.
"""

from __future__ import annotations

from typing import Literal

import geopandas as gpd
import pyproj

from natseg.io import InputError


def utm_crs(lon: float, lat: float) -> pyproj.CRS:
    """WGS 84 / UTM zone containing (lon, lat).

    No Norway/Svalbard exceptions: the study areas natseg targets are far from
    those zones.
    """
    # Clamp so lon = 180 (zone 61 by the formula) lands in zone 60.
    zone = min(max(int((lon + 180) // 6) + 1, 1), 60)
    return pyproj.CRS.from_epsg((32600 if lat >= 0 else 32700) + zone)


def select_crs(study_area: gpd.GeoDataFrame, setting: Literal["auto"] | int) -> pyproj.CRS:
    """Working CRS: the EPSG code in ``setting``, or the UTM zone of the study area."""
    if setting != "auto":
        return pyproj.CRS.from_epsg(setting)
    if study_area.crs is None:
        raise InputError("study area has no CRS")
    # Take the centroid with shapely on the dissolved geometry: geopandas'
    # GeoSeries.centroid warns in a geographic CRS. The small distortion of a
    # lon/lat centroid does not matter for picking a 6-degree zone.
    centroid = study_area.to_crs(4326).union_all().centroid
    return utm_crs(centroid.x, centroid.y)


def to_crs(gdf: gpd.GeoDataFrame, crs: pyproj.CRS, *, name: str) -> gpd.GeoDataFrame:
    """Reproject a layer, failing clearly if it has no CRS to reproject from."""
    if gdf.crs is None:
        raise InputError(f"{name} has no CRS")
    return gdf.to_crs(crs)
