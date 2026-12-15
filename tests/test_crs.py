"""Projected CRS selection (spec Section 4)."""

from __future__ import annotations

import geopandas as gpd
import pytest
from shapely import box

from natseg.crs import select_crs, to_crs, utm_crs
from natseg.io import InputError


@pytest.mark.parametrize(
    ("lon", "lat", "epsg"),
    [
        (80.9, 26.9, 32644),  # Lucknow
        (7.0, 7.5, 32632),  # Kogi
        (28.3, -15.4, 32735),  # Lusaka
        (180.0, 10.0, 32660),  # clamped to zone 60
    ],
)
def test_utm_crs(lon: float, lat: float, epsg: int) -> None:
    assert utm_crs(lon, lat).to_epsg() == epsg


def test_select_crs_auto() -> None:
    area = gpd.GeoDataFrame(geometry=[box(80.8, 26.8, 81.0, 27.0)], crs=4326)
    assert select_crs(area, "auto").to_epsg() == 32644


def test_select_crs_explicit() -> None:
    area = gpd.GeoDataFrame(geometry=[box(80.8, 26.8, 81.0, 27.0)], crs=4326)
    assert select_crs(area, 24378).to_epsg() == 24378


def test_no_crs_is_an_error() -> None:
    area = gpd.GeoDataFrame(geometry=[box(0, 0, 1, 1)])
    with pytest.raises(InputError, match="no CRS"):
        select_crs(area, "auto")
    with pytest.raises(InputError, match="features has no CRS"):
        to_crs(area, utm_crs(0, 0), name="features")


def test_to_crs_reprojects() -> None:
    area = gpd.GeoDataFrame(geometry=[box(80.8, 26.8, 81.0, 27.0)], crs=4326)
    out = to_crs(area, utm_crs(80.9, 26.9), name="study area")
    assert out.crs.to_epsg() == 32644
