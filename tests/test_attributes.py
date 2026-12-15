"""The M4 PSU flags (spec 5.4, 5.7): flag_artificial and flag_large_structures."""

from __future__ import annotations

import geopandas as gpd
import pandas as pd
import pytest
from shapely import Point

from natseg.attributes import FLAG_COLUMNS, add_flags


def psus(sizes: dict[str, float]) -> gpd.GeoDataFrame:
    return gpd.GeoDataFrame(
        {"psu_id": list(sizes), "size_est": list(sizes.values())},
        geometry=[Point(i, 0) for i in range(len(sizes))],
    )


def blocks(psu_of: dict[int, str | None]) -> gpd.GeoDataFrame:
    return gpd.GeoDataFrame(
        {
            "block_id": list(psu_of),
            "psu_id": pd.array(list(psu_of.values()), dtype="string"),
        },
        geometry=[Point(i, 0) for i in range(len(psu_of))],
    )


def borders(rows: list[tuple[int, int | None, str]]) -> gpd.GeoDataFrame:
    """One row per (block_id, neighbor_id, class), recorded from both sides as M1 does."""
    both = rows + [(n, b, c) for b, n, c in rows if n is not None]
    return gpd.GeoDataFrame(
        {
            "block_id": [b for b, _, _ in both],
            "neighbor_id": pd.array([n for _, n, _ in both], dtype="Int64"),
            "boundary_class": [c for _, _, c in both],
        },
        geometry=[Point(0, 0)] * len(both),
    )


def no_buildings() -> gpd.GeoDataFrame:
    return gpd.GeoDataFrame(
        {
            "block_id": pd.array([], dtype="Int64"),
            "p_residential": pd.array([], dtype="float64"),
            "hh_per_building": pd.array([], dtype="float64"),
        },
        geometry=[],
    )


def flags(out: gpd.GeoDataFrame, column: str) -> dict[str, bool]:
    return dict(zip(out["psu_id"], out[column].tolist(), strict=True))


def test_flag_columns_before_geometry() -> None:
    out = add_flags(
        psus({"1-1": 10}), blocks({1: "1-1"}), borders([]), no_buildings(), "households"
    )
    assert list(out.columns) == ["psu_id", "size_est", *FLAG_COLUMNS, "geometry"]


def test_artificial_border_between_psus_flags_both() -> None:
    out = add_flags(
        psus({"1-1": 10, "1-2": 10}),
        blocks({1: "1-1", 2: "1-2"}),
        borders([(1, 2, "artificial"), (1, None, "minor_road")]),
        no_buildings(),
        "households",
    )
    assert flags(out, "flag_artificial") == {"1-1": True, "1-2": True}


def test_artificial_border_inside_one_psu_is_not_flagged() -> None:
    out = add_flags(
        psus({"1-1": 10, "1-2": 10}),
        blocks({1: "1-1", 2: "1-1", 3: "1-2"}),
        borders([(1, 2, "artificial"), (1, 3, "minor_road"), (2, 3, "minor_road")]),
        no_buildings(),
        "households",
    )
    assert flags(out, "flag_artificial") == {"1-1": False, "1-2": False}


def test_artificial_border_facing_excluded_land_is_flagged() -> None:
    out = add_flags(
        psus({"1-1": 10}),
        blocks({1: "1-1", 2: None}),
        borders([(1, 2, "artificial")]),
        no_buildings(),
        "households",
    )
    assert flags(out, "flag_artificial") == {"1-1": True}


@pytest.mark.parametrize(
    ("largest", "size", "expected"),
    [(30.0, 50.0, True), (20.0, 50.0, False), (25.0, 50.0, True), (0.0, 0.0, False)],
)
def test_flag_large_structures(largest: float, size: float, expected: bool) -> None:
    # The rest of the PSU is two smaller buildings, so `largest` is the largest.
    rest = (size - largest) / 2
    b = gpd.GeoDataFrame(
        {
            "block_id": pd.array([1, 1, 1], dtype="Int64"),
            "p_residential": [1.0, 1.0, 1.0],
            "hh_per_building": [largest, rest, rest],
        },
        geometry=[Point(0, 0), Point(1, 0), Point(2, 0)],
    )
    out = add_flags(psus({"1-1": size}), blocks({1: "1-1"}), borders([]), b, "households")
    assert flags(out, "flag_large_structures") == {"1-1": expected}


def test_flag_large_structures_measure_buildings() -> None:
    # Under measure: buildings a building contributes p_residential, so the
    # large hh_per_building value is ignored.
    b = gpd.GeoDataFrame(
        {
            "block_id": pd.array([1, 1, 1], dtype="Int64"),
            "p_residential": [1.0, 1.0, 0.5],
            "hh_per_building": [100.0, 1.0, 1.0],
        },
        geometry=[Point(0, 0), Point(1, 0), Point(2, 0)],
    )
    out = add_flags(psus({"1-1": 2.5}), blocks({1: "1-1"}), borders([]), b, "buildings")
    assert flags(out, "flag_large_structures") == {"1-1": False}
    out = add_flags(psus({"1-1": 2.0}), blocks({1: "1-1"}), borders([]), b, "buildings")
    assert flags(out, "flag_large_structures") == {"1-1": True}
