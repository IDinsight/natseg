"""PSU attributes (spec 5.7): the M4 flags, the M5 attribute table, and the run summary."""

from __future__ import annotations

import dataclasses
import json
import math
from collections.abc import Mapping
from typing import Any, NamedTuple

import geopandas as gpd
import pandas as pd
import pytest
import shapely
from helpers import config
from shapely import Point, Polygon, box

from natseg.attributes import (
    FLAG_COLUMNS,
    PSU_ATTRIBUTE_COLUMNS,
    add_flags,
    config_values_note,
    describe_psus,
    run_summary,
)
from natseg.config import NatsegConfig
from natseg.pipeline import OccupancySummary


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


# --------------------------------------------------------------------------
# M5: describe_psus on hand-built frames (spec 5.7, 6.5)
# --------------------------------------------------------------------------

SQ1 = box(0, 0, 100, 100)
SQ2 = box(100, 0, 200, 100)
CFG = config()  # defaults: min 30, max 50; low_factor 0.8, high_factor 1.25

# Two squares side by side; every row is 100 m (spec 5.2 border records,
# recorded from each block's side). Block 1's left edge is a unit edge on no
# feature; block 2's right edge is a river on the unit edge.
TWO_SQUARE_ROWS: list[tuple[int, int | None, str | None]] = [
    (1, None, "minor_road"),
    (1, None, "major_road"),
    (1, None, None),
    (1, 2, "artificial"),
    (2, None, "minor_road"),
    (2, None, "major_road"),
    (2, None, "river"),
    (2, 1, "artificial"),
]
# (block_id, p_residential, hh_per_building): block 1 sums to 30, block 2 to 40.
TWO_SQUARE_BUILDINGS = [(1, 1.0, 10.0), (1, 1.0, 20.0), (1, 0.0, 5.0), (2, 1.0, 40.0)]


class Case(NamedTuple):
    psus: gpd.GeoDataFrame
    blocks: gpd.GeoDataFrame
    borders: gpd.GeoDataFrame
    buildings: gpd.GeoDataFrame
    units: gpd.GeoDataFrame


def case(
    geoms: dict[int, Polygon],
    psu_of: Mapping[int, str | None],
    rows: list[tuple[int, int | None, str | None]],
    sizes: dict[str, float],
    bldgs: list[tuple[int, float, float]],
    flag_size: dict[str, str] | None = None,
    mos: dict[str, float] | None = None,
) -> Case:
    """In-memory stage-5 output for one constraint unit "1", in local metres."""
    blocks = gpd.GeoDataFrame(
        {
            "block_id": list(geoms),
            "constraint_unit_id": ["1"] * len(geoms),
            "psu_id": pd.array(list(psu_of.values()), dtype="string"),
            "excluded_id": pd.array(
                [1 if p is None else None for p in psu_of.values()], dtype="Int64"
            ),
        },
        geometry=list(geoms.values()),
    )
    borders = gpd.GeoDataFrame(
        {
            "block_id": [b for b, _, _ in rows],
            "neighbor_id": pd.array([n for _, n, _ in rows], dtype="Int64"),
            "boundary_class": [c for _, _, c in rows],
            "length_m": [100.0] * len(rows),
        },
        geometry=[Point(0, 0)] * len(rows),
    )
    dissolved = blocks.loc[blocks["psu_id"].notna()].dissolve(by="psu_id")
    ids = list(sizes)
    geom = [dissolved.geometry[p] for p in ids]
    psus = gpd.GeoDataFrame(
        {
            "psu_id": ids,
            "constraint_unit_id": ["1"] * len(ids),
            "size_est": [float(sizes[p]) for p in ids],
            "mos": [float((mos or sizes)[p]) for p in ids],
            "flag_size": [(flag_size or {}).get(p, "ok") for p in ids],
            "flag_multipart": [g.geom_type == "MultiPolygon" for g in geom],
        },
        geometry=geom,
    )
    centre = {b: g.centroid for b, g in geoms.items()}
    buildings = gpd.GeoDataFrame(
        {
            "block_id": pd.array([b for b, _, _ in bldgs], dtype="Int64"),
            "p_residential": [p for _, p, _ in bldgs],
            "hh_per_building": [y for _, _, y in bldgs],
        },
        geometry=[
            box(centre[b].x + 3 * i, centre[b].y, centre[b].x + 3 * i + 2, centre[b].y + 2)
            for i, (b, _, _) in enumerate(bldgs)
        ],
    )
    units = gpd.GeoDataFrame(
        {"constraint_unit_id": ["1"]}, geometry=[shapely.union_all(list(geoms.values()))]
    )
    return Case(psus, blocks, borders, buildings, units)


def two_squares(psu_of: dict[int, str], sizes: dict[str, float]) -> Case:
    return case({1: SQ1, 2: SQ2}, psu_of, TWO_SQUARE_ROWS, sizes, TWO_SQUARE_BUILDINGS)


def describe(
    c: Case, cfg: NatsegConfig = CFG, known_sites: gpd.GeoDataFrame | None = None
) -> gpd.GeoDataFrame:
    return describe_psus(c.psus, c.blocks, c.borders, c.buildings, c.units, known_sites, cfg)


def col(out: gpd.GeoDataFrame, column: str) -> list[Any]:
    return list(out[column])


def test_separate_psus_known_answers() -> None:
    out = describe(two_squares({1: "1-1", 2: "1-2"}, {"1-1": 30, "1-2": 40}))
    assert col(out, "perim_by_class") == [
        '{"artificial": 100.0, "major_road": 100.0, "minor_road": 100.0, "none": 100.0}',
        '{"artificial": 100.0, "major_road": 100.0, "minor_road": 100.0, "river": 100.0}',
    ]
    assert col(out, "perim_natural_share") == [0.5, 0.75]
    assert col(out, "polsby_popper") == pytest.approx([math.pi / 4] * 2)
    assert col(out, "area_km2") == pytest.approx([0.01, 0.01])
    assert col(out, "n_buildings") == [3, 1]
    assert col(out, "n_buildings_filtered") == [2.0, 1.0]
    assert col(out, "n_blocks") == [1, 1]
    assert col(out, "hh_est") == [30.0, 40.0]
    assert col(out, "hh_est_low") == [24.0, 32.0]
    assert col(out, "hh_est_high") == [37.5, 50.0]
    assert col(out, "flag_sensitive") == [True, False]
    assert col(out, "flag_artificial") == [True, True]


def test_one_psu_internal_rows_are_not_perimeter() -> None:
    out = describe(two_squares({1: "1-1", 2: "1-1"}, {"1-1": 70}))
    assert col(out, "perim_by_class") == [
        '{"major_road": 200.0, "minor_road": 200.0, "none": 100.0, "river": 100.0}'
    ]
    # Roads (400 m) and the river (100 m) are natural; the bare unit edge is not.
    assert col(out, "perim_natural_share") == pytest.approx([5 / 6])
    assert col(out, "n_blocks") == [2]
    assert col(out, "n_buildings") == [4]
    assert col(out, "polsby_popper") == pytest.approx([4 * math.pi * 20000 / 600**2])
    assert col(out, "flag_artificial") == [False]


def multipart() -> Case:
    rows: list[tuple[int, int | None, str | None]] = [
        (b, None, "minor_road") for b in (1, 2) for _ in range(4)
    ]
    return case({1: SQ1, 2: box(200, 0, 300, 100)}, {1: "1-1", 2: "1-1"}, rows, {"1-1": 40}, [])


def test_multipart_polsby_popper() -> None:
    out = describe(multipart())
    assert col(out, "flag_multipart") == [True]
    assert col(out, "polsby_popper") == pytest.approx([math.pi / 8])
    assert sum(json.loads(out["perim_by_class"].iloc[0]).values()) == 800.0
    assert col(out, "n_buildings") == [0]
    assert col(out, "n_buildings_filtered") == [0.0]


@pytest.mark.parametrize(
    "c",
    [
        two_squares({1: "1-1", 2: "1-2"}, {"1-1": 30, "1-2": 40}),
        two_squares({1: "1-1", 2: "1-1"}, {"1-1": 70}),
        multipart(),
    ],
)
def test_perimeter_matches_outline(c: Case) -> None:
    out = describe(c)
    for js, geom in zip(out["perim_by_class"], out.geometry, strict=True):
        lengths = json.loads(js)
        assert sum(lengths.values()) == pytest.approx(geom.length, abs=0.01 * len(lengths))


@pytest.mark.parametrize(
    ("size", "expected"),
    [(30, True), (40, False), (45, True), (50, True), (25, True), (20, False)],
)
def test_flag_sensitive_at_both_limits(size: float, expected: bool) -> None:
    out = describe(two_squares({1: "1-1", 2: "1-1"}, {"1-1": size}))
    assert col(out, "flag_sensitive") == [expected]


def test_flag_sensitive_factors_from_config() -> None:
    cfg = config(occupancy={"households_per_building": {"low_factor": 0.5, "high_factor": 2}})
    out = describe(two_squares({1: "1-1", 2: "1-1"}, {"1-1": 40}), cfg)
    assert col(out, "hh_est_low") == [20.0]
    assert col(out, "hh_est_high") == [80.0]
    assert col(out, "flag_sensitive") == [True]


@pytest.mark.parametrize(
    ("site", "expected"),
    [
        (Point(50, 50), [True, False]),
        (Point(100, 50), [True, True]),  # on the shared border
        (box(150, 20, 180, 40), [False, True]),
        (None, [False, False]),
    ],
)
def test_flag_institution(site: Point | Polygon | None, expected: list[bool]) -> None:
    sites = None if site is None else gpd.GeoDataFrame(geometry=[site])
    out = describe(two_squares({1: "1-1", 2: "1-2"}, {"1-1": 30, "1-2": 40}), known_sites=sites)
    assert col(out, "flag_institution") == expected


def test_measure_buildings_leaves_household_columns_blank() -> None:
    cfg = config(target={"measure": "buildings"})
    out = describe(two_squares({1: "1-1", 2: "1-2"}, {"1-1": 2, "1-2": 1}), cfg)
    for c in ("hh_est", "hh_est_low", "hh_est_high"):
        assert out[c].isna().all()
    assert out["flag_sensitive"].dtype == "boolean"
    assert out["flag_sensitive"].isna().all()
    assert col(out, "n_buildings_filtered") == [2.0, 1.0]


def test_compound_mode_counts_compounds() -> None:
    # Spec 6.6: a compound's values sit on its largest building, the others are 0.
    c = case(
        {1: SQ1},
        {1: "1-1"},
        [(1, None, "minor_road")] * 4,
        {"1-1": 2},
        [(1, 1.0, 2.0), (1, 0.0, 0.0), (1, 0.0, 0.0)],
    )
    out = describe(c)
    assert col(out, "n_buildings") == [3]
    assert col(out, "n_buildings_filtered") == [1.0]


def test_keep_mode_empty_psu_hh_est_is_size_not_mos() -> None:
    c = case(
        {1: SQ1},
        {1: "1-1"},
        [(1, None, "minor_road")] * 4,
        {"1-1": 0.2},
        [(1, 1.0, 0.2)],
        flag_size={"1-1": "empty"},
        mos={"1-1": 1.0},
    )
    out = describe(c)
    assert col(out, "hh_est") == [0.2]
    assert col(out, "mos") == [1.0]


def test_columns_and_dtypes() -> None:
    out = describe(two_squares({1: "1-1", 2: "1-2"}, {"1-1": 30, "1-2": 40}))
    assert list(out.columns) == [*PSU_ATTRIBUTE_COLUMNS, "geometry"]
    for c in ("psu_id", "constraint_unit_id", "perim_by_class", "flag_size"):
        assert pd.api.types.is_string_dtype(out[c]), c
    for c in ("n_buildings", "n_blocks"):
        assert out[c].dtype == "int64", c
    floats = [
        "size_est",
        "hh_est",
        "hh_est_low",
        "hh_est_high",
        "mos",
        "n_buildings_filtered",
        "area_km2",
        "perim_natural_share",
        "polsby_popper",
    ]
    for c in floats:
        assert out[c].dtype == "float64", c
    for c in ("flag_artificial", "flag_multipart", "flag_large_structures", "flag_institution"):
        assert out[c].dtype == bool, c
    assert out["flag_sensitive"].dtype == "boolean"


def test_zero_psus() -> None:
    c = two_squares({1: "1-1", 2: "1-2"}, {"1-1": 30, "1-2": 40})
    everything_excluded = c.blocks.assign(
        psu_id=pd.array([None, None], dtype="string"),
        excluded_id=pd.array([1, 1], dtype="Int64"),
    )
    out = describe_psus(
        c.psus.iloc[:0], everything_excluded, c.borders, c.buildings, c.units, None, CFG
    )
    assert len(out) == 0
    assert list(out.columns) == [*PSU_ATTRIBUTE_COLUMNS, "geometry"]


# --------------------------------------------------------------------------
# M5: run_summary
# --------------------------------------------------------------------------

OCC = OccupancySummary(
    n_buildings_loaded=5, n_dropped_in_water=1, n_outside_study_area=0, n_buildings=4
)
NO_EXCLUDED = gpd.GeoDataFrame({"constraint_unit_id": pd.array([], dtype=object)}, geometry=[])


def summary_psus(sizes: list[float], flag_size: list[str] | None = None) -> gpd.GeoDataFrame:
    return gpd.GeoDataFrame(
        {
            "psu_id": [f"1-{i}" for i in range(1, len(sizes) + 1)],
            "size_est": pd.array(sizes, dtype="float64"),
            "flag_size": pd.array(flag_size or ["ok"] * len(sizes), dtype=object),
            "flag_artificial": pd.array([False] * len(sizes), dtype=bool),
        },
        geometry=[Point(0, 0)] * len(sizes),
    )


def summarize(
    psus: gpd.GeoDataFrame,
    cfg: NatsegConfig = CFG,
    excluded: gpd.GeoDataFrame = NO_EXCLUDED,
    occ: OccupancySummary = OCC,
) -> str:
    c = two_squares({1: "1-1", 2: "1-2"}, {"1-1": 30, "1-2": 40})
    return run_summary(cfg, c.units, psus, c.blocks, c.buildings, excluded, occ)


def test_summary_sections() -> None:
    files = {"inputs": {"study_area": "s.gpkg", "features": {"source": "file", "path": "f"}}}
    text = summarize(summary_psus([30, 40]), config(target={"measure": "buildings"}, **files))
    assert "## PSUs" in text
    assert "## Buildings and population" in text
    assert "## Excluded areas" not in text
    assert "## Notes" not in text
    assert text.endswith("\n")
    assert "- Buildings: 5 loaded, 1 dropped inside water polygons, 0 outside" in text


def test_summary_excluded_table() -> None:
    c = case(
        {1: SQ1, 2: box(100, 0, 120, 20)},
        {1: "1-1", 2: None},
        [],
        {"1-1": 30},
        [(1, 1.0, 30.0), (2, 0.5, 0.0)],
    )
    excluded = gpd.GeoDataFrame(
        {"excluded_id": [1], "constraint_unit_id": ["1"], "size_est": [0.0]},
        geometry=[box(100, 0, 120, 20)],
    )
    text = run_summary(CFG, c.units, summary_psus([30]), c.blocks, c.buildings, excluded, OCC)
    assert "## Excluded areas" in text
    assert "| 1 | 1 | 0.0004 | 1 | 0.50 |" in text
    assert "| Total | 1 | 0.0004 | 1 | 0.50 |" in text


def test_summary_known_numbers() -> None:
    text = summarize(summary_psus([30, 40, 50], ["ok", "ok", "oversize"]))
    assert "- PSUs: 3 in 1 constraint units" in text
    assert "mean 40.00, SD 10.00, CV 0.25" in text
    assert "min 30.00, 10% 32.00, 25% 35.00, median 40.00, 75% 45.00, 90% 48.00, max 50.00" in text
    assert "ok 2, undersize 0, oversize 1, undersize_isolated 0, empty 0" in text
    assert "(undersize, oversize, undersize_isolated): 1 of 3 (33.3%)" in text
    assert "- With artificial borders: 0 of 3 (0.0%)" in text


def test_summary_one_and_zero_psus() -> None:
    one = summarize(summary_psus([30]))
    assert "mean 30.00, SD -, CV -" in one
    zero = summarize(summary_psus([]))
    assert "- PSUs: 0 in 1 constraint units" in zero
    assert "mean -, SD -, CV -" in zero
    assert "min -," in zero
    assert "- With artificial borders: 0 of 0 (-)" in zero


@pytest.mark.parametrize(
    ("inputs", "names"),
    [
        ({"features": {"source": "osm", "path": "f"}}, "OpenStreetMap"),
        (
            {
                "features": {"source": "file", "path": "f"},
                "buildings": {"source": "microsoft", "path": "b"},
            },
            "Microsoft building footprints",
        ),
        (
            {
                "features": {"source": "file", "path": "f"},
                "buildings": {"source": "file", "path": "b"},
            },
            None,
        ),
    ],
)
def test_summary_odbl_note(inputs: dict[str, Any], names: str | None) -> None:
    cfg = config(target={"measure": "buildings"}, inputs={"study_area": "s", **inputs})
    text = summarize(summary_psus([40]), cfg)
    if names is None:
        assert "ODbL" not in text
    else:
        assert f"Outputs include data derived from {names}, licensed under the ODbL." in text
        assert "## Notes" in text


def test_summary_population_and_column_lines() -> None:
    plain = summarize(summary_psus([40]))
    assert "Population raster" not in plain
    assert "Residential raster" not in plain
    assert "Occupancy column" not in plain
    occ = dataclasses.replace(
        OCC,
        population_total=12345.4,
        population_unallocated_share=0.155,
        zero_population_share=0.111,
        n_population_nodata=1,
        n_residential_nodata=2,
    )
    text = summarize(summary_psus([40]), occ=occ)
    assert "- Population raster: 12,345 people in cells touching the study area; 15.5%" in text
    assert "11.1% of buildings in zero-population cells; 1 buildings in nodata cells" in text
    assert "- Residential raster: 2 buildings in nodata cells" in text
    cfg = config(occupancy={"source": "column", "column": "hh", "filters": []})
    occ = dataclasses.replace(OCC, n_column_missing=3)
    text = summarize(summary_psus([40]), cfg, occ=occ)
    assert "- Occupancy column 'hh': 3 buildings had no value and were counted as 0" in text


def test_config_values_note() -> None:
    assert config_values_note(config(target={"measure": "buildings"})) is None
    note = config_values_note(CFG)
    assert note is not None
    assert note.startswith("Note: household estimates rest on config values")
    assert "occupancy.persons_per_household" in note
    column = config(occupancy={"source": "column", "column": "hh", "filters": []})
    assert config_values_note(column) is None
