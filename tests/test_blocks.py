"""Atomic blocks: units, polygonization, sliver merging, border records (spec 5.2)."""

from __future__ import annotations

from collections import Counter

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import shapely
from fixtures import X0 as GX0
from fixtures import Y0 as GY0
from fixtures import Fixture
from fixtures.dirty_topology import clean_topology, dirty_topology
from fixtures.grid_town import MAJOR_X, RIVER_Y, SIZE, UNIT_SPLIT_X, grid_town
from hypothesis import given, settings
from hypothesis import strategies as st
from shapely import LineString, box

from natseg.blocks import Blocks, build_blocks, merge_slivers, prepare_units
from natseg.config import DEFAULT_CLASSES, BoundariesConfig
from natseg.features import PreparedFeatures, prepare_features, remove_dangles

CRS = "EPSG:32632"
CONFIG = BoundariesConfig()
CLASSES = CONFIG.classes


def frame(geoms: list[shapely.Geometry], **cols: list[object]) -> gpd.GeoDataFrame:
    return gpd.GeoDataFrame(cols, geometry=geoms, crs=CRS)


def lines(rows: list[tuple[LineString, str]]) -> gpd.GeoDataFrame:
    return frame(
        [g for g, _ in rows],
        boundary_class=[c for _, c in rows],
        strength=[CLASSES[c].strength for _, c in rows],
        barrier=[CLASSES[c].barrier for _, c in rows],
    )


SQUARE = box(0, 0, 100, 100)


def one_unit(geom: shapely.Geometry = SQUARE) -> gpd.GeoDataFrame:
    return frame([geom], constraint_unit_id=["1"])


Run = tuple[PreparedFeatures, Blocks, gpd.GeoDataFrame]


def run(fx: Fixture, config: BoundariesConfig = CONFIG) -> Run:
    units = prepare_units(fx.study_area, fx.constraint_units, None)
    prepared = prepare_features(fx.features, fx.study_area, config)
    return prepared, build_blocks(units, prepared.lines, config), units


@pytest.fixture(scope="module")
def grid() -> Run:
    return run(grid_town())


# --------------------------------------------------------------------------
# prepare_units
# --------------------------------------------------------------------------


def test_units_without_layer() -> None:
    area = frame([box(0, 0, 10, 10), box(10, 0, 20, 10)])
    units = prepare_units(area, None, None)
    assert units["constraint_unit_id"].tolist() == ["1"]
    assert units.geometry.iloc[0].area == pytest.approx(200)


def test_units_id_field_cast_to_str() -> None:
    area = frame([box(0, 0, 20, 10)])
    layer = frame([box(0, 0, 10, 10), box(10, 0, 20, 10)], code=[7, 9], name=["a", "b"])
    units = prepare_units(area, layer, "code")
    assert units["constraint_unit_id"].tolist() == ["7", "9"]
    assert units["name"].tolist() == ["a", "b"]  # other attributes kept
    assert list(units.columns) == ["constraint_unit_id", "code", "name", "geometry"]


def test_units_row_numbers_when_no_id_field() -> None:
    area = frame([box(0, 0, 20, 10)])
    layer = frame([box(0, 0, 10, 10), box(10, 0, 20, 10)])
    assert prepare_units(area, layer, None)["constraint_unit_id"].tolist() == ["1", "2"]


def test_units_clipped_and_outside_dropped(caplog: pytest.LogCaptureFixture) -> None:
    area = frame([box(0, 0, 20, 10)])
    layer = frame([box(-5, 0, 10, 10), box(100, 100, 110, 110)])
    units = prepare_units(area, layer, None)
    assert units["constraint_unit_id"].tolist() == ["1"]
    assert units.geometry.iloc[0].area == pytest.approx(100)
    # Half the study area is not covered by any unit.
    assert "not covered" in caplog.text


def test_units_invalid_geometry_repaired() -> None:
    bowtie = shapely.Polygon([(0, 0), (10, 10), (10, 0), (0, 10)])
    units = prepare_units(frame([box(0, 0, 10, 10)]), frame([bowtie]), None)
    assert units.geometry.iloc[0].is_valid
    assert units.geometry.iloc[0].area == pytest.approx(50)


# --------------------------------------------------------------------------
# grid town
# --------------------------------------------------------------------------


def test_grid_town_counts(grid: Run) -> None:
    blocks = grid[1].blocks
    assert len(blocks) == 50
    assert blocks.groupby("constraint_unit_id").size().to_dict() == {"1": 22, "2": 28}
    assert len(run(grid_town(with_units=False))[1].blocks) == 43


def test_grid_town_tiles_units(grid: Run) -> None:
    _, result, units = grid
    _assert_tiles(result.blocks, units)


def _assert_tiles(blocks: gpd.GeoDataFrame, units: gpd.GeoDataFrame) -> None:
    assert blocks["block_id"].is_unique
    assert (blocks.geometry.geom_type == "Polygon").all()
    assert blocks.geometry.is_valid.all()
    assert np.allclose(blocks["area_m2"], blocks.geometry.area)
    left, _ = blocks.sindex.query(blocks.geometry, predicate="overlaps")
    assert len(left) == 0
    for unit_id, unit in zip(units["constraint_unit_id"], units.geometry, strict=True):
        mine = blocks.loc[blocks["constraint_unit_id"] == unit_id]
        assert mine.geometry.area.sum() == pytest.approx(unit.area, rel=1e-9)
        assert mine.geometry.within(unit.buffer(1e-6)).all()
        # No block crosses its unit: all of its area lies inside the unit.
        assert np.allclose(mine.geometry.intersection(unit).area, mine.geometry.area)


def test_grid_town_barriers_form_borders(
    grid: Run,
) -> None:
    _, result, _ = grid
    borders = result.borders
    barrier_rows = borders.loc[borders["barrier"]]
    assert barrier_rows["neighbor_id"].notna().all()
    covered = barrier_rows.geometry.union_all().buffer(1e-6)
    area = box(GX0, GY0, GX0 + SIZE, GY0 + SIZE)
    for x0, y0, x1, y1 in [(MAJOR_X, 0, MAJOR_X, SIZE), (0, RIVER_Y, SIZE, RIVER_Y)]:
        line = shapely.affinity.translate(LineString([(x0, y0), (x1, y1)]), GX0, GY0)
        assert line.intersection(area).difference(covered).length < 1e-6


def test_grid_town_border_records(grid: Run) -> None:
    _, result, _ = grid
    blocks, borders = result.blocks, result.borders
    assert list(borders.columns) == [
        "block_id",
        "neighbor_id",
        "constraint_unit_id",
        "boundary_class",
        "strength",
        "barrier",
        "length_m",
        "geometry",
    ]
    assert borders["neighbor_id"].dtype == "Int64"
    assert borders["strength"].dtype == "Int64"

    # Per block, border lengths sum to its perimeter.
    perim = borders.groupby("block_id")["length_m"].sum()
    expected = blocks.set_index("block_id").geometry.length
    assert np.allclose(perim.sort_index(), expected.sort_index())

    # Every internal row has a mirror row with the ids swapped.
    internal = borders.loc[borders["neighbor_id"].notna()]
    pairs = Counter(zip(internal["block_id"], internal["neighbor_id"].astype("int64"), strict=True))
    assert pairs == Counter({(b, a): n for (a, b), n in pairs.items()})

    mids = borders.geometry.interpolate(0.5, normalized=True)
    on_major = np.isclose(mids.x, GX0 + MAJOR_X)
    assert on_major.any()
    assert set(borders.loc[on_major, "boundary_class"]) == {"major_road"}
    on_split = np.isclose(mids.x, GX0 + UNIT_SPLIT_X)
    assert on_split.any()
    assert borders.loc[on_split, "boundary_class"].isna().all()
    assert borders.loc[on_split, "neighbor_id"].isna().all()
    assert not borders.loc[on_split, "barrier"].any()


def test_grid_town_pond_kept(grid: Run) -> None:
    _, result, _ = grid
    pond = result.blocks.loc[np.isclose(result.blocks["area_m2"], 400)]
    assert len(pond) == 1
    rows = result.borders.loc[result.borders["block_id"] == pond["block_id"].iloc[0]]
    assert set(rows["boundary_class"]) == {"river"}


# --------------------------------------------------------------------------
# block features, slivers, barrier dead ends
# --------------------------------------------------------------------------


def test_block_feature_min_class() -> None:
    footway = lines([(LineString([(-10, 50), (110, 50)]), "path")])
    assert len(build_blocks(one_unit(), footway, CONFIG).blocks) == 1
    low = BoundariesConfig(block_feature_min_class="path")
    assert len(build_blocks(one_unit(), footway, low).blocks) == 2


def _wedge(flat: str, slanted: str) -> gpd.GeoDataFrame:
    # Roads at y = 50 and from (0, 50) to (100, 54): a 200 m2 wedge between.
    return lines(
        [
            (LineString([(-10, 50), (110, 50)]), flat),
            (LineString([(0, 50), (100, 54)]), slanted),
        ]
    )


def _sorted_areas(blocks: Blocks) -> list[float]:
    return sorted(round(a, 6) for a in blocks.blocks["area_m2"])


def test_sliver_merged_into_longest_border() -> None:
    out = build_blocks(one_unit(), _wedge("minor_road", "minor_road"), CONFIG)
    assert _sorted_areas(out) == [5000, 5000]
    top = out.blocks.loc[out.blocks.geometry.contains(shapely.Point(50, 51))]
    assert top.geometry.iloc[0].contains(shapely.Point(50, 90))


def test_sliver_not_merged_across_barrier() -> None:
    out = build_blocks(one_unit(), _wedge("minor_road", "major_road"), CONFIG)
    assert _sorted_areas(out) == [4800, 5200]
    bottom = out.blocks.loc[out.blocks.geometry.contains(shapely.Point(50, 51))]
    assert bottom.geometry.iloc[0].contains(shapely.Point(50, 10))


def test_sliver_bounded_by_barriers_kept() -> None:
    out = build_blocks(one_unit(), _wedge("major_road", "major_road"), CONFIG)
    assert _sorted_areas(out) == [200, 4800, 5000]


def test_merge_slivers_requires_all_shared_rows_non_barrier() -> None:
    # Face 0 (small) shares a barrier and a non-barrier edge with face 1, and
    # nothing with anyone else: it must stay on its own.
    sides = pd.DataFrame(
        {
            "face": [0, 1, 0, 1],
            "neighbor": pd.array([1, 0, 1, 0], dtype="Int64"),
            "barrier": [True, True, False, False],
            "length_m": [10.0, 10.0, 50.0, 50.0],
        }
    )
    group = merge_slivers(np.array([10.0, 1000.0]), sides, 500)
    assert group.tolist() == [0, 1]


def test_merge_slivers_chain() -> None:
    # Two tiny faces in a row next to a big one: both end up in the big group.
    sides = pd.DataFrame(
        {
            "face": [0, 1, 1, 2],
            "neighbor": pd.array([1, 0, 2, 1], dtype="Int64"),
            "barrier": [False] * 4,
            "length_m": [5.0, 5.0, 5.0, 5.0],
        }
    )
    group = merge_slivers(np.array([100.0, 150.0, 10_000.0]), sides, 500)
    assert group.tolist() == [2, 2, 2]


def test_barrier_dead_end() -> None:
    rows = [
        (LineString([(-10, 50), (110, 50)]), "minor_road"),
        (LineString([(50, -10), (50, 80)]), "river"),  # ends inside the top block
    ]
    out = build_blocks(one_unit(), lines(rows), CONFIG)
    assert _sorted_areas(out) == [2500, 2500, 5000]
    river_rows = out.borders.loc[out.borders["boundary_class"] == "river"]
    assert river_rows["barrier"].all()
    assert river_rows["neighbor_id"].notna().all()
    # Only the stretch below y = 50 separates blocks; the dead end is no border.
    assert river_rows.geometry.union_all().equals(LineString([(50, 0), (50, 50)]))


def test_near_concurrent_crossing_leaves_no_tiny_block() -> None:
    # Two minor roads and a river meet within a fraction of a millimetre,
    # making a tiny triangle. Its minor-road edges are not barriers, so it
    # merges into a neighbor instead of surviving as a barrier-bounded block.
    rows = [
        (LineString([(-10, 50), (110, 50.0003)]), "minor_road"),
        (LineString([(50.0002, -10), (50, 110)]), "minor_road"),
        (LineString([(-10, -10.0004), (110, 110)]), "river"),
    ]
    out = build_blocks(one_unit(), lines(rows), CONFIG)
    assert len(out.blocks) == 6
    assert out.blocks["area_m2"].min() > 1000
    tiny = out.borders.loc[out.borders["length_m"] < 0.01]
    assert set(tiny["boundary_class"]) == {"minor_road", "river"}
    assert not tiny.loc[tiny["boundary_class"] == "minor_road", "barrier"].any()


def test_unit_with_hole_and_no_lines() -> None:
    donut = box(0, 0, 100, 100).difference(box(40, 40, 60, 60))
    out = build_blocks(one_unit(donut), lines([]), CONFIG)
    assert len(out.blocks) == 1
    assert out.blocks["area_m2"].iloc[0] == pytest.approx(9600)
    assert out.borders["neighbor_id"].isna().all()


# --------------------------------------------------------------------------
# dirty topology and determinism
# --------------------------------------------------------------------------


def test_dirty_topology_matches_clean() -> None:
    dirty_lines, dirty, _ = run(dirty_topology())
    _, clean, _ = run(clean_topology())
    assert len(dirty.blocks) == len(clean.blocks) == 10
    for geom in dirty.blocks.geometry:
        iou = clean.blocks.geometry.intersection(geom).area / clean.blocks.geometry.union(geom).area
        assert iou.max() > 0.99
    # Cleaning left no dangle shorter than min_dangle_m.
    assert len(remove_dangles(dirty_lines.lines, CONFIG.min_dangle_m)) == len(dirty_lines.lines)


def test_deterministic() -> None:
    _, a, _ = run(grid_town())
    _, b, _ = run(grid_town())
    assert a.blocks["block_id"].tolist() == b.blocks["block_id"].tolist()
    assert a.blocks.geometry.geom_equals_exact(b.blocks.geometry, 0).all()
    assert a.borders.drop(columns="geometry").equals(b.borders.drop(columns="geometry"))


# --------------------------------------------------------------------------
# property test
# --------------------------------------------------------------------------

BLOCK_CLASSES = sorted(set(DEFAULT_CLASSES) - {"artificial"})

random_line = st.tuples(
    st.booleans(),  # vertical (bottom to top) or horizontal (left to right)
    st.floats(1, 99),
    st.floats(1, 99),
    st.sampled_from(BLOCK_CLASSES),
)


@settings(max_examples=25, deadline=None)
@given(st.lists(random_line, min_size=1, max_size=8))
def test_blocks_tile_unit_property(specs: list[tuple[bool, float, float, str]]) -> None:
    rows = []
    for vertical, a, b, cls in specs:
        # Both ends outside the unit, so every line crosses it.
        geom = LineString([(a, -10), (b, 110)]) if vertical else LineString([(-10, a), (110, b)])
        rows.append((geom, cls))
    units = one_unit()
    out = build_blocks(units, lines(rows), CONFIG)
    _assert_tiles(out.blocks, units)

    barrier_rows = out.borders.loc[out.borders["barrier"]]
    covered = (
        barrier_rows.geometry.union_all().buffer(1e-6) if len(barrier_rows) else shapely.Polygon()
    )
    unit = units.geometry.iloc[0]
    for geom, cls in rows:
        if CLASSES[cls].barrier:
            assert geom.intersection(unit).difference(covered).length < 1e-6
