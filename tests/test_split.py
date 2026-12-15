"""Stage 4, splitting oversized blocks (spec 5.4): unit tests and known answers."""

from __future__ import annotations

from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import shapely
from fixtures import Fixture, features_frame, polygons, shift
from fixtures.splitting import footpath_settlement, roadless_rural
from geopandas.testing import assert_geodataframe_equal
from helpers import (
    blocks_and_lines,
    buildings_at,
    check_borders,
    check_invariants,
    config,
    in_memory,
)
from hypothesis import given, settings
from hypothesis import strategies as st
from shapely import LineString, box

from natseg.attach import attach_occupancy, column_occupancy
from natseg.blocks import Blocks
from natseg.config import NatsegConfig
from natseg.pipeline import Psus, build_psus
from natseg.split import bisect_groups, n_pieces, split_oversized, voronoi_lines

COLUMN = {"source": "column", "column": "hh"}
BLOCK_COLUMNS = ["block_id", "constraint_unit_id", "area_m2", "geometry"]


def check(out: Psus, units: gpd.GeoDataFrame, cfg: NatsegConfig) -> None:
    """Border records and spec 11 invariants on one in-memory run."""
    check_borders(out.blocks, out.borders)
    check_invariants(
        units, out.blocks, out.borders, out.psus, out.excluded, cfg.boundaries.min_shared_border_m
    )


def run(fx: Fixture, buildings: gpd.GeoDataFrame, **sections: dict[str, Any]) -> Psus:
    cfg = config(**sections)
    out = in_memory(fx, buildings, cfg)
    check(out, blocks_and_lines(fx, cfg.boundaries)[0], cfg)
    return out


def fixture_buildings(fx: Fixture) -> gpd.GeoDataFrame:
    """A fixture's buildings with occupancy read from its ``hh`` column."""
    assert fx.buildings is not None
    return column_occupancy(fx.buildings, config(occupancy=COLUMN).occupancy)[0]


def sizes(out: Psus, ids: Any = None) -> list[float]:
    b = out.blocks if ids is None else out.blocks.loc[out.blocks["block_id"].isin(ids)]
    return sorted(b["size_est"].round(9).tolist())


def new_blocks(out: Psus, first: int) -> gpd.GeoDataFrame:
    return out.blocks.loc[out.blocks["block_id"] >= first]


def classes(borders: gpd.GeoDataFrame) -> set[str]:
    return set(borders["boundary_class"].dropna())


def no_artificial(out: Psus) -> bool:
    """No artificial border row anywhere and no PSU flagged for one."""
    return "artificial" not in classes(out.borders) and not out.psus["flag_artificial"].any()


# --------------------------------------------------------------------------
# n_pieces, bisect_groups, voronoi_lines
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("size", "target", "k"),
    [(300, 40, 8), (260, 40, 7), (100, 40, 3), (81, 40, 2), (50, 40, 2), (520, 80, 7)],
)
def test_n_pieces(size: float, target: float, k: int) -> None:
    # 260 / 40 = 6.5 rounds up to 7 (Python's round gives 6); 50 / 40 hits the floor of 2.
    assert n_pieces(size, target) == k


def along_x(n: int) -> np.ndarray:
    return np.column_stack([np.arange(n, dtype=float), np.zeros(n)])


def test_bisect_equal_sites_halves() -> None:
    assert bisect_groups(along_x(4), np.ones(4), 2).tolist() == [0, 0, 1, 1]


def test_bisect_cuts_the_longer_axis() -> None:
    xy = np.array([[0.0, 0.0], [1.0, 10.0], [0.5, 20.0], [0.2, 30.0]])
    assert bisect_groups(xy, np.ones(4), 2).tolist() == [0, 0, 1, 1]
    # Reversed in y: still cut by y, so the labels follow y order.
    assert bisect_groups(xy[::-1].copy(), np.ones(4), 2).tolist() == [1, 1, 0, 0]


def test_bisect_balances_weight_not_count() -> None:
    assert bisect_groups(along_x(4), np.array([3.0, 1, 1, 1]), 2).tolist() == [0, 1, 1, 1]


def test_bisect_three_groups() -> None:
    labels = bisect_groups(along_x(6), np.ones(6), 3)
    assert np.bincount(labels).tolist() == [2, 2, 2]


def test_bisect_ties_take_the_smallest_cut() -> None:
    labels = bisect_groups(along_x(4), np.ones(4), 3)
    assert np.bincount(labels).tolist() == [1, 1, 2]


def test_bisect_single_positive_site_is_one_group() -> None:
    assert bisect_groups(along_x(3), np.array([0.0, 5, 0]), 3).tolist() == [0, 0, 0]


def test_bisect_zero_weight_sites_never_alone() -> None:
    w = np.array([0.0, 0, 1, 1, 0, 0])
    assert bisect_groups(along_x(6), w, 2).tolist() == [0, 0, 0, 1, 1, 1]


@settings(max_examples=50, deadline=None)
@given(
    data=st.data(),
    n=st.integers(1, 30),
    k=st.integers(2, 10),
)
def test_bisect_properties(data: st.DataObject, n: int, k: int) -> None:
    pts = data.draw(
        st.lists(
            st.tuples(st.integers(0, 50), st.integers(0, 50)),
            min_size=n,
            max_size=n,
            unique=True,
        )
    )
    xy = np.array(pts, dtype=float)
    w = np.array(
        data.draw(st.lists(st.sampled_from([0, 0.5, 1, 3, 100]), min_size=n, max_size=n)),
        dtype=float,
    )
    labels = bisect_groups(xy, w, k)
    n_groups = labels.max() + 1
    assert n_groups <= k
    assert sorted(set(labels.tolist())) == list(range(n_groups))
    if (w > 0).any():
        assert (np.bincount(labels, weights=w) > 0).all()
    # Scale invariance: doubling every weight changes no cut.
    assert bisect_groups(xy, 2 * w, k).tolist() == labels.tolist()


def inside(lines: np.ndarray, block: shapely.Geometry) -> shapely.Geometry:
    return shapely.line_merge(shapely.intersection(shapely.union_all(lines), block))


def test_voronoi_two_sites() -> None:
    block = box(0, 0, 100, 100)
    xy = np.array([[25.0, 50.0], [75.0, 50.0]])
    cut = inside(voronoi_lines(xy, np.array([0, 1]), block), block)
    assert cut.equals(LineString([(50, 0), (50, 100)]))


def test_voronoi_dissolves_groups() -> None:
    block = box(0, 0, 100, 100)
    xy = np.array([[10.0, 50.0], [50.0, 50.0], [90.0, 50.0]])
    cut = inside(voronoi_lines(xy, np.array([0, 0, 1]), block), block)
    assert cut.equals(LineString([(70, 0), (70, 100)]))


# --------------------------------------------------------------------------
# split_oversized on the fixtures
# --------------------------------------------------------------------------


def test_left_whole_between_max_and_split_above() -> None:
    fx = footpath_settlement()
    # H = 120 is not above split_above = 120.
    out = run(fx, fixture_buildings(fx), target={"split_above": 120})
    _, m1_blocks, m1_borders, _ = blocks_and_lines(fx)
    assert_geodataframe_equal(out.blocks[BLOCK_COLUMNS], m1_blocks)
    assert_geodataframe_equal(out.borders, m1_borders)
    assert out.psus["size_est"].tolist() == [120.0]
    assert out.psus["flag_size"].tolist() == ["oversize"]
    assert no_artificial(out)


def test_roadless_rural_block() -> None:
    fx = roadless_rural()
    out = run(fx, fixture_buildings(fx))
    blocks, borders = out.blocks, out.borders
    # M1 ids are 1 (south) and 2 (north); the eight pieces follow, consecutive.
    assert blocks["block_id"].tolist() == list(range(2, 11))
    pieces = new_blocks(out, 3)
    assert sorted(pieces["size_est"]) == [37.0] * 4 + [38.0] * 4
    assert sorted(set(pieces["area_m2"].round(6))) == [14_800.0, 15_200.0]

    # The north block now faces the top pieces along the whole road, and each
    # of those pieces has the matching row.
    north = borders.loc[(borders["block_id"] == 2) & borders["neighbor_id"].notna()]
    assert set(north["neighbor_id"].astype(int)) <= set(range(3, 11))
    assert north["length_m"].sum() == pytest.approx(400.0)
    assert (north["boundary_class"] == "major_road").all() and north["barrier"].all()
    mirror = borders.loc[borders["neighbor_id"] == 2]
    assert mirror["length_m"].sum() == pytest.approx(400.0)
    assert (mirror["boundary_class"] == "major_road").all() and mirror["barrier"].all()

    between = borders.loc[
        (borders["block_id"] >= 3) & (borders["neighbor_id"].fillna(0) >= 3).to_numpy()
    ]
    assert len(between) and (between["boundary_class"] == "artificial").all()

    assert len(out.psus) == 8
    assert (out.psus["flag_size"] == "ok").all()
    assert out.psus["flag_artificial"].all()
    assert not out.psus["flag_large_structures"].any()
    assert blocks.loc[blocks["block_id"] == 2, "excluded_id"].tolist() == [1]


def test_footpath_settlement() -> None:
    fx = footpath_settlement()
    out = run(fx, fixture_buildings(fx))
    strips = new_blocks(out, 3)
    assert len(strips) == 3
    assert strips["area_m2"].round(6).tolist() == [20_000.0] * 3
    assert strips["size_est"].tolist() == [40.0] * 3
    between = out.borders.loc[
        out.borders["block_id"].isin(strips["block_id"])
        & out.borders["neighbor_id"].isin(strips["block_id"]).to_numpy()
    ]
    assert len(between) and (between["boundary_class"] == "path").all()
    assert no_artificial(out)
    assert out.psus["size_est"].tolist() == [40.0] * 3
    assert (out.psus["flag_size"] == "ok").all()


def test_step_one_then_step_two() -> None:
    fx = footpath_settlement()
    points = [(10.0 + 20 * i, 5.0 + 10 * j) for i in range(5) for j in range(20)]
    points += [(x0 + 50.0, 10.0 + 20 * j) for x0 in (100, 200) for j in range(10)]
    out = run(fx, buildings_at(points, [1.0] * len(points)))
    # Step 1 kept (largest strip 100 < 120); the west strip (100 > 80) gets
    # k = round(2.5) = 3 and splits into artificial pieces.
    assert sizes(out) == [0.0, 10.0, 10.0, 33.0, 33.0, 34.0]
    assert {"path", "artificial"} <= classes(out.borders)
    path_rows = out.borders.loc[out.borders["boundary_class"] == "path"]
    assert path_rows["length_m"].sum() == pytest.approx(4 * 200.0)


def footpath_geometry(*extra: LineString, strip_paths: bool = True) -> Fixture:
    """Fixture 3's study area and road, with or without its two footways, plus ``extra``."""
    footway = {"highway": "footway"}
    rows = [(LineString([(-50, 200), (350, 200)]), {"highway": "residential"})]
    if strip_paths:
        rows += [(LineString([(x, -50), (x, 200)]), footway) for x in (100, 200)]
    rows += [(line, footway) for line in extra]
    return footpath_settlement()._replace(features=features_frame(rows))


def test_step_one_rejected() -> None:
    # A footway cutting an empty 800 m2 corner off the south block: pieces of
    # 0 and 120 do not lower the largest piece, so step 1 is dropped.
    fx = footpath_geometry(LineString([(250, 210), (310, 150)]), strip_paths=False)
    points = [(10.0 + 20 * i, 10.0 + 20 * j) for i in range(12) for j in range(10)]
    out = run(fx, buildings_at(points, [1.0] * len(points)))
    assert "path" not in classes(out.borders)
    pieces = new_blocks(out, 3)
    assert pieces["size_est"].tolist() == [40.0] * 3
    assert sorted(pieces["area_m2"].round(6)) == [16_000.0, 22_000.0, 22_000.0]


def test_sliver_merges_back() -> None:
    corner = LineString([(-10, 30), (30, -10)])  # cuts a 200 m2 corner
    fx = footpath_geometry(corner)
    out = run(fx, fixture_buildings(footpath_settlement()))
    strips = new_blocks(out, 3)
    assert strips["area_m2"].round(6).tolist() == [20_000.0] * 3
    mid = shapely.line_interpolate_point(
        np.asarray(out.borders.geometry.array, dtype=object), 0.5, normalized=True
    )
    assert (shapely.distance(mid, shift(corner)) > 1e-3).all()


def u_shape() -> Fixture:
    """A U-shaped block (70 000 m2) around a 100 x 200 notch block."""
    road = LineString([(100, 350), (100, 100), (200, 100), (200, 350)])
    return Fixture(
        study_area=polygons([box(0, 0, 300, 300)]),
        constraint_units=None,
        features=features_frame([(road, {"highway": "residential"})]),
    )


BOTTOM = [(25.0 + 50 * i, 20.0) for i in range(6)]


def test_u_shaped_block_gives_one_block_per_arm() -> None:
    top = [(20.0, 290.0), (50.0, 290.0), (80.0, 290.0), (220.0, 290.0), (250.0, 290.0)]
    top.append((280.0, 290.0))
    out = run(u_shape(), buildings_at(BOTTOM + top, [7.0] * 12))
    # H = 84, k = 2, cut by y: the upper group's cell meets both arms.
    assert sizes(out, new_blocks(out, 3)["block_id"]) == [21.0, 21.0, 42.0]
    assert (shapely.get_num_geometries(out.blocks.geometry.to_numpy()) == 1).all()


@pytest.mark.parametrize("mode", ["merge", "exclude"])
def test_u_shaped_block_empty_part(mode: str) -> None:
    top = [(20.0, 290.0), (50.0, 290.0), (80.0, 290.0)]
    out = run(
        u_shape(), buildings_at(BOTTOM + top, [7.0] * 6 + [14.0] * 3), empty_blocks={"mode": mode}
    )
    pieces = new_blocks(out, 3)
    assert sizes(out, pieces["block_id"]) == [0.0, 42.0, 42.0]
    empty_piece = pieces.loc[pieces["size_est"] == 0]
    if mode == "exclude":
        assert empty_piece["excluded_id"].notna().all()
    else:
        assert out.blocks["psu_id"].notna().all()


LARGE = (210.0, 160.0)
SMALL = [(25.0 + 50 * i, 50.0 + 100 * j) for i in range(8) for j in range(3)]


def large_psu(out: Psus) -> pd.Series:
    """The PSU row holding the large building."""
    pt = shift(shapely.Point(LARGE))
    block = out.blocks.loc[out.blocks.geometry.intersects(pt)]
    pid = block["psu_id"].iloc[0]
    row: pd.Series = out.psus.loc[out.psus["psu_id"] == pid].iloc[0]
    return row


def test_single_large_building_is_left_oversize() -> None:
    out = run(roadless_rural(), buildings_at([*SMALL, LARGE], [1.0] * 24 + [100.0]))
    # H = 124, k = 3: pieces of 12, 8, and 104 around the large building.
    assert sizes(out, new_blocks(out, 3)["block_id"]) == [8.0, 12.0, 104.0]
    above = out.blocks.loc[out.blocks["size_est"] > 80]
    assert len(above) == 1
    assert above.geometry.iloc[0].intersects(shift(shapely.Point(LARGE)))
    row = large_psu(out)
    assert row["flag_size"] == "oversize" and row["flag_large_structures"]
    assert out.psus["flag_large_structures"].sum() == 1


def test_small_artificial_pieces_are_not_merged_as_slivers() -> None:
    # Twenty 40-household buildings 20 m apart: H = 800, k = 20, one building
    # per group. Inner Voronoi cells are 400 m2, below min_block_area_m2
    # (500); merging them as slivers would rejoin groups and leave a block
    # above split_above that no single building explains (spec 5.4).
    pts = [(150.0 + 20 * i, 100.0 + 20 * j) for i in range(5) for j in range(4)]
    out = run(roadless_rural(), buildings_at(pts, [40.0] * len(pts)))
    assert sizes(out, new_blocks(out, 3)["block_id"]) == [40.0] * 20
    assert (out.psus["flag_size"] == "ok").all()


def test_one_building_only_stays_whole() -> None:
    fx = roadless_rural()
    out = run(fx, buildings_at([LARGE], [100.0]))
    _, m1_blocks, _, _ = blocks_and_lines(fx)
    assert_geodataframe_equal(out.blocks[BLOCK_COLUMNS], m1_blocks)
    row = large_psu(out)
    assert row["flag_size"] == "oversize" and row["flag_large_structures"]
    assert no_artificial(out)


# --------------------------------------------------------------------------
# determinism and random weights
# --------------------------------------------------------------------------

RURAL = roadless_rural()
RURAL_M1 = blocks_and_lines(RURAL)
assert RURAL.buildings is not None
RURAL_POINTS = [
    (p.x, p.y) for p in RURAL.buildings.geometry.centroid.translate(-500_000.0, -830_000.0)
]


def split_once(buildings: gpd.GeoDataFrame, cfg: NatsegConfig) -> Blocks:
    units, blocks, borders, lines = RURAL_M1
    assigned, sized = attach_occupancy(buildings, blocks, cfg.target.measure)
    return split_oversized(sized, borders, assigned, lines, units, cfg)


def test_split_deterministic() -> None:
    cfg = config()
    a = split_once(fixture_buildings(RURAL), cfg)
    b = split_once(fixture_buildings(RURAL), cfg)
    assert_geodataframe_equal(a.blocks, b.blocks)
    assert_geodataframe_equal(a.borders, b.borders)


@settings(max_examples=10, deadline=None)
@given(
    weights=st.lists(
        st.sampled_from([0.0, 0.5, 1.0, 2.0, 90.0]),
        min_size=len(RURAL_POINTS),
        max_size=len(RURAL_POINTS),
    ),
    seed=st.integers(0, 1000),
    mode=st.sampled_from(["merge", "keep", "exclude"]),
)
def test_split_random_weights(weights: list[float], seed: int, mode: str) -> None:
    cfg = config(run={"name": "t", "output_dir": "out", "seed": seed}, empty_blocks={"mode": mode})
    buildings = buildings_at(RURAL_POINTS, weights)
    units, blocks, borders, lines = RURAL_M1
    out = build_psus(units, blocks, borders, lines, buildings, cfg)
    check(out, units, cfg)
    total = out.psus["size_est"].sum() + out.excluded["size_est"].sum()
    assert total == pytest.approx(sum(weights), rel=1e-9, abs=1e-9)
    again = build_psus(units, blocks, borders, lines, buildings, cfg)
    assert_geodataframe_equal(out.blocks, again.blocks)
    assert_geodataframe_equal(out.borders, again.borders)
    assert_geodataframe_equal(out.psus, again.psus)
