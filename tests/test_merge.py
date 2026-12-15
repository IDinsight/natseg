"""Stage 5: empty blocks, target overrides, merge_blocks (spec 5.5, 5.6, 8)."""

from __future__ import annotations

import logging
from typing import Any

import geopandas as gpd
import pytest
from fixtures import Fixture, features_frame, polygons
from fixtures.grid_town import grid_town
from helpers import blocks_of, check_invariants, config, dual_graph, local_centroids
from hypothesis import given, settings
from hypothesis import strategies as st
from shapely import LineString, box

from natseg.config import EmptyBlocksConfig, NatsegConfig, TargetLimits
from natseg.io import InputError
from natseg.merge import EXCLUDED_COLUMNS, PSU_COLUMNS, handle_empty, merge_blocks, unit_limits

S_MAX = 10

# --------------------------------------------------------------------------
# handle_empty on hand-built graphs
# --------------------------------------------------------------------------


def empty_cfg(**kw: Any) -> EmptyBlocksConfig:
    return EmptyBlocksConfig(**kw)


def test_group_totals() -> None:
    # 1 - 2 - 3 and 4 - 5 - 6: candidates 1, 2 total 0.6 (populated); 4, 5
    # total 0.4 (an empty group).
    dg = dual_graph(
        {1: 0.3, 2: 0.3, 3: 40, 4: 0.2, 5: 0.2, 6: 40},
        [(1, 2, 4), (2, 3, 4), (4, 5, 4), (5, 6, 4)],
    )
    out = handle_empty(dg, empty_cfg(mode="exclude"), 0, S_MAX)
    assert out.excluded == [(4, 5)]
    assert out.empty_psus == []
    assert sorted(out.graph.graph.nodes) == [1, 2, 3, 6]
    merged = handle_empty(dg, empty_cfg(), 0, S_MAX)
    assert merged.graph.graph.nodes[6]["blocks"] == (4, 5, 6)
    assert merged.excluded == []


def test_groups_do_not_wrap_round_a_barrier_end() -> None:
    # Candidates 1 - 3 - 2 with a barrier pair (1, 2): two groups, not one.
    dg = dual_graph({1: 0, 2: 0, 3: 0}, [(1, 3, 2), (3, 2, 4)], barriers=[(1, 2)])
    out = handle_empty(dg, empty_cfg(mode="exclude"), 0, S_MAX)
    assert out.excluded == [(1, 3), (2,)]


def test_merge_joins_weakest_boundary() -> None:
    # Group {1, 4}: its border with 2 is max(1, 7) = 7, with 3 it is 3.
    dg = dual_graph({1: 0, 4: 0, 2: 40, 3: 40}, [(1, 4, 0), (1, 2, 1), (4, 2, 7), (1, 3, 3)])
    out = handle_empty(dg, empty_cfg(), 0, S_MAX)
    assert out.graph.graph.nodes[3]["blocks"] == (1, 3, 4)
    assert out.graph.graph.nodes[2]["blocks"] == (2,)


def test_merge_passes_over_barrier_separated_neighbour() -> None:
    # Group {1, 4}: 1 touches 2 weakly, but 4 shares a barrier with 2.
    dg = dual_graph(
        {1: 0, 4: 0, 2: 40, 3: 40},
        [(1, 4, 0), (1, 2, 1), (1, 3, 5)],
        barriers=[(4, 2)],
    )
    out = handle_empty(dg, empty_cfg(), 0, S_MAX)
    assert out.graph.graph.nodes[3]["blocks"] == (1, 3, 4)


def test_two_groups_sharing_a_barrier_cannot_join_one_block() -> None:
    # Groups {1} and {2} share a barrier border; both touch 3, and 2 also 4.
    dg = dual_graph(
        {1: 0, 2: 0, 3: 40, 4: 40}, [(1, 3, 1), (2, 3, 1), (2, 4, 6)], barriers=[(1, 2)]
    )
    out = handle_empty(dg, empty_cfg(), 0, S_MAX)
    assert out.graph.graph.nodes[3]["blocks"] == (1, 3)
    assert out.graph.graph.nodes[4]["blocks"] == (2, 4)
    # Without block 4 the second group takes the isolated fallback.
    dg = dual_graph({1: 0, 2: 0, 3: 40}, [(1, 3, 1), (2, 3, 1)], barriers=[(1, 2)])
    out = handle_empty(dg, empty_cfg(), 0, S_MAX)
    assert out.excluded == [(2,)]


@pytest.mark.parametrize("isolated", ["keep", "exclude"])
def test_merge_isolated_fallback(isolated: str) -> None:
    dg = dual_graph({1: 0, 2: 40}, [], barriers=[(1, 2)])
    out = handle_empty(dg, empty_cfg(isolated=isolated), 0, S_MAX)
    if isolated == "keep":
        assert (out.empty_psus, out.excluded) == ([(1,)], [])
    else:
        assert (out.empty_psus, out.excluded) == ([], [(1,)])
    assert sorted(out.graph.graph.nodes) == [2]


@pytest.mark.parametrize("mode", ["keep", "exclude"])
def test_keep_and_exclude_links(mode: str) -> None:
    dg = dual_graph({1: 0, 2: 40, 3: 40, 4: 40}, [(1, 2, 3), (1, 3, 5), (1, 4, 1)])
    out = handle_empty(dg, empty_cfg(mode=mode), 0, S_MAX)
    assert (out.empty_psus if mode == "keep" else out.excluded) == [(1,)]
    assert sorted(out.graph.graph.nodes) == [2, 3, 4]
    assert out.graph.links == {(2, 3): 5, (2, 4): 3, (3, 4): 5}


# --------------------------------------------------------------------------
# unit_limits
# --------------------------------------------------------------------------

W_OVERRIDE = {"size": 10, "min": 5, "max": 15, "split_above": 30}


def overrides_config(**extra: Any) -> NatsegConfig:
    return config(
        target={"overrides": {"field": "unit_name", "values": {"W": W_OVERRIDE}}}, **extra
    )


@pytest.fixture(scope="module")
def grid() -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame, gpd.GeoDataFrame]:
    return blocks_of(grid_town())


def test_unit_limits_no_field(grid: Any) -> None:
    units = grid[0]
    limits = unit_limits(units, config().target)
    assert limits == {"1": TargetLimits(), "2": TargetLimits()}


def test_unit_limits_overrides(grid: Any, caplog: pytest.LogCaptureFixture) -> None:
    units = grid[0]
    with caplog.at_level(logging.WARNING):
        limits = unit_limits(units, overrides_config().target)
    assert limits["1"] == TargetLimits(**W_OVERRIDE)
    assert limits["2"] == TargetLimits()
    assert "No target override for unit_name='E'" in caplog.text


def test_unit_limits_null_value_uses_top_level(grid: Any) -> None:
    units = grid[0].copy()
    units["unit_name"] = [None, "W"]
    limits = unit_limits(units, overrides_config().target)
    assert limits == {"1": TargetLimits(), "2": TargetLimits(**W_OVERRIDE)}


def test_unit_limits_missing_field(grid: Any) -> None:
    cfg = config(target={"overrides": {"field": "nope"}})
    with pytest.raises(InputError, match="'nope' is not a column"):
        unit_limits(grid[0], cfg.target)
    no_layer = blocks_of(grid_town(with_units=False))[0]
    with pytest.raises(InputError, match="'unit_name' is not a column"):
        unit_limits(no_layer, overrides_config().target)


# --------------------------------------------------------------------------
# merge_blocks on in-memory blocks with sizes set directly
# --------------------------------------------------------------------------


def row_of_three() -> Fixture:
    """Three 100 x 100 blocks in a row, split by minor roads at x = 100 and 200."""
    rows = [(LineString([(x, -50), (x, 150)]), {"highway": "residential"}) for x in (100.0, 200.0)]
    return Fixture(polygons([box(0, 0, 300, 100)]), None, features_frame(rows))


@pytest.fixture(scope="module")
def three() -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame, gpd.GeoDataFrame]:
    return blocks_of(row_of_three())


def with_sizes(blocks: gpd.GeoDataFrame, west: float, mid: float, east: float) -> gpd.GeoDataFrame:
    x = local_centroids(blocks)["x"]
    size = [west if xi < 100 else mid if xi < 200 else east for xi in x]
    return blocks.assign(size_est=size)


def run_three(three: Any, sizes: tuple[float, float, float], cfg: NatsegConfig) -> Any:
    units, blocks, borders = three
    merged = merge_blocks(with_sizes(blocks, *sizes), borders, units, cfg)
    check_invariants(units, merged.blocks, borders, merged.psus, merged.excluded, 10.0)
    return merged


def test_pass_through_exclude(three: Any) -> None:
    m = run_three(three, (20, 0, 20), config(empty_blocks={"mode": "exclude"}))
    assert len(m.psus) == 1
    psu = m.psus.iloc[0]
    assert psu["size_est"] == 40
    assert psu["flag_multipart"]
    assert psu["flag_size"] == "ok"
    assert len(m.excluded) == 1
    assert list(m.psus.columns) == PSU_COLUMNS
    assert list(m.excluded.columns) == EXCLUDED_COLUMNS
    assert m.excluded["excluded_id"].tolist() == [1]


def test_pass_through_keep(three: Any) -> None:
    m = run_three(three, (20, 0, 20), config(empty_blocks={"mode": "keep", "floor_mos": 2}))
    assert sorted(m.psus["flag_size"]) == ["empty", "ok"]
    ok = m.psus.loc[m.psus["flag_size"] == "ok"].iloc[0]
    assert ok["flag_multipart"]
    assert ok["mos"] == 40
    empty = m.psus.loc[m.psus["flag_size"] == "empty"].iloc[0]
    assert not empty["flag_multipart"]
    assert empty["mos"] == 2
    assert empty["size_est"] == 0
    assert len(m.excluded) == 0


def test_pass_through_merge(three: Any) -> None:
    m = run_three(three, (20, 0, 20), config())
    assert len(m.psus) == 1
    assert m.psus["size_est"].tolist() == [40]
    assert not m.psus["flag_multipart"].any()
    assert len(m.excluded) == 0
    assert list(m.excluded.columns) == EXCLUDED_COLUMNS


def test_oversized_block_stays_whole(three: Any, caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.INFO):
        m = run_three(three, (100, 20, 20), config())
    assert "1 blocks are above split_above" in caplog.text
    big = m.psus.loc[m.psus["size_est"] == 100]
    assert len(big) == 1
    assert big["flag_size"].iloc[0] == "oversize"
    west = m.blocks.loc[m.blocks["size_est"] == 100].geometry.iloc[0]
    assert big.geometry.iloc[0].equals(west)
    assert sorted(m.psus["size_est"]) == [40, 100]


def test_rule_b_flags_oversize(three: Any) -> None:
    m = run_three(three, (45, 20, 45), config())
    assert sorted(m.psus["flag_size"]) == ["ok", "oversize"]
    assert sorted(m.psus["size_est"]) == [45, 65]


def test_flags_agree_with_greedy_at_min() -> None:
    # Four blocks in a row; 0.4 + 2.4 + 27.2 is 30 (min) when summed in one
    # order and 29.999999999999996 in another. Greedy stops at 30, so that
    # PSU must not then be flagged undersize_isolated next to an allowed
    # neighbour (the 40 block).
    rows = [(LineString([(x, -50), (x, 150)]), {"highway": "residential"}) for x in (100, 200, 300)]
    units, blocks, borders = blocks_of(
        Fixture(polygons([box(0, 0, 400, 100)]), None, features_frame(rows))
    )
    sizes = [[0.4, 2.4, 27.2, 40.0][int(x // 100)] for x in local_centroids(blocks)["x"]]
    m = merge_blocks(blocks.assign(size_est=sizes), borders, units, config())
    check_invariants(units, m.blocks, borders, m.psus, m.excluded, 10.0)
    assert "undersize_isolated" not in set(m.psus["flag_size"])


def test_psu_ids_follow_lowest_block_id(grid: Any) -> None:
    units, blocks, borders = grid
    # 10 per block, the pond (the only block under 1000 m2) empty.
    sizes = (blocks["area_m2"] > 1000).astype(float) * 10
    m = merge_blocks(blocks.assign(size_est=sizes), borders, units, config())
    assert m.excluded["excluded_id"].tolist() == [1]
    for uid in ("1", "2"):
        mine = m.psus.loc[m.psus["constraint_unit_id"] == uid, "psu_id"].tolist()
        assert mine == [f"{uid}-{k}" for k in range(1, len(mine) + 1)]
        lowest = m.blocks.groupby("psu_id")["block_id"].min()
        assert [lowest[p] for p in mine] == sorted(lowest[p] for p in mine)
    assert m.blocks["psu_id"].dtype == "string"
    assert m.blocks["excluded_id"].dtype == "Int64"


def test_overrides_per_unit(grid: Any) -> None:
    units, blocks, borders = grid
    # Every block 10, the pond included (so the pond is a PSU, not empty).
    m = merge_blocks(blocks.assign(size_est=10.0), borders, units, overrides_config())
    check_invariants(units, m.blocks, borders, m.psus, m.excluded, 10.0)
    west = m.psus.loc[m.psus["constraint_unit_id"] == "1"]
    east = m.psus.loc[m.psus["constraint_unit_id"] == "2"]
    assert (west["size_est"] == 10).all()
    assert (west["flag_size"] == "ok").all()
    assert len(west) == (blocks["constraint_unit_id"] == "1").sum()
    assert (east["size_est"] >= 30).all()
    assert not (east["flag_size"] == "undersize_isolated").any()


# --------------------------------------------------------------------------
# scaling invariance (spec 11)
# --------------------------------------------------------------------------

LEVELS = [0.0, 0.2, 5.0, 10.0, 25.0, 60.0, 100.0]


def scaled_config(factor: float, mode: str) -> NatsegConfig:
    return config(
        target={
            "size": 40 * factor,
            "min": 30 * factor,
            "max": 50 * factor,
            "split_above": 80 * factor,
        },
        empty_blocks={"mode": mode, "below": 0.5 * factor},
    )


@settings(max_examples=15, deadline=None)
@given(
    sizes=st.lists(st.sampled_from(LEVELS), min_size=50, max_size=50),
    mode=st.sampled_from(["merge", "keep", "exclude"]),
)
def test_scaling_invariance(grid: Any, sizes: list[float], mode: str) -> None:
    # Factor 2 so float sums scale exactly and no comparison flips.
    units, blocks, borders = grid
    base = merge_blocks(blocks.assign(size_est=sizes), borders, units, scaled_config(1, mode))
    doubled = merge_blocks(
        blocks.assign(size_est=[2 * s for s in sizes]), borders, units, scaled_config(2, mode)
    )
    assert base.blocks["psu_id"].equals(doubled.blocks["psu_id"])
    assert base.blocks["excluded_id"].equals(doubled.blocks["excluded_id"])
    assert (doubled.psus["size_est"].to_numpy() == 2 * base.psus["size_est"].to_numpy()).all()
    assert base.psus["flag_size"].tolist() == doubled.psus["flag_size"].tolist()
