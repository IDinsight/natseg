"""End-to-end runs on the synthetic fixtures: spec 11 invariants and known answers (M3, M4)."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import geopandas as gpd
import pandas as pd
import pytest
from fixtures import write_fixture
from fixtures.barriers import barrier_end
from fixtures.grid_town import grid_town
from geopandas.testing import assert_geodataframe_equal, assert_geoseries_equal
from helpers import (
    block_at,
    blocks_of,
    check_borders,
    check_invariants,
    config,
    local_centroids,
)
from hypothesis import given, settings
from hypothesis import strategies as st

import natseg
from natseg.attach import contributions
from natseg.config import NatsegConfig, load_config
from natseg.merge import merge_blocks
from natseg.pipeline import Result

BIG_TARGET = {"size": 250, "min": 200, "max": 300, "split_above": 600}


def run_fixture(
    name: str, directory: Path, cfg: Mapping[str, Mapping[str, Any]] | None = None
) -> Result:
    """Write a fixture, run it end to end, and check the invariants."""
    result = natseg.run(load_config(write_fixture(name, directory, cfg)))
    check(result)
    return result


def check(result: Result, merged: Any = None) -> None:
    m = merged or result
    check_borders(m.blocks, result.borders)
    check_invariants(
        result.units,
        m.blocks,
        result.borders,
        m.psus,
        m.excluded,
        result.config.boundaries.min_shared_border_m,
    )


def with_seed(cfg: NatsegConfig, seed: int, **sections: dict[str, Any]) -> NatsegConfig:
    data = cfg.model_dump()
    data["run"]["seed"] = seed
    for section, values in sections.items():
        data[section].update(values)
    return NatsegConfig.model_validate(data)


def psu_blocks(result: Any) -> dict[str, set[int]]:
    """psu_id -> block ids."""
    b = result.blocks.loc[result.blocks["psu_id"].notna()]
    return {str(k): {int(x) for x in v} for k, v in b.groupby("psu_id")["block_id"]}


# --------------------------------------------------------------------------
# grid town (fixture 1)
# --------------------------------------------------------------------------


@pytest.fixture(scope="module")
def grid_run(tmp_path_factory: pytest.TempPathFactory) -> Result:
    return run_fixture("grid_town", tmp_path_factory.mktemp("grid"))


def test_total_size_preserved_from_buildings(grid_run: Result) -> None:
    b = grid_run.buildings
    assert b["block_id"].notna().all()
    from_buildings = float((b["p_residential"] * b["hh_per_building"]).sum())
    assert from_buildings == 490.0
    total = grid_run.psus["size_est"].sum() + grid_run.excluded["size_est"].sum()
    assert total == pytest.approx(from_buildings, rel=1e-9)


def test_deterministic(grid_run: Result) -> None:
    again = natseg.run(grid_run.config)
    assert_geodataframe_equal(grid_run.psus, again.psus)
    assert_geodataframe_equal(grid_run.excluded, again.excluded)
    assert grid_run.blocks["psu_id"].equals(again.blocks["psu_id"])


def test_grid_town_river_and_major_road_are_borders(grid_run: Result) -> None:
    blocks = grid_run.blocks
    xy = local_centroids(blocks).assign(psu=blocks["psu_id"], unit=blocks["constraint_unit_id"])
    for _, g in xy.loc[xy["psu"].notna()].groupby("psu"):
        assert (g["y"] < 350).nunique() == 1
        if (g["unit"] == "2").all():
            assert (g["x"] < 300).nunique() == 1
    assert not grid_run.psus["flag_multipart"].any()
    # The pond is the only excluded row (merge-mode isolated fallback).
    assert len(grid_run.excluded) == 1
    pond = block_at(blocks, 50, 50)
    assert blocks.loc[blocks["block_id"] == pond, "excluded_id"].tolist() == [1]


def test_grid_town_known_partition(grid_run: Result) -> None:
    for seed in (0, 1, 7):
        cfg = with_seed(grid_run.config, seed, target=BIG_TARGET)
        m = merge_blocks(grid_run.blocks, grid_run.borders, grid_run.units, cfg)
        check(grid_run, m)
        assert (m.psus["flag_size"] == "undersize_isolated").all()
        xy = local_centroids(m.blocks).assign(psu=m.blocks["psu_id"])
        regions: dict[tuple[str, bool, bool], tuple[float, int]] = {}
        for pid, g in xy.loc[xy["psu"].notna()].groupby("psu"):
            row = m.psus.loc[m.psus["psu_id"] == pid].iloc[0]
            key = (row["constraint_unit_id"], bool(g["x"].min() >= 300), bool(g["y"].min() > 350))
            assert key not in regions
            regions[key] = (row["size_est"], len(g))
        assert regions == {
            ("1", False, False): (120.0, 12),
            ("1", False, True): (90.0, 9),
            ("2", False, False): (40.0, 4),
            ("2", False, True): (30.0, 3),
            ("2", True, False): (120.0, 12),
            ("2", True, True): (90.0, 9),
        }


def test_grid_town_isolated_keep(tmp_path: Path) -> None:
    r = run_fixture("grid_town", tmp_path, {"empty_blocks": {"isolated": "keep"}})
    assert len(r.excluded) == 0
    empty = r.psus.loc[r.psus["flag_size"] == "empty"]
    assert len(empty) == 1
    assert empty["mos"].tolist() == [1.0]
    pond = block_at(r.blocks, 50, 50)
    assert psu_blocks(r)[empty["psu_id"].iloc[0]] == {pond}


# --------------------------------------------------------------------------
# island (fixture 4) and a barrier ending partway across a unit
# --------------------------------------------------------------------------


def test_island(tmp_path: Path) -> None:
    r = run_fixture("island", tmp_path)
    assert sorted(r.psus["size_est"]) == [5.0, 40.0, 40.0]
    flags = dict(zip(r.psus["size_est"], r.psus["flag_size"], strict=False))
    assert flags == {5.0: "undersize_isolated", 40.0: "ok"}
    island_psu = r.psus.loc[r.psus["size_est"] == 5.0, "psu_id"].iloc[0]
    assert psu_blocks(r)[island_psu] == {block_at(r.blocks, 300, 300)}


def test_barrier_end(tmp_path: Path) -> None:
    r = run_fixture("barrier_end", tmp_path)
    ids = {
        name: block_at(r.blocks, x, y)
        for name, x, y in [
            ("WS", 50, 50),
            ("WN", 50, 150),
            ("MS", 150, 50),
            ("MN", 150, 150),
            ("ES", 250, 50),
            ("EN", 250, 150),
        ]
    }
    for seed in range(20):
        m = merge_blocks(r.blocks, r.borders, r.units, with_seed(r.config, seed))
        check(r, m)
        # Some seeds never try a merge across the barrier's end with the
        # default target; with a target every component is under, greedy
        # keeps merging until blocked.
        m = merge_blocks(r.blocks, r.borders, r.units, with_seed(r.config, seed, target=BIG_TARGET))
        check(r, m)
        assert (m.psus["flag_size"] == "undersize_isolated").all()
        groups = sorted(psu_blocks(m).values(), key=min)
        assert len(groups) == 2
        south = next(g for g in groups if ids["WS"] in g)
        north = next(g for g in groups if ids["WN"] in g)
        assert ids["MS"] in south
        assert ids["MN"] in north
        assert south != north


# --------------------------------------------------------------------------
# fixtures 2 (roadless rural block) and 3 (footpath settlement): splitting (M4)
# --------------------------------------------------------------------------


def total_from_buildings(result: Result) -> float:
    b = result.buildings
    assert b["block_id"].notna().all()
    return float(contributions(b, result.config.target.measure).sum())


def assert_same_run(a: Result, b: Result) -> None:
    assert_geodataframe_equal(a.psus, b.psus)
    assert_geodataframe_equal(a.excluded, b.excluded)
    assert_geodataframe_equal(a.blocks, b.blocks)
    assert_geodataframe_equal(a.borders, b.borders)


def test_roadless_rural_end_to_end(tmp_path: Path) -> None:
    r = run_fixture("roadless_rural", tmp_path)
    assert total_from_buildings(r) == 300.0
    assert r.psus["size_est"].sum() + r.excluded["size_est"].sum() == pytest.approx(300.0)
    assert len(r.psus) == 8
    assert sorted(r.psus["size_est"]) == [37.0] * 4 + [38.0] * 4
    assert (r.psus["flag_size"] == "ok").all()
    assert r.psus["flag_artificial"].all()
    assert not r.psus["flag_large_structures"].any()
    assert len(r.excluded) == 1
    assert_same_run(r, natseg.run(r.config))


def test_footpath_settlement_end_to_end(tmp_path: Path) -> None:
    r = run_fixture("footpath_settlement", tmp_path)
    assert total_from_buildings(r) == 120.0
    assert r.psus["size_est"].tolist() == [40.0] * 3
    assert (r.psus["flag_size"] == "ok").all()
    assert not r.psus["flag_artificial"].any()
    assert len(r.excluded) == 0
    assert_same_run(r, natseg.run(r.config))


@pytest.mark.parametrize("name", ["roadless_rural", "footpath_settlement"])
def test_scaling_invariance(tmp_path: Path, name: str) -> None:
    """Doubling every building's size and every target gives the same PSUs (spec 11).

    Factor 2 so float arithmetic scales exactly: multiplying by a power of
    two is exact, so every sum and comparison scales with it.
    """
    base = run_fixture(name, tmp_path / "base")
    config_path = write_fixture(
        name,
        tmp_path / "double",
        {
            "target": {"size": 80, "min": 60, "max": 100, "split_above": 160},
            "empty_blocks": {"below": 1.0},
        },
    )
    path = tmp_path / "double" / "buildings.gpkg"
    buildings = gpd.read_file(path)
    buildings["hh"] = buildings["hh"] * 2
    buildings.to_file(path, engine="pyogrio")
    double = natseg.run(load_config(config_path))
    check(double)

    a = base.blocks.sort_values("block_id").reset_index(drop=True)
    b = double.blocks.sort_values("block_id").reset_index(drop=True)
    assert a["block_id"].tolist() == b["block_id"].tolist()
    assert_geoseries_equal(a.geometry, b.geometry)
    assert a["psu_id"].equals(b["psu_id"])
    assert (b["size_est"] == 2 * a["size_est"]).all()
    rows = ["block_id", "neighbor_id", "boundary_class"]
    assert base.borders[rows].equals(double.borders[rows])
    flags = ["psu_id", "flag_size", "flag_multipart", "flag_artificial", "flag_large_structures"]
    assert base.psus[flags].equals(double.psus[flags])
    assert (double.psus["size_est"] == 2 * base.psus["size_est"]).all()


# --------------------------------------------------------------------------
# fixture 6: the three empty-block modes
# --------------------------------------------------------------------------

F6_POINTS = {
    "SE": (300, 50),
    "SW": (100, 50),
    "NW": (100, 250),
    "NE": (250, 200),
    "pond": (75, 215),
    "corner": (360, 260),
}


@pytest.mark.parametrize(
    "mode",
    [
        {"mode": "merge"},
        {"mode": "merge", "isolated": "keep"},
        {"mode": "keep"},
        {"mode": "exclude"},
    ],
)
def test_fixture6_empty_modes(tmp_path: Path, mode: dict[str, str]) -> None:
    r = run_fixture("mixed_footprints", tmp_path, {"empty_blocks": mode})
    ids = {k: block_at(r.blocks, x, y) for k, (x, y) in F6_POINTS.items()}
    sizes = dict(zip(r.blocks["block_id"], r.blocks["size_est"], strict=True))
    assert {k: round(sizes[v], 6) for k, v in ids.items()} == {
        "SE": 0,
        "SW": 52,
        "NW": 24,
        "NE": 16,
        "pond": 0,
        "corner": 0,
    }
    groups = psu_blocks(r)
    flag = dict(zip(r.psus["psu_id"], r.psus["flag_size"], strict=True))
    psu_of = {int(b): p for b, p in zip(r.blocks["block_id"], r.blocks["psu_id"], strict=True)}
    excluded = set(r.blocks.loc[r.blocks["excluded_id"].notna(), "block_id"].astype(int))
    empty_psus = [g for p, g in groups.items() if flag[p] == "empty"]

    # NE (16) joins NW (24): 40 ok. SW (52) is above max but never undersize.
    assert {ids["NE"], ids["NW"]} <= groups[psu_of[ids["NE"]]]
    assert flag[psu_of[ids["NE"]]] == "ok"
    assert flag[psu_of[ids["SW"]]] == "oversize"

    if mode == {"mode": "merge"}:
        assert not pd.isna(psu_of[ids["SE"]])
        assert excluded == {ids["pond"], ids["corner"]}
        assert len(r.excluded) == 2
        assert empty_psus == []
    elif mode == {"mode": "merge", "isolated": "keep"}:
        assert sorted(empty_psus, key=min) == sorted([{ids["pond"]}, {ids["corner"]}], key=min)
        assert excluded == set()
    elif mode == {"mode": "keep"}:
        assert sorted(empty_psus, key=min) == sorted(
            [{ids["SE"]}, {ids["pond"]}, {ids["corner"]}], key=min
        )
        assert (r.psus.loc[r.psus["flag_size"] == "empty", "mos"] == 1.0).all()
        assert excluded == set()
    else:
        assert excluded == {ids["SE"], ids["pond"], ids["corner"]}
        assert len(r.excluded) == 3
        assert all(pd.isna(psu_of[ids[k]]) for k in ("SE", "pond", "corner"))


# --------------------------------------------------------------------------
# hypothesis on merge_blocks with fixture blocks
# --------------------------------------------------------------------------

LEVELS = [0.0, 0.2, 5.0, 10.0, 25.0, 60.0, 100.0]
GRID = blocks_of(grid_town())
BARRIER_END = blocks_of(barrier_end())


@settings(max_examples=25, deadline=None)
@given(
    which=st.sampled_from(["grid", "barrier_end"]),
    data=st.data(),
    mode=st.sampled_from(["merge", "keep", "exclude"]),
    isolated=st.sampled_from(["keep", "exclude"]),
    seed=st.integers(0, 1000),
)
def test_invariants_random_sizes(
    which: str, data: st.DataObject, mode: str, isolated: str, seed: int
) -> None:
    units, blocks, borders = GRID if which == "grid" else BARRIER_END
    sizes = data.draw(st.lists(st.sampled_from(LEVELS), min_size=len(blocks), max_size=len(blocks)))
    cfg = config(
        run={"name": "t", "output_dir": "out", "seed": seed},
        empty_blocks={"mode": mode, "isolated": isolated},
    )
    sized = blocks.assign(size_est=sizes)
    m = merge_blocks(sized, borders, units, cfg)
    check_invariants(units, m.blocks, borders, m.psus, m.excluded, 10.0)
    again = merge_blocks(sized, borders, units, cfg)
    assert_geodataframe_equal(m.psus, again.psus)
    assert m.blocks["psu_id"].equals(again.blocks["psu_id"])
