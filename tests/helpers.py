"""Test helpers: hand-built graphs, in-memory blocks and pipeline runs, invariant checks."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

import geopandas as gpd
import networkx as nx
import pandas as pd
import pytest
import shapely
from fixtures import X0, Y0, Fixture, polygons

from natseg.blocks import build_blocks, prepare_units
from natseg.config import BoundariesConfig, NatsegConfig, TargetLimits
from natseg.features import prepare_features
from natseg.graph import DualGraph
from natseg.pipeline import Psus, build_psus

LIMITS = TargetLimits()  # size 40, min 30, max 50, split_above 80


def config(**sections: dict[str, Any]) -> NatsegConfig:
    """A valid config with the given sections; inputs are never read."""
    data: dict[str, Any] = {
        "run": {"name": "t", "output_dir": "out"},
        "inputs": {"study_area": "study_area.gpkg"},
        "occupancy": {"persons_per_household": 5.0},
    }
    for section, values in sections.items():
        data[section] = {**data.get(section, {}), **values}
    return NatsegConfig.model_validate(data)


def dual_graph(
    sizes: Mapping[int, float],
    edges: Iterable[tuple[int, int, int]],
    barriers: Iterable[tuple[int, int]] = (),
    links: Mapping[tuple[int, int], int] | None = None,
    limits: TargetLimits = LIMITS,
    areas: Mapping[int, float] | None = None,
) -> DualGraph:
    """A dual graph built by hand, without geometry. Edges are (u, v, strength)."""
    g = nx.Graph()
    for v, s in sizes.items():
        g.add_node(v, blocks=(v,), size=float(s), area_m2=float((areas or {}).get(v, 1.0)))
    for u, v, st in edges:
        g.add_edge(u, v, strength=st, length_m=100.0)
    nbrs: defaultdict[int, set[int]] = defaultdict(set)
    for u, v in barriers:
        nbrs[u].add(v)
        nbrs[v].add(u)
    return DualGraph(
        unit_id="1",
        limits=limits,
        graph=g,
        barrier_nbrs={k: frozenset(v) for k, v in nbrs.items()},
        links=dict(links or {}),
    )


def blocks_and_lines(
    fx: Fixture, boundaries: BoundariesConfig | None = None
) -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame, gpd.GeoDataFrame, gpd.GeoDataFrame]:
    """(units, blocks, borders, prepared lines) for a fixture, built in memory."""
    cfg = boundaries or BoundariesConfig()
    units = prepare_units(fx.study_area, fx.constraint_units, None)
    prepared = prepare_features(fx.features, fx.study_area, cfg)
    out = build_blocks(units, prepared.lines, cfg)
    return units, out.blocks, out.borders, prepared.lines


def blocks_of(
    fx: Fixture, boundaries: BoundariesConfig | None = None
) -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame, gpd.GeoDataFrame]:
    """(units, blocks, borders) for a fixture, built in memory (no occupancy)."""
    units, blocks, borders, _ = blocks_and_lines(fx, boundaries)
    return units, blocks, borders


def buildings_at(
    points: Sequence[tuple[float, float]], weights: Sequence[float]
) -> gpd.GeoDataFrame:
    """2 x 2 m buildings centred on local points, with occupancy columns set directly.

    ``p_residential`` is 1, so each building contributes its weight under
    ``measure: households``.
    """
    return polygons(
        [shapely.box(x - 1, y - 1, x + 1, y + 1) for x, y in points],
        p_residential=[1.0] * len(points),
        hh_per_building=[float(w) for w in weights],
    )


def in_memory(fx: Fixture, buildings: gpd.GeoDataFrame, cfg: NatsegConfig) -> Psus:
    """Stages 2 to 5 on a fixture's geometry and the given buildings, without files."""
    units, blocks, borders, lines = blocks_and_lines(fx, cfg.boundaries)
    return build_psus(units, blocks, borders, lines, buildings, cfg)


def block_at(blocks: gpd.GeoDataFrame, x: float, y: float) -> int:
    """The id of the block containing local point (x, y)."""
    hit = blocks.loc[blocks.geometry.contains(shapely.Point(X0 + x, Y0 + y))]
    assert len(hit) == 1, (x, y)
    return int(hit["block_id"].iloc[0])


def local_centroids(blocks: gpd.GeoDataFrame) -> pd.DataFrame:
    """Block centroids in fixture-local coordinates, indexed like ``blocks``."""
    c = blocks.geometry.centroid
    return pd.DataFrame({"x": c.x - X0, "y": c.y - Y0}, index=blocks.index)


def check_invariants(
    units: gpd.GeoDataFrame,
    blocks: gpd.GeoDataFrame,
    borders: gpd.GeoDataFrame,
    psus: gpd.GeoDataFrame,
    excluded: gpd.GeoDataFrame,
    min_shared_border_m: float,
) -> None:
    """Assert the spec 11 invariants on one run's outputs."""
    # 5. Every block has exactly one of psu_id, excluded_id.
    has_psu = blocks["psu_id"].notna().to_numpy()
    has_exc = blocks["excluded_id"].notna().to_numpy()
    assert (has_psu ^ has_exc).all()

    # 1. Coverage per unit, without overlaps.
    for uid, unit in zip(units["constraint_unit_id"], units.geometry, strict=True):
        pieces = list(psus.loc[psus["constraint_unit_id"] == uid].geometry) + list(
            excluded.loc[excluded["constraint_unit_id"] == uid].geometry
        )
        union = shapely.union_all(pieces)
        tol = 1e-6 * unit.area
        assert shapely.symmetric_difference(union, unit).area <= tol
        assert abs(sum(p.area for p in pieces) - union.area) <= tol

    # 2. No PSU crosses a unit.
    unit_geom = dict(zip(units["constraint_unit_id"], units.geometry, strict=True))
    per_psu = blocks.loc[has_psu].groupby("psu_id")["constraint_unit_id"].nunique()
    assert (per_psu == 1).all()
    for uid, geom in zip(psus["constraint_unit_id"], psus.geometry, strict=True):
        assert geom.difference(unit_geom[uid]).area <= 1e-6 * geom.area

    # 3. No PSU or excluded group straddles a barrier.
    psu_of = dict(zip(blocks["block_id"], blocks["psu_id"], strict=True))
    exc_of = dict(zip(blocks["block_id"], blocks["excluded_id"], strict=True))
    bar = borders.loc[borders["barrier"].to_numpy() & borders["neighbor_id"].notna().to_numpy()]
    for a, b in zip(bar["block_id"], bar["neighbor_id"], strict=True):
        for lookup in (psu_of, exc_of):
            x, y = lookup[int(a)], lookup[int(b)]
            assert pd.isna(x) or pd.isna(y) or x != y, (a, b)

    # 4. Connectivity: a PSU not flagged multipart is one polygon, and its
    # blocks are joined by non-barrier borders longer than min_shared_border_m.
    inner = borders.loc[borders["neighbor_id"].notna().to_numpy()]
    shared = (
        pd.DataFrame(
            {
                "a": inner["block_id"].to_numpy(dtype="int64"),
                "b": inner["neighbor_id"].to_numpy(dtype="int64"),
                "barrier": inner["barrier"].to_numpy(dtype=bool),
                "length": inner["length_m"].to_numpy(dtype="float64"),
            }
        )
        .groupby(["a", "b"])
        .agg(barrier=("barrier", "any"), length=("length", "sum"))
        .reset_index()
    )
    ok = shared.loc[~shared["barrier"] & (shared["length"] > min_shared_border_m)]
    g = nx.Graph()
    g.add_edges_from(zip(ok["a"], ok["b"], strict=True))
    members = blocks.loc[has_psu].groupby("psu_id")["block_id"].apply(list)
    for pid, multi, geom in zip(psus["psu_id"], psus["flag_multipart"], psus.geometry, strict=True):
        if multi:
            continue
        assert geom.geom_type == "Polygon", pid
        bs = [int(b) for b in members[pid]]
        sub = g.subgraph(bs).copy()
        sub.add_nodes_from(bs)
        assert nx.is_connected(sub), pid

    # 6. Size is preserved.
    total = float(blocks["size_est"].sum())
    out = float(psus["size_est"].sum()) + float(excluded["size_est"].sum())
    assert out == pytest.approx(total, rel=1e-9, abs=1e-9)


def check_borders(blocks: gpd.GeoDataFrame, borders: gpd.GeoDataFrame) -> None:
    """Assert the border records are consistent with the blocks (M1 format, kept by M4)."""
    unit_of = dict(
        zip(blocks["block_id"].astype(int), blocks["constraint_unit_id"].astype(str), strict=True)
    )
    own = borders["block_id"].astype(int).to_numpy()
    row_unit = borders["constraint_unit_id"].astype(str).to_numpy()
    assert all(b in unit_of and unit_of[b] == u for b, u in zip(own, row_unit, strict=True))
    inner = borders.loc[borders["neighbor_id"].notna().to_numpy()]
    a = inner["block_id"].astype(int).to_numpy()
    b = inner["neighbor_id"].astype(int).to_numpy()
    # Every neighbour is a block of the same unit, never the block itself.
    assert all(
        int(x) in unit_of and unit_of[int(x)] == unit_of[int(y)] for x, y in zip(b, a, strict=True)
    )
    assert (a != b).all()
    # Internal rows always have a class (graph.build_graph relies on it).
    assert inner["boundary_class"].notna().all()

    # A block's rows cover its whole outline.
    summed = borders.groupby("block_id")["length_m"].sum()
    for bid, geom in zip(blocks["block_id"].astype(int), blocks.geometry, strict=True):
        assert summed.get(bid, 0.0) == pytest.approx(geom.length, rel=1e-9), bid

    # Every internal segment is recorded from both sides, with the same classes.
    pairs = (
        pd.DataFrame(
            {
                "a": a,
                "b": b,
                "cls": inner["boundary_class"].to_numpy(),
                "len": inner["length_m"].to_numpy(),
            }
        )
        .groupby(["a", "b"])
        .agg(length=("len", "sum"), classes=("cls", frozenset))
    )
    length = dict(zip(pairs.index, pairs["length"], strict=True))
    kinds = dict(zip(pairs.index, pairs["classes"], strict=True))
    for (x, y), n in length.items():
        assert length[(y, x)] == pytest.approx(n, rel=1e-9), (x, y)
        assert kinds[(y, x)] == kinds[(x, y)], (x, y)
