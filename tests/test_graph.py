"""Dual graph, cut cost, contraction, and tie ranks (spec 5.5)."""

from __future__ import annotations

from typing import Any

import pandas as pd
import pytest
from fixtures.grid_town import grid_town
from helpers import LIMITS, blocks_of, dual_graph, local_centroids

from natseg.config import BoundariesConfig
from natseg.graph import DualGraph, build_graph, contract, cut_cost, tie_ranks

# --------------------------------------------------------------------------
# cut_cost
# --------------------------------------------------------------------------


def test_cut_cost_convention() -> None:
    assert cut_cost(10, 10) == 1
    assert cut_cost(0, 10) == 11
    costs = [cut_cost(s, 10) for s in range(11)]
    assert costs == sorted(costs, reverse=True)
    assert len(set(costs)) == len(costs)  # strictly decreasing in strength


def test_cut_cost_default_classes() -> None:
    cfg = BoundariesConfig()
    s_max = cfg.max_strength
    assert cut_cost(cfg.classes["major_road"].strength, s_max) == 3
    assert cut_cost(cfg.classes["path"].strength, s_max) == 10


# --------------------------------------------------------------------------
# build_graph on hand-made border records
# --------------------------------------------------------------------------


def borders(rows: list[tuple[int, int | None, int | None, bool, float]]) -> pd.DataFrame:
    """Border records from (block, neighbour, strength, barrier, length).

    Internal rows are written from both sides, as M1 does.
    """
    out: list[dict[str, Any]] = []
    for a, b, st, bar, length in rows:
        sides = [(a, b)] if b is None else [(a, b), (b, a)]
        for x, y in sides:
            out.append(
                {
                    "block_id": x,
                    "neighbor_id": y,
                    "constraint_unit_id": "1",
                    "boundary_class": None if st is None else "c",
                    "strength": st,
                    "barrier": bar,
                    "length_m": length,
                }
            )
    df = pd.DataFrame(out)
    df["neighbor_id"] = df["neighbor_id"].astype("Int64")
    df["strength"] = df["strength"].astype("Int64")
    return df


def blocks_frame(ids: list[int]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "block_id": ids,
            "size_est": [float(i) for i in ids],
            "area_m2": [100.0 * i for i in ids],
        }
    )


def graph_of(rows: list[tuple[int, int | None, int | None, bool, float]], n: int = 4) -> DualGraph:
    return build_graph("1", blocks_frame(list(range(1, n + 1))), borders(rows), LIMITS, 10.0)


def test_build_graph_strength_max_and_lengths_sum() -> None:
    dg = graph_of([(1, 2, 4, False, 6.0), (1, 2, 1, False, 6.0)])
    e = dg.graph.edges[1, 2]
    assert e["strength"] == 4
    assert e["length_m"] == pytest.approx(12.0)


def test_build_graph_min_shared_border_is_strict() -> None:
    dg = graph_of([(1, 2, 4, False, 10.0), (3, 4, 4, False, 10.001)])
    assert not dg.graph.has_edge(1, 2)
    assert dg.graph.has_edge(3, 4)
    assert dg.barrier_nbrs == {}


def test_build_graph_barrier_removes_edge_even_when_short() -> None:
    dg = graph_of(
        [
            (1, 2, 4, False, 50.0),
            (1, 2, 8, True, 1.0),  # one short barrier segment is enough
            (3, 4, 8, True, 2.0),
        ]
    )
    assert dg.graph.number_of_edges() == 0
    assert dg.barrier_nbrs == {
        1: frozenset({2}),
        2: frozenset({1}),
        3: frozenset({4}),
        4: frozenset({3}),
    }
    assert dg.separated([1], {2})
    assert not dg.separated([1], {3})


def test_build_graph_ignores_outer_edge_and_keeps_isolated_nodes() -> None:
    dg = graph_of([(1, None, None, False, 400.0), (2, 3, 4, False, 50.0)])
    assert sorted(dg.graph.nodes) == [1, 2, 3, 4]
    assert list(dg.graph.edges) == [(2, 3)]
    assert dg.graph.nodes[3] == {"blocks": (3,), "size": 3.0, "area_m2": 300.0}
    assert dg.unit_id == "1"
    assert dg.limits == LIMITS


# --------------------------------------------------------------------------
# build_graph on grid town
# --------------------------------------------------------------------------


def test_build_graph_grid_town() -> None:
    units, blocks, border_rows = blocks_of(grid_town())
    blocks = blocks.assign(size_est=0.0)
    xy = local_centroids(blocks)
    at = dict(zip(blocks["block_id"], zip(xy["x"], xy["y"], strict=True), strict=True))
    n_nodes = n_edges = n_barrier = 0
    for uid in units["constraint_unit_id"]:
        mine = blocks.loc[blocks["constraint_unit_id"] == uid]
        dg = build_graph(
            uid,
            mine,
            border_rows.loc[border_rows["constraint_unit_id"] == uid],
            LIMITS,
            10.0,
        )
        n_nodes += dg.graph.number_of_nodes()
        n_edges += dg.graph.number_of_edges()
        n_barrier += sum(len(v) for v in dg.barrier_nbrs.values()) // 2
        for u, v in dg.graph.edges:
            (xu, yu), (xv, yv) = at[u], at[v]
            # No edge across the river or (in the east unit) the major road.
            assert (yu < 350) == (yv < 350)
            if uid == "2":
                assert (xu < 300) == (xv < 300)
    assert (n_nodes, n_edges, n_barrier) == (50, 63, 15)


# --------------------------------------------------------------------------
# contract, tie_ranks
# --------------------------------------------------------------------------


def test_contract() -> None:
    dg = dual_graph(
        {1: 1.0, 2: 2.0, 3: 3.0, 4: 4.0, 5: 5.0},
        [(1, 3, 2), (2, 3, 6), (1, 4, 1), (2, 4, 1)],
        barriers=[(2, 5), (4, 5)],
        areas={1: 10.0, 2: 20.0, 3: 30.0, 4: 40.0, 5: 50.0},
    )
    out = contract(dg, {1: [1, 2], 3: [3], 5: [5]}, links={(1, 5): 7})
    g = out.graph
    assert sorted(g.nodes) == [1, 3, 5]  # node 4 is in no group: dropped
    assert g.nodes[1] == {"blocks": (1, 2), "size": 3.0, "area_m2": 30.0}
    assert g.edges[1, 3]["strength"] == 6
    assert g.edges[1, 3]["length_m"] == pytest.approx(200.0)
    assert list(g.edges) == [(1, 3)]
    # Barrier pair (2, 5) carried to the group; (4, 5) dropped with node 4.
    assert out.barrier_nbrs == {1: frozenset({5}), 5: frozenset({1})}
    assert out.links == {(1, 5): 7}
    assert out.limits == dg.limits


def test_tie_ranks() -> None:
    nodes = [5, 3, 9, 1, 7]
    r = tie_ranks(nodes, 3)
    assert r == tie_ranks(list(reversed(nodes)), 3)
    assert sorted(r.values()) == list(range(len(nodes)))
    assert set(r) == set(nodes)
    assert any(tie_ranks(nodes, s) != r for s in range(10))
