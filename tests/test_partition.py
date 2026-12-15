"""GreedyPartitioner on hand-built graphs (spec 5.5, 5.6).

Limits are min 30, size 40, max 50 unless stated. Only final labels are
observable, so in the choice tests the neighbours A chooses between are at
or above ``min``: they are never popped themselves, and the losing neighbour
stays a PSU of its own. Otherwise a losing undersize neighbour would merge in
later under rule (b) and every node would share one label.
"""

from __future__ import annotations

import math
from collections import defaultdict

import networkx as nx
from helpers import config, dual_graph
from hypothesis import given, settings
from hypothesis import strategies as st

from natseg.config import NatsegConfig, TargetLimits
from natseg.graph import DualGraph
from natseg.partition.base import Partitioner
from natseg.partition.greedy import GreedyPartitioner

A, B, C, D, X = 1, 2, 3, 4, 5
CFG = config()


def groups(labels: dict[int, int]) -> set[frozenset[int]]:
    """The partition as a set of node sets."""
    out: defaultdict[int, set[int]] = defaultdict(set)
    for v, lab in labels.items():
        out[lab].add(v)
    return {frozenset(s) for s in out.values()}


def part(dg: DualGraph, cfg: NatsegConfig = CFG) -> set[frozenset[int]]:
    p: Partitioner = GreedyPartitioner()
    labels = p.partition(dg, cfg)
    assert set(labels) == set(dg.graph.nodes)
    return groups(labels)


def test_no_merges_when_all_at_or_above_min() -> None:
    dg = dual_graph({A: 30, B: 45, C: 60}, [(A, B, 1), (B, C, 1)])
    assert part(dg) == {frozenset({A}), frozenset({B}), frozenset({C})}


def test_rule_a_weakest_boundary() -> None:
    dg = dual_graph({A: 10, B: 30, C: 30}, [(A, B, 4), (A, C, 1)])
    assert part(dg) == {frozenset({A, C}), frozenset({B})}


def test_rule_a_skips_neighbours_over_max() -> None:
    dg = dual_graph({A: 10, B: 45, C: 30}, [(A, B, 1), (A, C, 4)])
    assert part(dg) == {frozenset({A, C}), frozenset({B})}


def test_area_cap() -> None:
    limits = TargetLimits(max_area_km2=1.0)
    # B is the weaker boundary but breaks the cap; C stays within it.
    dg = dual_graph(
        {A: 10, B: 30, C: 30},
        [(A, B, 1), (A, C, 4)],
        limits=limits,
        areas={A: 1e5, B: 9.5e5, C: 1e5},
    )
    assert part(dg) == {frozenset({A, C}), frozenset({B})}
    # Every neighbour breaks the cap: rule (a') takes the weakest within max
    # (D is weaker still but over max).
    dg = dual_graph(
        {A: 10, B: 30, C: 30, D: 45},
        [(A, B, 1), (A, C, 4), (A, D, 0)],
        limits=limits,
        areas={A: 1e5, B: 9.5e5, C: 9.5e5, D: 9.5e5},
    )
    assert part(dg) == {frozenset({A, B}), frozenset({C}), frozenset({D})}


def test_rule_b_weakest_regardless_of_size() -> None:
    dg = dual_graph({A: 10, B: 45, C: 45}, [(A, B, 4), (A, C, 1)])
    assert part(dg) == {frozenset({A, C}), frozenset({B})}


def test_component_boundary_is_strongest_shared_edge() -> None:
    # A and X merge first (strength 0). {A, X} then sees C across max(1, 8) =
    # 8 and D across 5, so it takes D. A rule using the weakest edge (1)
    # would take C instead.
    dg = dual_graph(
        {A: 5, X: 5, C: 30, D: 25},
        [(A, X, 0), (A, C, 1), (X, C, 8), (X, D, 5)],
    )
    assert part(dg) == {frozenset({A, X, D}), frozenset({C})}


def test_barrier_across_components() -> None:
    # Path A - B - C with a barrier pair (A, C): whatever B joins first, the
    # other end can no longer join, though it is a graph neighbour.
    dg = dual_graph({A: 10, B: 10, C: 10}, [(A, B, 4), (B, C, 4)], barriers=[(A, C)])
    for seed in range(20):
        result = part(dg, config(run={"name": "t", "output_dir": "out", "seed": seed}))
        assert not any({A, C} <= g for g in result)
        assert result in (
            {frozenset({A, B}), frozenset({C})},
            {frozenset({A}), frozenset({B, C})},
        )


def test_isolated_node_stays_alone() -> None:
    dg = dual_graph({A: 5, B: 20, C: 20}, [(B, C, 4)])
    assert part(dg) == {frozenset({A}), frozenset({B, C})}


def test_links_only_without_direct_neighbour() -> None:
    dg = dual_graph({A: 10, B: 30, C: 30}, [(A, B, 6)], links={(A, C): 1})
    assert part(dg) == {frozenset({A, B}), frozenset({C})}


def test_links_follow_rules() -> None:
    dg = dual_graph({A: 10, B: 30, C: 30}, [], links={(A, B): 6, (A, C): 2})
    assert part(dg) == {frozenset({A, C}), frozenset({B})}
    # Rule (a) over links: the weaker link would go over max.
    dg = dual_graph({A: 10, B: 30, C: 45}, [], links={(A, B): 6, (A, C): 2})
    assert part(dg) == {frozenset({A, B}), frozenset({C})}


def test_barrier_separated_link_not_used() -> None:
    dg = dual_graph({A: 10, B: 30}, [], barriers=[(A, B)], links={(A, B): 2})
    assert part(dg) == {frozenset({A}), frozenset({B})}


def test_ties_are_seeded() -> None:
    dg = dual_graph({A: 10, B: 30, C: 30}, [(A, B, 4), (A, C, 4)])
    outcomes = set()
    for seed in range(20):
        cfg = config(run={"name": "t", "output_dir": "out", "seed": seed})
        first = part(dg, cfg)
        assert part(dg, cfg) == first
        assert len(first) == 2
        outcomes.add(frozenset(first))
    assert len(outcomes) == 2


# --------------------------------------------------------------------------
# property test on random grid graphs
# --------------------------------------------------------------------------


@st.composite
def grid_graphs(draw: st.DrawFn) -> tuple[DualGraph, int]:
    rows = draw(st.integers(2, 6))
    cols = draw(st.integers(2, 6))
    n = rows * cols
    sizes = {v: draw(st.floats(0, 70)) for v in range(n)}
    pairs = [(r * cols + c, r * cols + c + 1) for r in range(rows) for c in range(cols - 1)]
    pairs += [(r * cols + c, (r + 1) * cols + c) for r in range(rows - 1) for c in range(cols)]
    edges: list[tuple[int, int, int]] = []
    barriers: list[tuple[int, int]] = []
    for u, v in pairs:
        if draw(st.integers(0, 4)) == 0:
            barriers.append((u, v))
        else:
            edges.append((u, v, draw(st.integers(0, 10))))
    return dual_graph(sizes, edges, barriers), draw(st.integers(0, 1000))


@settings(max_examples=50, deadline=None)
@given(grid_graphs())
def test_greedy_properties(case: tuple[DualGraph, int]) -> None:
    dg, seed = case
    cfg = config(run={"name": "t", "output_dir": "out", "seed": seed})
    labels = GreedyPartitioner().partition(dg, cfg)
    assert set(labels) == set(dg.graph.nodes)
    assert GreedyPartitioner().partition(dg, cfg) == labels

    comps: defaultdict[int, set[int]] = defaultdict(set)
    for v, lab in labels.items():
        comps[lab].add(v)
    for lab, ms in comps.items():
        assert nx.is_connected(dg.graph.subgraph(ms))
        assert not dg.separated(ms, ms)  # no barrier pair inside a component
        # fsum, as the partitioner sums component sizes.
        if math.fsum(dg.graph.nodes[v]["size"] for v in ms) < dg.limits.min:
            # Undersize only when every neighbouring component is separated.
            for other in {labels[y] for x in ms for y in dg.graph.adj[x]} - {lab}:
                assert dg.separated(ms, comps[other])
