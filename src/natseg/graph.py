"""The dual graph of one constraint unit, its barrier pairs, and the cut cost (spec 5.5).

One node per atomic block, an edge between blocks that share a non-barrier
border longer than ``min_shared_border_m``. Barrier pairs get no edge but are
kept beside the graph, because a barrier may stop partway across a unit and
every merge must still be checked against it (spec 5.5).

The edge-weight convention lives in :func:`cut_cost` and nowhere else.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Collection, Iterable, Mapping
from dataclasses import dataclass, field

import networkx as nx
import numpy as np
import pandas as pd

from natseg.config import TargetLimits


def cut_cost(strength: int, s_max: int) -> int:
    """Cost of cutting a dual-graph edge, c_ij = s_max + 1 - s_ij (spec 5.5).

    A PSU border along a strong feature (major road, river) is good, so
    cutting there is cheap; a border along a footpath or artificial line is
    bad, so cutting there is expensive. ``s_max`` is the largest strength in
    the config (``BoundariesConfig.max_strength``), so every cost is >= 1.
    This is the only place the convention is defined: every "weakest
    boundary" choice in natseg ranks by the highest cut cost.
    """
    return s_max + 1 - strength


@dataclass(frozen=True)
class DualGraph:
    """The dual graph of one constraint unit, as one partitioning problem (spec 5.5).

    graph: networkx.Graph. Node = block id (after :func:`contract`, the id of
        one block standing for a group of blocks). Node attributes:
        ``blocks`` (tuple[int, ...], sorted block ids the node stands for),
        ``size`` (float, sum of size_est in the configured measure),
        ``area_m2`` (float). Edge attributes: ``strength`` (int, s_ij, the
        strongest feature on the shared border) and ``length_m`` (float).
        Nobody mutates it after construction.
    barrier_nbrs: node -> nodes it shares a barrier border with. Barrier
        pairs have no edge; they are kept here so merges of multi-block
        components can be checked (spec 5.5: a barrier may end partway
        across a unit).
    links: pass-through links (spec 5.6), (lo, hi) node pair -> strength.
        Empty except in keep and exclude modes.
    """

    unit_id: str
    # The limits travel with the graph because the partitioner protocol only
    # receives (graph, config), and limits can differ by unit (target.overrides).
    limits: TargetLimits
    graph: nx.Graph
    barrier_nbrs: Mapping[int, frozenset[int]]
    links: Mapping[tuple[int, int], int] = field(default_factory=dict)

    def separated(self, a: Iterable[int], b: Collection[int]) -> bool:
        """Whether any node in ``a`` shares a barrier border with any node in ``b``."""
        return any(not self.barrier_nbrs.get(x, frozenset()).isdisjoint(b) for x in a)


def build_graph(
    unit_id: str,
    blocks: pd.DataFrame,
    borders: pd.DataFrame,
    limits: TargetLimits,
    min_shared_border_m: float,
) -> DualGraph:
    """Build one unit's dual graph from M1's border records, without geometry.

    ``blocks`` holds that unit's ``block_id``, ``size_est``, ``area_m2``;
    ``borders`` its rows of ``natseg.blocks.BORDER_COLUMNS``. Two blocks are
    adjacent when the summed length of their shared border is strictly above
    ``min_shared_border_m`` ("length above", spec 5.5) and no part of it is a
    barrier. A pair with any barrier segment is a barrier pair whatever its
    length. Blocks touching only at a point share no border row, so they are
    not adjacent.
    """
    inner = borders.loc[borders["neighbor_id"].notna()]
    # M1 records every internal segment once from each side; keeping one
    # direction counts each segment once.
    inner = inner.loc[inner["block_id"].to_numpy() < inner["neighbor_id"].to_numpy(dtype="int64")]
    pairs = (
        pd.DataFrame(
            {
                "lo": inner["block_id"].to_numpy(dtype="int64"),
                "hi": inner["neighbor_id"].to_numpy(dtype="int64"),
                "barrier": inner["barrier"].to_numpy(dtype=bool),
                "strength": inner["strength"].to_numpy(dtype="float64", na_value=np.nan),
                "length_m": inner["length_m"].to_numpy(dtype="float64"),
            }
        )
        .groupby(["lo", "hi"], sort=True)
        .agg(
            barrier=("barrier", "any"),
            strength=("strength", "max"),
            length_m=("length_m", "sum"),
        )
        .reset_index()
    )
    assert not pairs["strength"].isna().any(), (
        "an internal border has no class; internal block edges always lie on feature lines (M1)"
    )

    g = nx.Graph()
    ordered = blocks.sort_values("block_id")
    for b, size, area in zip(
        ordered["block_id"].to_numpy(dtype="int64"),
        ordered["size_est"].to_numpy(dtype="float64"),
        ordered["area_m2"].to_numpy(dtype="float64"),
        strict=True,
    ):
        g.add_node(int(b), blocks=(int(b),), size=float(size), area_m2=float(area))

    barrier_nbrs: defaultdict[int, set[int]] = defaultdict(set)
    is_barrier = pairs["barrier"].to_numpy(dtype=bool)
    for lo, hi in pairs.loc[is_barrier, ["lo", "hi"]].itertuples(index=False):
        barrier_nbrs[int(lo)].add(int(hi))
        barrier_nbrs[int(hi)].add(int(lo))

    edges = pairs.loc[~is_barrier & (pairs["length_m"].to_numpy() > min_shared_border_m)]
    for lo, hi, strength, length in edges[["lo", "hi", "strength", "length_m"]].itertuples(
        index=False
    ):
        g.add_edge(int(lo), int(hi), strength=int(strength), length_m=float(length))

    return DualGraph(
        unit_id=unit_id,
        limits=limits,
        graph=g,
        barrier_nbrs={k: frozenset(v) for k, v in barrier_nbrs.items()},
    )


def contract(
    dg: DualGraph,
    groups: Mapping[int, Collection[int]],
    links: Mapping[tuple[int, int], int] | None = None,
) -> DualGraph:
    """A graph whose node ``h`` stands for the nodes ``groups[h]`` (h in groups[h]).

    Nodes in no group are dropped with their edges. Sizes and areas add up,
    ``blocks`` are concatenated and sorted, edges between groups keep the
    strongest strength and the summed length, and barrier pairs are carried
    over to the groups (so a merged node is separated from everything any
    of its members was separated from). ``links`` (already keyed by group
    ids) replaces the links.
    """
    src = dg.graph
    group_of = {v: h for h, members in groups.items() for v in members}

    g = nx.Graph()
    for h in sorted(groups):
        members = groups[h]
        g.add_node(
            h,
            blocks=tuple(sorted(b for v in members for b in src.nodes[v]["blocks"])),
            size=float(sum(src.nodes[v]["size"] for v in members)),
            area_m2=float(sum(src.nodes[v]["area_m2"] for v in members)),
        )

    for u, v, data in src.edges(data=True):
        hu, hv = group_of.get(u), group_of.get(v)
        if hu is None or hv is None or hu == hv:
            continue
        if g.has_edge(hu, hv):
            e = g.edges[hu, hv]
            e["strength"] = max(e["strength"], data["strength"])
            e["length_m"] += data["length_m"]
        else:
            g.add_edge(hu, hv, strength=data["strength"], length_m=data["length_m"])

    barrier_nbrs: defaultdict[int, set[int]] = defaultdict(set)
    for x, ys in dg.barrier_nbrs.items():
        hx = group_of.get(x)
        if hx is None:
            continue
        for y in ys:
            hy = group_of.get(y)
            if hy is not None and hy != hx:
                barrier_nbrs[hx].add(hy)

    return DualGraph(
        unit_id=dg.unit_id,
        limits=dg.limits,
        graph=g,
        barrier_nbrs={k: frozenset(v) for k, v in barrier_nbrs.items()},
        links=dict(links or {}),
    )


def tie_ranks(nodes: Iterable[int], seed: int) -> dict[int, int]:
    """A random rank per node, fixed by ``seed``, for breaking ties (spec 5.5).

    Ranks depend only on the seed and the sorted node ids, so results are
    identical across runs with the same seed and inputs. Lower rank wins a tie.
    """
    order = sorted(nodes)
    perm = np.random.default_rng(seed).permutation(len(order))
    return {v: int(r) for v, r in zip(order, perm, strict=True)}
