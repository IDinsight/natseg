"""Stage 5, ``merge_blocks``: empty-block handling and merging blocks into PSUs (spec 5.5, 5.6).

Per constraint unit: build the dual graph, handle empty blocks, run the
partitioner, then number the PSUs and build the ``psus`` and ``excluded``
tables. Pure functions, no file access.

Each unit is partitioned on its own. That is how spec 5 describes the
pipeline, and it loses nothing: M1 builds blocks per unit, so no border row
joins blocks of different units and the graph has no edge between units.
"""

from __future__ import annotations

import logging
import math
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely

from natseg.config import EmptyBlocksConfig, NatsegConfig, TargetConfig, TargetLimits
from natseg.graph import DualGraph, build_graph, contract, cut_cost, tie_ranks
from natseg.io import InputError
from natseg.partition.greedy import GreedyPartitioner

logger = logging.getLogger(__name__)

PSU_COLUMNS = [
    "psu_id",
    "constraint_unit_id",
    "size_est",
    "mos",
    "flag_size",
    "flag_multipart",
    "geometry",
]
EXCLUDED_COLUMNS = ["excluded_id", "constraint_unit_id", "size_est", "geometry"]


# --------------------------------------------------------------------------
# target limits per unit
# --------------------------------------------------------------------------


def unit_limits(units: gpd.GeoDataFrame, target: TargetConfig) -> dict[str, TargetLimits]:
    """Target limits for each constraint unit, applying ``target.overrides`` (spec 8).

    A unit whose override value has no entry falls back to the top-level
    target with the warning ``limits_for`` logs; a null value uses the
    top-level target.
    """
    ids = units["constraint_unit_id"].astype(str).tolist()
    field = target.overrides.field
    if field is None:
        return dict.fromkeys(ids, target.limits_for(None))
    if field not in units.columns:
        # Also the case with no constraint layer: the one unit then has only
        # constraint_unit_id, so an override field cannot be read.
        raise InputError(
            f"target.overrides.field {field!r} is not a column of the constraint units layer"
        )
    return {
        uid: target.limits_for(None if pd.isna(v) else v)
        for uid, v in zip(ids, units[field].tolist(), strict=True)
    }


# --------------------------------------------------------------------------
# empty blocks (spec 5.6)
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class EmptyBlocks:
    """Result of :func:`handle_empty` for one unit."""

    graph: DualGraph  # what the partitioner sees
    empty_psus: list[tuple[int, ...]]  # block ids of each `empty` PSU
    excluded: list[tuple[int, ...]]  # block ids of each excluded group


def _empty_groups(dg: DualGraph, below: float) -> list[set[int]]:
    """Connected groups of candidate blocks (size < ``below``), lowest block id first.

    Candidates are joined along graph edges, weakest edge first, skipping any
    join that would put two barrier-separated blocks in one group, so a group
    cannot wrap around a barrier's end (spec 5.5: "and when forming empty
    groups").
    """
    g = dg.graph
    candidates = sorted(v for v in g.nodes if g.nodes[v]["size"] < below)
    group_of: dict[int, set[int]] = {v: {v} for v in candidates}
    cand_edges = sorted(
        (int(st), min(u, v), max(u, v))
        for u, v, st in g.edges(data="strength")
        if u in group_of and v in group_of
    )
    for _, u, v in cand_edges:
        gu, gv = group_of[u], group_of[v]
        if gu is gv or dg.separated(gu, gv):
            continue
        gu |= gv
        for x in gv:
            group_of[x] = gu
    unique = {id(s): s for s in group_of.values()}.values()
    return sorted(unique, key=min)


def _border_strengths(dg: DualGraph, group: set[int], populated: set[int]) -> dict[int, int]:
    """Populated block -> strongest edge strength between it and ``group``."""
    s: dict[int, int] = {}
    for x in group:
        for p, data in dg.graph.adj[x].items():
            if p in populated:
                s[p] = max(s.get(p, data["strength"]), data["strength"])
    return s


def handle_empty(dg: DualGraph, cfg: EmptyBlocksConfig, seed: int, s_max: int) -> EmptyBlocks:
    """Find empty groups and apply ``empty_blocks.mode`` (spec 5.6).

    Works on ``dg`` as built by ``build_graph``: barrier edges and short
    borders are already gone, so empty-block handling never joins land across
    a barrier.
    """
    rank = tie_ranks(dg.graph.nodes, seed)
    groups = _empty_groups(dg, cfg.below)
    # A group is empty only if its total is below `below` (spec 5.6); the
    # blocks of other candidate groups are ordinary populated blocks.
    empty = [grp for grp in groups if sum(dg.graph.nodes[v]["size"] for v in grp) < cfg.below]
    in_empty = {v for grp in empty for v in grp}
    populated = {v for v in dg.graph.nodes if v not in in_empty}

    empty_psus: list[tuple[int, ...]] = []
    excluded: list[tuple[int, ...]] = []

    def blocks_of(grp: set[int]) -> tuple[int, ...]:
        return tuple(sorted(b for v in grp for b in dg.graph.nodes[v]["blocks"]))

    if cfg.mode == "merge":
        host: dict[int, set[int]] = {p: {p} for p in populated}
        for grp in empty:
            s = _border_strengths(dg, grp, populated)
            # Checked against the block plus the groups already joined to it,
            # so two groups that share a barrier border cannot both join it.
            allowed = [p for p in s if not dg.separated(grp, host[p])]
            if allowed:
                p = min(allowed, key=lambda q: (-cut_cost(s[q], s_max), rank[q]))
                host[p] |= grp
            elif cfg.isolated == "keep":
                empty_psus.append(blocks_of(grp))
            else:
                excluded.append(blocks_of(grp))
        return EmptyBlocks(contract(dg, host), empty_psus, excluded)

    # keep and exclude: the groups leave the graph, and populated blocks that
    # border the same group are linked so villages are not cut off (spec 5.6).
    # No barrier check here: the partitioner checks a link when it uses one.
    links: dict[tuple[int, int], int] = {}
    for grp in empty:
        (empty_psus if cfg.mode == "keep" else excluded).append(blocks_of(grp))
        s = _border_strengths(dg, grp, populated)
        nbrs = sorted(s)
        for i, p in enumerate(nbrs):
            for q in nbrs[i + 1 :]:
                links[(p, q)] = max(links.get((p, q), -1), s[p], s[q])
    return EmptyBlocks(contract(dg, {p: {p} for p in populated}, links), empty_psus, excluded)


# --------------------------------------------------------------------------
# merge_blocks
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Merged:
    """Output of :func:`merge_blocks`.

    blocks: the input blocks plus ``psu_id`` (string, NA when excluded) and
        ``excluded_id`` (Int64, NA otherwise).
    psus: ``PSU_COLUMNS``, one row per PSU, in unit order then sequence.
    excluded: ``EXCLUDED_COLUMNS``, one row per excluded group; zero rows if
        nothing is excluded.
    """

    blocks: gpd.GeoDataFrame
    psus: gpd.GeoDataFrame
    excluded: gpd.GeoDataFrame


def _flag_size(size: float, is_empty: bool, lim: TargetLimits) -> str:
    if is_empty:
        return "empty"
    # Greedy stops only when the undersize components left have no allowed
    # neighbour (spec 5.5), so every undersize greedy PSU is isolated.
    if size < lim.min:
        return "undersize_isolated"
    if size > lim.max:
        return "oversize"
    return "ok"


def merge_blocks(
    blocks: gpd.GeoDataFrame,
    borders: gpd.GeoDataFrame,
    units: gpd.GeoDataFrame,
    config: NatsegConfig,
) -> Merged:
    """Stage 5: group each unit's blocks into PSUs. ``blocks`` must carry ``size_est``."""
    limits = unit_limits(units, config.target)
    s_max = config.boundaries.max_strength
    unit_of_block = blocks["constraint_unit_id"].astype(str)

    # Splitting (stage 4) leaves a block above split_above only when one
    # building is too large to split (spec 5.4); its PSU is flagged oversize.
    split_above = unit_of_block.map({u: lim.split_above for u, lim in limits.items()})
    n_big = int((blocks["size_est"].to_numpy() > split_above.to_numpy(dtype="float64")).sum())
    if n_big:
        logger.info("%d blocks are above split_above after splitting", n_big)

    psu_of: dict[int, str] = {}
    psu_size: dict[str, float] = {}
    empty_psu_ids: set[str] = set()
    psu_order: list[str] = []
    excluded_groups: list[tuple[int, ...]] = []
    # ASSUMPTION: rows sharing a constraint_unit_id form one unit; their
    # blocks are partitioned together, in order of the id's first row
    # (decision M3-9).
    unit_ids = list(dict.fromkeys(units["constraint_unit_id"].astype(str)))
    border_unit = borders["constraint_unit_id"].astype(str)
    for i, unit_id in enumerate(unit_ids):
        mine = blocks.loc[(unit_of_block == unit_id).to_numpy()]
        dg = build_graph(
            unit_id,
            mine,
            borders.loc[(border_unit == unit_id).to_numpy()],
            limits[unit_id],
            config.boundaries.min_shared_border_m,
        )
        empty = handle_empty(dg, config.empty_blocks, config.run.seed, s_max)
        # partition.method allows only "greedy" in v1.
        labels = GreedyPartitioner().partition(empty.graph, config)
        pg = empty.graph.graph
        by_label: defaultdict[int, list[int]] = defaultdict(list)
        node_sizes: defaultdict[int, list[float]] = defaultdict(list)
        for node, label in labels.items():
            by_label[label].extend(pg.nodes[node]["blocks"])
            node_sizes[label].append(pg.nodes[node]["size"])
        # A PSU's size is the fsum of its partition-graph node sizes, exactly
        # what the partitioner compared with min and max, so flag_size agrees
        # with the partitioner's decisions even at the limits.
        sets = [
            (tuple(sorted(bs)), False, math.fsum(node_sizes[lab])) for lab, bs in by_label.items()
        ]
        sets += [
            (bs, True, math.fsum(dg.graph.nodes[b]["size"] for b in bs)) for bs in empty.empty_psus
        ]
        # Sequence numbers follow each PSU's lowest block id, so they depend
        # only on the blocks (stable for a fixed seed and inputs).
        sets.sort(key=lambda t: t[0][0])
        for k, (bs, is_empty, sz) in enumerate(sets, start=1):
            pid = f"{unit_id}-{k}"
            psu_order.append(pid)
            psu_size[pid] = sz
            if is_empty:
                empty_psu_ids.add(pid)
            for b in bs:
                psu_of[b] = pid
        excluded_groups += sorted(empty.excluded, key=lambda t: t[0])
        logger.info(
            "Constraint unit %s (%d/%d): %d blocks, %d PSUs, %d excluded areas",
            unit_id,
            i + 1,
            len(unit_ids),
            len(mine),
            len(sets),
            len(empty.excluded),
        )

    excluded_of = {b: j for j, grp in enumerate(excluded_groups, start=1) for b in grp}
    ids = blocks["block_id"].astype("int64")
    out = blocks.copy()
    out["psu_id"] = pd.array(ids.map(psu_of).tolist(), dtype="string")
    out["excluded_id"] = pd.array(ids.map(excluded_of).tolist(), dtype="Int64")

    return Merged(
        blocks=out,
        psus=_psu_table(
            out, psu_order, psu_size, empty_psu_ids, limits, config.empty_blocks.floor_mos
        ),
        excluded=_excluded_table(out),
    )


def _psu_table(
    blocks: gpd.GeoDataFrame,
    order: list[str],
    sizes: Mapping[str, float],
    empty_ids: set[str],
    limits: Mapping[str, TargetLimits],
    floor_mos: float,
) -> gpd.GeoDataFrame:
    """One row per PSU with the M3 columns (spec 5.7; attributes.describe_psus adds the rest)."""
    sub = blocks.loc[
        blocks["psu_id"].notna().to_numpy(),
        ["psu_id", "constraint_unit_id", "geometry"],
    ]
    psus = sub.dissolve(by="psu_id", aggfunc={"constraint_unit_id": "first"})
    # Dissolve sorts "1-10" before "1-2", so put rows back in generation order.
    psus = psus.reindex(order).reset_index()
    psus["psu_id"] = psus["psu_id"].astype(str)
    # Sizes from merge_blocks rather than the dissolve's sum: a sum in
    # another order can fall one ulp on the other side of min or max.
    psus["size_est"] = psus["psu_id"].map(sizes).astype("float64")
    psus["constraint_unit_id"] = psus["constraint_unit_id"].astype(str)
    is_empty = psus["psu_id"].isin(empty_ids).to_numpy()
    size = psus["size_est"].to_numpy(dtype="float64")
    # mos = size_est except for empty PSUs, which get at least floor_mos (spec 5.6).
    psus["mos"] = np.where(is_empty, np.maximum(size, floor_mos), size)
    psus["flag_size"] = [
        _flag_size(float(sz), bool(e), limits[u])
        for sz, e, u in zip(size, is_empty, psus["constraint_unit_id"], strict=True)
    ]
    # Only pass-through merges put blocks that share no border into one PSU,
    # so a dissolved PSU with several polygons is "in several parts separated
    # by empty land" (spec 5.7).
    psus["flag_multipart"] = shapely.get_num_geometries(psus.geometry.to_numpy()) > 1
    return gpd.GeoDataFrame(psus[PSU_COLUMNS], geometry="geometry", crs=blocks.crs)


def _excluded_table(blocks: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """One row per excluded group (spec 5.6, 5.8); zero rows when nothing is excluded."""
    sub = blocks.loc[
        blocks["excluded_id"].notna().to_numpy(),
        ["excluded_id", "constraint_unit_id", "size_est", "geometry"],
    ]
    if sub.empty:
        return gpd.GeoDataFrame(
            {
                "excluded_id": pd.array([], dtype="int64"),
                "constraint_unit_id": pd.array([], dtype=object),
                "size_est": pd.array([], dtype="float64"),
            },
            geometry=gpd.GeoSeries([], crs=blocks.crs),
            crs=blocks.crs,
        )
    sub = sub.assign(excluded_id=sub["excluded_id"].astype("int64"))
    out = sub.dissolve(by="excluded_id", aggfunc={"constraint_unit_id": "first", "size_est": "sum"})
    out = out.reset_index()
    out["constraint_unit_id"] = out["constraint_unit_id"].astype(str)
    return gpd.GeoDataFrame(out[EXCLUDED_COLUMNS], geometry="geometry", crs=blocks.crs)
