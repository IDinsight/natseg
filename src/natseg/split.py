"""Stage 4, ``split_oversized``: split blocks above ``target.split_above`` (spec 5.4).

Each oversized block is handled in two steps:

1. **Natural sub-features.** The block is re-polygonized with the prepared
   lines weaker than ``block_feature_min_class`` (the tracks, paths and
   streams M1 held back). The result is kept if it lowers the largest piece.
2. **Artificial split.** A piece still above ``split_above`` (or the whole
   block, if step 1 was not kept) is split by recursive spatial bisection of
   its buildings on estimated size. The borders are the outlines of the
   dissolved Voronoi cells of each group, clipped to the block, and are
   recorded with class ``artificial``. Each part of a group's area becomes
   its own block.

Border records keep the M1 shape (one row per segment per side, internal
rows always classed): a piece's border on its parent's outline inherits the
parent row's class, barrier status and neighbour, and the neighbour gets
matching rows. So the M3 graph, empty-block handling and partitioner work on
split blocks unchanged.

Sizes computed here only decide the splits. Buildings are re-assigned to the
split blocks afterwards with ``attach.attach_occupancy`` (the M2 rule), which
sets the final sizes; see :func:`split_oversized`. Pure functions, no file
access.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass

import geopandas as gpd
import numpy as np
import numpy.typing as npt
import pandas as pd
import shapely

from natseg import attach, merge, occupancy
from natseg.blocks import BORDER_COLUMNS, Blocks, merge_slivers, polygonize_faces
from natseg.config import BoundariesConfig, NatsegConfig
from natseg.features import EPS, class_rank, geom_array

logger = logging.getLogger(__name__)

# Class of every border drawn in step 2. Config validation merges user
# classes over the defaults, so this class always exists (decision M0-2).
ARTIFICIAL = "artificial"

BLOCK_COLUMNS = ["block_id", "constraint_unit_id", "area_m2", "geometry"]


# --------------------------------------------------------------------------
# step 2 building blocks: piece count, bisection, Voronoi borders
# --------------------------------------------------------------------------


def n_pieces(size: float, target_size: float) -> int:
    """k = max(2, round(size / target_size)), halves rounded up (spec 5.4).

    Not Python's ``round``, which rounds halves to even (6.5 -> 6). Doubling
    ``size`` and ``target_size`` gives the same quotient exactly, so k does
    not depend on the scale of the size measure.
    """
    return max(2, math.floor(size / target_size + 0.5))


def bisect_groups(
    xy: npt.NDArray[np.float64], weight: npt.NDArray[np.float64], k: int
) -> npt.NDArray[np.intp]:
    """Group sites into at most k groups balanced on weight (spec 5.4).

    ``xy`` (n, 2) are distinct site coordinates, ``weight`` their estimated
    sizes (>= 0). Returns a group label 0..g-1 per site, numbered in the
    order groups are produced (depth first, lower part first); g <= k.

    Each cut is along the longer side of the sites' bounding box (x on
    ties), gives ``k // 2`` groups to the lower part and the rest to the
    upper, and aims the lower part at that share of the weight. The cut
    nearest the target wins (the earlier one on ties), and a cut must leave
    positive weight on both sides. Only comparisons of cumulative sums with
    a proportional target decide a cut, so scaling every weight by a power
    of two leaves every cut unchanged.
    """
    labels = np.zeros(len(xy), dtype=np.intp)
    n_groups = 0

    def split(idx: npt.NDArray[np.intp], k: int) -> None:
        nonlocal n_groups
        w = weight[idx]
        # Stop at one group, or when fewer than two sites carry weight: a
        # single building cannot be split (spec 5.4), so a site holding all
        # the weight is never cut off from the zero-weight sites around it.
        if k == 1 or np.count_nonzero(w > 0) < 2:
            labels[idx] = n_groups
            n_groups += 1
            return
        pts = xy[idx]
        span = np.ptp(pts, axis=0)
        axis = 0 if span[0] >= span[1] else 1
        # Sort by the cut axis, then the other axis, then site index. Sites
        # are distinct, so the last key never decides; it makes the order
        # total by construction.
        order = np.lexsort((idx, pts[:, 1 - axis], pts[:, axis]))
        s = idx[order]
        c = np.cumsum(weight[s])
        k1 = k // 2
        target = c[-1] * k1 / k
        pos = np.flatnonzero(weight[s] > 0)
        # The lower part is the first j sites, j in [pos[0] + 1, pos[-1]]:
        # positive weight on both sides.
        j_all = np.arange(pos[0] + 1, pos[-1] + 1)
        j = int(j_all[np.argmin(np.abs(c[j_all - 1] - target))])  # first minimum on ties
        split(s[:j], k1)
        split(s[j:], k - k1)

    if len(xy):
        split(np.arange(len(xy), dtype=np.intp), k)
    return labels


def voronoi_lines(
    xy: npt.NDArray[np.float64], group: npt.NDArray[np.intp], block: shapely.Geometry
) -> npt.NDArray[np.object_]:
    """Outlines of the dissolved Voronoi cells of each group, as LineStrings (spec 5.4).

    Called with at least two groups, so at least two distinct sites. The
    lines are not clipped: :func:`cut_block` nodes them with the block's
    border, and the parts outside the block make no face inside it.
    """
    # Grow the block's bounding box by its longest side, so the diagram
    # covers the block with margin and no cell edge runs along its outline.
    minx, miny, maxx, maxy = block.bounds
    d = max(maxx - minx, maxy - miny)
    extent = shapely.box(minx - d, miny - d, maxx + d, maxy + d)
    # Sites are distinct, which GEOS needs: duplicate points would merge cells.
    cells = shapely.get_parts(shapely.voronoi_polygons(shapely.multipoints(xy), extend_to=extent))
    # Cell -> site by containment rather than `ordered=True`, which needs
    # shapely 2.1 and GEOS 3.12 (pyproject only requires shapely 2).
    pt, cell = shapely.STRtree(cells).query(shapely.points(xy), predicate="within")
    assert len(cells) == len(xy) and np.array_equal(np.sort(pt), np.arange(len(xy))), (
        "each Voronoi site must lie in exactly one cell"
    )
    cell_group = np.empty(len(cells), dtype=np.intp)
    cell_group[cell] = group[pt]
    dissolved = np.array(
        [shapely.union_all(cells[cell_group == g]) for g in range(int(group.max()) + 1)],
        dtype=object,
    )
    # A between-group edge appears twice, once per side; the union inside
    # polygonize_faces merges the copies.
    return np.asarray(
        shapely.get_parts(shapely.get_parts(shapely.boundary(dissolved))), dtype=object
    )


# --------------------------------------------------------------------------
# cutting one block and replacing it in the tables
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Cut:
    """A block re-polygonized into pieces, with border rows keyed by piece index.

    pieces: Polygons, ordered by each piece's lowest face index.
    rows: one row per border segment per side of each piece:
        ``piece`` (int), ``nbr_piece`` (Int64: the piece on the other side,
        NA on the block's outline), ``neighbor_id`` (Int64: on the outline,
        the parent row's neighbour, NA on a unit edge; NA inside the block),
        ``boundary_class``, ``strength`` (Int64), ``barrier`` (bool),
        ``length_m``, ``geometry`` (the edge).
    """

    pieces: npt.NDArray[np.object_]
    rows: pd.DataFrame


def cut_block(
    geom: shapely.Geometry,
    parent: gpd.GeoDataFrame,
    lines: gpd.GeoDataFrame,
    boundaries: BoundariesConfig,
    min_area: float,
) -> Cut:
    """Re-polygonize one block with ``lines`` inside it.

    ``parent`` holds the block's own border rows (``block_id`` == it);
    ``lines`` needs ``boundary_class`` and ``geometry``. Used by both steps;
    only ``lines`` differs (lower-class features in step 1, Voronoi outlines
    classed ``artificial`` in step 2). Faces below ``min_area`` merge as
    slivers (M1's rule); step 2 passes 0, so every face is its own piece.
    """
    classes = boundaries.classes
    # The block's own border rows as the outline: each outline edge then lies
    # on exactly one parent row and can inherit its class and neighbour.
    parent_geoms = geom_array(parent)
    faces, edges, sides = polygonize_faces(geom, lines, class_rank(classes), boundary=parent_geoms)
    n = len(sides)
    side_edges = edges[sides["edge"].to_numpy()]
    outer = sides["neighbor"].isna().to_numpy()
    cls = sides["boundary_class"].to_numpy(dtype=object).copy()
    strength = pd.array([pd.NA] * n, dtype="Int64")
    barrier = np.zeros(n, dtype=bool)
    neighbor_id = pd.array([pd.NA] * n, dtype="Int64")

    # Outline sides copy the parent row they lie on, nearest first (the M1
    # matching rule), so the piece keeps the parent's outer border exactly:
    # barriers, neighbours and null-class unit edges included.
    out_pos = np.flatnonzero(outer)
    mid = shapely.line_interpolate_point(side_edges[out_pos], 0.5, normalized=True)
    q, r = shapely.STRtree(parent_geoms).query(mid, predicate="dwithin", distance=EPS)
    order = np.lexsort((r, shapely.distance(mid[q], parent_geoms[r]), q))
    q, r = q[order], r[order]
    first = np.r_[True, q[1:] != q[:-1]] if len(q) else np.zeros(0, dtype=bool)
    q, r = q[first], r[first]
    assert np.array_equal(q, np.arange(len(out_pos))), (
        "an outline edge lies on no border row of its block"
    )
    prow = parent.iloc[r]
    cls[out_pos] = prow["boundary_class"].to_numpy(dtype=object)
    strength[out_pos] = prow["strength"].array
    barrier[out_pos] = prow["barrier"].to_numpy(dtype=bool)
    neighbor_id[out_pos] = prow["neighbor_id"].array

    # Inner sides lie on `lines`, so they always have a class.
    in_pos = np.flatnonzero(~outer)
    assert not pd.isna(cls[in_pos]).any(), "an inner edge of a cut block lies on no line"
    strength[in_pos] = [classes[c].strength for c in cls[in_pos]]
    barrier[in_pos] = [classes[c].barrier for c in cls[in_pos]]

    # Slivers merge as in M1 (spec 5.2) when min_area > 0. Outline rows have
    # no neighbour face, so they never take part.
    group = merge_slivers(
        shapely.area(faces),
        pd.DataFrame(
            {
                "face": sides["face"].to_numpy(),
                "neighbor": sides["neighbor"].array,
                "barrier": barrier,
                "length_m": sides["length_m"].to_numpy(),
            }
        ),
        min_area,
    )
    # Pieces in order of each group's lowest face index (GEOS output order is
    # fixed for fixed input, so this is deterministic).
    lowest = pd.Series(np.arange(len(faces))).groupby(group).min().sort_values()
    piece_of_group = np.zeros(len(faces), dtype=np.intp)
    piece_of_group[lowest.index.to_numpy()] = np.arange(len(lowest))
    piece_of_face = piece_of_group[group]
    # A merged group is joined by shared edges, so each piece is one
    # Polygon. Faces are joined no other way, so each part of a Voronoi
    # group's area inside the block is its own piece (spec 5.4).
    pieces = np.array(
        [shapely.union_all(faces[piece_of_face == p]) for p in range(len(lowest))], dtype=object
    )

    piece = piece_of_face[sides["face"].to_numpy(dtype=np.intp)]
    nbr_piece = pd.array([pd.NA] * n, dtype="Int64")
    nbr_piece[in_pos] = piece_of_face[sides["neighbor"].to_numpy(dtype=np.intp, na_value=0)[in_pos]]
    # Rows inside a merged sliver group are no longer borders.
    keep = outer | (nbr_piece.to_numpy(dtype=np.int64, na_value=-1) != piece)
    rows = pd.DataFrame(
        {
            "piece": piece,
            "nbr_piece": nbr_piece,
            "neighbor_id": neighbor_id,
            "boundary_class": cls,
            "strength": strength,
            "barrier": barrier,
            "length_m": sides["length_m"].to_numpy(dtype=np.float64),
            "geometry": side_edges,
        }
    )
    return Cut(pieces=pieces, rows=rows.loc[keep].reset_index(drop=True))


def replace_block(
    blocks: gpd.GeoDataFrame,
    borders: gpd.GeoDataFrame,
    block_id: int,
    cut: Cut,
    first_id: int,
) -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame, npt.NDArray[np.int64]]:
    """Replace one block by the pieces of ``cut``, with ids first_id, first_id + 1, ...

    Returns the new tables and the new ids (in piece order).
    """
    ids = first_id + np.arange(len(cut.pieces), dtype=np.int64)
    is_parent = (blocks["block_id"] == block_id).to_numpy()
    unit = str(blocks.loc[is_parent, "constraint_unit_id"].iloc[0])
    new_blocks = gpd.GeoDataFrame(
        {
            "block_id": ids,
            "constraint_unit_id": unit,
            "area_m2": shapely.area(cut.pieces),
        },
        geometry=list(cut.pieces),
        crs=blocks.crs,
    )
    out_blocks = gpd.GeoDataFrame(
        pd.concat([blocks.loc[~is_parent], new_blocks], ignore_index=True),
        geometry="geometry",
        crs=blocks.crs,
    )

    rows = cut.rows
    inner = rows["nbr_piece"].notna().to_numpy()
    neighbor = rows["neighbor_id"].array.copy()
    neighbor[inner] = ids[rows["nbr_piece"].to_numpy(dtype=np.intp, na_value=0)[inner]]
    new = pd.DataFrame(
        {
            "block_id": ids[rows["piece"].to_numpy(dtype=np.intp)],
            "neighbor_id": neighbor,
            "constraint_unit_id": unit,
            "boundary_class": rows["boundary_class"].to_numpy(dtype=object),
            "strength": rows["strength"].array,
            "barrier": rows["barrier"].to_numpy(dtype=bool),
            "length_m": rows["length_m"].to_numpy(dtype=np.float64),
            "geometry": rows["geometry"].to_numpy(dtype=object),
        }
    )
    # The neighbour's rows that faced the parent were the same segments as
    # the parent's outline rows, and the new outline edges partition those.
    # So mirrored outline rows replace them, keeping every internal segment
    # recorded once from each side. Neighbours are in the same unit (M1
    # builds blocks per unit), so the unit id carries over.
    outward = ~inner & rows["neighbor_id"].notna().to_numpy()
    mirror = new.loc[outward].copy()
    mirror["block_id"] = new.loc[outward, "neighbor_id"].to_numpy(dtype=np.int64)
    mirror["neighbor_id"] = pd.array(new.loc[outward, "block_id"].to_numpy(), dtype="Int64")

    drop = (borders["block_id"] == block_id).to_numpy() | (
        (borders["neighbor_id"] == block_id).fillna(False).to_numpy(dtype=bool)
    )
    out_borders = gpd.GeoDataFrame(
        pd.concat(
            [pd.DataFrame(borders.loc[~drop]), new, mirror],
            ignore_index=True,
        ),
        geometry="geometry",
        crs=borders.crs,
    )
    out_borders["block_id"] = out_borders["block_id"].astype("int64")
    out_borders["neighbor_id"] = out_borders["neighbor_id"].astype("Int64")
    out_borders["strength"] = out_borders["strength"].astype("Int64")
    out_borders["barrier"] = out_borders["barrier"].astype(bool)
    return out_blocks, out_borders[[*BORDER_COLUMNS, "geometry"]], ids


# --------------------------------------------------------------------------
# stage entry point
# --------------------------------------------------------------------------


def _locate(
    points: npt.NDArray[np.object_], pieces: npt.NDArray[np.object_]
) -> npt.NDArray[np.intp]:
    """Piece index per point, with the M2 rule: lowest piece index on ties, -1 if none.

    Pieces get ids in piece order, so the lowest index is the lowest new id.
    A point lies in no piece only through float noise at the outline.
    """
    out = np.full(len(points), len(pieces), dtype=np.intp)
    pt, pc = shapely.STRtree(pieces).query(points, predicate="intersects")
    np.minimum.at(out, pt, pc)
    out[out == len(pieces)] = -1
    return out


def _renumber(
    values: npt.NDArray[np.int64], new_ids: npt.NDArray[np.int64], start: int
) -> npt.NDArray[np.int64]:
    """Map each id in sorted ``new_ids`` to start, start + 1, ...; others unchanged."""
    if not len(new_ids):
        return values
    pos = np.searchsorted(new_ids, values)
    hit = new_ids[np.minimum(pos, len(new_ids) - 1)] == values
    out = values.copy()
    out[hit] = start + pos[hit]
    return out


def split_oversized(
    blocks: gpd.GeoDataFrame,
    borders: gpd.GeoDataFrame,
    buildings: gpd.GeoDataFrame,
    lines: gpd.GeoDataFrame,
    units: gpd.GeoDataFrame,
    config: NatsegConfig,
) -> Blocks:
    """Stage 4: split every block above its unit's split_above (spec 5.4).

    ``blocks`` are M1 blocks with ``size_est`` and ``buildings`` carry
    ``block_id``, ``p_residential`` and ``hh_per_building`` (both from
    ``attach.attach_occupancy``); ``borders`` are M1 border records;
    ``lines`` are the prepared feature lines of every class
    (``features.prepare_features``).

    Returns ``natseg.blocks.Blocks``: blocks with ``block_id``,
    ``constraint_unit_id``, ``area_m2``, ``geometry`` (no ``size_est``: call
    ``attach_occupancy`` again), and border records in the M1 format.

    Buildings must be re-assigned afterwards. Each building is in exactly one
    block, and a point on a shared border goes to the lower ``block_id``
    (decision M2-4). New pieces get the highest ids, so a building on the
    parent's outline that went to the parent now goes to the neighbour.
    Re-running ``attach_occupancy`` applies that rule everywhere and gives
    sizes for which the invariants (total preserved, each building counted
    once) hold by construction. The in-split sizes used here can differ from
    those only for such border points.
    """
    bcfg = config.boundaries
    limits = merge.unit_limits(units, config.target)
    # Exactly the lines M1 held back from block building (spec 5.2).
    floor = bcfg.classes[bcfg.block_feature_min_class].strength
    lower = lines.loc[(lines["strength"] < floor).to_numpy()].reset_index(drop=True)
    art = bcfg.classes[ARTIFICIAL]

    unit_of = dict(
        zip(
            blocks["block_id"].astype("int64"),
            blocks["constraint_unit_id"].astype(str),
            strict=True,
        )
    )
    split_above = (
        blocks["constraint_unit_id"]
        .astype(str)
        .map({u: lim.split_above for u, lim in limits.items()})
    )
    # Strictly above (spec 5.4), in ascending block id.
    big = np.sort(
        blocks.loc[
            blocks["size_est"].to_numpy() > split_above.to_numpy(dtype=np.float64), "block_id"
        ].to_numpy(dtype=np.int64)
    )
    out_blocks = gpd.GeoDataFrame(blocks[BLOCK_COLUMNS], geometry="geometry", crs=blocks.crs)
    if not len(big):
        return Blocks(blocks=out_blocks.reset_index(drop=True), borders=borders)

    # Sites, sizes and ownership (plan Section 3.6). Every stage locates a
    # building by its representative point (spec 5.3); in compound mode the
    # compound's weight sits on its largest building, located by its point.
    w = attach.contributions(buildings, config.target.measure)
    pts = np.asarray(occupancy.representative_points(buildings).array, dtype=object)
    xy = shapely.get_coordinates(pts)
    owner = buildings["block_id"].to_numpy(dtype=np.int64, na_value=-1)

    out_borders = borders
    max_orig = int(blocks["block_id"].max())
    next_id = max_orig + 1
    n_natural = n_artificial = n_result = n_left_above = 0

    def apply_cut(
        block_id: int, cut: Cut, mask: npt.NDArray[np.bool_]
    ) -> tuple[npt.NDArray[np.int64], list[float]]:
        """Replace ``block_id`` by ``cut``; re-assign its buildings; return ids, in-split sizes."""
        nonlocal out_blocks, out_borders, next_id
        out_blocks, out_borders, ids = replace_block(
            out_blocks, out_borders, block_id, cut, next_id
        )
        next_id += len(ids)
        piece = _locate(pts[mask], cut.pieces)
        owner[mask] = np.where(piece >= 0, ids[np.maximum(piece, 0)], -1)
        for i in ids:
            unit_of[int(i)] = unit_of[block_id]
        sizes = [math.fsum(w[mask][piece == p]) for p in range(len(ids))]
        return ids, sizes

    def geom_of(block_id: int) -> shapely.Geometry:
        return out_blocks.geometry.to_numpy()[(out_blocks["block_id"] == block_id).to_numpy()][0]

    def rows_of(block_id: int) -> gpd.GeoDataFrame:
        return out_borders.loc[(out_borders["block_id"] == block_id).to_numpy()]

    # One iteration per oversized block, like M1's loop over units; the work
    # inside each is vectorised (spec 13). Replacements are applied to the
    # tables one block at a time, not collected for the end, because a split
    # rewrites its neighbours' rows (mirrors): a later oversized block's own
    # rows then already point at the earlier block's pieces.
    for b in big.tolist():
        lim = limits[unit_of[b]]
        mask_b = owner == b
        # B's in-split size, an fsum like every other size compared here.
        # Not size_est: pandas sums in another order and can differ in the
        # last bit, so a cut leaving every building in one piece could look
        # like a reduction.
        h_b = math.fsum(w[mask_b])
        result: dict[int, float] = {b: h_b}
        targets = [(b, h_b)]

        # Step 1: natural sub-features. Keep the cut if it lowers the
        # largest piece ("reduces the maximum piece size").
        # Step 1 is block building with more features, so slivers merge as
        # in M1 (spec 5.2).
        cut = cut_block(geom_of(b), rows_of(b), lower, bcfg, bcfg.min_block_area_m2)
        if len(cut.pieces) >= 2:
            piece = _locate(pts[mask_b], cut.pieces)
            sizes = [math.fsum(w[mask_b][piece == p]) for p in range(len(cut.pieces))]
            if max(sizes) < h_b:
                ids, sizes = apply_cut(b, cut, mask_b)
                n_natural += 1
                del result[b]
                result.update(zip(ids.tolist(), sizes, strict=True))
                targets = [
                    (int(i), s) for i, s in zip(ids, sizes, strict=True) if s > lim.split_above
                ]

        # Step 2: artificial split, once per target.
        for t, h_t in targets:
            mask_t = owner == t
            # All of T's buildings are sites, zero-weight ones included.
            # ASSUMPTION: spec 5.4 draws Voronoi cells "around building
            # representative points", not only around weighted ones. Sites
            # are distinct points (Voronoi needs that); buildings sharing a
            # point stay together.
            sites, inverse = np.unique(xy[mask_t], axis=0, return_inverse=True)
            site_w = np.bincount(
                inverse.reshape(-1), weights=w[mask_t], minlength=len(sites)
            ).astype(np.float64)
            group = bisect_groups(sites, site_w, n_pieces(h_t, lim.size))
            if group.max(initial=0) == 0:
                logger.debug("Block %d left whole: its weight is on one building", t)
                continue
            # A lines frame like prepare_features' output, all one class.
            art_geoms = gpd.GeoSeries(voronoi_lines(sites, group, geom_of(t)), crs=blocks.crs)
            art_lines = gpd.GeoDataFrame(
                {"boundary_class": ARTIFICIAL, "strength": art.strength, "barrier": art.barrier},
                index=art_geoms.index,
                geometry=art_geoms,
            )
            # No sliver merging in step 2: spec 5.4 makes each part of a
            # group's area its own block (empty parts go to empty-block
            # handling), and merging small pieces would rejoin groups that
            # bisection separated, leaving blocks above split_above in dense
            # areas where Voronoi cells are smaller than min_block_area_m2.
            cut = cut_block(geom_of(t), rows_of(t), art_lines, bcfg, 0.0)
            if len(cut.pieces) < 2:
                logger.debug("Block %d left whole: the split left one piece", t)
                continue
            ids, sizes = apply_cut(t, cut, mask_t)
            n_artificial += 1
            del result[t]
            result.update(zip(ids.tolist(), sizes, strict=True))

        # A piece still above split_above (bisection stopped at a single
        # building) stays a block; M3 flags its PSU oversize.
        n_result += len(result)
        n_left_above += sum(s > lim.split_above for s in result.values())

    # Ids of step-1 pieces that step 2 replaced are gone. Renumber the
    # surviving new ids so they stay consecutive after the largest input id
    # and depend only on the inputs.
    ids_now = out_blocks["block_id"].to_numpy(dtype=np.int64)
    new_ids = np.sort(ids_now[ids_now > max_orig])
    start = max_orig + 1
    out_blocks["block_id"] = _renumber(ids_now, new_ids, start)
    out_blocks = out_blocks.sort_values("block_id").reset_index(drop=True)
    out_borders = out_borders.reset_index(drop=True)
    out_borders["block_id"] = _renumber(
        out_borders["block_id"].to_numpy(dtype=np.int64), new_ids, start
    )
    nbr = _renumber(
        out_borders["neighbor_id"].to_numpy(dtype=np.int64, na_value=-1), new_ids, start
    )
    neighbor = pd.array(nbr, dtype="Int64")
    neighbor[nbr < 0] = pd.NA  # the unit's outer edge
    out_borders["neighbor_id"] = neighbor

    logger.info(
        "Split %d oversized blocks into %d blocks: %d along lower-class features, "
        "%d with artificial borders; %d blocks left above split_above",
        len(big),
        n_result,
        n_natural,
        n_artificial,
        n_left_above,
    )
    return Blocks(blocks=out_blocks, borders=out_borders)
