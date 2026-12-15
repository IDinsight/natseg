"""Polygonize features into atomic blocks, merge slivers, record border classes (spec 5.2).

Blocks are built independently inside each constraint unit, so no block can
cross a unit boundary. Each block's border is recorded segment by segment with
the class of the feature it follows; M3 builds the dual graph from these
records and M5 reports the natural share of each PSU's perimeter from them.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import geopandas as gpd
import numpy as np
import numpy.typing as npt
import pandas as pd
import shapely

from natseg.config import BoundariesConfig
from natseg.features import EPS, best_class, class_rank, geom_array

logger = logging.getLogger(__name__)

BORDER_COLUMNS = [
    "block_id",
    "neighbor_id",
    "constraint_unit_id",
    "boundary_class",
    "strength",
    "barrier",
    "length_m",
]


@dataclass(frozen=True)
class Blocks:
    """Output of :func:`build_blocks`.

    ``blocks``: ``block_id``, ``constraint_unit_id``, ``area_m2``, ``geometry``.
    ``borders``: one row per border segment per side; see :func:`build_blocks`.
    """

    blocks: gpd.GeoDataFrame
    borders: gpd.GeoDataFrame


def _polygonal(geoms: npt.NDArray[np.object_]) -> npt.NDArray[np.object_]:
    """Make geometries valid and keep only their polygonal parts (as MultiPolygons).

    Admin boundaries are often invalid (self-intersections, slivers), and GEOS
    overlay fails on invalid input. ``make_valid`` and intersections can return
    collections with stray lines or points; those carry no area and are dropped.
    """
    valid = shapely.make_valid(geoms)
    parts, idx = shapely.get_parts(valid, return_index=True)
    # get_parts flattens one level; a GeometryCollection may hold MultiPolygons.
    parts, sub = shapely.get_parts(parts, return_index=True)
    idx = idx[sub]
    keep = shapely.get_type_id(parts) == 3  # Polygon
    out = np.empty(len(geoms), dtype=object)
    out[:] = shapely.from_wkt("MULTIPOLYGON EMPTY")
    out = shapely.multipolygons(parts[keep], indices=idx[keep], out=out)
    return np.asarray(out, dtype=object)


def prepare_units(
    study_area: gpd.GeoDataFrame,
    constraint_units: gpd.GeoDataFrame | None,
    id_field: str | None,
) -> gpd.GeoDataFrame:
    """Constraint units clipped to the study area, with a string ``constraint_unit_id``.

    With no constraint layer, the dissolved study area is one unit, id ``"1"``.
    With ``id_field`` null, units are identified by 1-based row number. Other
    unit columns are kept (M3 reads ``target.overrides.field`` from them).
    """
    area_geom = shapely.union_all(_polygonal(geom_array(study_area)))
    if constraint_units is None:
        return gpd.GeoDataFrame(
            {"constraint_unit_id": ["1"]}, geometry=[area_geom], crs=study_area.crs
        )

    if id_field is None:
        # ASSUMPTION: row order of the constraint layer is stable between runs
        # (decision M0-5), so row numbers identify units.
        ids = [str(i) for i in range(1, len(constraint_units) + 1)]
    else:
        ids = constraint_units[id_field].astype(str).tolist()
    geoms = _polygonal(shapely.intersection(_polygonal(geom_array(constraint_units)), area_geom))

    attrs = pd.DataFrame(constraint_units.drop(columns=constraint_units.geometry.name))
    attrs = attrs.drop(columns="constraint_unit_id", errors="ignore")
    attrs.insert(0, "constraint_unit_id", ids)
    units = gpd.GeoDataFrame(attrs.reset_index(drop=True), geometry=list(geoms), crs=study_area.crs)
    empty = units.geometry.is_empty.to_numpy()
    if empty.any():
        logger.warning(
            "Dropping %d constraint units outside the study area: %s",
            int(empty.sum()),
            units.loc[empty, "constraint_unit_id"].tolist(),
        )
    units = units.loc[~empty].reset_index(drop=True)

    # Uncovered study area gets no blocks. That may be intended (units cover
    # only part of the area), so it is a warning, not an error. The relative
    # tolerance ignores floating-point noise from the intersection.
    uncovered = shapely.difference(area_geom, units.union_all()).area
    if uncovered > 1e-9 * area_geom.area:
        logger.warning("%.1f m2 of the study area is not covered by any constraint unit", uncovered)
    return units


def merge_slivers(
    face_area: npt.NDArray[np.float64], sides: pd.DataFrame, min_area: float
) -> npt.NDArray[np.intp]:
    """Merge faces below ``min_area`` into neighbors; return face index -> group index.

    ``sides`` has one row per (edge, side) with columns ``face``, ``neighbor``
    (nullable: the unit's outer edge), ``barrier``, ``length_m``.

    A neighbor is eligible only if *every* border row shared with it is
    non-barrier. Requiring all rows means two faces that touch across a
    barrier are never joined, even where they also share a non-barrier edge
    past the barrier's end, so sliver cleanup never joins land across a
    barrier (spec 5.2, and M3's rule in 5.5). The smallest sliver with an
    eligible neighbor merges first, into the neighbor with the longest shared
    border; a merged group still under ``min_area`` stays a candidate. A
    sliver with no eligible neighbor is kept as its own block.
    """
    group = np.arange(len(face_area))
    area = face_area.astype("float64").copy()
    internal = sides[sides["neighbor"].notna()]
    face = internal["face"].to_numpy(dtype=np.intp)
    nbr = internal["neighbor"].to_numpy(dtype=np.intp)
    barrier = internal["barrier"].to_numpy(dtype=bool)
    length = internal["length_m"].to_numpy(dtype="float64")

    while True:
        g, h = group[face], group[nbr]
        between = g != h
        shared = (
            pd.DataFrame(
                {
                    "g": g[between],
                    "h": h[between],
                    "barrier": barrier[between],
                    "length": length[between],
                }
            )
            .groupby(["g", "h"], sort=True)
            .agg(barrier=("barrier", "any"), length=("length", "sum"))
            .reset_index()
        )
        shared = shared[~shared["barrier"]]
        shared = shared[area[shared["g"].to_numpy()] < min_area]
        if shared.empty:
            return group
        shared = shared.assign(g_area=area[shared["g"].to_numpy()])
        # Smallest sliver first (ties: lowest group), then its longest
        # eligible shared border (ties: lowest neighbor).
        sliver = int(shared.sort_values(["g_area", "g"])["g"].iloc[0])
        cand = shared[shared["g"] == sliver].sort_values(["length", "h"], ascending=[False, True])
        target = int(cand["h"].iloc[0])
        group[group == sliver] = target
        area[target] += area[sliver]
        area[sliver] = 0.0


def polygonize_faces(
    area: shapely.Geometry,
    lines: gpd.GeoDataFrame,
    rank: dict[str, int],
    boundary: npt.NDArray[np.object_] | None = None,
) -> tuple[npt.NDArray[np.object_], npt.NDArray[np.object_], pd.DataFrame]:
    """Polygonize ``lines`` inside ``area``; return faces, edges, and the edge-side table.

    ``boundary`` is the linework of the area's outline, noded together with
    ``lines``. Default ``[shapely.boundary(area)]`` (M1: a constraint unit).
    M4 passes a block's border-row geometries instead: ``union_all`` keeps
    every input endpoint as a node, so each outline edge then lies on exactly
    one of the block's border rows and can inherit its class and neighbour.

    ``sides`` has one row per (edge, side): ``edge``, ``face``, ``neighbor``
    (Int64, null on the outline), ``boundary_class`` (null where the edge lies
    on no line), ``length_m``.
    """
    outline = boundary if boundary is not None else np.array([shapely.boundary(area)])
    cand_idx = lines.sindex.query(area, predicate="intersects")
    cand = geom_array(lines)[cand_idx]
    # Lines are not pre-clipped to the area: a clipped end lies on the
    # outline only to within float error and would not node with it. The
    # union nodes the lines and the outline exactly instead.
    edges = shapely.get_parts(shapely.union_all(np.concatenate([cand, outline])))
    faces = shapely.get_parts(shapely.polygonize(edges))
    # Every face lies wholly inside or outside the area (its boundary is in
    # the edge set); keep the inside ones. Faces in holes are outside.
    shapely.prepare(area)
    faces = faces[shapely.within(shapely.point_on_surface(faces), area)]

    # Which faces each edge bounds. Exact: polygonize builds face rings from
    # the edges' own coordinates, so an edge is covered by the boundary of
    # each face it bounds and by no other. (A midpoint-distance test is not:
    # a very short edge has its midpoint near every face at that junction.)
    edge_idx, face_idx = shapely.STRtree(shapely.boundary(faces)).query(
        edges, predicate="covered_by"
    )
    n_sides = np.bincount(edge_idx, minlength=len(edges))
    assert n_sides.max(initial=0) <= 2, "an edge bounds more than two faces"

    # Edge class from the feature lines it lies on; none means the edge is
    # only the unit boundary.
    mid = shapely.line_interpolate_point(edges, 0.5, normalized=True)
    m_edge, m_line = shapely.STRtree(cand).query(mid, predicate="dwithin", distance=EPS)
    edge_class = best_class(
        m_edge,
        lines["boundary_class"].to_numpy()[cand_idx][m_line],
        shapely.distance(mid[m_edge], cand[m_line]),
        rank,
        len(edges),
    )

    # One row per (edge, side). For an edge with two faces, each row's
    # neighbor is the other face.
    order = np.lexsort((face_idx, edge_idx))
    edge_idx, face_idx = edge_idx[order], face_idx[order]
    other = np.full(len(edge_idx), -1, dtype=np.intp)
    two = n_sides[edge_idx] == 2
    # Rows for a two-sided edge are adjacent after sorting: swap pairwise.
    pos = np.flatnonzero(two)
    other[pos[0::2]] = face_idx[pos[1::2]]
    other[pos[1::2]] = face_idx[pos[0::2]]
    neighbor = pd.array(other, dtype="Int64")
    neighbor[other < 0] = pd.NA  # one-sided: the unit's outer edge
    sides = pd.DataFrame(
        {
            "edge": edge_idx,
            "face": face_idx,
            "neighbor": neighbor,
            "boundary_class": edge_class.to_numpy()[edge_idx],
            "length_m": shapely.length(edges[edge_idx]),
        }
    )
    return faces, edges, sides


def build_blocks(
    units: gpd.GeoDataFrame, lines: gpd.GeoDataFrame, config: BoundariesConfig
) -> Blocks:
    """Stage 2: atomic blocks per constraint unit, with border records.

    Only lines at or above ``block_feature_min_class`` are used; weaker ones
    are held back for the fallback splitter (M4). Barriers are always included
    (config validation guarantees they are at or above the threshold).

    ``borders`` columns: ``block_id``; ``neighbor_id`` (Int64, null on the
    unit's outer edge); ``constraint_unit_id``; ``boundary_class`` (null where
    the border is only the unit edge); ``strength`` (Int64); ``barrier``;
    ``length_m``; ``geometry``. Internal segments appear once from each side.
    """
    classes = config.classes
    rank = class_rank(classes)
    floor = classes[config.block_feature_min_class].strength
    block_lines = lines.loc[lines["strength"] >= floor].reset_index(drop=True)
    barrier_of = {name: c.barrier for name, c in classes.items()}
    strength_of = {name: c.strength for name, c in classes.items()}

    block_parts: list[gpd.GeoDataFrame] = []
    border_parts: list[gpd.GeoDataFrame] = []
    next_id = 1
    n_units = len(units)
    for i in range(n_units):
        unit_id = units["constraint_unit_id"].iloc[i]
        faces, edges, sides = polygonize_faces(units.geometry.iloc[i], block_lines, rank)
        cls = sides["boundary_class"]
        # A null class (unit edge with no feature) is not a barrier.
        sides["barrier"] = cls.map(barrier_of).fillna(False).astype(bool)
        group = merge_slivers(shapely.area(faces), sides, config.min_block_area_m2)

        # Block ids in order of each group's lowest face index. GEOS output
        # order is fixed for fixed input, so ids are deterministic.
        lowest = pd.Series(np.arange(len(faces))).groupby(group).min().sort_values()
        id_of_group = np.zeros(len(faces), dtype="int64")
        id_of_group[lowest.index.to_numpy()] = np.arange(next_id, next_id + len(lowest))
        next_id += len(lowest)
        face_block = id_of_group[group]  # face index -> block id

        dissolved = (
            gpd.GeoDataFrame({"block_id": face_block}, geometry=list(faces))
            .dissolve(by="block_id")
            .reset_index()
        )
        dissolved.insert(1, "constraint_unit_id", unit_id)
        block_parts.append(dissolved)

        block_id = face_block[sides["face"].to_numpy()]
        has_nbr = sides["neighbor"].notna().to_numpy()
        neighbor_id = pd.array(np.zeros(len(sides), dtype="int64"), dtype="Int64")
        neighbor_id[has_nbr] = face_block[sides["neighbor"][has_nbr].to_numpy(dtype=np.intp)]
        neighbor_id[~has_nbr] = pd.NA
        # Rows inside a merged group are no longer borders.
        keep = ~(has_nbr & (neighbor_id.fillna(0).to_numpy() == block_id))
        border = pd.DataFrame(
            {
                "block_id": block_id,
                "neighbor_id": neighbor_id,
                "constraint_unit_id": unit_id,
                "boundary_class": cls.to_numpy(dtype=object),
                "strength": cls.map(strength_of).astype("Int64").array,
                "barrier": sides["barrier"].to_numpy(dtype=bool),
                "length_m": sides["length_m"].to_numpy(),
            }
        )
        border_parts.append(
            gpd.GeoDataFrame(border.loc[keep], geometry=list(edges[sides["edge"].to_numpy()][keep]))
        )
        logger.info(
            "Constraint unit %s (%d/%d): %d faces, %d blocks",
            unit_id,
            i + 1,
            n_units,
            len(faces),
            len(lowest),
        )

    blocks = gpd.GeoDataFrame(
        pd.concat(block_parts, ignore_index=True), geometry="geometry", crs=units.crs
    )
    blocks["block_id"] = blocks["block_id"].astype("int64")
    blocks["constraint_unit_id"] = blocks["constraint_unit_id"].astype(str)
    blocks.insert(2, "area_m2", blocks.geometry.area)
    borders = gpd.GeoDataFrame(
        pd.concat(border_parts, ignore_index=True), geometry="geometry", crs=units.crs
    )
    borders["block_id"] = borders["block_id"].astype("int64")
    return Blocks(blocks=blocks, borders=borders)
