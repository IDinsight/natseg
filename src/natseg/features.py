"""Feature classification from OSM tags, topology cleaning, and noding (spec Section 5.1).

Input is a layer of OSM-style features (lines and polygons with string tag
columns named after OSM keys, as osmnx or ``ogr2ogr`` produce). Output is a set
of clean, noded line segments, each with a boundary class, ready to polygonize
into blocks, plus the water polygons M2 uses to drop buildings in water.

Every function here is pure (GeoDataFrames and config in, new GeoDataFrames
out) and works in the projected working CRS, in meters.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import geopandas as gpd
import numpy as np
import numpy.typing as npt
import pandas as pd
import shapely
import yaml
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from natseg.config import BoundariesConfig, BoundaryClass
from natseg.io import InputError

logger = logging.getLogger(__name__)

TagMap = dict[str, dict[str, tuple[str, ...]]]

# Section 8 default tag map: class -> OSM key -> values.
DEFAULT_OSM_TAG_MAP: TagMap = {
    # natural=water covers the outlines of lakes, ponds, reservoirs, and river
    # areas mapped as water polygons.
    "river": {"waterway": ("river", "riverbank"), "natural": ("water",)},
    "railway": {"railway": ("rail", "light_rail", "narrow_gauge")},
    "major_road": {
        "highway": (
            "motorway",
            "trunk",
            "primary",
            "motorway_link",
            "trunk_link",
            "primary_link",
        )
    },
    "canal": {"waterway": ("canal",)},
    "secondary": {
        "highway": ("secondary", "tertiary", "secondary_link", "tertiary_link"),
    },
    "minor_road": {
        "highway": ("residential", "unclassified", "living_street", "pedestrian", "road"),
    },
    "stream": {"waterway": ("stream", "drain", "ditch")},
    "track": {"highway": ("track", "service")},
    "path": {"highway": ("path", "footway", "cycleway", "bridleway", "steps")},
}

# OSM lifecycle values: features that are planned, being built, or no longer
# in use cannot be relied on as visible borders (spec Section 8).
LIFECYCLE_VALUES = ("proposed", "construction", "abandoned", "disused")

# Matching tolerance for re-attaching attributes to geometry that GEOS has
# rebuilt (noded segments, polygonized edges). Far below any real feature
# spacing, far above floating-point noise at UTM coordinate magnitudes.
EPS = 1e-3

# Distance within which several matched lines all count as the line a
# segment lies on (see best_class). Float noise at UTM magnitudes is about
# 1e-10 m, so coinciding lines tie; a line that only passes near a segment's
# end is farther away unless the segment is micrometres long.
ON_LINE_TOL = 1e-6

# Tolerance for inserting a snapped node into the line it was snapped onto.
# The point already lies on the line to within float error; anything larger
# lets shapely.snap move the line's existing vertices too (see snap_endpoints).
SNAP_INSERT_TOL = 1e-6

LINE_COLUMNS = ["boundary_class", "strength", "barrier"]


@dataclass(frozen=True)
class PreparedFeatures:
    """Output of :func:`prepare_features`.

    ``lines``: one row per noded segment, columns ``boundary_class``,
    ``strength``, ``barrier``, ``geometry`` (LineString); no overlaps.
    ``water``: water polygons (``geometry`` only), unclipped, for M2's building drop.
    """

    lines: gpd.GeoDataFrame
    water: gpd.GeoDataFrame


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------


def _tag(features: pd.DataFrame, key: str) -> pd.Series:
    """Tag column ``key``, or all-null if the layer does not have it."""
    if key in features.columns:
        return features[key]
    return pd.Series(None, index=features.index, dtype=object)


def geom_array(gdf: gpd.GeoDataFrame) -> npt.NDArray[np.object_]:
    """Geometry column as a plain numpy object array, for shapely's vectorized functions."""
    return np.asarray(gdf.geometry.array, dtype=object)


def _lines_frame(
    attrs: pd.DataFrame, geoms: npt.NDArray[np.object_], crs: object
) -> gpd.GeoDataFrame:
    """A lines GeoDataFrame with the standard class columns and a fresh index."""
    out = gpd.GeoDataFrame(
        attrs[LINE_COLUMNS].reset_index(drop=True), geometry=list(geoms), crs=crs
    )
    return out


def _endpoint_positions(idx: npt.NDArray[np.intp], n: int) -> tuple[np.ndarray, np.ndarray]:
    """Positions of each line's first and last coordinate in a get_coordinates array."""
    line_ids = np.arange(n)
    first = np.searchsorted(idx, line_ids, side="left")
    last = np.searchsorted(idx, line_ids, side="right") - 1
    return first, last


def class_rank(classes: Mapping[str, BoundaryClass]) -> dict[str, int]:
    """Precedence of boundary classes: 0 is best.

    This is the single place where the "which class wins" rule lives. It is used
    when a feature matches several classes and when coinciding segments are
    dissolved. Barriers come first, then higher strength, then name (for
    determinism). Barrier first so that where a barrier coincides with a
    stronger non-barrier, the segment keeps its barrier status and stays a
    block border that sliver merging and partitioning cannot cross.
    """
    order = sorted(classes, key=lambda n: (not classes[n].barrier, -classes[n].strength, n))
    return {name: i for i, name in enumerate(order)}


def best_class(
    query_idx: npt.NDArray[np.intp],
    line_class: npt.NDArray[np.object_],
    dist: npt.NDArray[np.float64],
    rank: Mapping[str, int],
    n_queries: int,
) -> pd.Series:
    """Best class for each query point, from (query, line) match pairs and their distances.

    Only the nearest matches count (within ``ON_LINE_TOL`` of the nearest);
    among those, the best by rank wins. Without the nearest-first rule, a
    segment shorter than about ``2 * EPS`` next to a crossing would take the
    crossing line's class, since its midpoint is within ``EPS`` of that line
    too: a minor-road stub would become a barrier. Coinciding lines are all
    at float-noise distance, so they tie and rank decides.

    Queries with no match get NaN.
    """
    inverse = {r: name for name, r in rank.items()}
    nearest = pd.Series(dist).groupby(query_idx).transform("min").to_numpy()
    on_line = dist <= nearest + ON_LINE_TOL
    ranks = pd.Series([rank[c] for c in line_class[on_line]], dtype="int64")
    best = ranks.groupby(query_idx[on_line]).min()
    out = pd.Series(np.nan, index=range(n_queries), dtype=object)
    out.loc[best.index] = best.map(inverse).to_numpy()
    return out


# --------------------------------------------------------------------------
# tags and classification
# --------------------------------------------------------------------------


def load_tag_map(
    setting: Literal["default"] | Path, classes: Mapping[str, BoundaryClass]
) -> TagMap:
    """The OSM tag map to classify with.

    ``"default"`` gives :data:`DEFAULT_OSM_TAG_MAP`. A path is read as YAML in
    the same shape (class -> OSM key -> list of values) and replaces the default
    entirely (spec Section 8).
    """
    if setting == "default":
        return DEFAULT_OSM_TAG_MAP
    data = yaml.safe_load(Path(setting).read_text(encoding="utf-8"))
    tag_map: TagMap = {
        cls: {key: tuple(values) for key, values in keys.items()} for cls, keys in data.items()
    }
    # Each class needs a strength, which only boundaries.classes provides.
    unknown = sorted(set(tag_map) - set(classes))
    if unknown:
        raise InputError(
            f"osm_tag_map {setting} names classes not in boundaries.classes: {unknown}"
        )
    return tag_map


def drop_invisible(features: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Drop features that cannot be seen or followed on the ground (spec Section 8).

    Tunnels and covered features run under something else, and lifecycle-tagged
    features (proposed, under construction, abandoned, disused) may not exist
    or may be overgrown, so none of them make a border a field team can follow.
    """
    reasons = {
        f"{key}=yes": _tag(features, key) == "yes"
        for key in ("tunnel", "covered", "disused", "abandoned")
    }
    for key in ("highway", "railway", "waterway"):
        reasons[f"{key} lifecycle"] = _tag(features, key).isin(LIFECYCLE_VALUES)
    drop = np.zeros(len(features), dtype=bool)
    for reason, mask in reasons.items():
        mask_arr = mask.fillna(False).to_numpy(dtype=bool)
        if mask_arr.any():
            logger.info("Dropping %d features tagged %s", int(mask_arr.sum()), reason)
        drop |= mask_arr
    return features.loc[~drop]


def water_polygons(features: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Polygonal water features, for dropping buildings in water (M2).

    Decided on tags rather than class, so it does not depend on the tag map.
    """
    polygonal = features.geometry.geom_type.isin(["Polygon", "MultiPolygon"]).to_numpy()
    is_water = (_tag(features, "natural") == "water") | _tag(features, "waterway").notna()
    keep = polygonal & is_water.fillna(False).to_numpy(dtype=bool)
    return gpd.GeoDataFrame(geometry=list(geom_array(features)[keep]), crs=features.crs)


def classify(
    features: gpd.GeoDataFrame, tag_map: TagMap, classes: Mapping[str, BoundaryClass]
) -> gpd.GeoDataFrame:
    """Assign a boundary class, strength, and barrier flag from OSM tags.

    A feature matching several classes (under different keys, or a value listed
    under two classes in a custom map) gets the best by :func:`class_rank`.
    Features matching no class are dropped.
    """
    rank = class_rank(classes)
    # Per key, value -> best rank among the classes that list it.
    lookup: dict[str, dict[str, int]] = {}
    for cls, keys in tag_map.items():
        for key, values in keys.items():
            per_key = lookup.setdefault(key, {})
            for value in values:
                per_key[value] = min(per_key.get(value, rank[cls]), rank[cls])

    best = pd.Series(np.nan, index=features.index, dtype="float64")
    for key, value_rank in lookup.items():
        if key in features.columns:
            best = np.fmin(best, features[key].map(value_rank).astype("float64"))

    matched = best.notna().to_numpy()
    if (~matched).any():
        logger.info("Dropping %d features that match no boundary class", int((~matched).sum()))
    inverse = {r: name for name, r in rank.items()}
    names = best[matched].astype("int64").map(inverse)
    attrs = pd.DataFrame(
        {
            "boundary_class": names.to_numpy(dtype=object),
            "strength": [classes[n].strength for n in names],
            "barrier": [classes[n].barrier for n in names],
        }
    )
    attrs["strength"] = attrs["strength"].astype("int64")
    attrs["barrier"] = attrs["barrier"].astype(bool)
    return _lines_frame(attrs, geom_array(features)[matched], features.crs)


def to_lines(features: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Turn every feature into single LineStrings; drop points and empties.

    Polygons become their rings (exterior and interior), so water polygons
    enter the line set as their outlines with their class.
    """
    geoms = geom_array(features)
    polygonal = np.isin(shapely.get_type_id(geoms), [3, 6])  # Polygon, MultiPolygon
    geoms = geoms.copy()
    geoms[polygonal] = shapely.boundary(geoms[polygonal])
    return _single_lines(_lines_frame(features, geoms, features.crs))


def _single_lines(lines: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Explode to single parts and keep non-empty LineStrings only."""
    exploded = lines.explode(index_parts=False)
    keep = (exploded.geometry.geom_type == "LineString") & ~exploded.geometry.is_empty
    return _lines_frame(exploded.loc[keep], geom_array(exploded.loc[keep]), lines.crs)


def clip_lines(
    lines: gpd.GeoDataFrame, study_area: gpd.GeoDataFrame, buffer: float
) -> gpd.GeoDataFrame:
    """Clip lines to the study area grown by ``buffer`` meters.

    The buffer keeps features on the study-area edge, and makes sure anything
    clipping creates (cut ends, short stubs) lies outside the study area where
    it cannot change the cleaning inside it.
    """
    clipped = gpd.clip(lines, study_area.union_all().buffer(buffer))
    # A line that only touches the clip edge comes back as a Point; explode
    # and keep LineStrings.
    return _single_lines(clipped)


# --------------------------------------------------------------------------
# topology cleaning
# --------------------------------------------------------------------------


def snap_endpoints(lines: gpd.GeoDataFrame, tolerance: float) -> gpd.GeoDataFrame:
    """Close small gaps: snap line ends to each other and onto nearby lines.

    Pass a (end to end): line ends within ``tolerance`` of each other are
    clustered (single linkage) and moved to the cluster mean, so two pieces
    of a road drawn with a gap become connected.

    Pass b (end to line): a remaining end within ``tolerance`` of another line
    (a T-junction drawn short, or a short overshoot) is moved to the nearest
    point ``q`` on the nearest such line, and ``q`` is inserted into that line
    as a vertex. The insertion matters: GEOS does not node an endpoint that is
    1e-10 m off a segment, so moving the end alone could leave the gap open.
    """
    if lines.empty:
        return lines
    geoms = geom_array(lines)
    n = len(geoms)

    # --- pass a: endpoint to endpoint -------------------------------------
    coords, idx = shapely.get_coordinates(geoms, return_index=True)
    first, last = _endpoint_positions(idx, n)
    ends = np.concatenate([coords[first], coords[last]])
    pairs = cKDTree(ends).query_pairs(tolerance, output_type="ndarray")
    if len(pairs):
        m = len(ends)
        graph = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(m, m))
        _, label = connected_components(graph, directed=False)
        counts = np.bincount(label)
        mean = np.column_stack([np.bincount(label, weights=ends[:, k]) / counts for k in range(2)])
        ends = mean[label]
        coords[first] = ends[:n]
        coords[last] = ends[n:]
        geoms = shapely.linestrings(coords, indices=idx)

    # --- pass b: endpoint to line -----------------------------------------
    # node_of_end[k] is the node id of end k (ends 0..n-1 are first points,
    # n..2n-1 last points); end k belongs to line k % n.
    nodes_xy, node_of_end = np.unique(ends, axis=0, return_inverse=True)
    node_of_end = node_of_end.ravel()
    end_line = np.concatenate([np.arange(n), np.arange(n)])
    node_pts = shapely.points(nodes_xy)

    tree = shapely.STRtree(geoms)
    node_idx, line_idx = tree.query(node_pts, predicate="dwithin", distance=tolerance)
    # A line is not a snap target for its own ends.
    own = np.isin(node_idx * n + line_idx, node_of_end * n + end_line)
    node_idx, line_idx = node_idx[~own], line_idx[~own]
    if len(node_idx):
        dist = shapely.distance(node_pts[node_idx], geoms[line_idx])
        # Nearest line per node; ties go to the lowest line index.
        order = np.lexsort((line_idx, dist, node_idx))
        node_idx, line_idx = node_idx[order], line_idx[order]
        firsts = np.concatenate([[True], node_idx[1:] != node_idx[:-1]])
        node_idx, line_idx = node_idx[firsts], line_idx[firsts]

        targets = geoms[line_idx]
        q = shapely.line_interpolate_point(
            targets, shapely.line_locate_point(targets, node_pts[node_idx])
        )

        # Insert q into each target line first, while q still lies on it.
        # SNAP_INSERT_TOL must be tiny: shapely.snap also moves any existing
        # vertex within the tolerance onto q. With snap_tolerance_m (2 m) it
        # would move a corner of the target where another line ends, and
        # disconnect that line.
        order = np.argsort(line_idx, kind="stable")
        uniq, grp = np.unique(line_idx[order], return_inverse=True)
        snap_to = shapely.multipoints(q[order], indices=grp)
        geoms = geoms.copy()
        geoms[uniq] = shapely.snap(geoms[uniq], snap_to, SNAP_INSERT_TOL)

        # Then move every end at a snapped node onto q. Inserting vertices
        # only adds interior coordinates, so first/last positions are
        # recomputed from the new coordinate array.
        coords, idx = shapely.get_coordinates(geoms, return_index=True)
        first, last = _endpoint_positions(idx, n)
        new_xy = np.full((len(nodes_xy), 2), np.nan)
        new_xy[node_idx] = shapely.get_coordinates(q)
        moved = new_xy[node_of_end]
        has_move = ~np.isnan(moved[:, 0])
        end_pos = np.concatenate([first, last])
        coords[end_pos[has_move]] = moved[has_move]
        geoms = shapely.linestrings(coords, indices=idx)

    # Lines whose ends all snapped to one point have collapsed.
    keep = shapely.length(geoms) > 0
    return _lines_frame(lines.loc[keep], geoms[keep], lines.crs)


def node_lines(lines: gpd.GeoDataFrame, classes: Mapping[str, BoundaryClass]) -> gpd.GeoDataFrame:
    """Node every intersection and dissolve duplicate linework.

    ``union_all`` splits lines at every crossing and merges exact, reversed,
    and partially overlapping copies into single segments. The class of each
    output segment is re-attached from the input lines it lies on; where
    lines of different classes coincide, the best by :func:`class_rank` wins.
    """
    if lines.empty:
        return lines
    src = geom_array(lines)
    segments = shapely.get_parts(shapely.union_all(src))
    mid = shapely.line_interpolate_point(segments, 0.5, normalized=True)
    seg_idx, line_idx = shapely.STRtree(src).query(mid, predicate="dwithin", distance=EPS)
    best = best_class(
        seg_idx,
        lines["boundary_class"].to_numpy()[line_idx],
        shapely.distance(mid[seg_idx], src[line_idx]),
        class_rank(classes),
        len(segments),
    )
    matched = best.notna().to_numpy()
    if (~matched).any():  # pragma: no cover - defensive; union output lies on its inputs
        logger.warning("Dropping %d noded segments with no source line", int((~matched).sum()))
    names = best[matched]
    attrs = pd.DataFrame(
        {
            "boundary_class": names.to_numpy(dtype=object),
            "strength": np.array([classes[c].strength for c in names], dtype="int64"),
            "barrier": np.array([classes[c].barrier for c in names], dtype=bool),
        }
    )
    return _lines_frame(attrs, segments[matched], lines.crs)


def remove_dangles(lines: gpd.GeoDataFrame, min_length: float) -> gpd.GeoDataFrame:
    """Remove dead ends shorter than ``min_length`` from noded segments.

    A dangle is a chain of segments between junctions (merged through
    degree-2 nodes, so a long dead end drawn in short pieces is measured
    whole) that is not closed, has a free end (degree 1), and is shorter than
    ``min_length``. Removal repeats until nothing changes, because removing a
    whisker can expose another short dead end behind it.
    """
    while not lines.empty:
        segs = geom_array(lines)
        ns = len(segs)
        coords, idx = shapely.get_coordinates(segs, return_index=True)
        first, last = _endpoint_positions(idx, ns)

        chains = shapely.get_parts(shapely.line_merge(shapely.multilinestrings(segs)))
        c_coords, c_idx = shapely.get_coordinates(chains, return_index=True)
        c_first, c_last = _endpoint_positions(c_idx, len(chains))

        # Node degree from segment ends, looked up at chain ends. Chains reuse
        # the segments' coordinates exactly, so exact matching is safe.
        pts = np.concatenate([coords[first], coords[last], c_coords[c_first], c_coords[c_last]])
        _, inv = np.unique(pts, axis=0, return_inverse=True)
        inv = inv.ravel()
        degree = np.bincount(inv[: 2 * ns])
        nc = len(chains)
        deg_a = degree[inv[2 * ns : 2 * ns + nc]]
        deg_b = degree[inv[2 * ns + nc :]]

        dangle = (
            ~shapely.is_closed(chains)
            & ((deg_a == 1) | (deg_b == 1))
            & (shapely.length(chains) < min_length)
        )
        if not dangle.any():
            break
        # Segments belong to a dangle chain if the chain covers them. This is
        # exact (chains are built from the segments' own coordinates), unlike
        # a midpoint-distance test, which misfires on segments a few
        # millimetres long next to a dangle.
        seg_hit, _ = shapely.STRtree(chains[dangle]).query(segs, predicate="covered_by")
        drop = np.zeros(ns, dtype=bool)
        drop[seg_hit] = True
        logger.debug("Removing %d dangle chains (%d segments)", int(dangle.sum()), len(seg_hit))
        lines = _lines_frame(lines.loc[~drop], segs[~drop], lines.crs)
    return lines


# --------------------------------------------------------------------------
# stage entry point
# --------------------------------------------------------------------------


def prepare_features(
    features: gpd.GeoDataFrame, study_area: gpd.GeoDataFrame, config: BoundariesConfig
) -> PreparedFeatures:
    """Stage 1: classified, cleaned, noded boundary lines plus water polygons.

    Inputs must already be in the working (projected) CRS.
    """
    logger.info("Preparing %d input features", len(features))
    visible = drop_invisible(features)
    water = water_polygons(visible)
    tag_map = load_tag_map(config.osm_tag_map, config.classes)
    lines = to_lines(classify(visible, tag_map, config.classes))

    # Twice the largest distance cleaning can reach (a snap plus a dangle
    # removal), so clip artifacts cannot affect cleaning inside the study area.
    clip_buffer = 2 * (config.min_dangle_m + config.snap_tolerance_m)
    lines = clip_lines(lines, study_area, clip_buffer)
    lines = snap_endpoints(lines, config.snap_tolerance_m)
    lines = node_lines(lines, config.classes)
    lines = remove_dangles(lines, config.min_dangle_m)
    logger.info("Prepared %d boundary segments and %d water polygons", len(lines), len(water))
    return PreparedFeatures(lines=lines, water=water)
