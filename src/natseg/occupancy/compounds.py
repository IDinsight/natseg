"""Compound mode: cluster nearby buildings into compounds (spec Section 6.6).

In many rural settings one household occupies several structures, so the unit
counted is the cluster of buildings within ``compound_distance_m`` of each
other (single linkage on footprint-to-footprint distance).
"""

from __future__ import annotations

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components


def cluster_compounds(geometry: gpd.GeoSeries, distance_m: float) -> pd.Series:
    """1-based compound id per building, numbered in order of each compound's first row.

    Two footprints are linked when they are within ``distance_m`` of each other
    (``distance_m=0`` links only touching footprints); compounds are the
    connected components of those links.
    """
    geoms = np.asarray(geometry.array, dtype=object)
    n = len(geoms)
    if n == 0:
        return pd.Series([], index=geometry.index, dtype="int64")
    left, right = shapely.STRtree(geoms).query(geoms, predicate="dwithin", distance=distance_m)
    graph = coo_matrix((np.ones(len(left)), (left, right)), shape=(n, n))
    _, labels = connected_components(graph, directed=False)
    # Relabel so ids follow row order, independent of scipy's numbering.
    _, first_row = np.unique(labels, return_index=True)
    new_id = np.empty(len(first_row), dtype=np.int64)
    new_id[np.argsort(first_row)] = np.arange(1, len(first_row) + 1)
    return pd.Series(new_id[labels], index=geometry.index)


def _largest(buildings: gpd.GeoDataFrame, compound_id: pd.Series) -> pd.Series:
    """Row position of each compound's largest building (ties to the lowest row)."""
    order = pd.DataFrame(
        {
            "cid": compound_id.to_numpy(),
            "area": buildings["footprint_area_m2"].to_numpy(dtype=np.float64),
            "pos": np.arange(len(buildings)),
        }
    ).sort_values(["cid", "area", "pos"], ascending=[True, False, True])
    return order.groupby("cid")["pos"].first()


def collapse(buildings: gpd.GeoDataFrame, compound_id: pd.Series) -> gpd.GeoDataFrame:
    """One row per compound, indexed by its largest building's index.

    The compound takes its largest building's geometry and settlement type, so
    it is located by that building's representative point (spec 5.3). Its area
    is the summed footprint area, and it is as residential as its most
    residential member (spec 6.6).
    """
    largest = _largest(buildings, compound_id)
    cid = compound_id.to_numpy()
    # The active geometry column need not be called "geometry" (e.g. GeoParquet
    # read as-is), so select it by name.
    geom = buildings.geometry.name
    units = buildings.iloc[largest.to_numpy()][["settlement_type", geom]].copy()
    units["footprint_area_m2"] = (
        buildings["footprint_area_m2"].groupby(cid).sum().loc[largest.index].to_numpy()
    )
    units["p_residential"] = (
        buildings["p_residential"].groupby(cid).max().loc[largest.index].to_numpy()
    )
    return units


def expand(
    buildings: gpd.GeoDataFrame, units_p: pd.Series, units_y: pd.Series
) -> tuple[pd.Series, pd.Series]:
    """Per-building ``p_residential`` and ``hh_per_building`` from compound values.

    The compound's values go on its largest building (the units' index) and
    the other buildings get 0, so summing ``p * y`` or ``p`` over buildings
    counts each compound once.
    """
    p = pd.Series(0.0, index=buildings.index)
    y = pd.Series(0.0, index=buildings.index)
    p.loc[units_p.index] = units_p.to_numpy()
    y.loc[units_y.index] = units_y.to_numpy()
    return p, y
