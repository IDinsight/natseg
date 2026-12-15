"""Adds the occupancy columns to a buildings layer (spec Section 6).

The one entry point natseg calls when ``occupancy.source: estimate``.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

import geopandas as gpd
import numpy as np
import pandas as pd

from natseg.occupancy.common import OccupancyInputError
from natseg.occupancy.compounds import cluster_compounds, collapse, expand
from natseg.occupancy.filters import ResidentialFilter
from natseg.occupancy.per_building import (
    SINGLE_SETTLEMENT_TYPE,
    HouseholdsPerBuildingModel,
    density_settlement_types,
    layer_settlement_types,
)


def estimate_occupancy(
    buildings: gpd.GeoDataFrame,
    *,
    filters: Sequence[ResidentialFilter] = (),
    model: HouseholdsPerBuildingModel | None,
    settlement_types: Literal["density"] | gpd.GeoDataFrame | None = None,
    compound_distance_m: float | None = None,
) -> gpd.GeoDataFrame:
    """Return a copy of ``buildings`` with the occupancy columns added.

    Columns: ``footprint_area_m2``, ``settlement_type``, ``p_residential``,
    ``hh_per_building``, and in compound mode (``compound_distance_m`` set)
    ``compound_id``. ``model=None`` (``measure: buildings``, spec 6.2) leaves
    ``hh_per_building`` null. The index is kept.
    """
    if buildings.crs is None or not buildings.crs.is_projected:
        raise OccupancyInputError(
            "buildings must be in a projected CRS (meters) so footprint areas are in m2"
        )
    # ASSUMPTION: the index is unique (natseg's loader resets it).
    out = buildings.copy()
    # Computed from the projected geometry for every source alike (spec 4.1);
    # a Google `area_in_meters` column is left as it is, as a cross-check.
    out["footprint_area_m2"] = out.geometry.area
    if isinstance(settlement_types, gpd.GeoDataFrame):
        out["settlement_type"] = layer_settlement_types(out, settlement_types)
    elif settlement_types == "density":
        out["settlement_type"] = density_settlement_types(out)
    else:
        out["settlement_type"] = SINGLE_SETTLEMENT_TYPE

    p = pd.Series(1.0, index=out.index)
    for f in filters:
        p = p * f.residential_probability(out)
    out["p_residential"] = p

    if compound_distance_m is None:
        units = out
    else:
        compound_id = cluster_compounds(out.geometry, compound_distance_m)
        units = collapse(out, compound_id)

    # No model under `measure: buildings` (spec 6.2): hh_per_building stays null.
    y = pd.Series(np.nan, index=units.index) if model is None else model.households(units)

    if compound_distance_m is None:
        out["hh_per_building"] = y
    else:
        p_b, y_b = expand(out, units["p_residential"], y)
        out["p_residential"] = p_b
        out["hh_per_building"] = np.nan if model is None else y_b
        out["compound_id"] = compound_id
    return out
