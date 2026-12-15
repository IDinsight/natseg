"""PSU attributes (spec 5.7).

M4 adds the two flags that splitting produces, ``flag_artificial`` and
``flag_large_structures``. M5 builds the full attribute table and the run
summary here.
"""

from __future__ import annotations

from typing import Literal

import geopandas as gpd
import numpy as np
import pandas as pd

from natseg.attach import contributions
from natseg.split import ARTIFICIAL

FLAG_COLUMNS = ["flag_artificial", "flag_large_structures"]


def add_flags(
    psus: gpd.GeoDataFrame,
    blocks: gpd.GeoDataFrame,
    borders: gpd.GeoDataFrame,
    buildings: gpd.GeoDataFrame,
    measure: Literal["households", "buildings"],
) -> gpd.GeoDataFrame:
    """The PSU table with flag_artificial and flag_large_structures inserted before geometry.

    ``psus`` and ``blocks`` (with ``psu_id``) come from ``merge.merge_blocks``,
    ``borders`` are the border records after splitting, and ``buildings``
    carry the ``block_id`` they were assigned after splitting.

    ``flag_artificial`` ("any artificial border", spec 5.7): the PSU's
    perimeter includes an ``artificial`` border row, that is one whose other
    side is another PSU or no PSU (excluded land). An artificial border
    between two pieces that ended up in the same PSU is not a border field
    teams need to find, so it does not count.

    ``flag_large_structures`` (spec 5.7): the largest single building's
    contribution is at least half of the PSU's ``size_est``, and
    ``size_est > 0``. The piece bisection leaves oversize around one
    building (spec 5.4) gets it this way, as that building alone is above
    ``split_above``.
    """
    psu_of = dict(
        zip(blocks["block_id"].astype("int64"), blocks["psu_id"].astype(object), strict=True)
    )

    art = borders.loc[(borders["boundary_class"] == ARTIFICIAL).to_numpy()]
    own = art["block_id"].map(psu_of).astype("string")
    other = art["neighbor_id"].map(psu_of).astype("string")
    # True | NA is True, so a row facing no PSU (excluded land) counts.
    crosses = (own.notna() & (other.isna() | (own != other))).fillna(False).to_numpy(dtype=bool)
    with_artificial = set(own[crosses])

    c = pd.Series(contributions(buildings, measure), index=buildings.index)
    psu_of_building = buildings["block_id"].map(psu_of)
    largest = c.groupby(psu_of_building.to_numpy(dtype=object, na_value=None)).max()
    size = psus["size_est"].to_numpy(dtype=np.float64)
    big = psus["psu_id"].map(largest).fillna(0.0).to_numpy(dtype=np.float64)

    out = psus.copy()
    geom = out.geometry.name
    out["flag_artificial"] = out["psu_id"].isin(with_artificial).to_numpy()
    out["flag_large_structures"] = (size > 0) & (big >= 0.5 * size)
    columns = [col for col in out.columns if col not in (geom, *FLAG_COLUMNS)]
    return gpd.GeoDataFrame(out[[*columns, *FLAG_COLUMNS, geom]], geometry=geom, crs=psus.crs)
