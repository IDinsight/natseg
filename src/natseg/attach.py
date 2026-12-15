"""Stage 3, attach occupancy (spec Sections 5.1, 5.3, 6.1).

The natseg side of occupancy: turns config into ``natseg.occupancy`` objects,
reads occupancy from a column instead (``occupancy.source: column``), drops
buildings in water or outside the study area, and sums building estimates to
blocks. Pure functions, no file access. Every building is located by its
representative point, so a building on a border is counted once.
"""

from __future__ import annotations

import logging
from typing import Literal

import geopandas as gpd
import numpy as np
import numpy.typing as npt
import pandas as pd
import shapely

from natseg import occupancy
from natseg.config import NatsegConfig, OccupancyConfig
from natseg.io import InputError

logger = logging.getLogger(__name__)


def residential_filters(
    cfg: NatsegConfig, known_sites: gpd.GeoDataFrame | None
) -> list[occupancy.ResidentialFilter]:
    """The configured residential filters, in config order.

    A filter whose input is not configured is skipped with a warning, so the
    default filter list works with any building source (docs/decisions.md, M2).
    """
    occ = cfg.occupancy
    out: list[occupancy.ResidentialFilter] = []
    for name in occ.filters:
        if name == "area":
            out.append(occupancy.AreaFilter(occ.min_building_area_m2, occ.max_residential_area_m2))
        elif name == "confidence":
            out.append(occupancy.ConfidenceFilter(occ.min_confidence))
        elif name == "known_sites":
            if known_sites is None:
                logger.warning("Skipping the known_sites filter: inputs.known_sites is not set")
            else:
                out.append(occupancy.KnownSitesFilter(known_sites))
        elif name == "raster":
            raster = cfg.inputs.residential_raster
            if raster is None:
                logger.warning("Skipping the raster filter: inputs.residential_raster is not set")
            else:
                out.append(occupancy.RasterFilter(raster))
        else:  # keep_all
            out.append(occupancy.KeepAllFilter())
    return out


def households_model(
    cfg: NatsegConfig, study_area: gpd.GeoDataFrame
) -> occupancy.HouseholdsPerBuildingModel | None:
    """The configured households-per-building model, or None under ``measure: buildings``.

    Called only with ``occupancy.source: estimate``; column mode needs no
    model, and so no population raster.
    """
    if cfg.target.measure == "buildings":
        return None  # block size is the filtered building count (spec 6.2)
    occ = cfg.occupancy
    hpb = occ.households_per_building
    if hpb.model == "population_raster":
        raster = cfg.inputs.population_raster
        if raster is None:
            raise InputError(
                "fetching WorldPop is not implemented yet; set inputs.population_raster "
                "to a local file"
            )
        # Config validation guarantees persons_per_household is set here.
        assert occ.persons_per_household is not None
        return occupancy.PopulationRasterHouseholds(
            raster, occ.persons_per_household, study_area.geometry
        )
    if hpb.model == "area_bins":
        return occupancy.AreaBinHouseholds(hpb.area_bins_m2, hpb.per_bin)
    return occupancy.ConstantHouseholds(hpb.rho)


def _points_in(buildings: gpd.GeoDataFrame, polygons: gpd.GeoSeries) -> pd.Series:
    """Whether each building's representative point lies in (or on) any polygon."""
    hit = np.zeros(len(buildings), dtype=bool)
    if len(polygons):
        points = occupancy.representative_points(buildings)
        hit[np.unique(polygons.sindex.query(points, predicate="intersects")[0])] = True
    return pd.Series(hit, index=buildings.index)


def drop_in_water(
    buildings: gpd.GeoDataFrame, water: gpd.GeoDataFrame
) -> tuple[gpd.GeoDataFrame, int]:
    """Drop buildings whose representative point lies in a water polygon (spec 5.1).

    Runs before occupancy is estimated, so a dropped building's share of its
    cell's population goes to the other buildings in that cell.
    """
    wet = _points_in(buildings, water.geometry).to_numpy()
    if wet.any():
        logger.info("Dropped %d buildings inside water polygons", int(wet.sum()))
    return buildings.loc[~wet], int(wet.sum())


def in_study_area(buildings: gpd.GeoDataFrame, study_area: gpd.GeoDataFrame) -> pd.Series:
    """Whether each building's representative point lies in the study area."""
    area = study_area.union_all()
    shapely.prepare(area)
    points = np.asarray(occupancy.representative_points(buildings).array, dtype=object)
    return pd.Series(shapely.intersects(area, points), index=buildings.index)


def column_occupancy(
    buildings: gpd.GeoDataFrame, occ: OccupancyConfig
) -> tuple[gpd.GeoDataFrame, int]:
    """Occupancy columns read from an existing column (spec 6.1).

    Returns the buildings with ``footprint_area_m2``, ``hh_per_building``, and
    ``p_residential`` added, and the number of missing values set to 0.
    ``natseg.occupancy`` is not used.
    """
    column = occ.column
    assert column is not None  # config validation requires it for source: column
    if column not in buildings.columns:
        raise InputError(f"occupancy.column {column!r} is not a column of the buildings layer")
    values = pd.to_numeric(buildings[column], errors="coerce").astype(np.float64)
    missing = values.isna()
    n_missing = int(missing.sum())
    if n_missing and occ.column_missing == "error":
        raise InputError(
            f"{n_missing} buildings have no numeric value in column {column!r}; "
            "set occupancy.column_missing: zero to treat them as 0"
        )
    values = values.fillna(0.0)
    if occ.column_units == "people":
        # Config validation guarantees a single number here.
        pph = occ.persons_per_household
        assert pph is not None and not isinstance(pph, dict)
        values = values / pph
    out = buildings.copy()
    out["footprint_area_m2"] = out.geometry.area  # spec 4.1, every source alike
    out["hh_per_building"] = values
    # External values are assumed to already reflect non-residential use.
    out["p_residential"] = np.where(values > 0, 1.0, 0.0)
    return out, n_missing


def contributions(
    buildings: pd.DataFrame, measure: Literal["households", "buildings"]
) -> npt.NDArray[np.float64]:
    """Each building's share of its block's size (spec 6.2): p_i * y_i, or p_i
    under ``measure: buildings``. In compound mode the compound's values sit on
    its largest building and the others contribute 0 (spec 6.6).

    The one place this rule lives; block sizes, splitting, and the
    large-structures flag all use it.
    """
    p = buildings["p_residential"].to_numpy(dtype=np.float64)
    if measure == "households":
        return np.asarray(p * buildings["hh_per_building"].to_numpy(dtype=np.float64))
    return p


def attach_occupancy(
    buildings: gpd.GeoDataFrame,
    blocks: gpd.GeoDataFrame,
    measure: Literal["households", "buildings"],
) -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame]:
    """Assign each building to one block and sum block sizes (spec 5.3).

    A building goes to the block containing its representative point; a point
    exactly on a shared border matches both blocks and goes to the lower
    ``block_id``, so it is counted once. Buildings get ``block_id`` (null if in
    no block); blocks get ``size_est``, the sum of ``p_residential *
    hh_per_building`` (households) or of ``p_residential`` (buildings).
    """
    points = occupancy.representative_points(buildings)
    pt, blk = blocks.sindex.query(points, predicate="intersects")
    block_ids = blocks["block_id"].to_numpy()
    lowest = pd.Series(block_ids[blk]).groupby(pt).min()
    block_id = pd.Series(pd.NA, index=buildings.index, dtype="Int64")
    block_id.iloc[lowest.index.to_numpy()] = lowest.to_numpy()
    n_unassigned = int(block_id.isna().sum())
    if n_unassigned:
        logger.info("%d buildings are in no block", n_unassigned)

    size = (
        pd.Series(contributions(buildings, measure), index=buildings.index).groupby(block_id).sum()
    )

    out_buildings = buildings.copy()
    out_buildings["block_id"] = block_id
    out_blocks = blocks.copy()
    out_blocks["size_est"] = out_blocks["block_id"].map(size).fillna(0.0).astype(np.float64)
    return out_buildings, out_blocks
