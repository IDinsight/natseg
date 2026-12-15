"""Orchestrates the pipeline stages (spec Section 5).

M1 runs the stages up to atomic blocks (read inputs, choose the CRS, prepare
features, build blocks). The remaining stages are added in M2 to M5.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import geopandas as gpd
import pyproj

from natseg.blocks import Blocks, build_blocks, prepare_units
from natseg.config import NatsegConfig
from natseg.crs import select_crs, to_crs
from natseg.features import PreparedFeatures, prepare_features
from natseg.io import InputError, read_layer

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class BlocksResult:
    """Everything produced up to the block stage, all in ``crs``."""

    crs: pyproj.CRS
    study_area: gpd.GeoDataFrame
    units: gpd.GeoDataFrame
    features: PreparedFeatures
    blocks: Blocks


def load_features(cfg: NatsegConfig) -> gpd.GeoDataFrame:
    """Read the boundary features layer from its local file.

    With ``source: osm`` the path may be a pre-downloaded extract; fetching
    from OSM is not available yet.
    """
    path = cfg.inputs.features.path
    if path is None:
        raise InputError(
            "fetching OSM data is not implemented yet; set inputs.features.path to a local file"
        )
    return read_layer(path)


def run_blocks(cfg: NatsegConfig) -> BlocksResult:
    """Run the pipeline from inputs to atomic blocks."""
    study_area = read_layer(cfg.inputs.study_area)
    units_path = cfg.inputs.constraint_units
    constraint_units = None if units_path is None else read_layer(units_path)
    features = load_features(cfg)

    crs = select_crs(study_area, cfg.run.crs)
    logger.info("Working CRS: %s", crs.to_string())
    study_area = to_crs(study_area, crs, name="study area")
    if constraint_units is not None:
        constraint_units = to_crs(constraint_units, crs, name="constraint units")
    features = to_crs(features, crs, name="features")

    units = prepare_units(study_area, constraint_units, cfg.inputs.constraint_id_field)
    prepared = prepare_features(features, study_area, cfg.boundaries)
    blocks = build_blocks(units, prepared.lines, cfg.boundaries)
    return BlocksResult(
        crs=crs, study_area=study_area, units=units, features=prepared, blocks=blocks
    )
