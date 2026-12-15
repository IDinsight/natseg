"""Orchestrates the pipeline stages (spec Section 5). File access lives here.

M1 runs the stages up to atomic blocks (read inputs, choose the CRS, prepare
features, build blocks). M2 adds the occupancy step on its own
(``run_occupancy``, for ``natseg occupancy``). M3 adds :func:`run`, the full
pipeline up to PSUs: blocks, occupancy attached to blocks, then empty-block
handling and greedy merging (``natseg.merge``). M4 adds splitting oversized
blocks (stage 4, ``natseg.split``) and the two flags it produces
(``natseg.attributes``), run on in-memory inputs by :func:`build_psus`. M5
adds stage 6, the full PSU attribute table (``attributes.describe_psus``),
and stage 7: :class:`Result` carries the run summary and manifest, and
``Result.write()`` writes every output file (spec 5.8).
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import geopandas as gpd
import pandas as pd
import pyproj

from natseg import attach, attributes, merge, occupancy, split
from natseg.blocks import Blocks, build_blocks, prepare_units
from natseg.config import NatsegConfig
from natseg.crs import select_crs, to_crs
from natseg.features import PreparedFeatures, drop_invisible, prepare_features, water_polygons
from natseg.io import (
    ATTRIBUTES_CSV,
    MANIFEST_JSON,
    OUTPUT_GPKG,
    SUMMARY_MD,
    InputError,
    build_manifest,
    read_layer,
    write_csv,
    write_layers,
)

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


def _study_area(cfg: NatsegConfig) -> tuple[pyproj.CRS, gpd.GeoDataFrame]:
    """Read the study area, choose the working CRS, and reproject to it."""
    study_area = read_layer(cfg.inputs.study_area)
    crs = select_crs(study_area, cfg.run.crs)
    logger.info("Working CRS: %s", crs.to_string())
    return crs, to_crs(study_area, crs, name="study area")


def run_blocks(cfg: NatsegConfig) -> BlocksResult:
    """Run the pipeline from inputs to atomic blocks."""
    crs, study_area = _study_area(cfg)
    units_path = cfg.inputs.constraint_units
    constraint_units = None if units_path is None else read_layer(units_path)
    features = load_features(cfg)

    if constraint_units is not None:
        constraint_units = to_crs(constraint_units, crs, name="constraint units")
    features = to_crs(features, crs, name="features")

    units = prepare_units(study_area, constraint_units, cfg.inputs.constraint_id_field)
    prepared = prepare_features(features, study_area, cfg.boundaries)
    blocks = build_blocks(units, prepared.lines, cfg.boundaries)
    return BlocksResult(
        crs=crs, study_area=study_area, units=units, features=prepared, blocks=blocks
    )


def boundaries_layer(blocks_run: BlocksResult) -> gpd.GeoDataFrame:
    """The ``boundaries`` output layer, shared by ``natseg blocks`` and ``natseg run``.

    Every classified line, including the classes held back for splitting,
    clipped back to the study area (the prepared lines extend past it by the
    clip buffer). Artificial borders are not lines here; they show as block
    and PSU outlines and in ``perim_by_class`` (decision M5-8).
    """
    return blocks_run.features.lines.clip(blocks_run.study_area.union_all())


# --------------------------------------------------------------------------
# Occupancy (M2)
# --------------------------------------------------------------------------


def load_buildings(
    cfg: NatsegConfig,
    bounds: tuple[float, float, float, float],
    bounds_crs: pyproj.CRS,
) -> gpd.GeoDataFrame:
    """Read the buildings intersecting ``bounds`` from the local buildings file.

    Any source may point at a local file; downloading Google, Microsoft,
    Overture, or Ecopia footprints is not available yet.
    """
    b = cfg.inputs.buildings
    if b.path is None:
        raise InputError(
            f"fetching {b.source} buildings is not implemented yet; "
            "set inputs.buildings.path to a local file"
        )
    return read_layer(b.path, bounds, bounds_crs)


@dataclass(frozen=True)
class OccupancySummary:
    """Numbers for ``run_summary.md``, also printed by ``natseg occupancy``.

    Fields that are None did not apply to the run (no population raster, no
    residential raster). Shares and counts cover the buildings kept in the
    study area (compounds in compound mode, for the population numbers).
    """

    n_buildings_loaded: int
    n_dropped_in_water: int
    n_outside_study_area: int
    n_buildings: int
    n_column_missing: int = 0
    population_total: float | None = None
    population_unallocated_share: float | None = None
    zero_population_share: float | None = None
    n_population_nodata: int | None = None
    n_residential_nodata: int | None = None


@dataclass(frozen=True)
class OccupancyRun:
    """Output of :func:`run_occupancy`, all in ``crs``."""

    crs: pyproj.CRS
    study_area: gpd.GeoDataFrame
    buildings: gpd.GeoDataFrame
    summary: OccupancySummary


def run_occupancy(cfg: NatsegConfig) -> OccupancyRun:
    """Load buildings and add their occupancy columns (spec Section 6)."""
    crs, study_area = _study_area(cfg)
    features = to_crs(load_features(cfg), crs, name="features")
    water = water_polygons(drop_invisible(features))
    occ = cfg.occupancy

    # Filters, model, and settlement layer exist only for the estimate source:
    # column mode must not need (or open) a raster or settlement layer (spec 6.1).
    filters: list[occupancy.ResidentialFilter] = []
    model: occupancy.HouseholdsPerBuildingModel | None = None
    settlement: gpd.GeoDataFrame | Literal["density"] | None = None
    if occ.source == "estimate":
        known_sites = None
        if "known_sites" in occ.filters and cfg.inputs.known_sites is not None:
            known_sites = to_crs(read_layer(cfg.inputs.known_sites), crs, name="known sites")
        st = occ.households_per_building.settlement_types
        if isinstance(st, Path):
            settlement = to_crs(read_layer(st), crs, name="settlement types")
        else:
            settlement = st
        filters = attach.residential_filters(cfg, known_sites)
        model = attach.households_model(cfg, study_area)

    # The raster model needs every building in the whole cells touching the
    # study area, not just those inside it (spec 6.5).
    if isinstance(model, occupancy.PopulationRasterHouseholds):
        bounds, bounds_crs = model.cell_bounds()
    else:
        minx, miny, maxx, maxy = study_area.total_bounds
        bounds, bounds_crs = (float(minx), float(miny), float(maxx), float(maxy)), crs
    buildings = to_crs(load_buildings(cfg, bounds, bounds_crs), crs, name="buildings")
    buildings = buildings.reset_index(drop=True)
    n_loaded = len(buildings)
    buildings, n_water = attach.drop_in_water(buildings, water)

    n_column_missing = 0
    if occ.source == "estimate":
        buildings = occupancy.estimate_occupancy(
            buildings,
            filters=filters,
            model=model,
            settlement_types=settlement,
            compound_distance_m=(occ.compound_distance_m if occ.count_unit == "compound" else None),
        )
    else:
        buildings, n_column_missing = attach.column_occupancy(buildings, occ)

    # Only now: buildings outside the study area shared their cells' population.
    kept = buildings.loc[attach.in_study_area(buildings, study_area).to_numpy()]
    summary = _summary(
        kept,
        n_loaded=n_loaded,
        n_water=n_water,
        n_outside=len(buildings) - len(kept),
        n_column_missing=n_column_missing,
        model=model,
        filters=filters,
    )
    logger.info("Occupancy summary: %s", summary)
    return OccupancyRun(crs=crs, study_area=study_area, buildings=kept, summary=summary)


def _summary(
    kept: gpd.GeoDataFrame,
    *,
    n_loaded: int,
    n_water: int,
    n_outside: int,
    n_column_missing: int,
    model: occupancy.HouseholdsPerBuildingModel | None,
    filters: list[occupancy.ResidentialFilter],
) -> OccupancySummary:
    def _kept(series: pd.Series) -> pd.Series:
        return series[series.index.isin(kept.index)]

    population_total: float | None = None
    unallocated_share: float | None = None
    zero_share: float | None = None
    n_population_nodata: int | None = None
    if isinstance(model, occupancy.PopulationRasterHouseholds) and model.report is not None:
        r = model.report
        zero = _kept(r.zero_population)
        population_total = r.population_total
        unallocated_share = (
            r.population_unallocated / r.population_total if r.population_total else 0.0
        )
        zero_share = float(zero.mean()) if len(zero) else 0.0
        n_population_nodata = int(_kept(r.nodata).sum())
    raster_filters = [f for f in filters if isinstance(f, occupancy.RasterFilter)]
    n_res_nodata = (
        sum(int(_kept(f.nodata).sum()) for f in raster_filters if f.nodata is not None)
        if raster_filters
        else None
    )
    return OccupancySummary(
        n_buildings_loaded=n_loaded,
        n_dropped_in_water=n_water,
        n_outside_study_area=n_outside,
        n_buildings=len(kept),
        n_column_missing=n_column_missing,
        population_total=population_total,
        population_unallocated_share=unallocated_share,
        zero_population_share=zero_share,
        n_population_nodata=n_population_nodata,
        n_residential_nodata=n_res_nodata,
    )


# --------------------------------------------------------------------------
# Full run (M3 to M5)
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Psus:
    """Output of :func:`build_psus`, all in the blocks' CRS."""

    blocks: gpd.GeoDataFrame  # split blocks + size_est, psu_id, excluded_id
    borders: gpd.GeoDataFrame  # border records after splitting
    buildings: gpd.GeoDataFrame  # + block_id (after splitting)
    psus: gpd.GeoDataFrame  # attributes.PSU_ATTRIBUTE_COLUMNS + geometry
    excluded: gpd.GeoDataFrame


def build_psus(
    units: gpd.GeoDataFrame,
    blocks: gpd.GeoDataFrame,
    borders: gpd.GeoDataFrame,
    lines: gpd.GeoDataFrame,
    buildings: gpd.GeoDataFrame,
    cfg: NatsegConfig,
    known_sites: gpd.GeoDataFrame | None = None,
) -> Psus:
    """Stages 3 to 6 on in-memory inputs (no file access).

    ``blocks`` and ``borders`` are M1's, ``lines`` the prepared feature lines
    of every class, ``buildings`` carry their occupancy columns, and
    ``known_sites`` (in the same CRS, or None) sets ``flag_institution``.
    """
    measure = cfg.target.measure
    assigned, sized = attach.attach_occupancy(buildings, blocks, measure)
    cut = split.split_oversized(sized, borders, assigned, lines, units, cfg)
    # Re-assign buildings to the split blocks with the M2 rule (see
    # split.split_oversized), which also sets the final block sizes.
    assigned, sized = attach.attach_occupancy(buildings, cut.blocks, measure)
    merged = merge.merge_blocks(sized, cut.borders, units, cfg)
    psus = attributes.describe_psus(
        merged.psus, merged.blocks, cut.borders, assigned, units, known_sites, cfg
    )
    return Psus(
        blocks=merged.blocks,
        borders=cut.borders,
        buildings=assigned,
        psus=psus,
        excluded=merged.excluded,
    )


@dataclass(frozen=True)
class Result:
    """Output of :func:`run` (spec 9), all in ``crs``."""

    config: NatsegConfig
    crs: pyproj.CRS
    units: gpd.GeoDataFrame
    blocks: gpd.GeoDataFrame  # split blocks + size_est, psu_id, excluded_id
    borders: gpd.GeoDataFrame  # border records after splitting
    buildings: gpd.GeoDataFrame  # + block_id (after splitting)
    psus: gpd.GeoDataFrame  # attributes.PSU_ATTRIBUTE_COLUMNS + geometry
    excluded: gpd.GeoDataFrame
    occupancy: OccupancySummary
    boundaries: gpd.GeoDataFrame  # classified feature lines, clipped to the study area
    summary: str  # text of run_summary.md
    manifest: dict[str, Any]  # content of run_manifest.json

    def _buildings_layer(self) -> gpd.GeoDataFrame:
        """Every kept building with its columns plus ``psu_id`` (NA if excluded or in no block)."""
        psu_of = pd.Series(
            self.blocks["psu_id"].astype("string").to_numpy(),
            index=self.blocks["block_id"].astype("int64").to_numpy(),
        )
        out = self.buildings.copy()
        out["psu_id"] = out["block_id"].map(psu_of).astype("string")
        return out

    def write(self) -> list[Path]:
        """Write the outputs to run.output_dir (stage 7, spec 5.8); return their paths.

        ``natseg_output.gpkg`` (layers psus, blocks, boundaries, excluded when
        anything is excluded, buildings when ``outputs.write_buildings_layer``;
        any existing file is replaced), ``psu_attributes.csv``,
        ``run_summary.md``, and ``run_manifest.json``. Only serializes what
        :func:`run` built, so writing twice gives the same files.
        """
        out_dir = self.config.run.output_dir
        out_dir.mkdir(parents=True, exist_ok=True)
        gpkg = out_dir / OUTPUT_GPKG
        layers = {"psus": self.psus, "blocks": self.blocks, "boundaries": self.boundaries}
        if len(self.excluded):
            layers["excluded"] = self.excluded
        if self.config.outputs.write_buildings_layer:
            layers["buildings"] = self._buildings_layer()
        write_layers(gpkg, layers)

        csv = out_dir / ATTRIBUTES_CSV
        write_csv(self.psus, csv)
        summary = out_dir / SUMMARY_MD
        summary.write_text(self.summary, encoding="utf-8", newline="\n")
        manifest = out_dir / MANIFEST_JSON
        manifest.write_text(
            json.dumps(self.manifest, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
            newline="\n",
        )
        return [gpkg, csv, summary, manifest]


def _now() -> str:
    """UTC time to the second, ISO 8601 (manifest timestamps)."""
    return datetime.now(UTC).isoformat(timespec="seconds")


def run(cfg: NatsegConfig) -> Result:
    """Run the whole pipeline (stages 1 to 6) and build the summary and manifest.

    The study area and features are read twice (once for blocks, once for
    occupancy), and known sites twice when the filter uses them. That costs
    little and keeps the M1 and M2 steps unchanged.
    """
    started_at = _now()
    blocks_run = run_blocks(cfg)
    occ = run_occupancy(cfg)
    known_sites = None
    if cfg.inputs.known_sites is not None:
        known_sites = to_crs(read_layer(cfg.inputs.known_sites), blocks_run.crs, name="known sites")
    out = build_psus(
        blocks_run.units,
        blocks_run.blocks.blocks,
        blocks_run.blocks.borders,
        blocks_run.features.lines,
        occ.buildings,
        cfg,
        known_sites=known_sites,
    )
    summary = attributes.run_summary(
        cfg, blocks_run.units, out.psus, out.blocks, out.buildings, out.excluded, occ.summary
    )
    manifest = build_manifest(cfg, blocks_run.crs, started_at, _now())
    return Result(
        config=cfg,
        crs=blocks_run.crs,
        units=blocks_run.units,
        blocks=out.blocks,
        borders=out.borders,
        buildings=out.buildings,
        psus=out.psus,
        excluded=out.excluded,
        occupancy=occ.summary,
        boundaries=boundaries_layer(blocks_run),
        summary=summary,
        manifest=manifest,
    )
