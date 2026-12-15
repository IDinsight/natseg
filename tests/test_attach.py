"""Stage 3, attach occupancy (spec 5.1, 5.3, 6.1), run on fixture 6."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
import pyproj
import pytest
import yaml
from fixtures import CRS, X0, Y0, Population, polygons, write_fixture, write_raster
from fixtures import mixed_footprints as mf
from rasterio.transform import from_origin
from shapely import Point, box

import natseg.occupancy
from natseg import attach
from natseg.config import NatsegConfig, load_config
from natseg.io import InputError, read_layer
from natseg.pipeline import run_blocks, run_occupancy

BASE: dict[str, Any] = {
    "run": {"name": "t", "output_dir": "out"},
    "inputs": {"study_area": "study_area.gpkg"},
}


def config(**occupancy: Any) -> NatsegConfig:
    return NatsegConfig.model_validate({**BASE, "occupancy": occupancy})


def fixture_config(tmp_path: Path, edit: dict[str, Any] | None = None) -> NatsegConfig:
    """Fixture 6's config, with ``edit`` merged one level deep into its sections."""
    path = write_fixture("mixed_footprints", tmp_path)
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    for section, values in (edit or {}).items():
        data.setdefault(section, {}).update(values)
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    return load_config(path)


def by_name(gdf: gpd.GeoDataFrame, name: str) -> pd.Series:
    rows = gdf.loc[gdf["name"] == name]
    assert len(rows) == 1
    row: pd.Series = rows.iloc[0]
    return row


# --------------------------------------------------------------------------
# column source (spec 6.1)
# --------------------------------------------------------------------------


def column_buildings(values: list[float]) -> gpd.GeoDataFrame:
    geoms = [box(20 * i, 0, 20 * i + 10, 10) for i in range(len(values))]
    return polygons(geoms, hh=values)


def test_column_values_reproduced() -> None:
    b = column_buildings([2.0, 0.0, -1.0, 0.5])
    out, n_missing = attach.column_occupancy(b, config(source="column", column="hh").occupancy)
    assert n_missing == 0
    assert out["hh_per_building"].tolist() == [2.0, 0.0, -1.0, 0.5]
    assert out["p_residential"].tolist() == [1.0, 0.0, 0.0, 1.0]
    assert out["footprint_area_m2"].tolist() == [100.0] * 4


def test_column_missing_values() -> None:
    b = column_buildings([2.0, np.nan, np.nan])
    with pytest.raises(InputError, match="2 buildings"):
        attach.column_occupancy(b, config(source="column", column="hh").occupancy)
    occ = config(source="column", column="hh", column_missing="zero").occupancy
    out, n_missing = attach.column_occupancy(b, occ)
    assert n_missing == 2
    assert out["hh_per_building"].tolist() == [2.0, 0.0, 0.0]
    assert out["p_residential"].tolist() == [1.0, 0.0, 0.0]


def test_column_people() -> None:
    occ = config(
        source="column", column="hh", column_units="people", persons_per_household=5
    ).occupancy
    out, _ = attach.column_occupancy(column_buildings([10.0, 2.5]), occ)
    assert out["hh_per_building"].tolist() == [2.0, 0.5]


def test_column_not_in_layer() -> None:
    occ = config(source="column", column="nope").occupancy
    with pytest.raises(InputError, match="'nope'"):
        attach.column_occupancy(column_buildings([1.0]), occ)


def test_column_source_does_not_run_occupancy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("natseg.occupancy must not run with source: column")

    monkeypatch.setattr(natseg.occupancy, "estimate_occupancy", fail)
    # No population raster under the default model and measure: column mode needs none.
    cfg = fixture_config(
        tmp_path,
        {
            "inputs": {"population_raster": None},
            "occupancy": {"source": "column", "column": "hh_external"},
        },
    )
    assert cfg.occupancy.households_per_building.model == "population_raster"
    assert cfg.target.measure == "households"
    result = run_occupancy(cfg)
    expected = {n: hh for n, (_, _, hh) in mf.BUILDINGS.items() if n not in {"pond", "edge_out"}}
    got = dict(zip(result.buildings["name"], result.buildings["hh_per_building"], strict=True))
    assert got == expected
    assert result.summary.population_total is None


# --------------------------------------------------------------------------
# config translation
# --------------------------------------------------------------------------


def test_residential_filters_order_and_parameters(tmp_path: Path) -> None:
    raster = tmp_path / "share.tif"
    cfg = NatsegConfig.model_validate(
        {
            **BASE,
            "inputs": {"study_area": "s.gpkg", "residential_raster": str(raster)},
            "occupancy": {
                "persons_per_household": 5,
                "filters": ["raster", "area", "keep_all", "known_sites", "confidence"],
                "min_building_area_m2": 20,
                "max_residential_area_m2": 500,
                "min_confidence": 0.8,
            },
        }
    )
    sites = polygons([Point(0, 0)])
    filters = attach.residential_filters(cfg, sites)
    assert [type(f).__name__ for f in filters] == [
        "RasterFilter",
        "AreaFilter",
        "KeepAllFilter",
        "KnownSitesFilter",
        "ConfidenceFilter",
    ]
    assert filters[0].raster == raster  # type: ignore[attr-defined]
    assert filters[1] == natseg.occupancy.AreaFilter(20, 500)
    assert filters[4] == natseg.occupancy.ConfidenceFilter(0.8)


def test_residential_filters_skip_missing_inputs(caplog: pytest.LogCaptureFixture) -> None:
    cfg = config(persons_per_household=5, filters=["known_sites", "raster", "area"])
    with caplog.at_level(logging.WARNING):
        filters = attach.residential_filters(cfg, None)
    assert [type(f).__name__ for f in filters] == ["AreaFilter"]
    assert "known_sites" in caplog.text
    assert "residential_raster" in caplog.text


def test_households_model() -> None:
    sa = polygons([mf.STUDY_AREA])
    measure_buildings = NatsegConfig.model_validate({**BASE, "target": {"measure": "buildings"}})
    assert attach.households_model(measure_buildings, sa) is None
    with pytest.raises(InputError, match="WorldPop is not implemented yet"):
        attach.households_model(config(persons_per_household=5), sa)
    bins = attach.households_model(
        config(
            households_per_building={
                "model": "area_bins",
                "area_bins_m2": [0, 50],
                "per_bin": [0.5, 1],
            }
        ),
        sa,
    )
    assert bins == natseg.occupancy.AreaBinHouseholds([0, 50], [0.5, 1])
    const = attach.households_model(config(households_per_building={"model": "constant"}), sa)
    assert const == natseg.occupancy.ConstantHouseholds(1.5)


# --------------------------------------------------------------------------
# water, study area, whole cells (spec 5.1, 6.5)
# --------------------------------------------------------------------------


def test_drop_in_water() -> None:
    water = polygons([mf.POND])
    kept, n = attach.drop_in_water(mf.buildings(), water)
    assert n == 1
    assert "pond" not in set(kept["name"])
    assert len(kept) == len(mf.BUILDINGS) - 1
    same, none = attach.drop_in_water(mf.buildings(), water.iloc[:0])
    assert none == 0
    assert len(same) == len(mf.BUILDINGS)


def test_water_drop_keeps_cell_population(tmp_path: Path) -> None:
    layer = tmp_path / "settlement.gpkg"
    mf.settlement_layer().to_file(layer, engine="pyogrio")
    persons = {"urban": 4.0, "rural": 6.0}
    cfg = fixture_config(
        tmp_path,
        {
            "occupancy": {
                "persons_per_household": persons,
                "households_per_building": {"settlement_types": str(layer)},
            }
        },
    )
    b = run_occupancy(cfg).buildings
    urban, rural = by_name(b, "urban"), by_name(b, "rural")
    assert urban["settlement_type"] == "urban"
    assert rural["settlement_type"] == "rural"
    # The mixed cell's 100 people go to the two remaining buildings, not the pond one.
    assert urban["hh_per_building"] == pytest.approx(10.0)
    assert rural["hh_per_building"] == pytest.approx(10.0)
    people = 4 * urban["hh_per_building"] + 6 * rural["hh_per_building"]
    assert people == pytest.approx(100.0)


def test_run_occupancy_fixture(tmp_path: Path) -> None:
    result = run_occupancy(fixture_config(tmp_path))
    b = result.buildings
    names = set(b["name"])
    assert "edge_out" not in names
    assert "pond" not in names
    # Whole-cell share: the edge building did not get the whole cell.
    assert by_name(b, "edge_in")["hh_per_building"] == pytest.approx(50 / 5 * 100 / 250)
    s = result.summary
    assert (s.n_buildings_loaded, s.n_dropped_in_water, s.n_outside_study_area) == (20, 1, 1)
    assert s.n_buildings == len(b) == 18
    assert s.population_total == pytest.approx(mf.POPULATION_TOTAL)
    assert s.population_unallocated_share == pytest.approx(
        mf.POPULATION_UNALLOCATED / mf.POPULATION_TOTAL
    )
    assert s.zero_population_share == pytest.approx(2 / 18)
    assert s.n_population_nodata == 1
    assert s.n_residential_nodata is None
    assert s.n_column_missing == 0


def test_run_occupancy_all_estimate_inputs(tmp_path: Path) -> None:
    # Known sites, a residential raster, a settlement layer, and compound mode together.
    sites = tmp_path / "sites.gpkg"
    polygons([Point(115, 120)]).to_file(sites, engine="pyogrio")  # inside a400
    share = np.full((5, 5), 0.5)
    share[1, 3] = -1.0  # nodata under the compounds
    residential = write_raster(
        tmp_path / "share.tif",
        Population(share, from_origin(X0 - 50, Y0 + 350, 100, 100), CRS, -1.0),
    )
    cfg = fixture_config(
        tmp_path,
        {
            "inputs": {"known_sites": str(sites), "residential_raster": str(residential)},
            "occupancy": {
                "filters": ["area", "known_sites", "raster"],
                "count_unit": "compound",
                "households_per_building": {"settlement_types": "density"},
            },
        },
    )
    result = run_occupancy(cfg)
    b = result.buildings
    assert by_name(b, "a400")["p_residential"] == 0.0
    assert by_name(b, "a150")["p_residential"] == 0.5
    assert by_name(b, "c1")["p_residential"] == 1.0  # nodata keeps p
    assert by_name(b, "c1")["compound_id"] == by_name(b, "c3")["compound_id"]
    assert set(b["settlement_type"]) == {"rural"}
    assert result.summary.n_residential_nodata == 4


def test_load_buildings_needs_a_path(tmp_path: Path) -> None:
    cfg = fixture_config(tmp_path, {"inputs": {"buildings": {"source": "google"}}})
    with pytest.raises(InputError, match="fetching google buildings is not implemented yet"):
        run_occupancy(cfg)


# --------------------------------------------------------------------------
# block aggregation (spec 5.3)
# --------------------------------------------------------------------------


def test_attach_occupancy_counts_each_building_once(tmp_path: Path) -> None:
    cfg = fixture_config(tmp_path)
    blocks = run_blocks(cfg).blocks.blocks
    b = run_occupancy(cfg).buildings
    out_b, out_blocks = attach.attach_occupancy(b, blocks, "households")

    road = by_name(out_b, "road")
    # Its representative point lies on the border of the two northern blocks.
    pt = natseg.occupancy.representative_points(b.loc[b["name"] == "road"]).iloc[0]
    touching = blocks.loc[blocks.intersects(pt), "block_id"]
    assert len(touching) == 2
    assert road["block_id"] == touching.min()
    assert out_b["block_id"].notna().all()

    total = float((b["p_residential"] * b["hh_per_building"]).sum())
    assert out_blocks["size_est"].sum() == pytest.approx(total)

    def size_at(x: float, y: float) -> float:
        hit = out_blocks.loc[out_blocks.contains(Point(X0 + x, Y0 + y)), "size_est"]
        assert len(hit) == 1
        return float(hit.iloc[0])

    assert size_at(300, 75) == 0.0  # SE block, connected
    assert size_at(360, 260) == 0.0  # corner block, cut off by the barrier
    assert size_at(75, 215) == 0.0  # the pond

    _, counted = attach.attach_occupancy(b, blocks, "buildings")
    assert counted["size_est"].sum() == pytest.approx(b["p_residential"].sum())


def test_attach_occupancy_building_outside_blocks() -> None:
    blocks = polygons([box(0, 0, 100, 100)], block_id=[7])
    b = polygons([box(10, 10, 20, 20), box(500, 500, 510, 510)], p_residential=[1.0, 1.0])
    b["hh_per_building"] = [2.0, 3.0]
    out_b, out_blocks = attach.attach_occupancy(b, blocks, "households")
    assert out_b["block_id"].tolist() == [7, pd.NA]
    assert out_blocks["size_est"].tolist() == [2.0]


# --------------------------------------------------------------------------
# read_layer bounds
# --------------------------------------------------------------------------


@pytest.mark.parametrize("suffix", [".gpkg", ".parquet"])
def test_read_layer_bounds(tmp_path: Path, suffix: str) -> None:
    gdf = polygons([box(0, 0, 10, 10), box(500, 500, 510, 510)], n=[1, 2])
    path = tmp_path / f"layer{suffix}"
    if suffix == ".parquet":
        gdf.to_parquet(path)
    else:
        gdf.to_file(path, engine="pyogrio")
    assert len(read_layer(path)) == 2
    local = (X0 - 5, Y0 - 5, X0 + 50, Y0 + 50)
    assert read_layer(path, local)["n"].tolist() == [1]
    # The same bounds given in EPSG:4326 are transformed to the layer's CRS.
    to_4326 = pyproj.Transformer.from_crs(CRS, 4326, always_xy=True)
    bounds_4326 = to_4326.transform_bounds(*local)
    got = read_layer(path, bounds_4326, pyproj.CRS.from_epsg(4326))
    assert got["n"].tolist() == [1]


def test_read_layer_bounds_needs_crs(tmp_path: Path) -> None:
    path = tmp_path / "nocrs.gpkg"
    gpd.GeoDataFrame(geometry=[box(0, 0, 1, 1)]).to_file(path, engine="pyogrio")
    with pytest.raises(InputError, match="no CRS"):
        read_layer(path, (0, 0, 1, 1), pyproj.CRS.from_epsg(4326))
