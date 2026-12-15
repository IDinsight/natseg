"""natseg.occupancy: isolation, filters, households models, settlement types, compounds.

These tests import only ``natseg.occupancy`` and the fixtures: the module
must work on its own (spec Section 6.1).
"""

from __future__ import annotations

import ast
import logging
import math
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import rasterio
from fixtures import CRS, X0, Y0, Population, polygons, write_raster
from fixtures import mixed_footprints as mf
from rasterio.transform import from_bounds, from_origin
from shapely import Point, box

import natseg
from natseg.occupancy import (
    AreaBinHouseholds,
    AreaFilter,
    ConfidenceFilter,
    ConstantHouseholds,
    KeepAllFilter,
    KnownSitesFilter,
    OccupancyInputError,
    PopulationRasterHouseholds,
    RasterFilter,
    ResidentialFilter,
    cluster_compounds,
    density_settlement_types,
    estimate_occupancy,
    layer_settlement_types,
    representative_points,
)

OCCUPANCY_DIR = Path(natseg.__file__).parent / "occupancy"
DEFAULT_EDGES = [12.0, 40.0, 100.0, 250.0]
DEFAULT_PER_BIN = [0.25, 0.75, 1.0, 2.0]


# --------------------------------------------------------------------------
# isolation (spec 6.1)
# --------------------------------------------------------------------------


def _natseg_imports(path: Path) -> list[str]:
    """Modules outside natseg.occupancy imported by one source file."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    bad: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            if node.level > 0:
                # Relative imports: `from . import x` stays inside the
                # subpackage; `from .. import x` (level 2+) leaves it.
                names = [] if node.level == 1 else [f"natseg.{node.module or ''}"]
            else:
                names = [node.module or ""]
        else:
            continue
        bad += [
            n
            for n in names
            if (n == "natseg" or n.startswith("natseg."))
            and not (n == "natseg.occupancy" or n.startswith("natseg.occupancy."))
        ]
    return bad


def test_occupancy_imports_nothing_else_from_natseg() -> None:
    files = sorted(OCCUPANCY_DIR.rglob("*.py"))
    assert files, "natseg.occupancy has no source files"
    offenders = {str(f.relative_to(OCCUPANCY_DIR)): _natseg_imports(f) for f in files}
    assert {k: v for k, v in offenders.items() if v} == {}


def test_import_checker_catches_violations(tmp_path: Path) -> None:
    # Guard against the checker silently passing everything.
    f = tmp_path / "x.py"
    f.write_text(
        "import natseg.config\n"
        "from natseg import graph\n"
        "from .. import blocks\n"
        "from . import filters\n"
        "from natseg.occupancy import estimate\n",
        encoding="utf-8",
    )
    assert _natseg_imports(f) == ["natseg.config", "natseg", "natseg."]


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------


def frame(geoms: list[Any], **cols: Any) -> gpd.GeoDataFrame:
    """Local-coordinate geometries shifted into the fixture's UTM position."""
    return polygons(geoms, **cols)


def with_area(gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    out = gdf.copy()
    out["footprint_area_m2"] = out.geometry.area
    return out


def squares(areas: list[float], spacing: float = 100.0) -> gpd.GeoDataFrame:
    """Square buildings of the given areas, far apart, as model input."""
    geoms = [
        box(i * spacing, 0, i * spacing + math.sqrt(a), math.sqrt(a)) for i, a in enumerate(areas)
    ]
    gdf = with_area(frame(geoms))
    gdf["footprint_area_m2"] = areas  # exact, free of sqrt round-off
    gdf["settlement_type"] = "all"
    gdf["p_residential"] = 1.0
    return gdf


def fixture_raster(tmp_path: Path) -> Path:
    return write_raster(tmp_path / "population.tif", mf.population())


def study_area() -> gpd.GeoSeries:
    return polygons([mf.STUDY_AREA]).geometry


def by_name(gdf: gpd.GeoDataFrame, name: str) -> pd.Series:
    rows = gdf.loc[gdf["name"] == name]
    assert len(rows) == 1
    row: pd.Series = rows.iloc[0]
    return row


def local_cells(gdf: gpd.GeoDataFrame) -> pd.Series:
    """Fixture raster cell (row, col) of each building, computed independently."""
    pts = representative_points(gdf)
    col = np.floor((pts.x.to_numpy() - X0 - mf.ORIGIN_X) / mf.CELL).astype(int)
    row = np.floor((Y0 + mf.TOP_Y - pts.y.to_numpy()) / mf.CELL).astype(int)
    return pd.Series(list(zip(row.tolist(), col.tolist(), strict=True)), index=gdf.index)


# --------------------------------------------------------------------------
# filters (spec 6.4)
# --------------------------------------------------------------------------


def test_area_filter() -> None:
    b = squares([11.9, 12.0, 500.0])
    assert AreaFilter().residential_probability(b).tolist() == [0.0, 1.0, 1.0]
    assert AreaFilter(12, 400).residential_probability(b).tolist() == [0.0, 1.0, 0.0]


def test_confidence_filter(caplog: pytest.LogCaptureFixture) -> None:
    b = squares([50.0, 50.0, 50.0])
    b["confidence"] = [0.69, 0.70, np.nan]
    assert ConfidenceFilter().residential_probability(b).tolist() == [0.0, 1.0, 1.0]
    with caplog.at_level(logging.WARNING):
        p = ConfidenceFilter().residential_probability(b.drop(columns="confidence"))
    assert p.tolist() == [1.0, 1.0, 1.0]
    assert "no 'confidence' column" in caplog.text


def test_known_sites_filter() -> None:
    b = with_area(frame([box(0, 0, 10, 10), box(50, 0, 60, 10), box(100, 0, 110, 10)]))
    sites = frame([Point(5, 5), box(58, 8, 70, 20), Point(500, 500)])
    assert KnownSitesFilter(sites).residential_probability(b).tolist() == [0.0, 0.0, 1.0]
    # Sites in another CRS are reprojected.
    sites_4326 = sites.to_crs(4326)
    assert KnownSitesFilter(sites_4326).residential_probability(b).tolist() == [0.0, 0.0, 1.0]
    empty = sites.iloc[:0]
    assert KnownSitesFilter(empty).residential_probability(b).tolist() == [1.0, 1.0, 1.0]


def share_raster(tmp_path: Path) -> Path:
    """2 x 2 residential-share raster over local [0, 200] x [0, 200]."""
    values = np.array([[0.5, -1.0], [0.25, 0.0]])
    pop = Population(values, from_origin(X0, Y0 + 200, 100, 100), CRS, -1.0)
    return write_raster(tmp_path / "share.tif", pop)


def test_raster_filter(tmp_path: Path) -> None:
    # Cells: (0,0) 0.5, (0,1) nodata, (1,0) 0.25, (1,1) 0; one building off the raster.
    b = with_area(
        frame(
            [
                box(40, 140, 50, 150),
                box(140, 140, 150, 150),
                box(40, 40, 50, 50),
                box(140, 40, 150, 50),
                box(400, 400, 410, 410),
            ]
        )
    )
    f = RasterFilter(share_raster(tmp_path))
    assert f.nodata is None
    assert f.residential_probability(b).tolist() == [0.5, 1.0, 0.25, 0.0, 1.0]
    assert f.nodata is not None
    assert f.nodata.tolist() == [False, True, False, False, True]


def test_keep_all_filter() -> None:
    assert KeepAllFilter().residential_probability(squares([1.0, 500.0])).tolist() == [1.0, 1.0]


def test_filters_multiply(tmp_path: Path) -> None:
    # Both buildings in the 0.5 cell; the first is below the area cutoff.
    b = frame([box(10, 110, 13, 113), box(40, 140, 50, 150)])
    raster = RasterFilter(share_raster(tmp_path))
    both = estimate_occupancy(b, filters=[AreaFilter(), raster], model=None)
    assert both["p_residential"].tolist() == [0.0, 0.5]
    alone = estimate_occupancy(b, filters=[raster], model=None)
    assert alone["p_residential"].tolist() == [0.5, 0.5]


# --------------------------------------------------------------------------
# area bins and constant (spec 6.5)
# --------------------------------------------------------------------------


def test_area_bins_default_values() -> None:
    b = squares([11.0, 12.0, 39.9, 40.0, 300.0])
    y = AreaBinHouseholds(DEFAULT_EDGES, DEFAULT_PER_BIN).households(b)
    assert y.tolist() == [0.0, 0.25, 0.25, 0.75, 2.0]


def test_area_bins_by_settlement_type() -> None:
    b = squares([50.0, 50.0, 5.0])
    b["settlement_type"] = ["urban", "rural", "rural"]
    model = AreaBinHouseholds([12, 40], {"urban": [0.5, 1.0], "rural": [0.25, 2.0]})
    assert model.households(b).tolist() == [1.0, 2.0, 0.0]
    b.loc[0, "settlement_type"] = "peri-urban"
    with pytest.raises(OccupancyInputError, match="peri-urban"):
        model.households(b)


def test_constant_by_settlement_type() -> None:
    b = squares([50.0, 50.0])
    b["settlement_type"] = ["urban", "rural"]
    y = ConstantHouseholds({"urban": 2.0, "rural": 1.25}).households(b)
    assert y.tolist() == [0.5, 0.8]
    with pytest.raises(OccupancyInputError, match="rural"):
        ConstantHouseholds({"urban": 2.0}).households(b)


@pytest.mark.parametrize("compound", [None, 5.0])
def test_single_area_bin_equals_constant(compound: float | None) -> None:
    b = mf.buildings()
    filters: list[ResidentialFilter] = [AreaFilter(), ConfidenceFilter()]
    bins = estimate_occupancy(
        b, filters=filters, model=AreaBinHouseholds([0], [1 / 1.5]), compound_distance_m=compound
    )
    const = estimate_occupancy(
        b, filters=filters, model=ConstantHouseholds(1.5), compound_distance_m=compound
    )
    np.testing.assert_allclose(bins["hh_per_building"], const["hh_per_building"], rtol=1e-12)
    pd.testing.assert_series_equal(bins["p_residential"], const["p_residential"])


# --------------------------------------------------------------------------
# PopulationRasterHouseholds (spec 6.5) on fixture 6
# --------------------------------------------------------------------------


def run_population(
    tmp_path: Path,
    persons: float | dict[str, float] = mf.PERSONS_PER_HOUSEHOLD,
    settlement: gpd.GeoDataFrame | None = None,
    raster: Path | None = None,
) -> tuple[gpd.GeoDataFrame, PopulationRasterHouseholds]:
    model = PopulationRasterHouseholds(raster or fixture_raster(tmp_path), persons, study_area())
    out = estimate_occupancy(
        mf.buildings(),
        filters=[AreaFilter(), ConfidenceFilter()],
        model=model,
        settlement_types=settlement,
    )
    return out, model


def persons_of(out: gpd.GeoDataFrame, persons: float | dict[str, float]) -> np.ndarray:
    if isinstance(persons, dict):
        return np.asarray(out["settlement_type"].map(persons), dtype=float)
    return np.full(len(out), persons)


@pytest.mark.parametrize(
    ("persons", "with_layer"), [(mf.PERSONS_PER_HOUSEHOLD, False), ({"urban": 4, "rural": 6}, True)]
)
def test_population_preserved_per_cell(
    tmp_path: Path, persons: float | dict[str, float], with_layer: bool
) -> None:
    settlement = mf.settlement_layer() if with_layer else None
    out, _ = run_population(tmp_path, persons, settlement)
    if with_layer:
        assert set(out["settlement_type"]) == {"urban", "rural"}
    out["cell"] = local_cells(out)
    out["people"] = out["p_residential"] * out["hh_per_building"] * persons_of(out, persons)
    out["weight"] = out["p_residential"] * out["footprint_area_m2"]
    cells = out.groupby("cell").agg(people=("people", "sum"), weight=("weight", "sum"))
    grid = mf.population_grid()
    checked = 0
    for (r, c), row in cells.iterrows():
        value = float(grid[r, c])
        if row["weight"] > 0 and value != mf.NODATA:
            assert row["people"] == pytest.approx(value, rel=1e-9), (r, c)
            checked += 1
    assert checked >= 6
    if with_layer:
        # The mixed cell holds both settlement types.
        assert set(out.loc[out["cell"] == (1, 1), "settlement_type"]) == {"urban", "rural"}


def test_population_larger_footprints_get_more(tmp_path: Path) -> None:
    out, _ = run_population(tmp_path)
    y60 = by_name(out, "a60")["hh_per_building"]
    y150 = by_name(out, "a150")["hh_per_building"]
    assert y150 / y60 == pytest.approx(150 / 60, rel=1e-12)
    # D = 25 + 60 + 150 + 400; a9 fails the area filter.
    assert y60 == pytest.approx(200 / 5 * 60 / 635, rel=1e-12)


def test_population_report(tmp_path: Path) -> None:
    out, model = run_population(tmp_path)
    assert by_name(out, "tiny")["hh_per_building"] == 0.0  # D = 0 cell
    report = model.report
    assert report is not None
    assert report.population_total == pytest.approx(mf.POPULATION_TOTAL)
    assert report.population_unallocated == pytest.approx(mf.POPULATION_UNALLOCATED)
    zero = out.loc[report.zero_population[report.zero_population].index, "name"]
    assert set(zero) == {"zero_pop", "nodata"}
    assert by_name(out, "zero_pop")["hh_per_building"] == 0.0
    nodata = out.loc[report.nodata[report.nodata].index, "name"]
    assert set(nodata) == {"nodata"}


def test_population_whole_cells(tmp_path: Path) -> None:
    # The edge cell's population is shared with the building outside the study area.
    out, _ = run_population(tmp_path)
    assert by_name(out, "edge_in")["hh_per_building"] == pytest.approx(50 / 5 * 100 / 250)
    assert by_name(out, "edge_out")["hh_per_building"] == pytest.approx(50 / 5 * 150 / 250)


def test_population_cell_bounds(tmp_path: Path) -> None:
    model = PopulationRasterHouseholds(fixture_raster(tmp_path), 5.0, study_area())
    bounds, crs = model.cell_bounds()
    # Rows 0-3 (y -50 to 350) and all five columns (x -50 to 450).
    assert bounds == pytest.approx((X0 - 50, Y0 - 50, X0 + 450, Y0 + 350))
    assert crs.to_epsg() == 32632


def test_population_native_crs(tmp_path: Path) -> None:
    # The same kind of grid in EPSG:4326: buildings are reprojected to the
    # raster, never the raster to the buildings.
    left, bottom, right, top = polygons([box(-60, -60, 460, 360)]).to_crs(4326).total_bounds
    rng = np.random.default_rng(0)
    values = rng.uniform(10, 100, size=(6, 6))
    pop = Population(values, from_bounds(left, bottom, right, top, 6, 6), "EPSG:4326", -9999.0)
    raster = write_raster(tmp_path / "pop4326.tif", pop)
    out, model = run_population(tmp_path, raster=raster)
    assert model.report is not None
    pts = representative_points(out).to_crs(4326)
    with rasterio.open(raster) as src:
        cells = [src.index(x, y) for x, y in zip(pts.x, pts.y, strict=True)]
    out["cell"] = cells
    out["people"] = out["p_residential"] * out["hh_per_building"] * mf.PERSONS_PER_HOUSEHOLD
    out["weight"] = out["p_residential"] * out["footprint_area_m2"]
    sums = out.groupby("cell").agg(people=("people", "sum"), weight=("weight", "sum"))
    stored = values.astype("float32")
    for (r, c), row in sums.iterrows():
        if row["weight"] > 0:
            assert row["people"] == pytest.approx(float(stored[r, c]), rel=1e-6)


def test_population_raster_without_crs(tmp_path: Path) -> None:
    path = tmp_path / "nocrs.tif"
    with rasterio.open(
        path, "w", driver="GTiff", height=2, width=2, count=1, dtype="float32"
    ) as dst:
        dst.write(np.ones((2, 2), dtype="float32"), 1)
    with pytest.raises(OccupancyInputError, match="no CRS"):
        run_population(tmp_path, raster=path)
    with pytest.raises(OccupancyInputError, match="cannot open"):
        run_population(tmp_path, raster=tmp_path / "missing.tif")


def test_population_outside_raster(tmp_path: Path) -> None:
    # A raster that misses the study area: nothing allocated, nothing reported.
    pop = Population(np.ones((2, 2)), from_origin(X0 + 5000, Y0 + 5000, 100, 100), CRS, -1.0)
    raster = write_raster(tmp_path / "far.tif", pop)
    out, model = run_population(tmp_path, raster=raster)
    assert (out["hh_per_building"] == 0).all()
    assert model.report is not None
    assert model.report.population_total == 0
    assert model.report.nodata.all()


# --------------------------------------------------------------------------
# settlement types (spec 6.5)
# --------------------------------------------------------------------------


def test_layer_settlement_types() -> None:
    b = frame([box(0, 0, 10, 10), box(200, 0, 210, 10), box(1000, 1000, 1010, 1010)])
    layer = frame([box(-50, -50, 100, 100), box(100, -50, 300, 100)], settlement_type=["u", "r"])
    assert layer_settlement_types(b, layer).tolist() == ["u", "r", "other"]
    # Overlap: the first polygon wins; another CRS is reprojected.
    overlap = frame([box(-50, -50, 300, 100), box(-50, -50, 300, 100)], settlement_type=["a", "b"])
    assert layer_settlement_types(b, overlap.to_crs(4326)).tolist() == ["a", "a", "other"]
    with pytest.raises(OccupancyInputError, match="settlement_type"):
        layer_settlement_types(b, layer.drop(columns="settlement_type"))


def test_density_settlement_types() -> None:
    # 625 buildings within 120 m of each other: 625 / 19.63 ha = 31.8 per ha.
    grid = [box(5 * i, 5 * j, 5 * i + 3, 5 * j + 3) for i in range(25) for j in range(25)]
    b = frame([*grid, box(10_000, 10_000, 10_003, 10_003)])
    types = density_settlement_types(b)
    assert (types.iloc[:625] == "urban").all()
    assert types.iloc[625] == "rural"
    assert density_settlement_types(b.iloc[:0]).tolist() == []


def test_density_through_estimate() -> None:
    out = estimate_occupancy(mf.buildings(), model=None, settlement_types="density")
    assert set(out["settlement_type"]) == {"rural"}  # 20 buildings is sparse
    plain = estimate_occupancy(mf.buildings(), model=None)
    assert set(plain["settlement_type"]) == {"all"}


# --------------------------------------------------------------------------
# compounds (spec 6.6)
# --------------------------------------------------------------------------


def compound_buildings() -> gpd.GeoDataFrame:
    return mf.buildings().set_index("name", drop=False)


def test_cluster_compounds_single_linkage() -> None:
    b = compound_buildings()
    group = b.loc[["c1", "c2", "c3", "c4"]].geometry
    assert cluster_compounds(group, 5).tolist() == [1, 1, 1, 2]
    assert cluster_compounds(group, 0).tolist() == [1, 2, 3, 4]
    touching = frame([box(0, 0, 10, 10), box(10, 0, 20, 10), box(30, 0, 40, 10)]).geometry
    assert cluster_compounds(touching, 0).tolist() == [1, 1, 2]
    assert cluster_compounds(touching.iloc[:0], 5).tolist() == []


def test_compounds_count_once() -> None:
    b = compound_buildings()
    out = estimate_occupancy(
        b, filters=[AreaFilter()], model=ConstantHouseholds(1.5), compound_distance_m=5
    )
    assert out.index.equals(b.index)
    ids = out["compound_id"]
    assert ids["c1"] == ids["c2"] == ids["c3"] != ids["c4"]
    assert ids.nunique() == len(b) - 2
    hh = (out["p_residential"] * out["hh_per_building"]).groupby(ids).sum()
    residential = out["p_residential"].groupby(ids).max() > 0
    # a9 and tiny alone are filtered out; every other compound counts 1 / 1.5.
    assert (~residential).sum() == 2
    np.testing.assert_allclose(hh[residential], 1 / 1.5)
    assert (hh[~residential] == 0).all()
    # Only the largest building of a compound carries its values (c1, ties to the lowest row).
    assert out.loc[["c2", "c3"], ["p_residential", "hh_per_building"]].eq(0).all().all()
    assert out.loc["c1", "p_residential"] == 1.0

    counted = estimate_occupancy(b, filters=[AreaFilter()], model=None, compound_distance_m=5)
    assert counted["p_residential"].sum() == residential.sum()
    assert counted["hh_per_building"].isna().all()


def test_compound_residential_if_any_member_is() -> None:
    # The largest building fails the confidence filter; the smaller one passes.
    b = frame([box(0, 0, 10, 10), box(12, 0, 17, 5)], confidence=[0.5, 0.9])
    out = estimate_occupancy(
        b, filters=[ConfidenceFilter()], model=ConstantHouseholds(1.0), compound_distance_m=5
    )
    assert out["p_residential"].tolist() == [1.0, 0.0]
    assert out["hh_per_building"].tolist() == [1.0, 0.0]


def test_compounds_any_geometry_column_name() -> None:
    # GeoParquet keeps its own geometry column name; compound mode must not assume "geometry".
    b = frame([box(0, 0, 10, 10), box(12, 0, 17, 5)]).rename_geometry("geom")
    out = estimate_occupancy(b, model=ConstantHouseholds(1.0), compound_distance_m=5)
    assert out["compound_id"].tolist() == [1, 1]
    assert out["hh_per_building"].tolist() == [1.0, 0.0]


def test_compound_area_bins_use_summed_area() -> None:
    # 30 + 20 m2 = 50 m2, the 40 m2 bin; alone each would be in the 12 m2 bin.
    b = frame([box(0, 0, 6, 5), box(8, 0, 12, 5)])
    model = AreaBinHouseholds(DEFAULT_EDGES, DEFAULT_PER_BIN)
    out = estimate_occupancy(b, model=model, compound_distance_m=5)
    assert out["hh_per_building"].tolist() == [0.75, 0.0]
    alone = estimate_occupancy(b, model=model)
    assert alone["hh_per_building"].tolist() == [0.25, 0.25]


# --------------------------------------------------------------------------
# estimate_occupancy
# --------------------------------------------------------------------------


def test_estimate_occupancy_columns_and_index() -> None:
    b = frame([box(0, 0, 10, 10), box(50, 0, 55, 5)], area_in_meters=[1.0, 2.0])
    b.index = pd.Index([10, 20])
    out = estimate_occupancy(b, model=ConstantHouseholds(2.0))
    assert out.index.tolist() == [10, 20]
    assert {"footprint_area_m2", "settlement_type", "p_residential", "hh_per_building"} <= set(
        out.columns
    )
    assert "compound_id" not in out.columns
    assert out["footprint_area_m2"].tolist() == [100.0, 25.0]
    assert out["area_in_meters"].tolist() == [1.0, 2.0]  # kept as a cross-check
    assert out["p_residential"].tolist() == [1.0, 1.0]  # no filters
    assert out["hh_per_building"].tolist() == [0.5, 0.5]
    assert "footprint_area_m2" not in b.columns  # input untouched
    assert estimate_occupancy(b, model=None)["hh_per_building"].isna().all()


def test_estimate_occupancy_needs_projected_crs() -> None:
    b = frame([box(0, 0, 10, 10)]).to_crs(4326)
    with pytest.raises(OccupancyInputError, match="projected"):
        estimate_occupancy(b, model=None)
