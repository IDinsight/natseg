# Plan: M2 Occupancy

Spec: `docs/spec.md` Section 12, milestone M2: the separate `natseg.occupancy`
module (residential filters, `PopulationRasterHouseholds`, `AreaBinHouseholds`,
`ConstantHouseholds`, settlement types, compound mode), the `natseg occupancy`
command, the column source, and block aggregation. Relevant sections: 4, 4.2,
5.1 (last bullet), 5.3, 6, 8 (`occupancy`), 9, 11 (fixture 6 and the occupancy
tests), 13.

Out of scope: splitting, the dual graph, partitioning, empty-block handling,
PSU attributes, `run_summary.md`, the manifest and the full output set (M3 to
M5), network fetchers (Google/Microsoft/Overture/WorldPop download), and
calibration. No new config options and no new config validation rules.

## Data flow

```
config ─► pipeline.run_occupancy(cfg)
            io.read_layer(study_area) ─► crs.select_crs ─► crs.to_crs
            pipeline.load_features(cfg) ─► to_crs ─► features.water_polygons(drop_invisible(.))
            source estimate only (column mode builds neither, spec 6.1):
              attach.residential_filters(cfg, known_sites)   ─► list[ResidentialFilter]
              attach.households_model(cfg, study_area)       ─► HouseholdsPerBuildingModel | None
            load bounds: model.cell_bounds() (raster model) or study-area bounds
            pipeline.load_buildings(cfg, bounds, bounds_crs) ─► to_crs, reset_index
            attach.drop_in_water(buildings, water)                     (spec 5.1)
            source estimate: occupancy.estimate_occupancy(buildings, ...)   (spec 6)
            source column:   attach.column_occupancy(buildings, cfg.occupancy)  (spec 6.1)
            attach.in_study_area(buildings, study_area)  ─► drop the rest, only now
          ─► OccupancyRun(crs, study_area, buildings, summary)
cli.occupancy ─► io.write_layers(output_dir / "natseg_output.gpkg", {"buildings"})

attach.attach_occupancy(buildings, blocks, measure)  ─► buildings + block_id, blocks + size_est
   (pure stage function for M3's `run`; M2 tests it directly)
```

Where code lives:

- `natseg/occupancy/` (self-contained, takes plain arguments, never
  `NatsegConfig`): `common.py` (new: error class, representative points,
  raster sampling, per-type lookup), `filters.py`, `per_building.py`,
  `compounds.py`, `estimate.py`.
- `natseg/attach.py` (new, stage 3 of spec Section 5): the natseg side.
  Translates config into occupancy objects, the column source, the water drop,
  the study-area drop, and block aggregation. Pure functions, no file access.
- `natseg/pipeline.py`: file access and orchestration (`load_buildings`,
  `run_occupancy`).
- `natseg/io.py`: `read_layer` gains a bounds filter.

All geometry is in the working projected CRS. Buildings get a fresh
`RangeIndex` right after loading; every Series below is indexed like the
buildings it describes.

## 1. `natseg.occupancy` (spec 6)

May import numpy, pandas, geopandas, shapely, pyproj, rasterio, scipy, and
the standard library; nothing from natseg outside `natseg.occupancy` (the
existing test enforces it). Logging uses `logging.getLogger(__name__)`.

### `common.py`

- `class OccupancyInputError(ValueError)`: bad occupancy input (raster without
  a CRS or that cannot be opened, buildings not in a projected CRS, a
  settlement type with no value in a per-type mapping, a settlement layer with
  no `settlement_type` column). natseg's CLI reports it like `InputError`
  (which this package cannot import).
- `representative_points(gdf: gpd.GeoDataFrame) -> gpd.GeoSeries`:
  `gdf.representative_point()` (shapely `point_on_surface`, always inside the
  footprint). The one way a building is located everywhere (spec 5.3).
- `ByType = float | Mapping[str, float]`.
  `values_by_type(values: ByType, types: pd.Series) -> npt.NDArray[np.float64]`:
  a number gives a constant array; a mapping is looked up per type, and any
  type missing from it raises `OccupancyInputError` naming the missing types.
- Raster helpers. All read band 1, in the raster's native CRS, never resample
  (spec 4). A raster with no CRS, or that rasterio cannot open, raises
  `OccupancyInputError`.
  - `@dataclass(frozen=True) class CellSample: row: npt.NDArray[np.int64];
    col: npt.NDArray[np.int64]; value: npt.NDArray[np.float64]`.
    `value` is NaN where the cell is nodata or the point is outside the raster.
  - `sample_cells(path: Path, points: gpd.GeoSeries) -> CellSample`: reproject
    `points` to the raster CRS (skip if equal); `col, row = ~src.transform *
    (x, y)` on the numpy arrays, then `np.floor` to int. Points with row/col
    outside `[0, height) x [0, width)` get NaN. Read only the window spanning
    the inside points (`rasterio.windows.Window`), with `masked=True` so the
    nodata value and internal masks both count as nodata; masked or NaN -> NaN.
  - `_cell_range(src, area: gpd.GeoSeries) -> (row_min, row_max, col_min,
    col_max)`: `rasterio.warp.transform_bounds(area.crs, src.crs,
    *area.total_bounds, densify_pts=21)`, the four corners through
    `~src.transform`, floor, inclusive min/max. Not clipped to the raster.
    These are the whole cells touching the area's bounding box.
  - `cell_bounds(path: Path, area: gpd.GeoSeries) -> tuple[tuple[float, float,
    float, float], pyproj.CRS]`: the outer bounds of `_cell_range` (corners
    `src.transform * (col_min, row_min)` and `(col_max + 1, row_max + 1)`,
    min/max normalised) and the raster CRS as `pyproj.CRS`. Used to load
    buildings with a buffer of whole cells (spec 6.5).
  - `touching_cells(path: Path, area: gpd.GeoSeries) -> tuple[npt.NDArray[np.int64],
    npt.NDArray[np.float64]]`: cell keys (`row * width + col`) and values (nodata
    -> 0) of cells that touch `area`: read `_cell_range` clipped to the raster,
    `rasterio.features.geometry_mask(area_in_raster_crs, out_shape,
    transform=window_transform, all_touched=True, invert=True)`.

### `filters.py` (spec 6.3, 6.4)

```python
class ResidentialFilter(Protocol):
    """Returns P(residential) in [0, 1] for each building, indexed like the input."""

    def residential_probability(self, buildings: gpd.GeoDataFrame) -> pd.Series: ...
```

Input buildings carry `footprint_area_m2` and `geometry`. Each built-in
returns its own probability; `estimate_occupancy` multiplies them (decision 3).

| Class | Constructor | Returns |
|---|---|---|
| `AreaFilter` | `(min_area_m2: float = 12, max_area_m2: float \| None = None)` | 0 where `footprint_area_m2 < min_area_m2`, or `> max_area_m2` when set; else 1 |
| `ConfidenceFilter` | `(min_confidence: float = 0.70)` | 0 where the `confidence` column (Google Open Buildings) is `< min_confidence`; 1 where it is NaN. No `confidence` column: all 1 and a logged warning (decision 2) |
| `KnownSitesFilter` | `(sites: gpd.GeoDataFrame)` | 0 for buildings intersecting any site (points or polygons; `buildings.sindex.query(sites.geometry, predicate="intersects")`); sites reprojected to `buildings.crs` if different; else 1 |
| `RasterFilter` | `(raster: Path)` | residential share sampled at the representative point with `sample_cells`; NaN (nodata, outside) -> 1, no information (spec 4). Values used as-is. Sets `self.nodata: pd.Series \| None` (bool, True where NaN) on each call |
| `KeepAllFilter` | `()` | 1 |

`AreaFilter`, `ConfidenceFilter`, `KnownSitesFilter`, `KeepAllFilter` are
frozen dataclasses. `RasterFilter` is a plain class (it records `nodata`,
initialised to `None`). Spec 6.4 says "centroid"; the representative point is
used instead, matching 5.3 (decision 4).

### `per_building.py` (spec 6.3, 6.5)

```python
class HouseholdsPerBuildingModel(Protocol):
    """Returns expected households per building (y_i >= 0), indexed like the input.

    Input buildings carry `footprint_area_m2`, `settlement_type`, and
    `p_residential` columns (residential filters run first).
    """

    def households(self, buildings: gpd.GeoDataFrame) -> pd.Series: ...
```

- `ConstantHouseholds(rho: ByType)` (frozen dataclass): `y = 1 /
  values_by_type(rho, settlement_type)`.
- `AreaBinHouseholds(edges: Sequence[float], per_bin: Sequence[float] |
  Mapping[str, Sequence[float]])` (frozen dataclass):
  `k = np.searchsorted(edges, area, side="right") - 1`; `k < 0` (below the
  first edge) -> 0; else the bin value for the building's type (a sequence
  applies to every type; a mapping is looked up per type, missing type ->
  `OccupancyInputError`). `# ASSUMPTION: edges are ascending` (spec: "lower
  bin edges"); not checked. One bin at edge 0 equals `ConstantHouseholds`
  with `rho = 1 / per_bin[0]`.
- `@dataclass(frozen=True) class PopulationReport`:
  - `population_total: float`: sum of P_c over cells touching the study area
    (whole cells, nodata = 0).
  - `population_unallocated: float`: the part of that total in cells where
    `sum_j p_j a_j == 0` (no residential building, including no building).
  - `zero_population: pd.Series`: bool per input row, P_c == 0 (nodata and
    outside the raster count as 0).
  - `nodata: pd.Series`: bool per input row, cell is nodata or outside.
- `class PopulationRasterHouseholds`:
  `__init__(self, raster: Path, persons_per_household: ByType, area:
  gpd.GeoSeries)`. `area` is the study area (with CRS); it defines which cells
  the report covers and the building load extent. `self.report:
  PopulationReport | None = None`.
  - `cell_bounds(self) -> tuple[tuple[float, float, float, float], pyproj.CRS]`:
    `common.cell_bounds(self.raster, self.area)`.
  - `households(self, buildings) -> pd.Series`, run once over all buildings
    given (the whole study area plus the load buffer, never per unit):
    1. `s = sample_cells(raster, representative_points(buildings))`. Inside
       rows: key `row * width + col`; outside rows: key -1.
    2. `P_i = nan_to_num(s.value, nan=0)` (each building's cell population).
    3. `w_i = p_residential_i * footprint_area_m2_i`;
       `D_i = w.groupby(key).transform("sum")` (outside rows: D = 0).
    4. `m_i = values_by_type(persons_per_household, settlement_type)`.
    5. `y_i = P_i / m_i * a_i / D_i` where `D_i > 0`, else 0. This gives
       `sum_{i in c} p_i y_i m_i = P_c` for every cell with `D > 0`, including
       cells mixing settlement types, and y proportional to area within a
       cell and type.
    6. Report: `keys_t, pop_t = touching_cells(raster, area)`;
       `population_total = pop_t.sum()`; allocated keys = keys with `D > 0`;
       `population_unallocated = pop_t[~np.isin(keys_t, allocated)].sum()`;
       `zero_population = P_i == 0`; `nodata = isnan(s.value)`. Store in
       `self.report`; return `y` as a Series on `buildings.index`.
    Buildings outside the study area are kept here; the caller drops them
    afterwards, so an edge cell's population is shared with buildings across
    the edge instead of all going to the ones inside (spec 6.5).
- Settlement types (spec 6.5), each returning a str Series:
  - `layer_settlement_types(buildings, layer: gpd.GeoDataFrame) -> pd.Series`:
    the layer's `settlement_type` column (missing column ->
    `OccupancyInputError`) at the polygon containing the representative point
    (`layer.sindex.query(points, predicate="intersects")`, first layer row on
    overlap); no polygon -> `"other"`. Layer reprojected to `buildings.crs` if
    different.
  - `density_settlement_types(buildings) -> pd.Series`: `cKDTree` of
    representative-point coordinates, `query_ball_point(pts, r=DENSITY_RADIUS_M,
    return_length=True)` (count includes the building itself);
    `count / (pi * r^2 / 10_000) >= URBAN_MIN_BUILDINGS_PER_HA` -> `"urban"`,
    else `"rural"`. Module constants `DENSITY_RADIUS_M = 250.0`,
    `URBAN_MIN_BUILDINGS_PER_HA = 20.0` (decision 7).
  - No source: every building is `"all"` (`SINGLE_SETTLEMENT_TYPE = "all"`).

### `compounds.py` (spec 6.6)

- `cluster_compounds(geometry: gpd.GeoSeries, distance_m: float) -> pd.Series`:
  `shapely.STRtree(geoms).query(geoms, predicate="dwithin",
  distance=distance_m)` gives footprint-to-footprint pairs; single linkage with
  `scipy.sparse.csgraph.connected_components`; ids relabelled 1-based in order
  of each compound's first row. Int Series on `geometry.index`.
- `collapse(buildings: gpd.GeoDataFrame, compound_id: pd.Series) ->
  gpd.GeoDataFrame`: one row per compound, indexed by its largest building's
  index (largest `footprint_area_m2`, ties to the lowest row): `geometry` and
  `settlement_type` of the largest building (so the compound is located by its
  largest building's representative point, spec 5.3), `footprint_area_m2` =
  sum, `p_residential` = max over members.
- `expand(buildings, compound_id, units_p: pd.Series, units_y: pd.Series) ->
  tuple[pd.Series, pd.Series]`: per building, the compound's values on its
  largest building and 0/0 on the others, so summing `p * y` (or `p`) over
  buildings counts each compound once.

### `estimate.py`

```python
def estimate_occupancy(
    buildings: gpd.GeoDataFrame,
    *,
    filters: Sequence[ResidentialFilter] = (),
    model: HouseholdsPerBuildingModel | None,
    settlement_types: Literal["density"] | gpd.GeoDataFrame | None = None,
    compound_distance_m: float | None = None,  # None = count buildings
) -> gpd.GeoDataFrame
```

1. `buildings.crs` must be projected (`OccupancyInputError` otherwise:
   footprint areas would be in degrees). Work on a copy; index unchanged
   (`# ASSUMPTION: unique index`, guaranteed by natseg's loader).
2. `footprint_area_m2 = geometry.area` (spec 4.1: every source treated
   alike; a Google `area_in_meters` column is left untouched as the
   cross-check).
3. `settlement_type` from the layer, the density rule, or `"all"`.
4. `p_residential` = product of each filter's probabilities (no filters: 1).
5. Compound mode (`compound_distance_m` not None): `compound_id =
   cluster_compounds(...)`, `units = collapse(...)`; otherwise `units` is the
   buildings themselves.
6. `model is None` (used for `measure: buildings`, spec 6.2): `y` = NaN.
   Else `y = model.households(units)`.
7. Compound mode: `expand` back to buildings. Add columns
   `footprint_area_m2`, `settlement_type`, `p_residential`, `hh_per_building`,
   and `compound_id` (compound mode only). Return.

### `__init__.py`

Re-export the public names above (`ResidentialFilter`,
`HouseholdsPerBuildingModel`, the five filters, the three models,
`PopulationReport`, `OccupancyInputError`, `cluster_compounds`, the settlement
functions, `estimate_occupancy`). Keep the isolation note in the docstring.

## 2. `natseg/io.py`

`read_layer(path: Path, bounds: tuple[float, float, float, float] | None = None,
bounds_crs: pyproj.CRS | None = None) -> gpd.GeoDataFrame`: with `bounds`,
return only rows whose envelope intersects them. The layer's CRS comes from
`pyogrio.read_info(path)["crs"]` (OGR formats) or the read frame (Parquet); no
CRS -> `InputError`. Transform with `pyproj.Transformer.from_crs(bounds_crs,
layer_crs, always_xy=True).transform_bounds(*bounds, densify_pts=21)`. OGR
formats pass the result as pyogrio's `bbox`; Parquet reads the whole file and
filters with `.cx`. Existing callers are unchanged.

## 3. `natseg/attach.py` (stage 3, spec 5.1, 5.3, 6.1)

Config translation lives here, outside `natseg.occupancy`.

- `residential_filters(cfg: NatsegConfig, known_sites: gpd.GeoDataFrame | None)
  -> list[ResidentialFilter]`, in config order: `area` ->
  `AreaFilter(min_building_area_m2, max_residential_area_m2)`; `confidence` ->
  `ConfidenceFilter(min_confidence)`; `known_sites` ->
  `KnownSitesFilter(known_sites)`, or skipped with a warning when
  `inputs.known_sites` is null; `raster` -> `RasterFilter(residential_raster)`,
  or skipped with a warning when `inputs.residential_raster` is null;
  `keep_all` -> `KeepAllFilter()` (decision 2).
- `households_model(cfg, study_area: gpd.GeoDataFrame) ->
  HouseholdsPerBuildingModel | None`: `target.measure == "buildings"` -> None
  (spec 6.2). Only called when `occupancy.source == "estimate"`: column mode
  never needs a population raster, so the default `model:
  population_raster` with `inputs.population_raster: null` must not fail
  there. `population_raster`: `inputs.population_raster` null ->
  `InputError("fetching WorldPop is not implemented yet; set
  inputs.population_raster to a local file")` (decision 1); else
  `PopulationRasterHouseholds(raster, persons_per_household,
  study_area.geometry)`. `area_bins` -> `AreaBinHouseholds(area_bins_m2,
  per_bin)`. `constant` -> `ConstantHouseholds(rho)`.
- `drop_in_water(buildings, water) -> tuple[gpd.GeoDataFrame, int]`: drop
  buildings whose representative point intersects a water polygon; return the
  kept buildings and the count dropped (spec 5.1). Runs before occupancy, so
  a dropped building's share of its cell goes to the other buildings there.
- `in_study_area(buildings, study_area) -> pd.Series` (bool): representative
  point intersects the dissolved study area.
- `column_occupancy(buildings, occ: OccupancyConfig) -> tuple[gpd.GeoDataFrame,
  int]` (spec 6.1): column missing from the layer -> `InputError`. Values
  `pd.to_numeric`. NaN: `column_missing: error` -> `InputError` with the count;
  `zero` -> filled with 0, count returned. `column_units: people` -> divide by
  `persons_per_household` (a number, already validated). Adds
  `footprint_area_m2` (spec 4.1), `hh_per_building` = values, `p_residential`
  = `1.0` where value > 0 else `0.0`. Does not call `natseg.occupancy`.
- `attach_occupancy(buildings, blocks, measure: Literal["households",
  "buildings"]) -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame]` (spec 5.3):
  `blocks.sindex.query(representative_points, predicate="intersects")`; each
  building takes the lowest `block_id` among its matches (a point exactly on a
  shared border matches two blocks), so it is counted in exactly one block.
  Buildings get `block_id` (Int64, null if no block, logged count).
  Contribution `p_residential * hh_per_building` (households) or
  `p_residential` (buildings); blocks get `size_est` = sum per block, 0 where
  a block has no buildings.

## 4. `natseg/pipeline.py`

- `load_buildings(cfg, bounds, bounds_crs) -> gpd.GeoDataFrame`:
  `inputs.buildings.path` null (google/microsoft/overture/ecopia without a
  file) -> `InputError("fetching <source> buildings is not implemented yet;
  set inputs.buildings.path to a local file")`, matching M1's OSM rule. Any
  source with a path reads that file with `read_layer(path, bounds,
  bounds_crs)`.
- `@dataclass(frozen=True) class OccupancySummary`: numbers for
  `run_summary.md` (written in M5), returned now, logged at INFO, and printed
  by `natseg occupancy`:
  `n_buildings_loaded`, `n_dropped_in_water`, `n_outside_study_area`,
  `n_buildings` (kept), `n_column_missing: int = 0`, and, only when the
  relevant step ran (else None): `population_total`,
  `population_unallocated_share` (0 if total is 0), `zero_population_share`,
  `n_population_nodata`, `n_residential_nodata`. Shares and counts use the
  report rows still present after the study-area drop (`series[series.index.isin(kept.index)]`),
  which are compounds in compound mode.
- `@dataclass(frozen=True) class OccupancyRun: crs; study_area; buildings;
  summary`.
- `run_occupancy(cfg) -> OccupancyRun`: the data flow above. Study area read,
  CRS chosen, reprojected (share a small `_study_area(cfg)` helper with
  `run_blocks`). Water from `water_polygons(drop_invisible(to_crs(features)))`.
  With `source: estimate` only: known sites (if listed in filters and set) and
  a settlement-type layer (if `settlement_types` is a path) read with
  `read_layer` and reprojected, then `residential_filters` and
  `households_model`. With `source: column` none of these run (no filters, no
  model, no raster or settlement layer is opened). Load
  bounds: `model.cell_bounds()` for `PopulationRasterHouseholds`, else
  `study_area.total_bounds` in the working CRS. `estimate_occupancy` is called
  as `occupancy.estimate_occupancy` (after `from natseg import occupancy`) so a
  test can monkeypatch `natseg.occupancy.estimate_occupancy`. `compound_distance_m` is passed only when
  `count_unit == "compound"`. Then drop buildings outside the study area,
  build the summary.

## 5. `natseg/cli.py`: `natseg occupancy CONFIG.yaml`

`_load`, `run_occupancy` (catch `InputError` and `OccupancyInputError`:
`Error: ...`, exit 1). Write `output_dir / natseg_output.gpkg` with one layer,
`buildings` (input attributes plus `footprint_area_m2`, `p_residential`,
`hh_per_building`, and from the estimate source `settlement_type` and, in
compound mode, `compound_id`), replacing any existing file (decision 9). Echo:

```
Wrote N buildings to PATH
Dropped W buildings inside water polygons and O outside the study area.
Population: T in cells touching the study area; U% unallocated; Z% of buildings in zero-population cells; K in nodata cells.   (raster model only)
```

plus `n_column_missing` / `n_residential_nodata` lines when non-zero, then the
config-values note (spec 6.5, 8) from `_config_values_note(cfg) -> str | None`:
None under `measure: buildings` or for a column in households; otherwise
names the config values the household estimates rest on
(`occupancy.persons_per_household` for the raster model or `column_units:
people`; `occupancy.households_per_building.area_bins_m2` and `per_bin` for
`area_bins`; `occupancy.households_per_building.rho` for `constant`):

```
Note: household estimates rest on config values (<keys>). Defaults are placeholders: set them from local information (e.g. a recent DHS, NFHS, or census) and treat the estimates as rough.
```

Drop `occupancy` from `test_unimplemented_commands`.

## 6. Tests

Synthetic, generated in code, rasters written with rasterio into `tmp_path`,
no network, nothing binary committed.

### Fixture 6, `tests/fixtures/mixed_footprints.py`

`Fixture` gains two optional fields with defaults: `buildings:
gpd.GeoDataFrame | None = None` and `population: Population | None = None`,
where `Population = NamedTuple(values: np.ndarray, transform: Affine, crs:
str, nodata: float)`. `write_fixture` writes `buildings.gpkg`
(`source: file`) and `population.tif` when present and points the config at
them. Helper `write_raster(path, population) -> Path` (rasterio GTiff,
float32, one band). Local coordinates (shifted as usual), EPSG:32632:

- Study area `box(0, 0, 400, 300)`. Roads (`highway=residential`) x = 200 and
  y = 150; `highway=primary` (barrier) from (320, 220) up past the top and
  from (320, 220) right past the edge, cutting off the empty corner block
  [320, 400] x [220, 300]; the SE block [200, 400] x [0, 150] has no
  buildings but is connected (both for M3). Pond `natural=water`
  `box(60, 200, 90, 230)`.
- Population grid: 100 m cells, origin x = -50, top y = 350, 5 x 5, so cell
  edges at x = 50, 150, ... and the cell [-50, 50] x [50, 150] is cut by the
  study-area edge x = 0. Values chosen so the tests below each have a cell:
  populated cells with buildings; one with population and no building
  (in the SE block); one with buildings and P = 0; one nodata cell with a
  building.
- Buildings (squares, `confidence` and `hh_external` columns), covering:
  footprints 9, 25, 60, 150, 400 m2 (below, inside, and above the default
  bins); in the edge cell one building inside (x = 20) and one outside
  (x = -30); one building inside the pond; two buildings in the cell
  [50, 150] x [150, 250] on either side of x = 100 (settlement layer: two
  polygons, x < 100 `urban`, else `rural`, that together cover the whole
  raster extent, so no fixture building, including the one at x = -30, gets
  `"other"`, which a `{"urban": 4, "rural": 6}` mapping would reject); one
  10 x 10 building centred on the x = 200 road at a y between 150 and 220
  (its representative point lies exactly on the border between the two
  northern blocks; north of y = 150 so the SE block stays building-free);
  two buildings 3 m
  apart and a third 4 m from the second (one compound by single linkage at
  5 m) plus one 6 m from all (own compound); one building with confidence
  0.5; a cell where the only building is 9 m2 (all filtered: D = 0).
- Docstring lists the expected numbers the tests assert.

Update the `grid_town.py` docstring: its buildings come with M3's
partition tests.

### `tests/test_occupancy.py` (imports only `natseg.occupancy` and fixtures)

- Existing isolation tests stay.
- Filters: `AreaFilter` (11.9 -> 0, 12 -> 1, max set -> above it 0);
  `ConfidenceFilter` (< 0.7 -> 0, NaN -> 1, no column -> all 1 plus a
  warning in `caplog`); `KnownSitesFilter` (point inside, polygon overlap,
  disjoint, sites in EPSG:4326); `RasterFilter` (share at the point, nodata
  and outside -> 1 with `nodata` True); `KeepAllFilter`; product of filters
  in `estimate_occupancy` (area 0 x raster 0.5 = 0; raster alone 0.5).
- `AreaBinHouseholds` values at 11, 12, 39.9, 40, 300 m2 with the default
  bins; a per-type mapping; missing type -> `OccupancyInputError`.
- Area-bin single bin == constant: `AreaBinHouseholds([0], [1 / 1.5])` and
  `ConstantHouseholds(1.5)` give equal `hh_per_building` on the fixture
  buildings, in building and compound mode.
- `PopulationRasterHouseholds` on fixture 6:
  - every cell with D > 0: `sum(p * y * m) == P_c` (rel 1e-9), including the
    mixed cell with `persons_per_household={"urban": 4, "rural": 6}` and
    the settlement layer;
  - larger footprints get more: two residential buildings in one cell and
    type have `y` in the ratio of their areas;
  - D = 0 cell: all its buildings `y == 0`; its P_c is in
    `population_unallocated`, as is the building-free cell;
    `population_total` = sum over cells touching the study area;
  - P = 0 cell -> `y == 0`, `zero_population` True; nodata cell -> `nodata`
    True;
  - whole cells: the edge-cell building inside the study area gets
    `P_c / m * a_in / (a_in + a_out)`, not `P_c / m`;
  - native CRS: the same population written as an EPSG:4326 raster; per-cell
    preservation holds with cells found by `rasterio.index` on reprojected
    representative points;
  - raster without a CRS -> `OccupancyInputError`.
- Settlement types: layer (inside, outside -> `"other"`, missing column ->
  error); density (a 25 x 25 grid of 3 x 3 m buildings 5 m apart: all 625 lie
  within 250 m of each other, 625 / 19.63 ha = 31.8 per ha -> `"urban"`; an
  isolated building far away -> `"rural"`. A 10 x 10 grid is only 5.1 per ha
  and would come out rural, since 20 per ha needs at least 393 buildings
  within 250 m); none -> `"all"`.
- Compounds: `cluster_compounds` single linkage (3 m + 4 m chain is one
  compound, 6 m is separate, `distance_m=0` joins only touching footprints);
  compound counting (spec 11): with `ConstantHouseholds(1.5)` the sum of
  `p * y` per compound is `1 / 1.5`, and under `model=None` the sum of
  `p` is the number of residential compounds; non-largest buildings have
  `p = y = 0`; a compound whose largest building fails `ConfidenceFilter` but
  a smaller member passes is residential, stored on the largest; with
  `AreaBinHouseholds` a compound of a 30 m2 and a 20 m2 building falls in
  the 40 m2 bin.
- `estimate_occupancy`: columns, index preserved, `model=None` -> NaN,
  EPSG:4326 buildings -> `OccupancyInputError`.

### `tests/test_attach.py`

- Column source (spec 11): values reproduced; `p_residential` 1 for > 0 and
  0 for 0 and negative; NaN -> `InputError` by default; `column_missing:
  zero` -> 0 and the count; `column_units: people` with
  `persons_per_household: 5` divides by 5; missing column -> `InputError`;
  `run_occupancy` with `source: column` on fixture 6 with
  `natseg.occupancy.estimate_occupancy` monkeypatched to raise (not called),
  and with `inputs.population_raster: null` under the default `model:
  population_raster` and `measure: households` (no error: column mode needs
  no raster).
- `residential_filters`: order and parameters; `known_sites`/`raster` with no
  input skipped with a warning. `households_model`: `measure: buildings` ->
  None; population raster null -> `InputError`.
- `drop_in_water`: the pond building is dropped and counted; through
  `run_occupancy`, its cell's population is preserved over the remaining
  buildings.
- `run_occupancy` on fixture 6: the building at x = -30 is gone from the
  result, but the edge-cell building inside has the whole-cell share;
  summary counts match the fixture docstring.
- Straddling buildings (spec 11): blocks from `run_blocks` on fixture 6, then
  `attach_occupancy`: the road-centred building has one `block_id`; sum of
  `size_est` over blocks equals sum of `p * y` over buildings (and sum of `p`
  under `measure: buildings`); the building-free blocks have `size_est == 0`.
- `read_layer` bounds: GeoPackage and Parquet, bounds in another CRS, rows
  outside not returned.

### `tests/test_cli.py`

- `natseg occupancy` on `write_fixture("mixed_footprints", tmp_path)`: exit 0;
  `buildings` is the only layer; row count and occupancy columns; the
  population line and the `persons_per_household` note in the output.
- `model: area_bins` prints the `per_bin` note; `measure: buildings` prints
  no note.
- `buildings.source: google` with no path -> exit 1 "not implemented yet".

## 7. Docs

- `docs/decisions.md`: new `## M2` section (below); remove the two Open items
  (resolved by decisions 1 and 2).
- `CHANGELOG.md`: M2 entry (spec Section 12).
- Docstrings: `occupancy/*.py`, `pipeline.py`, `cli.py`, `io.py`,
  `data/buildings.py` and `data/population.py` (fetchers come before the M6
  pilots; M2 reads local files).

## Decisions to record in docs/decisions.md

1. **Population raster required by the raster model.** `population_raster:
   null` with `model: population_raster` is an error when the model runs
   (`measure: households`), until a WorldPop fetcher exists. Same rule as
   OSM features in M1.
2. **Missing filter inputs skip the filter with a warning**: `known_sites`
   without `inputs.known_sites`, `raster` without `inputs.residential_raster`,
   `confidence` on a layer with no `confidence` column. The default filter
   list then works for any building source. A NaN confidence counts as no
   information (kept).
3. **Filters combine by multiplying their probabilities**, which is what
   "applied in sequence, each able to lower p_i" gives for the built-ins.
4. **Every building is located by its representative point**, in the working
   CRS: water drop, raster cells (point reprojected to the raster's CRS; also
   for the residential raster, where 6.4 says centroid), settlement layer,
   study area, block. A point on a polygon edge counts as inside; a point on a
   shared block border goes to the lower `block_id`.
5. **Raster details.** Band 1. Points outside the raster count as nodata.
   Population shares in the report use whole cells touching the study area
   and the buildings (compounds in compound mode) kept in it.
6. **Building load extent**: the whole raster cells touching the study area's
   bounding box for the raster model, else the study area's bounding box;
   rows whose envelope intersects it are read.
7. **Settlement types.** A layer needs a `settlement_type` column; first
   polygon wins on overlap; buildings in no polygon get `"other"`. With no
   source every building is `"all"`. The density rule: buildings within
   250 m of a building's representative point, 20 or more per hectare ->
   `"urban"`, else `"rural"`; the constants are placeholders like `rho`.
8. **Compounds** are clustered over all buildings, including filtered ones.
   A compound takes the geometry and settlement type of its largest building
   (ties to the lowest row). `compound_id` is 1-based.
9. **`natseg occupancy` output** is `natseg_output.gpkg` with one
   `buildings` layer, replacing any existing file (as in M1-17). Building
   sources other than a local file need `inputs.buildings.path` until the
   fetchers exist.
10. **No per-building low/high columns.** With no config input for published
    bounds, `hh_est_low/high` are `low_factor`/`high_factor` times `hh_est`,
    computed in M5. Under `measure: buildings` no households model runs and
    `hh_per_building` is null.

## Verification

```
uv run ruff check .
uv run ruff format --check .
uv run mypy
uv run pytest --cov            # 85% floor, already configured
# CLI smoke run on fixture 6 (outputs/ is git-ignored)
uv run python -c "import sys; sys.path.insert(0, 'tests'); from fixtures import write_fixture; from pathlib import Path; print(write_fixture('mixed_footprints', Path('outputs/smoke-m2')))"
uv run natseg occupancy outputs/smoke-m2/config.yaml
uv run python -c "import geopandas as gpd; b = gpd.read_file('outputs/smoke-m2/out/natseg_output.gpkg', layer='buildings'); print(b[['footprint_area_m2', 'settlement_type', 'p_residential', 'hh_per_building']].describe())"
```

Show the output of each before calling M2 done.
