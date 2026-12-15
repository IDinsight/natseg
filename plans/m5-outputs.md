# Plan: M5 PSU attributes and outputs

Spec: `docs/spec.md` Section 12, milestone M5: full PSU attribute table,
sensitivity bounds, GeoPackage, CSV, summary, manifest. Relevant sections: 4
(nodata counts in `run_summary.md`), 4.3 (manifest records source,
version/download date, licence), 5 (stages 6 `describe_psus` and 7
`write_outputs`), 5.1 (buildings dropped in water reported), 5.6 (`mos`;
excluded area and building counts), 5.7 (every PSU field and the run-level
summary), 5.8 (output files and layers), 6.1 (column-mode missing count
reported), 6.5 (sensitivity bounds; unallocated population and
zero-population shares; config-value note), 8 (`outputs.write_buildings_layer`,
`low_factor`, `high_factor`), 9 (`Result`, `result.write()`, CLI), 10
(licences, ODbL note), 11 (scaling invariance of `hh_est`, determinism), 13.

Out of scope: network fetchers and real data (M6), printable maps,
calibration, METIS/ReCom. **No new config options and no new config
validation rules.** `outputs.write_buildings_layer`, `low_factor` and
`high_factor` already exist (M0).

## Data flow

```
pipeline.run(cfg) -> Result
  started_at = _now()
  run_blocks(cfg)                                  (M1)  units, blocks, borders, features.lines
  run_occupancy(cfg)                               (M2)  buildings, OccupancySummary
  known_sites = read inputs.known_sites if set     (new, for flag_institution)
  build_psus(units, blocks, borders, lines, buildings, cfg, known_sites)   (M4, extended)
      attach / split / attach / merge                    (M2-M4, unchanged)
      attributes.describe_psus(...)                      (new, stage 6; replaces the add_flags call)
  boundaries = boundaries_layer(blocks_run)        (new helper, shared with `natseg blocks`)
  summary = attributes.run_summary(...)            (new, markdown text)
  finished_at = _now()
  manifest = io.build_manifest(cfg, crs, started_at, finished_at)   (new)
  -> Result(..., boundaries, summary, manifest)
Result.write() -> list[Path]                       (stage 7: gpkg, csv, md, json)
```

Where code lives (spec 7 layout):

- `natseg/attributes.py`: `PSU_ATTRIBUTE_COLUMNS`, `NO_FEATURE`, `add_flags`
  (unchanged), `perimeters`, `describe_psus`, `config_values_note` (moved
  from `cli.py`), `run_summary`.
- `natseg/io.py`: output file-name constants, `input_files`, `sha256`,
  `LICENSES`, `data_sources`, `build_manifest`, `write_csv`, plus the
  existing `read_layer` / `write_layers`.
- `natseg/pipeline.py`: `boundaries_layer`, `build_psus(known_sites=...)`,
  `Result` (new fields, new `write`), `run`.
- `natseg/cli.py`: `run` prints the files written; `blocks` uses
  `boundaries_layer`; `_config_values_note` moves to `attributes`.

Import direction (no cycles): `pipeline -> attributes -> io -> config`.
`attributes` needs the `OccupancySummary` type from `pipeline` only for
annotations: import it under `if TYPE_CHECKING:` (the module already has
`from __future__ import annotations`).

---

## 1. `natseg/attributes.py`: the PSU attribute table (stage 6, spec 5.7)

### 1.1 Columns, order, dtypes

One constant, used for the `psus` layer (plus `geometry` last), the CSV, and
the tests:

```python
PSU_ATTRIBUTE_COLUMNS = [
    "psu_id",
    "constraint_unit_id",
    "size_est",
    "hh_est",
    "hh_est_low",
    "hh_est_high",
    "mos",
    "n_buildings",
    "n_buildings_filtered",
    "n_blocks",
    "area_km2",
    "perim_natural_share",
    "perim_by_class",
    "polsby_popper",
    "flag_artificial",
    "flag_multipart",
    "flag_size",
    "flag_large_structures",
    "flag_institution",
    "flag_sensitive",
]
NO_FEATURE = "none"  # perim_by_class key for unit-edge segments with no feature
```

The order is spec 5.7's table order.

| Column | dtype in `Result.psus` | Source and computation |
|---|---|---|
| `psu_id` | `str` (object) | M3, unchanged: `{constraint_unit_id}-{k}`, `k` from 1 in order of each PSU's lowest block id within its unit, `empty` PSUs included (decision M3-7). |
| `constraint_unit_id` | `str` | M3, unchanged. |
| `size_est` | `float64` | M3, unchanged: `math.fsum` of the PSU's partition-node sizes (M3-10), so H_k in the size measure. |
| `hh_est` | `float64` | `measure: households`: equal to `size_est` (H_k = Σ p_i y_i is the central household estimate, spec 6.2). `measure: buildings`: NaN (no household model runs, M2-10). Also equal to `size_est`, not `mos`, for `keep`-mode `empty` PSUs. |
| `hh_est_low` | `float64` | `low_factor * hh_est` (section 2); NaN under `measure: buildings`. |
| `hh_est_high` | `float64` | `high_factor * hh_est`; NaN under `measure: buildings`. |
| `mos` | `float64` | M3, unchanged: `size_est`, except `keep`-mode `empty` PSUs: `max(size_est, floor_mos)` (spec 5.6). |
| `n_buildings` | `int64` | Number of building rows whose `block_id` (assigned after splitting) is a block of this PSU. All kept buildings count, whatever their `p_residential`, including the non-largest buildings of a compound. 0 when none. |
| `n_buildings_filtered` | `float64` | Σ `p_residential` over the same buildings: spec 6.2's "filtered building (or compound) count". In compound mode only each compound's largest building carries `p`, so this counts compounds. In column mode `p` is 0/1, so this counts buildings with a positive value. With the raster filter it can be fractional, hence float. Under `measure: buildings` it equals `size_est` up to summation order. 0.0 when none. |
| `n_blocks` | `int64` | Number of rows of `blocks` with this `psu_id` (final, post-split blocks). |
| `area_km2` | `float64` | `psus.geometry.area / 1e6` (working CRS is projected metres). A multipart PSU sums its parts; holes (e.g. excluded land) are not counted. |
| `perim_natural_share` | `float64` | Section 1.2. |
| `perim_by_class` | `str` (JSON) | Section 1.2. |
| `polsby_popper` | `float64` | `4 * pi * A / P**2` with `A = geom.area`, `P = geom.length` of the dissolved PSU geometry. Shapely sums area and length over all parts of a MultiPolygon (spec: "both summed over all parts") and counts interior rings in `length`. NaN if `P == 0` (cannot happen for a real PSU). |
| `flag_artificial` | `bool` | M4 `add_flags`, unchanged. |
| `flag_multipart` | `bool` | M3, unchanged. |
| `flag_size` | `str` | M3, unchanged (`ok`, `oversize`, `undersize_isolated`, `empty`; greedy never gives plain `undersize`). |
| `flag_large_structures` | `bool` | M4 `add_flags`, unchanged. |
| `flag_institution` | `bool` | Section 1.3. |
| `flag_sensitive` | pandas `"boolean"` (nullable) | Section 2. `<NA>` under `measure: buildings`. |

The same columns, in the same order, go to the `psus` layer and to
`psu_attributes.csv` (section 4.2 says how booleans and missing values
appear in each).

### 1.2 Perimeters: `perimeters(blocks, borders) -> pd.DataFrame`

Input: `blocks` with `block_id`, `psu_id` (string, NA when excluded), and the
post-split border records (`block_id`, `neighbor_id` (Int64, NA on the
unit's outer edge), `boundary_class` (NA where the border is only the unit
edge, M1-15), `length_m`).

1. `psu_of = block_id -> psu_id`. For each border row: `own =
   psu_of[block_id]`, `other = psu_of[neighbor_id]` (NA when `neighbor_id`
   is NA or the neighbour is excluded).
2. A row is on the PSU's perimeter when `own` is not NA and (`other` is NA or
   `other != own`). This is the same test as `add_flags` uses for
   `flag_artificial`; factor it into one private helper
   `_perimeter_rows(blocks, borders) -> (mask, own)` and use it in both
   places. Rows between two blocks of the same PSU are not perimeter.
   (Every internal segment is recorded once from each side, so each
   perimeter segment is counted once, from the PSU's own side.)
3. `key = boundary_class.fillna(NO_FEATURE)`.
4. Per PSU, `length_by_class = groupby([own, key]).length_m.sum()` (use
   `math.fsum` per group, or a plain `sum`; both are deterministic for fixed
   row order).
5. `perim_by_class = json.dumps({k: round(v, 2) for k, v in sorted(...)})`:
   keys sorted alphabetically, metres rounded to 0.01, default separators
   (`", "`, `": "`). Only classes present appear. Example:
   `{"artificial": 100.0, "major_road": 100.0, "minor_road": 100.0, "none": 100.0}`.
6. `perim_natural_share = natural / total`, from the **unrounded** lengths,
   where `total` is the sum over all perimeter rows and `natural` the sum
   over rows whose class is not `artificial` and not null (`NO_FEATURE`).
   A unit edge with no feature is not on any feature, so it is not natural
   (decision 1). NaN if `total == 0`.

Returns a frame indexed by `psu_id` with `perim_by_class` and
`perim_natural_share`. `describe_psus` maps them onto the PSU rows.

Check: the sum of a PSU's perimeter rows equals `geom.length` of its
dissolved geometry (each block's rows cover its outline, `check_borders`),
so `perim_by_class` and `polsby_popper` describe the same outline.

### 1.3 `flag_institution`

`True` when the PSU's geometry intersects any feature of
`inputs.known_sites` (points or polygons): `psus.sindex.query(sites.geometry,
predicate="intersects")` and mark the hit PSU rows. A site on a shared border
flags both PSUs. Uses the layer whenever `inputs.known_sites` is set, whether
or not the `known_sites` residential filter is configured. With no layer
(`known_sites is None`) or an empty one, every PSU is `False` (it contains no
*known* site). Excluded land is not a PSU, so a site there flags nothing.

### 1.4 `describe_psus`

```python
def describe_psus(
    psus: gpd.GeoDataFrame,  # merge.PSU_COLUMNS (from merge_blocks)
    blocks: gpd.GeoDataFrame,  # merged blocks: block_id, psu_id, excluded_id
    borders: gpd.GeoDataFrame,  # post-split border records
    buildings: gpd.GeoDataFrame,  # assigned: block_id, p_residential, hh_per_building
    units: gpd.GeoDataFrame,  # for per-unit target limits
    known_sites: gpd.GeoDataFrame | None,  # already in the working CRS
    cfg: NatsegConfig,
) -> gpd.GeoDataFrame:
    """Stage 6 (spec 5.7): the full PSU attribute table, PSU_ATTRIBUTE_COLUMNS + geometry."""
```

Steps: call `add_flags` (M4, unchanged) for `flag_artificial` and
`flag_large_structures`; compute the other columns as in 1.1-1.3 and
section 2; return `gpd.GeoDataFrame(out[[*PSU_ATTRIBUTE_COLUMNS,
geom]], geometry=geom, crs=psus.crs)`. Row order is unchanged (unit order,
then sequence). Must work on zero PSUs (everything excluded): return an
empty frame with the right columns and dtypes. Per-unit limits come from
`merge.unit_limits(units, cfg.target)`.

Pure, no file access, vectorized (groupbys and one spatial-index query; no
Python loop over geometries).

---

## 2. Sensitivity bounds (spec 6.5)

**No supported input supplies published bounds in v1.** The population
raster is a single band read from a local file, and the config has no
option for lower/upper rasters (adding one is out of scope). So for every
run with `measure: households`, whatever `occupancy.source` or model:

```
hh_est_low  = occupancy.households_per_building.low_factor  * hh_est
hh_est_high = occupancy.households_per_building.high_factor * hh_est
```

This is exactly "multiplying every households-per-building value by
`low_factor`" because H_k = Σ p_i y_i is linear in y. It applies to the
column source too: its values are households per building (decision M2-10
already chose this; restate it under M5 for completeness).

`flag_sensitive` (spec 5.7: low and high "fall on opposite sides of
`target.min` or `target.max`"), with the PSU's unit limits
(`unit_limits`), using the same comparisons as `flag_size` (undersize is
`< min`, oversize is `> max`):

```
flag_sensitive = ((low < min) != (high < min)) or ((low > max) != (high > max))
```

Written with `!=` so it does not depend on `low_factor <= high_factor`
(no validation rule enforces that, and none is added). Computed for every
PSU, `empty` and `undersize_isolated` included. `<NA>` under
`measure: buildings`.

Known answers with the defaults (0.8, 1.25; min 30, max 50): `size_est` 30 →
24 / 37.5 → `True`; 40 → 32 / 50 → `False` (50 is not `> 50`); 45 → 36 /
56.25 → `True`; 37 → 29.6 / 46.25 → `True`; 38 → 30.4 / 47.5 → `False`.

---

## 3. Run summary: `attributes.run_summary` (spec 5.7, 4, 5.1, 5.6, 6.1, 6.5, 10)

```python
def config_values_note(
    cfg: NatsegConfig,
) -> str | None: ...  # moved verbatim from cli._config_values_note


def run_summary(
    cfg: NatsegConfig,
    units: gpd.GeoDataFrame,
    psus: gpd.GeoDataFrame,  # full attribute table
    blocks: gpd.GeoDataFrame,
    buildings: gpd.GeoDataFrame,  # assigned (block_id)
    excluded: gpd.GeoDataFrame,
    occupancy: OccupancySummary,
) -> str:
    """The text of run_summary.md (Markdown)."""
```

`config_values_note` keeps its current text, including the `"Note: "`
prefix, so the existing CLI tests stay unchanged; the summary uses the same
string as a bullet.

No timestamps or absolute paths in the summary, so it is byte-identical
across runs with the same inputs (timestamps live in the manifest only).

### 3.1 Format

Exactly these sections, in this order. Lines marked *(when ...)* are left out
otherwise. Numbers: sizes and `n_buildings_filtered` 2 decimals; CV 2
decimals; shares as percentages with 1 decimal; areas in km² with 4 decimals
(a 400 m² pond is 0.0004); counts as integers; population with thousands
separators and no decimals. A statistic that cannot be computed (no PSUs, or
SD of one PSU, or CV when the mean is 0) prints as `-`.

```markdown
# natseg run summary: {run.name}

natseg {version}; size measure: {households|buildings}; seed {run.seed}.

## PSUs

- PSUs: {n} in {n_units} constraint units
- size_est: mean {mean}, SD {sd}, CV {cv}
- size_est quantiles: min {q0}, 10% {q10}, 25% {q25}, median {q50}, 75% {q75}, 90% {q90}, max {q100}
- Size flags: ok {a}, undersize {b}, oversize {c}, undersize_isolated {d}, empty {e}
- Failing size limits (undersize, oversize, undersize_isolated): {k} of {n} ({share})
- With artificial borders: {k} of {n} ({share})

## Excluded areas                                  (when len(excluded) > 0)

Empty land left out of the frame (spec 5.6). Households there have no chance of selection.

| Constraint unit | Excluded areas | Area (km²) | Buildings | Buildings after filters |
|---|---|---|---|---|
| {unit} | {count} | {area} | {n_buildings} | {n_buildings_filtered} |
| Total | ... | ... | ... | ... |

## Buildings and population

- Buildings: {n_buildings_loaded} loaded, {n_dropped_in_water} dropped inside water polygons, {n_outside_study_area} outside the study area, {n_buildings} kept
- Population raster: {population_total} people in cells touching the study area; {unallocated_share} unallocated (cells with no residential building); {zero_population_share} of buildings in zero-population cells; {n_population_nodata} buildings in nodata cells      (when occupancy.population_total is not None)
- Residential raster: {n_residential_nodata} buildings in nodata cells (residential probability left unchanged)      (when occupancy.n_residential_nodata is not None)
- Occupancy column '{column}': {n_column_missing} buildings had no value and were counted as 0      (when occupancy.source == "column")

## Notes                                           (when there is at least one note)

- {config_values_note(cfg)}                         (when not None)
- Outputs include data derived from {names}, licensed under the ODbL. Share-alike terms may apply to published derived databases.      (when any data source licence is "ODbL")
```

Definitions:

- `n_units = units["constraint_unit_id"].nunique()`.
- Mean, SD, CV, quantiles over **all** PSUs' `size_est` (`empty` ones
  included, as spec 5.7 says "distribution of `size_est`"). SD with
  `ddof=1` (what Stata `summarize` and R `sd()` report on the CSV). CV =
  SD / mean. Quantiles with `numpy.quantile(..., method="linear")` (pandas
  and R type 7 default).
- Size flag counts list all five spec 5.7 values, zeros included.
- "Failing size limits": `flag_size` in `{undersize, oversize,
  undersize_isolated}` (decision 6). `empty` PSUs are counted in the flags
  line but are a user-chosen mode, not a failure.
- Shares: `k / n`; `-` when `n == 0`.
- Excluded areas (spec 5.6, 5.7: "overall and by constraint unit", including
  the `merge`-mode isolated fallback, which already writes to `excluded`):
  one row per constraint unit that has any excluded area, in unit order
  (first-row order of `units["constraint_unit_id"]`), then a `Total` row.
  "Excluded areas" = rows of the `excluded` layer; area = Σ
  `excluded.geometry.area / 1e6`; buildings = building rows whose block has
  a non-null `excluded_id`; "after filters" = Σ `p_residential` over them
  (same definitions as `n_buildings` / `n_buildings_filtered`).
- Population line: `OccupancySummary.population_total`,
  `population_unallocated_share`, `zero_population_share`,
  `n_population_nodata` (M2, already computed).
- ODbL `names`: from `io.data_sources(cfg)` (section 5.3), the display name of
  each source whose licence is `"ODbL"`, joined with " and ":
  `osm` → "OpenStreetMap", `microsoft` → "Microsoft building footprints",
  `overture` → "Overture building footprints".

---

## 4. Outputs (spec 5.8): `Result.write()` and `natseg/io.py`

### 4.1 Files and layers

`Result.write() -> list[Path]` writes to `cfg.run.output_dir` (created if
missing) and returns the paths written, in this order:

1. `natseg_output.gpkg` (`write_layers`, which replaces any existing file),
   layers in this order:
   - `psus`: `PSU_ATTRIBUTE_COLUMNS` + geometry.
   - `blocks`: as M3/M4 (`block_id`, `constraint_unit_id`, `area_m2`,
     `size_est`, `psu_id`, `excluded_id`, geometry). Unchanged.
   - `boundaries`: `Result.boundaries` (section 4.3).
   - `excluded`: only when `len(excluded) > 0`. Columns unchanged
     (`excluded_id`, `constraint_unit_id`, `size_est`, geometry).
   - `buildings`: only when `cfg.outputs.write_buildings_layer`. Every kept
     building with all its columns (including `p_residential`,
     `hh_per_building`, `block_id`, and `compound_id` in compound mode) plus
     `psu_id` (string; NA for buildings in excluded blocks or in no block).
2. `psu_attributes.csv` (`io.write_csv`, section 4.2).
3. `run_summary.md`: `Result.summary`, UTF-8, ending with a newline.
4. `run_manifest.json`: `json.dumps(Result.manifest, indent=2,
   ensure_ascii=False) + "\n"`, UTF-8.

File-name constants in `io.py`: `OUTPUT_GPKG` (exists),
`ATTRIBUTES_CSV = "psu_attributes.csv"`, `SUMMARY_MD = "run_summary.md"`,
`MANIFEST_JSON = "run_manifest.json"`.

### 4.2 `io.write_csv(psus, path)`

`pd.DataFrame(psus[PSU_ATTRIBUTE_COLUMNS])`, with every boolean column
written as 0/1 (plain `bool` → `int64`; nullable `flag_sensitive` →
`Int64`, so `<NA>` stays missing), then `to_csv(path, index=False,
lineterminator="\n", encoding="utf-8")`. Missing values (NaN, `<NA>`)
are written as empty cells, which Stata and R read as missing. Floats use
pandas' default (shortest round-trip) formatting. Header = exactly
`PSU_ATTRIBUTE_COLUMNS`.

0/1 matches how GeoPackage stores booleans (integer fields with a boolean
subtype; a nullable boolean column round-trips as a boolean field with NULL,
checked with pyogrio), so the CSV and the layer hold the same values, and
both Stata and R load the CSV columns as numeric (decision 5).

### 4.3 `boundaries` layer

`pipeline.boundaries_layer(blocks_run: BlocksResult) -> gpd.GeoDataFrame`:
`blocks_run.features.lines.clip(blocks_run.study_area.union_all())`, the
code now inline in `cli.blocks`. Columns `boundary_class`, `strength`,
`barrier`, geometry. `natseg blocks` and `natseg run` both use this helper,
so the two commands write the same `boundaries` layer: the classified
feature lines of every class, including those held back for splitting.
Artificial borders are not lines in this layer; they appear as block and PSU
outlines and in `perim_by_class` (decision 8).

### 4.4 `Result`

```python
@dataclass(frozen=True)
class Result:
    config: NatsegConfig
    crs: pyproj.CRS
    units: gpd.GeoDataFrame
    blocks: gpd.GeoDataFrame
    borders: gpd.GeoDataFrame
    buildings: gpd.GeoDataFrame
    psus: gpd.GeoDataFrame  # now PSU_ATTRIBUTE_COLUMNS + geometry
    excluded: gpd.GeoDataFrame
    occupancy: OccupancySummary
    boundaries: gpd.GeoDataFrame  # new
    summary: str  # new: run_summary.md text
    manifest: dict[str, Any]  # new: run_manifest.json content

    def write(self) -> list[Path]: ...
```

`summary` and `manifest` are built in `run()`, so `result.write()`
serializes exactly what `result.summary` / `result.manifest` show, and
calling `write()` twice writes the same files (decision 9).

### 4.5 `pipeline.run` and `build_psus`

- `build_psus(units, blocks, borders, lines, buildings, cfg, known_sites=None)`:
  the new keyword defaults to None so every existing test call still works.
  It replaces the `attributes.add_flags(...)` call with
  `attributes.describe_psus(merged.psus, merged.blocks, cut.borders,
  assigned, units, known_sites, cfg)`. `Psus.psus` is now the full table.
- `run(cfg)`:
  1. `started_at = _now()` where `_now()` returns
     `datetime.now(UTC).isoformat(timespec="seconds")`, e.g.
     `"2026-12-15T10:42:07+00:00"`.
  2. `run_blocks`, `run_occupancy` (unchanged).
  3. `known_sites = to_crs(read_layer(p), crs, name="known sites")` when
     `cfg.inputs.known_sites` is set, else None. (`run_occupancy` reads it
     too, only for the filter; reading twice is fine, as for the study area.)
  4. `build_psus(..., known_sites=known_sites)`.
  5. `boundaries = boundaries_layer(blocks_run)`.
  6. `summary = attributes.run_summary(cfg, units, psus, blocks, buildings,
     excluded, occ.summary)`.
  7. `finished_at = _now()`; `manifest = io.build_manifest(cfg, crs,
     started_at, finished_at)`.
- Update module docstrings (`pipeline`, `attributes`, `io`, `cli`, `merge`'s
  `_psu_table` "M5 adds the rest" comment) to describe M5 as done.

---

## 5. Manifest: `io.build_manifest` (spec 5.8, 4.3, 10)

### 5.1 Content

```json
{
  "natseg_version": "0.1.0",
  "started_at": "2026-12-15T10:42:07+00:00",
  "finished_at": "2026-12-15T10:42:19+00:00",
  "seed": 20261214,
  "working_crs": "EPSG:32632",
  "config": { "...": "cfg.model_dump(mode=\"json\"): every key, defaults filled in" },
  "inputs": {
    "inputs.study_area": {
      "path": "/abs/path/study_area.gpkg",
      "files": [{"path": "/abs/path/study_area.gpkg", "sha256": "..."}]
    },
    "inputs.buildings.path": { "path": "...", "files": [ ... ] }
  },
  "data_sources": {
    "buildings": {"source": "google", "version": null, "license": "CC BY 4.0"},
    "features": {"source": "osm", "version": null, "license": "ODbL"},
    "population": {"source": "worldpop", "version": null, "license": "CC BY 4.0"}
  }
}
```

- `natseg_version`: `importlib.metadata.version("natseg")`. Do not import
  `natseg.__version__` in `io` (circular: `natseg/__init__` imports
  `pipeline`, which imports `io`).
- `seed`: `cfg.run.seed` (also inside `config`; spec 5.8 lists it
  separately).
- `working_crs`: `crs.to_string()`, the CRS `run.crs: auto` resolved to.
- `config`: `cfg.model_dump(mode="json")`, the full resolved config. Paths
  appear as written (relative to the working directory, decision M0-1);
  `inputs` gives them absolute. `NatsegConfig.model_validate(manifest["config"])`
  must equal `cfg` (tested).
- `inputs`: one entry per item of `cfg.local_input_paths()` (study area,
  constraint units, buildings, features, known sites, population raster,
  residential raster, calibration, settlement-types layer, custom OSM tag
  map, whichever are set), keyed by config location, in that method's
  order. `path` is `str(Path(p).resolve())`; `files` from 5.2.
- `data_sources`: section 5.3.
- Key order as shown; `json.dumps` keeps insertion order.

### 5.2 Hashes: `input_files(path) -> list[Path]` and `sha256(path) -> str`

- `sha256(path)`: `hashlib.file_digest(f, "sha256").hexdigest()` on the
  file opened in binary mode (Python 3.11+, streams the file; buildings
  files can be gigabytes).
- `input_files(path)`, all results resolved to absolute paths and sorted by
  path string:
  - a directory (e.g. a FileGDB or a partitioned Parquet dataset): every
    regular file under it, recursively;
  - a `.shp` file (case-insensitive suffix): every regular file in the same
    folder whose name is `<stem>.<anything>` (`glob(glob.escape(stem) +
    ".*")`), so `.shp`, `.shx`, `.dbf`, `.prj`, `.cpg`, `.shp.xml` and the
    rest are each hashed;
  - any other existing file: `[path]`;
  - a path that does not exist (e.g. `inputs.calibration`, which nothing
    reads yet): `[]`.
- Each file's entry is `{"path": str, "sha256": hex}`. No combined hash:
  per-file hashes are simpler and say which sidecar changed.

### 5.3 Data sources and licences: `LICENSES` and `data_sources(cfg)`

Buildings and boundary features have a `source` in the config. The
population raster has none, but spec 4.2 and 10 make WorldPop its default
product with a stated licence, so it gets an entry too (spec 10: "the run
manifest records the license of each data source"):

```python
LICENSES = {
    ("buildings", "google"): "CC BY 4.0",
    ("buildings", "microsoft"): "ODbL",
    ("buildings", "overture"): "ODbL",
    (
        "buildings",
        "ecopia",
    ): "Ecopia restricted humanitarian licence (user supplies the files and is responsible for compliance)",
    ("features", "osm"): "ODbL",
    ("population", "worldpop"): "CC BY 4.0",
}
```

`data_sources(cfg) -> dict[str, dict[str, str | None]]` returns
`{"buildings": {...}, "features": {...}}`, each `{"source": <cfg source>,
"version": None, "license": LICENSES.get((kind, source))}`, plus
`"population": {"source": "worldpop", "version": None, "license": "CC BY 4.0"}`
when `cfg.inputs.population_raster` is set (it is then also listed under
`inputs`). A `file` source gets `license: null` (the user's own data;
natseg cannot know its licence).

- A local file with `source: google` (or `osm`, ...) is recorded with that
  source's licence: the source says where the file came from.
- `version` is `null` for every local file. Spec 4.3 asks fetchers to record
  a version or download date; there are no fetchers until M6, and a local
  file carries no reliable version. The SHA-256 in `inputs` identifies it.
- The population raster has no `source` key, so a local raster is recorded
  as spec 10's default, WorldPop under CC BY 4.0. Mark this
  `# ASSUMPTION:` in the code: no config key says which product the file
  is, and adding one is out of scope. No entry for the residential raster
  (spec 10 gives it no default licence).
- Overture is not in spec 10's list. Its buildings theme is distributed under
  the ODbL; mark this `# ASSUMPTION:` in the code.

### 5.4 Determinism

Everything in the manifest except `started_at` and `finished_at` is a
function of the config and the input bytes. Determinism tests drop those two
keys and compare the rest with `==`.

---

## 6. CLI (`natseg/cli.py`)

`run`:

```
Wrote 12 PSUs in 2 constraint units to {output_dir}:
  {output_dir}/natseg_output.gpkg
  {output_dir}/psu_attributes.csv
  {output_dir}/run_summary.md
  {output_dir}/run_manifest.json
PSU size flags: ok 10, oversize 1, undersize_isolated 1, empty 0
Excluded 1 empty areas (layer `excluded`).          (when any)
Note: household estimates rest on config values (...)   (when config_values_note is not None)
```

One line per path returned by `result.write()`. The size-flag, excluded and
note lines are unchanged from M3. The note satisfies spec 6.5/8 ("the CLI
states this in its output"); the summary repeats it.

`blocks`: replace the inline clip with `pipeline.boundaries_layer(result)`;
output unchanged.

`occupancy`: unchanged, except it imports `config_values_note` from
`attributes`.

Update the module docstring (`run` is the full pipeline now).

---

## 7. Tests

All synthetic, no network. **No new end-to-end pipeline runs** except where
noted: new assertions go onto runs that already exist (`grid_run` module
fixture, `test_deterministic`, `test_roadless_rural_end_to_end`,
`test_footpath_settlement_end_to_end`, `test_scaling_invariance`,
`test_fixture6_empty_modes`, `test_run_grid_town`). Known-answer attribute
tests call `describe_psus` on hand-built frames in milliseconds. The suite
should stay near its current ~75 s.

### 7.1 `tests/test_attributes.py` (hand-built, fast)

Add a builder for a small known case, reusing the existing `blocks` /
`borders` helpers' style but with real geometry and `length_m`. Local
coordinates are enough (no CRS needed; areas in m²).

**Case "two squares"**: unit `box(0, 0, 200, 100)`; block 1 =
`box(0, 0, 100, 100)`, block 2 = `box(100, 0, 200, 100)`. Border rows (each
100 m): block 1: bottom `minor_road`, top `major_road`, left null class
(unit edge, `neighbor_id` NA), right `artificial` with neighbour 2; block 2:
bottom `minor_road`, top `major_road`, right `river` (unit edge), left
`artificial` with neighbour 1. Buildings (2 x 2 m) in block 1: `(p, y)` =
`(1, 10)`, `(1, 20)`, `(0, 5)`; in block 2: `(1, 40)`. `psus` input from M3
form (`psu_id`, `constraint_unit_id`, `size_est`, `mos`, `flag_size`,
`flag_multipart`, geometry) with sizes 30 and 40.

Tests:

1. **Separate PSUs** (`1-1` = block 1, `1-2` = block 2):
   - `perim_by_class`: `1-1` → `{"artificial": 100.0, "major_road": 100.0,
     "minor_road": 100.0, "none": 100.0}`; `1-2` → `{"artificial": 100.0,
     "major_road": 100.0, "minor_road": 100.0, "river": 100.0}` (exact JSON
     strings).
   - `perim_natural_share`: 0.5 and 0.75.
   - `polsby_popper` ≈ π/4 ≈ 0.7854 for both (spec: "a square about
     0.79"); `area_km2` == 0.01.
   - `n_buildings` 3 and 1; `n_buildings_filtered` 2.0 and 1.0; `n_blocks`
     1 and 1.
   - `hh_est` == `size_est`; `hh_est_low` 24.0 / 32.0; `hh_est_high` 37.5 /
     50.0; `flag_sensitive` True / False.
2. **One PSU** (both blocks `1-1`, size 70): the internal artificial
   rows are not perimeter: `perim_by_class` `{"major_road": 200.0,
   "minor_road": 200.0, "none": 100.0, "river": 100.0}`;
   `perim_natural_share` 4/6; `n_blocks` 2; `polsby_popper` =
   4π·20000/600² ≈ 0.6981; `flag_artificial` False.
3. **Multipart PSU**: two separate squares `box(0,0,100,100)` and
   `box(200,0,300,100)` in one PSU (geometry a MultiPolygon, all rows unit
   edges): `polsby_popper` = 4π·20000/800² = π/8 ≈ 0.3927; perimeter totals
   800 m.
4. **Perimeter matches the outline**: for cases 1-3, the sum of the
   `perim_by_class` values equals `geometry.length` (abs 0.01 per class).
5. **flag_sensitive at both limits** (parametrized over `size_est` with
   default limits min 30, max 50 and factors 0.8 / 1.25):
   30 → True (24 < 30 ≤ 37.5); 40 → False (32, 50); 45 → True (36, 56.25 >
   50); 50 → True (40, 62.5 > 50); 25 → True (20 < 30 ≤ 31.25); 20 → False
   (16 and 25 both < 30). Plus one case with `low_factor: 0.5, high_factor:
   2` in the config (size 40 → 20 / 80 → True) to show the factors come from
   config.
6. **flag_institution**: known sites as (a) a point inside block 1 → `1-1`
   True, `1-2` False; (b) a point on the shared border x = 100 → both True;
   (c) a polygon overlapping block 2 only → `1-2` only; (d) `None` → all
   False.
7. **measure: buildings** (config `target: {measure: buildings, ...}` with
   valid limits): `hh_est`, `hh_est_low`, `hh_est_high` all NaN;
   `flag_sensitive` all `<NA>` with dtype `boolean`;
   `n_buildings_filtered` still Σ p.
8. **Compound mode values**: three buildings in one block, largest with
   `p = 1, y = 2`, the other two `p = 0, y = 0` (as spec 6.6 stores them):
   `n_buildings` 3, `n_buildings_filtered` 1.0.
9. **keep-mode empty PSU**: an input row with `flag_size = "empty"`,
   `size_est = 0.2`, `mos = 1.0`: `hh_est` 0.2 (not `mos`), `mos` 1.0
   unchanged.
10. **Columns and dtypes**: output columns are `PSU_ATTRIBUTE_COLUMNS` +
    `geometry`; dtypes as in the table in 1.1. Zero-row input gives zero
    rows with the same columns.

Run-summary unit tests (call `run_summary` with hand-built frames and an
`OccupancySummary`):

11. Headings `## PSUs`, `## Buildings and population` always; `## Excluded
    areas` only with a non-empty `excluded`; `## Notes` only when a note
    applies.
12. Known numbers on sizes [30, 40, 50]: `mean 40.00, SD 10.00, CV 0.25`,
    `median 40.00`, `min 30.00`, `max 50.00`.
13. One PSU: `SD -`; zero PSUs: `PSUs: 0 ...`, stats `-`, no exception.
14. ODbL note present with `features.source: osm` (names "OpenStreetMap")
    and with `buildings.source: microsoft`; absent when both are `file`.
15. Population and nodata lines appear only when the `OccupancySummary`
    fields are set; column-missing line only with `occupancy.source:
    column`.

`config_values_note` tests move with the function (the existing CLI tests
for the note still pass unchanged).

### 7.2 `tests/test_io.py` (new, fast)

1. `sha256` of a file containing `b"abc"` equals
   `ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad`.
2. Shapefile: write a 2-row GeoDataFrame with `to_file(tmp/"x.shp")`;
   `input_files(tmp/"x.shp")` lists every `x.*` file (at least `.shp`,
   `.shx`, `.dbf`, `.prj`), sorted, and not an unrelated `y.shp` in the
   same folder.
3. Directory input: two files in nested folders, both listed. Missing path:
   `[]`.
4. `data_sources`: `google` → `"CC BY 4.0"`, `microsoft` → `"ODbL"`, `osm`
   → `"ODbL"`, `file` → `None`; `version` is `None`. A `population` entry
   (`worldpop`, `"CC BY 4.0"`) only when `inputs.population_raster` is set.
5. `build_manifest` on a config pointing at small files in `tmp_path`: keys
   in the documented order; `natseg_version == natseg.__version__`; `seed`;
   `working_crs`; `NatsegConfig.model_validate(m["config"]) == cfg`;
   `inputs` keys equal `cfg.local_input_paths()` keys, each `path`
   absolute and each file's `sha256` equal to `hashlib.sha256(bytes)`;
   `json.dumps(m)` succeeds.
6. `write_csv`: header equals `PSU_ATTRIBUTE_COLUMNS`; booleans written as
   0/1; NaN and `<NA>` as empty cells.

### 7.3 `tests/test_pipeline_invariants.py` (extend existing runs only)

- `grid_run` (module fixture), new test functions on it (no rerun):
  - Grid town reads `hh` with p = 1 for hh > 0 and one building per block:
    for every PSU `n_buildings == n_blocks`, `n_buildings_filtered ==
    n_blocks`, `hh_est == size_est`.
  - Σ `area_km2` + Σ excluded area / 1e6 == 0.36 (approx, rel 1e-9).
  - For every PSU, Σ `perim_by_class` values ≈ `geometry.length` (abs
    0.01 × number of classes); keys ⊆ configured class names ∪ {"none"};
    no `"artificial"` key (no splits in grid town); `flag_institution` all
    False (no known sites); `0 < polsby_popper <= 1`.
  - `grid_run.summary` contains `## Excluded areas` with a row for unit `1`
    (`| 1 | 1 | 0.0004 | 0 | 0.00 |`) and a `Total` row; "dropped inside
    water polygons" line present; no ODbL note (features `source: file`).
  - `result.write()` to the fixture's output dir: returns the four paths,
    all exist; gpkg layers == {`psus`, `blocks`, `boundaries`, `excluded`};
    `psus` layer columns == `PSU_ATTRIBUTE_COLUMNS + ["geometry"]`; CSV
    header == `PSU_ATTRIBUTE_COLUMNS`; CSV and layer values agree
    column by column (read the CSV with `dtype={"psu_id": str,
    "constraint_unit_id": str}`, compare booleans as 0/1 and floats with
    `pytest.approx`).
  - Buildings layer: `dataclasses.replace(grid_run, config=<cfg with
    outputs.write_buildings_layer true and output_dir under tmp_path>)`,
    `.write()`: a `buildings` layer exists with `psu_id`, one row per
    kept building, and `psu_id` matches `blocks`' `psu_id` via `block_id`.
    (No rerun: `write()` only serializes.)
- `test_deterministic` (already runs grid town twice): also
  `grid_run.write()`, copy the output dir aside (`shutil.copytree`),
  `again.write()`, then: CSV bytes equal; `run_summary.md` bytes equal;
  manifests equal after dropping `started_at` and `finished_at`; every gpkg
  layer equal via `gpd.read_file` + `assert_geodataframe_equal`. (GeoPackage
  files are not compared byte for byte: SQLite pages and `gpkg_contents`
  carry write times.) Also `assert_geodataframe_equal(grid_run.psus,
  again.psus)` already covers the in-memory table.
- `test_roadless_rural_end_to_end`: `flag_sensitive` is True exactly for
  the four PSUs of 37 (29.6 < 30) and False for the four of 38;
  `perim_by_class` of every PSU has an `"artificial"` key;
  `perim_natural_share < 1`.
- `test_footpath_settlement_end_to_end`: three PSUs of 40, `flag_sensitive`
  all False (50 is not above max 50).
- `test_scaling_invariance` (spec 11: scaling `hh_est`): add
  `hh_est`, `hh_est_low`, `hh_est_high` of the doubled run == 2 × base
  (exact: factor 2); `flag_sensitive`, `n_buildings`, `n_blocks`,
  `area_km2`, `perim_by_class`, `perim_natural_share`, `polsby_popper`,
  `flag_institution` equal; `n_buildings_filtered` equal (column mode, p is
  0/1 in both).
- `test_fixture6_empty_modes`, `exclude` branch only: `r.summary` contains
  "20 loaded, 1 dropped inside water polygons, 1 outside the study area, 18
  kept", "580 people", "15.5% unallocated", "11.1% of buildings in
  zero-population cells", "1 buildings in nodata cells", and an `## Excluded
  areas` table whose `Total` row has 3 areas and 0 buildings; the population
  raster config note is under `## Notes`.

### 7.4 `tests/test_cli.py`

- `test_run_grid_town`: output contains `Wrote {n} PSUs in 2 constraint
  units to {out_dir}:` and one line for each of the four files; all four
  exist; gpkg layers == {`psus`, `blocks`, `boundaries`, `excluded`};
  `psus` columns == `PSU_ATTRIBUTE_COLUMNS + ["geometry"]` (replace the M4
  list).
- `test_run_roadless_rural`, `test_run_isolated_keep_has_no_excluded_layer`:
  update the expected layer sets (add `boundaries`) and the "Wrote ..."
  line.
- `test_blocks_grid_town`: unchanged (the refactor keeps its output).

---

## 8. Docs

- `docs/decisions.md`: new `## M5` section with the decisions below. Leave
  the M1-15 text as it is; M5-1 resolves it and says so.
- `CHANGELOG.md`: M5 entry at the top (spec 12), e.g.:
  - `natseg.attributes.describe_psus` (stage 6): the full spec 5.7 PSU
    table: `hh_est`, `hh_est_low`/`hh_est_high` (from `low_factor` /
    `high_factor`; no input supplies published bounds in v1), building
    counts, `n_blocks`, `area_km2`, `perim_natural_share`,
    `perim_by_class`, `polsby_popper`, `flag_institution`,
    `flag_sensitive`.
  - `run_summary.md`: PSU size distribution, size and artificial-border
    shares, excluded area and building counts by constraint unit, building
    drops, population mismatches and nodata counts, config-value and ODbL
    notes.
  - `run_manifest.json`: resolved config, natseg version, working CRS,
    input paths with per-file SHA-256 (Shapefile sidecars and directories
    included), data sources and licences, seed, timestamps.
  - `Result` gains `boundaries`, `summary`, `manifest`; `Result.write()` and
    `natseg run` write `natseg_output.gpkg` (`psus`, `blocks`, `boundaries`,
    `excluded` when any, `buildings` when `outputs.write_buildings_layer`),
    `psu_attributes.csv`, `run_summary.md`, `run_manifest.json`.
  - Design decisions in `docs/decisions.md` under M5.
  - Still to come: data fetchers and the real-data pilots (M6).
- `README.md`: status M5; describe the four output files and the `psus`
  columns by pointing at spec 5.7 rather than listing every column; drop
  "the full PSU attribute table and outputs (M5) are still to come".

## Decisions to record in docs/decisions.md (M5)

1. **Perimeters** come from the border records: a PSU's perimeter is every
   border row of its blocks that faces no block, another PSU's block, or
   excluded land. Unit-edge segments with no feature (M1-15) are keyed
   `"none"` in `perim_by_class` and are not natural in
   `perim_natural_share`, as they lie on no visible feature.
   `perim_by_class` has sorted keys and lengths rounded to 0.01 m; the share
   uses unrounded lengths. `polsby_popper` uses the dissolved geometry's
   area and length, so interior rings (around excluded land) count as
   perimeter.
2. **Building counts.** `n_buildings` counts building rows in the PSU;
   `n_buildings_filtered` is Σ `p_residential`, spec 6.2's filtered building
   (or compound) count: one per compound in compound mode, fractional with
   the raster filter.
3. **Sensitivity.** No supported input publishes population bounds, so
   `hh_est_low/high` are always `low_factor`/`high_factor` × `hh_est`
   (as M2-10), for every households run including the column source;
   `hh_est = size_est`. `flag_sensitive` uses the PSU's unit limits and
   `flag_size`'s comparisons: `(low < min) != (high < min)` or `(low > max)
   != (high > max)`.
4. **`flag_institution`**: the PSU intersects any feature of
   `inputs.known_sites`, whether or not the `known_sites` filter runs;
   `False` everywhere without that input.
5. **CSV encoding**: same columns as the `psus` layer without geometry;
   booleans as 0/1 (as GeoPackage stores them; numeric in Stata and R);
   missing values as empty cells.
6. **Summary statistics**: over all PSUs, `empty` included; SD with
   `ddof=1`; linear quantiles at 0, 10, 25, 50, 75, 90, 100%. "Failing size
   limits" means `undersize`, `oversize`, or `undersize_isolated`; `empty`
   is a chosen mode and is only counted. The summary has no timestamps, so
   it is identical across runs.
7. **Manifest inputs and licences.** Every path from `local_input_paths()`
   is recorded absolute, with a SHA-256 per file: all `<stem>.*` files for
   a Shapefile, all files under a directory, none for a missing path.
   Licences are recorded for buildings and features from their `source`
   (a local file with `source: google` gets CC BY 4.0); `file` sources get
   null; `version` is null for local files (no fetchers yet; the hash
   identifies the file). The population raster has no `source` key; when it
   is set it is recorded as spec 10's default, WorldPop under CC BY 4.0
   (an assumption: the config cannot say otherwise). Overture buildings are recorded as ODbL
   (not in spec 10's list). Timestamps `started_at` / `finished_at` are UTC
   ISO 8601 to the second, set by `run()`; the manifest also records the
   resolved working CRS.
8. **Output layers.** `boundaries` is the same layer `natseg blocks`
   writes (classified feature lines of every class, clipped to the study
   area); artificial borders are not added as lines. The optional
   `buildings` layer is every kept building with its columns plus
   `psu_id`.
9. **`Result.summary`** is the Markdown text and **`Result.manifest`** the
   JSON-ready dict, both built by `run()`; `write()` only serializes them
   and returns the paths written.

## Verification

```
uv run ruff check .
uv run ruff format --check .
uv run mypy
uv run pytest --cov            # 85% floor, already configured; suite should stay near 75 s
# CLI smoke run on fixture 6 with exclusions, the population raster, and the buildings layer
uv run python -c "import sys; sys.path.insert(0, 'tests'); from fixtures import write_fixture; from pathlib import Path; print(write_fixture('mixed_footprints', Path('outputs/smoke-m5'), {'empty_blocks': {'mode': 'exclude'}, 'outputs': {'write_buildings_layer': True}}))"
uv run natseg run outputs/smoke-m5/config.yaml
ls -l outputs/smoke-m5/out
uv run python -c "import pyogrio; print(pyogrio.list_layers('outputs/smoke-m5/out/natseg_output.gpkg'))"
head -5 outputs/smoke-m5/out/psu_attributes.csv
cat outputs/smoke-m5/out/run_summary.md
uv run python -c "import json; m = json.load(open('outputs/smoke-m5/out/run_manifest.json')); print(json.dumps({k: v for k, v in m.items() if k != 'config'}, indent=2))"
# and the grid town run, for the excluded-areas table and a multi-unit summary
uv run python -c "import sys; sys.path.insert(0, 'tests'); from fixtures import write_fixture; from pathlib import Path; print(write_fixture('grid_town', Path('outputs/smoke-m5-grid')))"
uv run natseg run outputs/smoke-m5-grid/config.yaml
cat outputs/smoke-m5-grid/out/run_summary.md
```

Expected: fixture 6 lists the four files; layers `psus`, `blocks`,
`boundaries`, `excluded`, `buildings`; the CSV header is
`PSU_ATTRIBUTE_COLUMNS`; the summary shows 20 loaded / 1 in water / 1
outside / 18 kept, 580 people, 15.5% unallocated, 11.1% zero-population, 1
in nodata cells, three excluded areas with 0 buildings, and the
persons-per-household note; the manifest lists each input with a hash and
`data_sources` with `source: file`, `license: null` for buildings and
features and `worldpop` / `CC BY 4.0` for the population raster. Grid town shows two
constraint units and one excluded area of 0.0004 km² in unit 1. Show the
output of each command before calling M5 done.
