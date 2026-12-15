# Plan: M1 Blocks

Spec: `docs/spec.md` Section 12, milestone M1: feature classification, topology
cleaning, polygonization, sliver merging, `natseg blocks` command, tested on
fixtures 1 (grid town) and 5 (dirty topology). Relevant sections: 4, 5.1, 5.2,
7, 8 (`boundaries`, default OSM tag map), 9, 11, 13.

Out of scope: occupancy, splitting, partitioning, the dual graph, the full
output set and manifest (M5), and network fetchers (osmnx, Geofabrik
download). `natseg.data.*` and `natseg fetch` stay as they are. No new config
options and no new config validation rules.

## Data flow

```
config ─► pipeline.run_blocks(cfg)
            io.read_layer(study_area / constraint_units / features.path)
            crs.select_crs(study_area, cfg.run.crs) ─► crs.to_crs(each layer)
            blocks.prepare_units(study_area, constraint_units, id_field)  ─► units
            features.prepare_features(features, study_area, cfg.boundaries) ─► PreparedFeatures(lines, water)
            blocks.build_blocks(units, prepared.lines, cfg.boundaries)      ─► Blocks(blocks, borders)
cli.blocks ─► io.write_layers(output_dir / "natseg_output.gpkg", {"blocks", "boundaries"})
```

Every stage function is pure: GeoDataFrames plus a config model in, new
GeoDataFrames out, no file access (spec Section 5). All geometry is in the
working projected CRS, in meters.

## 1. `natseg/io.py` (inputs and outputs)

Update the docstring to "Reading input layers and writing outputs".

- `class InputError(Exception)`: a user input problem (missing file, no CRS,
  features not available). The CLI turns it into a message and exit code 1.
- `read_layer(path: Path) -> gpd.GeoDataFrame`: `gpd.read_parquet(path)` when
  the suffix is `.parquet` or `.geoparquet`, else
  `gpd.read_file(path, engine="pyogrio")` (GeoPackage, Shapefile, GeoJSON).
  Missing file raises `InputError`. Multi-layer GeoPackages: first layer
  (pyogrio's default).
- `OUTPUT_GPKG = "natseg_output.gpkg"`.
- `write_layers(path: Path, layers: Mapping[str, gpd.GeoDataFrame]) -> None`:
  create the parent directory, delete `path` if it exists (so no stale layers
  from an earlier run survive), then `gdf.to_file(path, layer=name,
  driver="GPKG", engine="pyogrio")` for each layer.

## 2. `natseg/crs.py`

- `utm_crs(lon: float, lat: float) -> pyproj.CRS`: zone
  `int((lon + 180) // 6) + 1`, clamped to 1..60; EPSG `32600 + zone` if
  `lat >= 0` else `32700 + zone`. No Norway/Svalbard exceptions.
- `select_crs(study_area: gpd.GeoDataFrame, setting: Literal["auto"] | int)
  -> pyproj.CRS`: an int gives `pyproj.CRS.from_epsg(setting)`. `"auto"`:
  `study_area.to_crs(4326).union_all().centroid`, then `utm_crs(x, y)`. Uses
  the shapely centroid (no geopandas geographic-CRS warning). The study area
  must have a CRS (`InputError` otherwise).
- `to_crs(gdf: gpd.GeoDataFrame, crs: pyproj.CRS, *, name: str)
  -> gpd.GeoDataFrame`: `InputError(f"{name} has no CRS")` if `gdf.crs is
  None`, else `gdf.to_crs(crs)`.

## 3. `natseg/features.py` (spec 5.1)

### Expected input columns

A features layer (read from `inputs.features.path`, any of the four formats)
has a geometry column (LineString, MultiLineString, Polygon, MultiPolygon;
points are dropped) and string OSM tag columns named after the OSM keys:

| Column | Used for |
|---|---|
| `highway`, `railway`, `waterway`, `natural` | classification (default tag map) |
| `tunnel`, `covered` | dropped when the value is `yes` |
| `disused`, `abandoned` | dropped when the value is `yes` |

Every column is optional; a missing column is treated as all null. Values are
compared exactly (OSM values are lowercase). Other columns are ignored. This is
the shape osmnx and `ogr2ogr` exports of OSM produce. A user tag map may name
other keys; those columns are then read the same way.

### Constants and types

- `DEFAULT_OSM_TAG_MAP: dict[str, dict[str, tuple[str, ...]]]`, class ->
  key -> values, exactly the Section 8 table, e.g.
  `"river": {"waterway": ("river", "riverbank"), "natural": ("water",)}`,
  `"major_road": {"highway": ("motorway", "trunk", "primary", "motorway_link",
  "trunk_link", "primary_link")}`, `"track": {"highway": ("track", "service")}`.
- `LIFECYCLE_VALUES = ("proposed", "construction", "abandoned", "disused")`.
- `@dataclass(frozen=True) class PreparedFeatures: lines: gpd.GeoDataFrame;
  water: gpd.GeoDataFrame`.
- `lines` columns: `boundary_class: str`, `strength: int`, `barrier: bool`,
  `geometry` (LineString). One row per noded segment, no overlaps, no
  duplicate segments.
- `water` columns: `geometry` (Polygon/MultiPolygon), unclipped. Kept for M2's
  building drop (spec 5.1); M1 only returns it.

### Functions (in pipeline order)

1. `load_tag_map(setting: Literal["default"] | Path,
   classes: Mapping[str, BoundaryClass]) -> dict[str, dict[str, tuple[str, ...]]]`.
   `"default"` returns `DEFAULT_OSM_TAG_MAP`. A path is read with
   `yaml.safe_load` in the same shape (class -> key -> list of values) and
   replaces the default entirely (spec Section 8). A class name not in
   `classes` raises `InputError` (strength lookup would fail otherwise).
2. `drop_invisible(features: gpd.GeoDataFrame) -> gpd.GeoDataFrame`: drop rows
   where `tunnel == "yes"`, `covered == "yes"`, `disused == "yes"`,
   `abandoned == "yes"`, or any of `highway`/`railway`/`waterway` is in
   `LIFECYCLE_VALUES` (OSM's `highway=construction`, `railway=abandoned`,
   ...). Log counts per reason at INFO.
3. `water_polygons(features) -> gpd.GeoDataFrame`: polygonal rows with
   `natural == "water"` or a non-null `waterway`. Decided on tags, not class,
   so it does not depend on the tag map.
4. `classify(features, tag_map, classes) -> gpd.GeoDataFrame`: build a long
   lookup table (key, value, class); for each key column present,
   `features[key].map(...)` to candidate classes; when a feature matches more
   than one class, keep the best by `class_rank` (below). Add
   `boundary_class`, `strength`, `barrier` from `classes`. Unmatched rows are
   dropped (count logged).
5. `class_rank(classes) -> dict[str, int]`: one place for the precedence rule,
   ordering by `(barrier desc, strength desc, name asc)`. Barrier first, so a
   segment where a barrier coincides with a stronger non-barrier keeps barrier
   status and stays a block border.
6. `to_lines(features) -> gpd.GeoDataFrame`: polygons become
   `shapely.boundary(...)` (exterior and interior rings), then
   `explode(index_parts=False)` to single LineStrings; points and empties
   dropped. Water outlines therefore enter the line set with their class
   (`river` under the default map).
7. Clip: `gpd.clip(lines, study_area.union_all().buffer(clip_buffer))`, then
   explode again and keep LineStrings only (a line that only touches the clip
   edge comes back as a Point, checked with geopandas `clip`).
   `clip_buffer = 2 * (min_dangle_m + snap_tolerance_m)` (54 m
   by default) so that anything clipping creates (cut ends, short stubs)
   lies outside the study area and cannot change cleaning inside it.
8. `snap_endpoints(lines, tolerance: float) -> gpd.GeoDataFrame`, two vectorized
   passes on `shapely.get_coordinates(..., return_index=True)`:
   a. **Endpoint to endpoint.** Collect first/last coordinates,
      `scipy.spatial.cKDTree(pts).query_pairs(tolerance, output_type="ndarray")`,
      `scipy.sparse.csgraph.connected_components` on those pairs, and move each
      endpoint to its cluster's mean coordinate. Rebuild with
      `shapely.linestrings(coords, indices=idx)`.
   b. **Endpoint to line** (T-junction gaps and short overshoots). Take the
      unique node points; `shapely.STRtree(lines).query(nodes,
      predicate="dwithin", distance=tolerance)`; discard pairs where the line
      has that node as an endpoint; keep the nearest remaining line per node
      (`shapely.distance`, ties to the lowest line index). Move the node to
      `q = shapely.line_interpolate_point(L, shapely.line_locate_point(L, node))`
      in every line that ends there, and insert `q` into `L` with
      `shapely.snap(L, shapely.multipoints(qs, indices=target), SNAP_INSERT_TOL)`
      with `SNAP_INSERT_TOL = 1e-6` m, a module constant. The insertion
      matters: an endpoint 1e-10 m off a segment is not noded by GEOS (checked
      with shapely 2.2), so without it the gap stays open. The tolerance must
      be tiny, not `snap_tolerance_m`: `q` already lies on `L` to within float
      error, and `shapely.snap` also moves any existing vertex of `L` within
      the tolerance onto `q`. With 2 m it moves a corner of `L` where another
      line ends, which disconnects that line (checked: snapping (100, 0) into
      `(0 0, 101 0, 101 100)` with tolerance 2 gives `(0 0, 100 0, 101 100)`;
      with 1e-6 it inserts the vertex and keeps the corner).
   Drop lines whose length is 0 after snapping.
9. `node_lines(lines, classes) -> gpd.GeoDataFrame`:
   `shapely.get_parts(shapely.union_all(lines.geometry))` nodes every
   intersection and dissolves exact, reversed, and partially overlapping
   duplicates (checked). Re-attach classes: midpoint of each output segment
   (`shapely.line_interpolate_point(seg, 0.5, normalized=True)`),
   `STRtree(snapped lines).query(mid, predicate="dwithin", distance=EPS)`,
   best class by `class_rank` among matches. `EPS = 1e-3` m, a module constant
   reused in `blocks.py`.
10. `remove_dangles(lines, min_length: float) -> gpd.GeoDataFrame`. Repeat until
    nothing changes: node degree from segment endpoints (`np.unique(...,
    axis=0, return_counts=True)`); chains =
    `shapely.get_parts(shapely.line_merge(MultiLineString(segments)))` (merges
    through degree-2 nodes, so a long dead end made of short pieces is
    measured whole); a chain is a dangle if it is not closed, an endpoint has
    degree 1, and `length < min_length`. Drop segments whose midpoint is within
    `EPS` of a dangle chain. Repeating handles whiskers whose removal exposes
    another short dead end.
11. `prepare_features(features: gpd.GeoDataFrame, study_area: gpd.GeoDataFrame,
    config: BoundariesConfig) -> PreparedFeatures`: steps 2, 3, 1+4, 6, 7, 8,
    9, 10 in that order. Inputs must already be in the working CRS. Logs
    counts in and out at INFO.

## 4. `natseg/blocks.py` (spec 5.2)

### `prepare_units`

`prepare_units(study_area: gpd.GeoDataFrame, constraint_units:
gpd.GeoDataFrame | None, id_field: str | None) -> gpd.GeoDataFrame`

- Geometries pass through `shapely.make_valid` (polygonal parts kept), since
  admin boundaries are often invalid and GEOS overlay fails on them.
- No constraint layer: one unit, the dissolved study area, id `"1"`.
- Otherwise: `constraint_unit_id` = `id_field` cast to `str`, or the 1-based
  row number as `str` when `id_field` is null (decision M0-5). Units are
  intersected with the dissolved study area; empty results dropped. Study
  area not covered by any unit is logged as a warning with its area (not an
  error). All other unit columns are kept, so M3 can read
  `target.overrides.field`.
- Output columns: `constraint_unit_id`, original attributes, `geometry`.

### `build_blocks`

`build_blocks(units: gpd.GeoDataFrame, lines: gpd.GeoDataFrame, config:
BoundariesConfig) -> Blocks` with `@dataclass(frozen=True) class Blocks:
blocks: gpd.GeoDataFrame; borders: gpd.GeoDataFrame`.

First keep lines with `strength >= classes[block_feature_min_class].strength`
(barriers are always included, by the M0 validation rule). Then for each unit
(loop over units, not geometries; log progress per unit):

1. **Polygonize.** Candidate lines `lines.sindex.query(unit, predicate=
   "intersects")`. Do **not** pre-clip lines to the unit: a clipped end lies on
   the unit boundary only within floating-point error and would not node.
   Instead `edges = get_parts(union_all([*candidates, shapely.boundary(unit)]))`
   (union nodes the crossings exactly), `faces =
   get_parts(shapely.polygonize(edges))`, keep faces whose
   `shapely.point_on_surface` is within the unit. Faces outside the unit or in
   its holes are discarded. Polygonize returns faces with holes (checked), so
   ponds and enclosed blocks are handled.
2. **Edge sides.** `shapely.STRtree(shapely.boundary(kept_faces)).query(edges,
   predicate="covered_by")`. This is exact: polygonize builds face rings from
   the edges' own coordinates, so an edge is covered by the boundary of each
   face it bounds and by no other. Do not use a midpoint `dwithin` test here:
   an edge shorter than about `2 * EPS` (near-concurrent crossings produce
   these) has its midpoint within `EPS` of every face meeting at that
   junction (checked: three near-concurrent lines in a square gave up to 7
   matches with `dwithin 1e-3`, and 0/1/2 with `covered_by`). 0 matches:
   dangle, cut edge, or outside the unit, so not a border; dropped. 1 match:
   on the unit's outer edge (neighbor null). 2 matches: internal. More than 2
   is a bug (assert).
   Edge class: midpoint query against the candidate lines, best by
   `class_rank`; no match means a constraint-unit edge with no feature
   (`boundary_class` null, `barrier` False).
3. **Sliver merging.** See below. Produces a mapping face -> group.
4. **Assemble.** Block geometry = faces dissolved by group
   (`GeoDataFrame.dissolve`); faces share exact edges, so the union is clean.
   Border rows: one row per (edge, side), relabelled to groups, dropping rows
   where both sides are now the same block.

Block ids are integers, 1-based, unique across the run, assigned in unit order
and then by each group's lowest face index (deterministic: GEOS output order is
fixed for fixed input).

### Sliver merging

`merge_slivers(face_area: np.ndarray, sides: pd.DataFrame, min_area: float)
-> np.ndarray` (face index -> group index). `sides` has `face`, `neighbor`
(nullable), `barrier`, `length_m`. A loop over the table, not over
geometries:

- A group is a sliver if its area < `min_block_area_m2`.
- A neighbor is **eligible** if every border row the group shares with it is
  non-barrier. Requiring all rows (not just one) means two faces that touch
  across a barrier are never joined, even if they also share a non-barrier
  edge where the barrier ends, so sliver cleanup can never join land across a
  barrier (spec 5.2, and M3's rule in 5.5).
- While some sliver has an eligible neighbor: take the smallest such sliver
  (ties: lowest group index), merge it into the eligible neighbor with the
  longest total shared border (ties: lowest index), update areas and
  relabel rows. A merged group still under the threshold stays a candidate.
- A sliver with no eligible neighbor (bounded only by barriers and/or the
  unit's outer edge) is kept as its own block.

### Output columns

`blocks`: `block_id` (int), `constraint_unit_id` (str), `area_m2` (float),
`geometry` (Polygon).

`borders` (one row per border segment per side of the segment):

| Column | Type | Meaning |
|---|---|---|
| `block_id` | int | the block on this side |
| `neighbor_id` | Int64, nullable | block on the other side; null on the unit's outer edge |
| `constraint_unit_id` | str | |
| `boundary_class` | str, nullable | feature class; null where the border is only the unit edge |
| `strength` | Int64, nullable | from the class |
| `barrier` | bool | False when class is null |
| `length_m` | float | |
| `geometry` | LineString | |

Why record borders now: M3 builds the dual graph from them (shared length for
`min_shared_border_m`, strongest `s_ij`, barrier edges, and the
"shares a barrier border" check), and M5 computes `perim_by_class` and
`perim_natural_share` from rows where `neighbor_id` is outside the PSU.
`natseg blocks` does not write this table (Section 5.8 has no such layer); it
is returned in memory.

## 5. `natseg/pipeline.py`

Update the docstring (stages up to blocks in M1, the rest in M3).

- `@dataclass(frozen=True) class BlocksResult: crs: pyproj.CRS; study_area:
  gpd.GeoDataFrame; units: gpd.GeoDataFrame; features: PreparedFeatures;
  blocks: Blocks`.
- `load_features(cfg: NatsegConfig) -> gpd.GeoDataFrame`: reads
  `inputs.features.path` with `read_layer` for either source. With
  `source: osm` and `path: null`, raise `InputError("fetching OSM data is not
  implemented yet; set inputs.features.path to a local file")`.
- `run_blocks(cfg: NatsegConfig) -> BlocksResult`: read study area and
  constraint units (`read_layer`), select CRS, reproject all three layers,
  `prepare_units`, `prepare_features`, `build_blocks`.

## 6. `natseg/cli.py`: `natseg blocks CONFIG.yaml`

`_load(config)`, `run_blocks(cfg)` (catch `InputError`: print `Error: ...`,
exit 1), then write `cfg.run.output_dir / "natseg_output.gpkg"` with two
layers, replacing any existing file:

- `blocks`: the blocks GeoDataFrame.
- `boundaries`: `prepared.lines` clipped to the dissolved study area (the
  classified lines used, all classes including those held back for splitting).

Echo `Wrote N blocks in K constraint units to PATH`. Drop `blocks` from the
`test_unimplemented_commands` parametrization.

## 7. Tests

Synthetic only, generated in code, no network, no binary files committed.
Everything in EPSG:32632 near (500000, 830000), so `run.crs: auto` picks the
same zone and reprojection is a no-op. All features extend 50 m past the study
area so clipping is exercised.

### `tests/fixtures/`

- `__init__.py`: `Fixture = NamedTuple(study_area, constraint_units | None,
  features)` and `write_fixture(name: str, directory: Path) -> Path`, which
  writes the layers as GeoPackages plus a `config.yaml` (features `source:
  file`, `persons_per_household: 5`, `output_dir: directory/out`) and returns
  the config path. Used by the CLI test and the smoke run.
- `grid_town.py`, `grid_town(with_units: bool = True) -> Fixture` (spec
  fixture 1, M1 part; buildings come in M2):
  - Study area: square [0, 600] x [0, 600] m.
  - `highway=residential` lines at x = 100, 200, 400, 500 and y = 100, 200,
    300, 400, 500; `highway=primary` at x = 300 (the major road);
    `waterway=river` at y = 350; a `natural=water` pond, polygon
    [40, 60] x [40, 60] (400 m2).
  - Constraint units: west [0, 250] x [0, 600] and east [250, 600] x [0, 600],
    `unit_name` column "W"/"E".
  - Known answer: with units, 7 columns x 7 rows = 49 blocks plus the pond =
    50 (west 22, east 28); without units, 6 x 7 + 1 = 43.
  - Extra rows that must be dropped: `highway=primary` with `tunnel=yes`,
    `highway=construction`, `railway=abandoned`, `highway=residential` with
    `covered=yes`, `amenity=school` polygon (unclassified), a point.
- `dirty_topology.py`, `dirty_topology() -> Fixture` and
  `clean_topology() -> Fixture` (spec fixture 5): study area [0, 300]².
  The clean version has `highway=residential` at x = 100, 200 and
  y = 100, 200, a road from (150, 350) down to (150, 200) ending exactly on
  y = 200, and a 60 m dead end from (250, 100) up to (250, 160): 10 blocks.
  The dirty version has the same roads with these defects:
  - T-gap: x = 100 drawn as two pieces ending 1.5 m and 1 m short of y = 200;
  - end-to-end gap: y = 100 drawn as two pieces whose ends are 1.2 m apart at
    x = 150 (away from any junction);
  - overshoot: the x = 150 road continues to (150, 190), 10 m past y = 200
    (a dangle shorter than `min_dangle_m`, so removed);
  - duplicates: y = 200 also present as an exact copy, a reversed copy, and a
    partial copy over x in [50, 250];
  - the 60 m dead end, longer than `min_dangle_m`, which must be kept.
  The 5 m gap (above tolerance, must stay open) is a unit test in
  `test_features.py`, not part of the fixture.

### `tests/test_crs.py`

- `utm_crs`: Lucknow (80.9, 26.9) -> 32644; Kogi (7.0, 7.5) -> 32632;
  Lusaka (28.3, -15.4) -> 32735; lon 180 clamps to zone 60.
- `select_crs` with `"auto"` on a 4326 study area, and with an explicit EPSG.
- `to_crs` / `select_crs` raise `InputError` on a layer with no CRS.

### `tests/test_features.py`

- Default tag map: parametrized over every row of the Section 8 table ->
  expected class. A feature matching two classes keeps the `class_rank` winner.
- `class_rank`: barrier beats a stronger non-barrier (e.g. `canal` set to
  barrier vs `railway`).
- Drops: each of `tunnel=yes`, `covered=yes`, `disused=yes`, `abandoned=yes`,
  and each lifecycle value under `highway`, `railway`, `waterway`; unknown
  tags dropped; missing tag columns treated as null.
- `load_tag_map`: user YAML replaces the default; unknown class name raises.
- Water: `natural=water` and `waterway=riverbank` polygons appear in `water`
  and their outlines appear in `lines` as `river`.
- Clipping keeps a line on the study-area edge.
- Snapping: 1.5 m T-gap closed (the end node lies on the other line, and the
  other line has a vertex there); 1.2 m end-to-end gap closed; 5 m gap not
  closed.
- Noding: two crossing lines give four segments sharing one node.
- Duplicates: exact, reversed, and partial copies leave no two segments that
  share a stretch (for every pair from `sindex.query(segments,
  predicate="intersects")`, the intersection has length 0); total length
  equals the clean version's; the higher-ranked class wins on a shared
  stretch.
- Dangles: 10 m overshoot removed; 60 m dead end kept; a 60 m dead end made of
  three 20 m pieces kept; a 20 m stub with two 5 m whiskers removed entirely.
- `prepare_features` output schema and dtypes.

### `tests/test_blocks.py`

- `prepare_units`: no layer -> one unit `"1"`; `id_field` used and cast to
  str; null `id_field` -> `"1"`, `"2"`; units clipped to the study area;
  attributes kept; a unit outside the study area dropped.
- Grid town counts: 50 blocks with units (22/28), 43 without.
- Tiling, per unit: block areas sum to the unit area (rel. 1e-9), pairwise
  overlap area 0 (`sindex.query(predicate="overlaps")` returns nothing), every
  block a valid Polygon within its unit (`unit.buffer(1e-6).contains`).
- No block crosses a constraint unit: each block's area inside its own unit
  equals its area.
- Barriers form borders: the river and major road, clipped to the study area,
  minus the union of border rows with `barrier == True` buffered by 1e-6,
  have length < 1e-6; those rows have a non-null `neighbor_id`.
- Borders: per block, `sum(length_m)` equals the block perimeter; every
  internal row has a mirror row with ids swapped; rows on x = 300 are
  `major_road`; rows on x = 250 (the unit split) have null class and null
  neighbor.
- Pond: a 400 m² block bounded only by `river` is kept (barrier-only sliver).
- `block_feature_min_class`: a `highway=footway` across a cell does not split
  it by default, and does with `block_feature_min_class: path`.
- Slivers, in a 100 x 100 unit with a road at y = 50 and a road from (0, 50)
  to (100, 54) (a 200 m² wedge):
  both `residential` -> merged into the top block (blocks 5000/5000);
  slanted road `primary` (barrier) -> merged into the bottom block across
  y = 50 (5200/4800); both barriers -> wedge kept (3 blocks).
- Barrier dead end: a river ending inside a block leaves that block whole;
  the stretch that separates faces is a barrier border.
- Dirty topology: `build_blocks` on dirty and clean fixtures gives the same
  number of blocks, and each dirty block matches a clean block with
  IoU > 0.99. The `boundaries` lines contain no dangle shorter than 25 m.
- Determinism: two runs give identical ids and `geom_equals_exact`.
- Property test (`hypothesis`, `max_examples=25`, `deadline=None`): 1 to 8
  random straight lines with random default classes, each crossing a
  square unit with both ends outside it. Blocks tile the unit, ids are
  unique, and every barrier line inside the unit is covered by barrier
  border rows.

### `tests/test_cli.py`

- `natseg blocks` on `write_fixture("grid_town", tmp_path)`: exit 0;
  `pyogrio.list_layers` shows `blocks` and `boundaries`; 50 rows in `blocks`.
- `source: osm` with `path: null` -> exit 1 with the "not implemented"
  message. Missing study-area file -> exit 1 with `Error:`.

## 8. Docs

- `docs/decisions.md`, new `## M1` section (list below).
- `CHANGELOG.md`: an M1 entry (spec Section 12 requires one per milestone).
- Update the docstrings of `crs.py`, `features.py`, `blocks.py`, `io.py`,
  `pipeline.py`, `cli.py` that say "Planned for M1".

## Decisions to record in docs/decisions.md

1. **Unknown tags are dropped.** Section 5.1 mentions a configurable default
   class, but Section 8 has no option for it. Users who want more features
   classified list their tags in a custom `osm_tag_map`.
2. **Custom tag map format** is class -> OSM key -> list of values, the same
   shape as the default table; it replaces the default entirely.
3. **Multiple matches and coinciding segments** keep one class, ranked by
   barrier first, then strength, then name, so barrier status is never lost.
4. **Water polygons** are polygon features tagged `natural=water` or with any
   `waterway` tag, decided on tags so the result does not depend on the tag
   map. They are kept unclipped.
5. **Lifecycle and visibility drops** use `tunnel`/`covered`/`disused`/
   `abandoned` = `yes`, and `highway`/`railway`/`waterway` values `proposed`,
   `construction`, `abandoned`, `disused`. Other values (e.g. `tunnel=culvert`)
   are kept, as Section 8 names only `yes`.
6. **Clip buffer** is `2 * (min_dangle_m + snap_tolerance_m)`, derived from
   existing options so clip artifacts always lie outside the study area.
7. **Snapping** clusters endpoints within the tolerance (single linkage, moved
   to the cluster mean), then moves remaining ends onto the nearest other line
   within the tolerance and inserts that point into the line.
8. **Duplicates** means coincident linework (exact, reversed, or partial
   overlap). Near-parallel copies are not merged; the thin faces between them
   are handled by sliver merging.
9. **Dangle length** is measured along the whole dead-end chain between
   junctions, and removal repeats until nothing changes.
10. **Bridges and overpasses** are noded like crossings. Both lines are block
    borders either way, so the blocks are the same.
11. **Block features** are those with strength at or above
    `block_feature_min_class`'s strength.
12. **Sliver merge eligibility**: a neighbor is eligible only if none of the
    shared border is a barrier. A sliver with no eligible neighbor (barriers
    and/or the unit's outer edge only) stays.
13. **Unit ids** are the 1-based row number as a string when
    `constraint_id_field` is null, and `"1"` when there is no constraint
    layer. Units are clipped to the study area; uncovered study area is a
    logged warning.
14. **Inputs without a CRS** are an error (they cannot be reprojected).
    Input polygons pass through `make_valid`.
15. **Border segments on the unit's outer edge** with no feature have a null
    class. M5 decides how to label them in `perim_by_class`.
16. **Block ids** are 1-based integers unique across the run.
17. **`natseg blocks` output** is `natseg_output.gpkg` with `blocks` and
    `boundaries` layers, replacing any existing file. Border records are not
    written (no such layer in Section 5.8).
18. **OSM features need a local file** in M1: `source: osm` with no path is an
    error until the fetchers exist.

## Verification

```
uv run ruff check .
uv run ruff format --check .
uv run mypy
uv run pytest --cov            # 85% floor, already configured
# CLI smoke run on the grid-town fixture (outputs/ is git-ignored)
uv run python -c "import sys; sys.path.insert(0, 'tests'); from fixtures import write_fixture; from pathlib import Path; print(write_fixture('grid_town', Path('outputs/smoke')))"
uv run natseg blocks outputs/smoke/config.yaml
uv run python -c "import pyogrio; print(pyogrio.list_layers('outputs/smoke/out/natseg_output.gpkg'))"
```

Show the output of each before calling M1 done.
