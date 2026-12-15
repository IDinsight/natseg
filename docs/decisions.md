# Design decisions

Decisions not covered by [the spec](spec.md), recorded as Section 13 asks. Each
entry says what was chosen and why.

## M0

1. **Config paths are relative to the working directory**, not to the config
   file. The spec's example (`configs/avrugo.yaml` pointing at `data/...`) only
   works that way. The run manifest will record resolved absolute paths.
2. **Boundary classes merge over the defaults.** Section 8 describes changing one
   class (e.g. `canal.barrier: true`), so a user's `classes` entries update the
   default table field by field instead of replacing it. A new class name must
   give a strength. This also guarantees the `artificial` class always exists.
3. **`partition.method` accepts only `greedy`** until METIS and ReCom exist, so a
   config cannot select a partitioner that is not there.
4. **`run.seed` defaults to 0.**
5. **`constraint_id_field: null`** means constraint units are identified by row
   number (to be implemented in M1).
6. **The config is immutable after validation** (pydantic `frozen=True`), so the
   manifest describes exactly what a run used.
7. **Config validation is limited to the rules in Section 8**, plus two checks
   those rules or the pipeline cannot do without: `block_feature_min_class`
   must name a configured class, and `occupancy.source: column` needs
   `occupancy.column`. Other consistency checks wait until the code that
   depends on them exists.

## M1

1. **Unknown tags are dropped.** Section 5.1 mentions a configurable default
   class, but Section 8 has no option for it. Users who want more features
   classified list their tags in a custom `osm_tag_map`.
2. **Custom tag map format** is class -> OSM key -> list of values, the same
   shape as the default table; it replaces the default entirely. A class name
   not in `boundaries.classes` is an error, since it would have no strength.
3. **Multiple matches and coinciding segments** keep one class, ranked by
   barrier first, then strength, then name, so barrier status is never lost.
   When a noded segment or block edge gets its class back from the lines
   near its midpoint, only the nearest lines count (those within 1e-6 m of
   the nearest); rank decides among them. Otherwise a millimetre-long segment
   next to a crossing would take the crossing line's class, and a tiny face
   there could become a barrier-bounded block that never merges.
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
   within the tolerance and inserts that point into the line (with a 1e-6 m
   tolerance, so no existing vertex of the line moves).
8. **Duplicates** means coincident linework (exact, reversed, or partial
   overlap). Near-parallel copies are not merged; the thin faces between them
   are handled by sliver merging.
9. **Dangle length** is measured along the whole dead-end chain between
   junctions, and removal repeats until nothing changes. Segments are matched
   to dangle chains with an exact `covered_by` test rather than a midpoint
   distance, which misfires on segments a few millimetres long.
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

## M2

1. **Population raster required by the raster model.** `population_raster:
   null` with `model: population_raster` is an error when the model runs
   (`source: estimate`, `measure: households`), until a WorldPop fetcher
   exists. Same rule as OSM features in M1. Column mode never builds the
   model, so it needs no raster.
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
   rows intersecting it are read.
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
11. **Non-numeric values in an occupancy column count as missing**, so they
    follow `column_missing` like empty cells.

## M3

1. **Dual graph per constraint unit.** Two blocks are adjacent when the
   summed length of all their shared border segments is above
   `min_shared_border_m` (strictly) and none of it is a barrier. `s_ij` is
   the strongest class on any of those segments. A pair with any barrier
   segment is a barrier pair whatever its length. Blocks touching at a
   point only are not adjacent. M1 builds blocks per unit, so there is no
   edge between units and each unit is partitioned on its own.
2. **Seeded tie-breaking.** Each node gets a random rank from
   `numpy.random.default_rng(run.seed)` (a permutation over the unit's
   sorted node ids). Ties in size (smallest component first) and in boundary
   strength (neighbour choice, empty-group host choice) go to the lowest
   rank; a merged component keeps the lower of its two ranks.
3. **Empty groups** are built by joining candidate pairs along graph edges,
   weakest first, skipping any join that would put two barrier-separated
   blocks in one group, so a group cannot wrap around a barrier's end.
4. **Merge mode** handles groups in order of their lowest block id. A group
   joins the adjacent populated block whose strongest shared border is the
   weakest, checked for barriers against that block and the groups already
   joined to it. A group whose neighbours are all barrier-separated or
   empty takes the `isolated` fallback.
5. **Pass-through links** exist only in `keep` and `exclude` modes. When two
   components share several empty groups, the link takes the strongest of
   them. A merged PSU's area for `max_area_km2` leaves out the empty land.
   `flag_multipart` is set when the dissolved PSU has more than one polygon.
6. **Target overrides**: `target.overrides.field` must be a column of the
   constraint units layer (an input error otherwise, including when there is
   no constraint layer). A unit with a null value uses the top-level target.
7. **M3 output.** `natseg run` writes `natseg_output.gpkg` with `psus`
   (`psu_id`, `constraint_unit_id`, `size_est`, `mos`, `flag_size`,
   `flag_multipart`), `blocks` (with `size_est`, `psu_id`, `excluded_id`),
   and `excluded` when anything is excluded (one row per excluded group:
   `excluded_id`, `constraint_unit_id`, `size_est`), replacing any existing
   file. PSU sequence numbers follow each PSU's lowest block id within its
   unit, `empty` PSUs included; `excluded_id` counts from 1 across the run.
8. **Oversized blocks are ordinary nodes.** In M3 a block above
   `split_above` stayed whole. Since M4 such blocks are split first (stage
   4, see M4 below); one still above `split_above` after splitting (a
   single building too large to split) is an ordinary node, its PSU is
   flagged `oversize`, and the run logs how many there are.
9. **Rows sharing a `constraint_unit_id` are one unit.** When the
   constraint layer has several rows with the same id, their blocks are
   partitioned together and their PSUs numbered in one sequence, in order of
   the id's first row. M1 builds blocks row by row, so no border joins blocks
   of different rows and no PSU spans two rows. If such rows have different
   values of `target.overrides.field`, the last row's value sets the limits.
10. **Sizes are compared exactly, summed with `math.fsum`.** No tolerance:
    undersize is `< min` and a merge fits at `<= max`. A component's size is
    the `fsum` of its partition-graph node sizes, and that same number is the
    PSU's `size_est` and decides its `flag_size`. `fsum` does not depend on
    the order nodes merged in, so a PSU that greedy treated as reaching `min`
    is never reported (and flagged) one ulp below it.

## M4

1. **Natural sub-features** are the prepared lines weaker than
   `block_feature_min_class` (the ones M1 holds back), used together in one
   re-polygonization of the block. Slivers merge as in M1. The result is
   kept when its largest piece is strictly smaller than the block, with
   pieces sized by the buildings' representative points.
2. **Bisection.** Sites are the distinct representative points of the
   block's buildings, zero-weight ones included, weighted by `p_i * y_i` (or
   `p_i`). Each cut is along the longer side of the sites' bounding box (x on
   ties), splits k into `k // 2` and the rest, and aims the first part at
   that share of the weight; the cut nearest the target wins (the earlier
   cut on ties), and a cut must leave positive weight on both sides.
   Bisection stops at k = 1 or when fewer than two sites carry weight. Step 2
   runs once; a piece still above `split_above` stays.
3. **Voronoi borders.** The diagram covers the block's bounding box grown by
   its longest side. Cells are dissolved per group and their outlines
   polygonized with the block's border; each resulting face is a block, so
   a group in several parts gives several blocks (spec 5.4), and parts with
   no buildings go to empty-block handling. Unlike step 1, step 2 does not
   merge slivers: small pieces would otherwise rejoin groups that bisection
   separated (in dense areas a one-group Voronoi cell can be below
   `min_block_area_m2`), leaving blocks above `split_above` that no single
   building explains.
4. **Border records and ids.** A piece's border on its parent's outline
   inherits the parent row's class, barrier status, and neighbour, and the
   neighbour gets matching rows. New blocks get ids after the largest M1 id,
   consecutive, in order of the parent's id.
5. **Buildings are re-assigned after splitting** with the M2 rule (the
   `attach_occupancy` step runs again), so a building on a split block's
   outline can move to the neighbour with the lower id. Sizes computed during
   splitting only decide the splits.
6. **M4 flags.** `flag_artificial`: the PSU's perimeter includes an
   `artificial` border (one whose other side is another PSU or excluded
   land). `flag_large_structures`: spec 5.7's rule, largest building at least
   half of a positive `size_est`. Both are added to `psus` by
   `natseg.attributes.add_flags`; M5 builds the rest of the table.

## M5

1. **Perimeters** come from the border records: a PSU's perimeter is every
   border row of its blocks that faces no block, another PSU's block, or
   excluded land. Unit-edge segments with no feature (M1-15) are keyed
   `"none"` in `perim_by_class` and are not natural in
   `perim_natural_share`, as they lie on no visible feature.
   `perim_by_class` has sorted keys and lengths rounded to 0.01 m; the share
   uses unrounded lengths. `polsby_popper` uses the dissolved geometry's
   area and length, so interior rings (around excluded land) count as
   perimeter. This resolves M1-15.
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
   (an assumption: the config cannot say otherwise). Overture buildings are
   recorded as ODbL (not in spec 10's list). Timestamps `started_at` /
   `finished_at` are UTC ISO 8601 to the second, set by `run()`; the
   manifest also records the resolved working CRS.
8. **Output layers.** `boundaries` is the same layer `natseg blocks`
   writes (classified feature lines of every class, clipped to the study
   area); artificial borders are not added as lines. The optional
   `buildings` layer is every kept building with its columns plus
   `psu_id`.
9. **`Result.summary`** is the Markdown text and **`Result.manifest`** the
   JSON-ready dict, both built by `run()`; `write()` only serializes them
   and returns the paths written.
