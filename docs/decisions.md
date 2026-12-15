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
