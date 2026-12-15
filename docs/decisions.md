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

## Open

- Whether `inputs.population_raster: null` with the population-raster model is an
  error or means "fetch WorldPop". Decide when `natseg.data.population` is written.
- What happens when a configured filter's input is missing (`known_sites` with no
  `inputs.known_sites`, `raster` with no `inputs.residential_raster`). Decide in M2.
