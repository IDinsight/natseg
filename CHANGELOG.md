# Changelog

## M5 Outputs (2026-12-15)

- `natseg.attributes.describe_psus` (stage 6): the full spec 5.7 PSU
  table: `hh_est`, `hh_est_low`/`hh_est_high` (from `low_factor` /
  `high_factor`; no input supplies published bounds in v1), building
  counts, `n_blocks`, `area_km2`, `perim_natural_share`, `perim_by_class`,
  `polsby_popper`, `flag_institution`, `flag_sensitive`.
- `run_summary.md`: PSU size distribution, size and artificial-border
  shares, excluded area and building counts by constraint unit, building
  drops, population mismatches and nodata counts, config-value and ODbL
  notes.
- `run_manifest.json`: resolved config, natseg version, working CRS, input
  paths with per-file SHA-256 (Shapefile sidecars and directories
  included), data sources and licences, seed, timestamps.
- `Result` gains `boundaries`, `summary`, `manifest`; `Result.write()` and
  `natseg run` write `natseg_output.gpkg` (`psus`, `blocks`, `boundaries`,
  `excluded` when any, `buildings` when `outputs.write_buildings_layer`),
  `psu_attributes.csv`, `run_summary.md`, `run_manifest.json`.
- Design decisions in `docs/decisions.md` under M5.
- Still to come: data fetchers and the real-data pilots (M6).

## M4 Splitting (2026-12-15)

- `natseg.split` (stage 4): blocks above `split_above` are re-polygonized
  with the held-back lower-class features, kept when that lowers the
  largest piece; pieces still above go to recursive bisection on estimated
  size with dissolved Voronoi borders classed `artificial`; multipart
  pieces become separate blocks; a single building too large to split is
  left oversize.
- Border records are updated for every split (inherited outer classes and
  barriers, mirrored on neighbours), and buildings are re-assigned to the
  split blocks.
- `psus` gains `flag_artificial` and `flag_large_structures`
  (`natseg.attributes.add_flags`).
- `pipeline.build_psus` runs stages 3 to 5 on in-memory inputs.
- Fixtures 2 (roadless rural block) and 3 (footpath settlement); split,
  flag, scaling, invariant, and determinism tests.
- Design decisions in `docs/decisions.md` under M4.
- Still to come in M5: as listed in the M3 entry.

## M3 Greedy partition (2026-12-15)

- `natseg.graph`: the per-unit dual graph built from M1's border records
  (barrier pairs removed and kept beside the graph, short borders dropped),
  `cut_cost` (the one place the edge-weight convention lives), contraction,
  and seeded tie ranks.
- `natseg.partition`: the `Partitioner` protocol and `GreedyPartitioner`
  (smallest undersize component first; rules (a), (a'), (b); component
  boundaries at the strongest shared edge; barrier checks across whole
  components; pass-through links only without a direct neighbour).
- `natseg.merge` (stage 5): per-unit target limits from `target.overrides`,
  the three empty-block modes with the `isolated` fallback and pass-through
  links, PSU numbering `{constraint_unit_id}-{k}`, and the `psus` and
  `excluded` tables (`size_est`, `mos`, `flag_size`, `flag_multipart`).
- `natseg.run(cfg)` returns a `Result`; `Result.write()` and `natseg run
  CONFIG.yaml` write `natseg_output.gpkg` with `psus`, `blocks`, and
  `excluded` (when anything is excluded). Oversized blocks stay whole
  until M4.
- Fixtures: buildings for grid town (fixture 1), new island (fixture 4) and
  barrier-end fixtures; spec 11 invariant checks on every fixture, with
  `hypothesis` property tests for the partitioner and `merge_blocks`.
- Design decisions in `docs/decisions.md` under M3.
- Still to come in M5: the full PSU attribute table, sensitivity bounds,
  the `boundaries` and `buildings` output layers, `psu_attributes.csv`,
  `run_summary.md`, `run_manifest.json`, and `Result.summary` and
  `.manifest`.

## M2 Occupancy (2026-12-15)

- `natseg.occupancy` (self-contained, imports nothing else from natseg):
  `estimate_occupancy`; residential filters `AreaFilter`, `ConfidenceFilter`,
  `KnownSitesFilter`, `RasterFilter`, `KeepAllFilter`; households-per-building
  models `PopulationRasterHouseholds` (whole-cell allocation, native raster
  CRS, mismatch report), `AreaBinHouseholds`, `ConstantHouseholds`;
  settlement types from a layer or a building-density rule; compound mode.
- `natseg.attach`: config translation, the column source
  (`occupancy.source: column`), the water and study-area drops, and block
  aggregation (`size_est`, each building in exactly one block).
- `natseg occupancy CONFIG.yaml` writes `natseg_output.gpkg` with a
  `buildings` layer and prints drop counts, population mismatches, and a
  note when estimates rest on config values.
- `read_layer` can read only the rows inside given bounds.
- Synthetic fixture 6 (mixed footprints, generated population raster) with
  tests for the filters, models, compounds, column source, and aggregation.
- Design decisions in `docs/decisions.md` under M2.

## M1 Blocks (2026-12-15)

- `natseg blocks CONFIG.yaml` reads the study area, constraint units, and a local
  features file, builds atomic blocks, and writes `natseg_output.gpkg` with
  `blocks` and `boundaries` layers.
- `natseg.crs`: UTM zone of the study-area centroid, or `run.crs`.
- `natseg.features`: Section 8 default OSM tag map (or a custom YAML map),
  invisible and lifecycle-tagged features dropped, water polygons kept, lines
  clipped, endpoints snapped, intersections noded, duplicates dissolved, short
  dangles removed.
- `natseg.blocks`: constraint units prepared and clipped, per-unit
  polygonization, sliver merging that never crosses a barrier, and per-segment
  border records (class, strength, barrier, neighbor) for M3 and M5.
- Synthetic fixtures 1 (grid town) and 5 (dirty topology), with unit, property
  (`hypothesis`), and CLI tests.
- Design decisions in `docs/decisions.md` under M1.

## M0 Scaffold (2026-12-15)

- Package layout from spec Section 7, with uv, Python 3.11+, Apache-2.0 licence.
- Core dependencies plus optional extras `osm`, `metis`, `recom`, `overture`.
- `natseg.config`: pydantic models for the full Section 8 config. Unknown keys are
  errors; the Section 8 validation rules are enforced; target overrides inherit
  omitted keys; boundary classes merge over the defaults.
- CLI skeleton (`run`, `validate`, `blocks`, `occupancy`, `calibrate`, `fetch`,
  `--verbose`/`--quiet`/`--version`). `validate` checks the config and that local
  input files exist; the other commands validate the config, then report the
  milestone that will implement them.
- Example config `configs/avrugo.yaml`.
- CI on GitHub Actions: ruff, mypy (strict), pytest with an 85% coverage floor.
- Tests: config rules, CLI, the occupancy import-isolation rule, and a check that the
  Section 8 YAML in the spec still validates against the models.
