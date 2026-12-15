# Changelog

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
