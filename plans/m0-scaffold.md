# Plan: M0 Scaffold

Spec: `docs/spec.md` Section 12, milestone M0 — package layout, pyproject, config
models with validation, CLI skeleton, CI (ruff, mypy, pytest).

## Steps

1. **Project init**: `uv init --package --name natseg --python 3.11` in the
   existing folder (also creates `.git` and `.gitignore`; nothing committed).
   Move `natseg_spec.md` to `docs/spec.md`, as Section 7 lays out.
2. **Dependencies** (all via `uv add`):
   - core: geopandas, shapely>=2, pyogrio, pyproj, numpy, pandas, networkx,
     scipy, pydantic>=2, pyyaml, typer, rasterio
   - extras: `osm` (osmnx, momepy), `metis` (pymetis), `recom` (gerrychain),
     `overture` (overturemaps)
   - dev: pytest, pytest-cov, hypothesis, ruff, mypy, types-PyYAML, pandas-stubs
3. **Tool config in pyproject**: ruff (lint rules + format), mypy (strict on
   `src/`, pydantic plugin, ignore missing stubs for geo libraries), pytest,
   coverage (`fail_under = 85` on `src/natseg`). Console script `natseg`.
4. **Package layout** (Section 7): every module created with a docstring saying
   what it will hold and in which milestone. No pipeline logic in M0.
5. **`config.py`**: pydantic v2 models for every Section 8 block, `extra="forbid"`
   everywhere, defaults as in the spec, `load_config(path)` from YAML. Validation
   rules from Section 8:
   - `min <= size <= max <= split_above`, `split_above >= 2 * min`, for the
     top-level target and every override (overrides inherit omitted keys)
   - `empty_blocks.below < target.min` (top level and every override)
   - barrier classes at or above `block_feature_min_class` in strength
   - `len(area_bins_m2) == len(per_bin)`
   - `count_unit: compound` incompatible with `occupancy.source: column`
   - `persons_per_household` required for population-raster model with
     `measure: households`, or for `column_units: people` (then a single number)
   - plus the obvious source/path pairs (`source: file` needs `path`,
     `source: column` needs `column`), and filters configured with
     `source: column` are ignored with a warning.
   `TargetConfig.for_unit(value)` returns resolved limits for a constraint
   unit, warning when a value has no override entry.
6. **`cli.py`**: typer app with `run`, `validate`, `blocks`, `occupancy`,
   `calibrate`, `fetch`; global `--verbose/--quiet`. `validate` checks the config
   and that local input files exist. Other commands validate the config, then
   exit with a "not implemented yet (milestone Mx)" message.
7. **Repo files**: README, LICENSE (Apache-2.0), CLAUDE.md (first line
   `@~/.claude/python.md`), CHANGELOG.md, `docs/methods.md` (stub),
   `docs/decisions.md`, `configs/avrugo.yaml` (Section 8 example),
   `.github/workflows/ci.yml`.
8. **Tests**: `test_config.py` (defaults, each validation rule, unknown keys,
   overrides), `test_cli.py` (validate success/failure, stubs, flags),
   `test_occupancy.py` (occupancy imports nothing else from natseg — cheap to
   enforce from day one).
9. **Verify**: `uv run ruff check`, `uv run ruff format --check`,
   `uv run mypy`, `uv run pytest --cov`, and `uv run natseg --help`.

## Decisions to record in docs/decisions.md

- Config paths are taken relative to the working directory (the spec's example
  paths assume the project root), not to the config file.
- `boundaries.classes` must contain `artificial` (the fallback splitter needs it).
- `known_sites` filter with no `inputs.known_sites`: skipped with a warning
  (it is in the default filter list but the input is optional). `raster` filter
  with no `residential_raster`: error (it is opt-in, so a missing raster is a mistake).
- `partition.method` accepts only `greedy` until METIS/ReCom exist.

## Revision after review

Validation rules not in spec Section 8 were removed (projected CRS, Ecopia path,
constraint-field/layer pairing, override field/values pairing, bin ordering and
non-empty bins, low/high factor ordering, area cutoff ordering, persons-per-household
mapping needing settlement types, raster/known_sites filter inputs). See
docs/decisions.md item 7 for what remains beyond Section 8.
