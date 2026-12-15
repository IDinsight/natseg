# natseg

Natural-boundary segmentation for survey sampling frames.

natseg builds small primary sampling units (PSUs) for household surveys. Each PSU
is a manageable size for listing, follows borders a field team can see on the
ground (roads, rivers, railways, paths) wherever they exist, and nests inside the
administrative units, strata, or enumeration areas supplied as constraints. Where
no visible feature exists, natseg falls back to an artificial border and flags
the PSU.

**Status:** early development (milestone M4, splitting). The pipeline
builds atomic blocks, estimates building occupancy, splits oversized blocks
(along footpaths and streams where it can, with flagged artificial borders
where it cannot), and merges blocks into PSUs; the full PSU attribute table
and outputs (M5) are still to come. See [the spec](docs/spec.md) for the full
design and milestone plan.

## Install (development)

```
uv sync
uv run natseg --help
```

## Usage

```
uv run natseg validate configs/avrugo.yaml   # check a config and its input files
uv run natseg run configs/avrugo.yaml        # build PSUs
uv run natseg blocks configs/avrugo.yaml     # build atomic blocks for inspection in QGIS
uv run natseg occupancy configs/avrugo.yaml  # estimate households per building
```

`natseg run` writes `natseg_output.gpkg` to `run.output_dir` with layers `psus`
(`psu_id`, `constraint_unit_id`, `size_est`, `mos`, `flag_size`,
`flag_multipart`, `flag_artificial`, `flag_large_structures`), `blocks` (with each block's `psu_id` or `excluded_id`), and
`excluded` when any empty land is excluded. `natseg blocks` writes the same
file with layers `blocks` and `boundaries`, and `natseg occupancy` with one
`buildings` layer carrying `p_residential` and `hh_per_building`. All three
need local files for boundary features (`inputs.features.path`); `run` and
`occupancy` also for buildings (`inputs.buildings.path`) and, with the default
model, the population raster (`inputs.population_raster`). Fetching from OSM,
Google, or WorldPop is not implemented yet. `calibrate` and `fetch` are
defined but not yet implemented.

## Data

Input data (building footprints, OSM extracts, population rasters, boundaries)
goes in `data/`, which is git-ignored. Never commit survey data, listing data, or
credentials to this repository.

## Licence

Apache-2.0. See [LICENSE](LICENSE).
