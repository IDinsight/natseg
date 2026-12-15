# natseg

Natural-boundary segmentation for survey sampling frames.

natseg builds small primary sampling units (PSUs) for household surveys. Each PSU
is a manageable size for listing, follows borders a field team can see on the
ground (roads, rivers, railways, paths) wherever they exist, and nests inside the
administrative units, strata, or enumeration areas supplied as constraints. Where
no visible feature exists, natseg falls back to an artificial border and flags
the PSU.

**Status:** early development (milestone M2, occupancy). The config schema and
CLI exist; the pipeline builds atomic blocks and estimates building occupancy. See [the spec](docs/spec.md)
for the full design and milestone plan.

## Install (development)

```
uv sync
uv run natseg --help
```

## Usage

```
uv run natseg validate configs/avrugo.yaml   # check a config and its input files
uv run natseg blocks configs/avrugo.yaml     # build atomic blocks for inspection in QGIS
uv run natseg occupancy configs/avrugo.yaml  # estimate households per building
```

`natseg blocks` writes `natseg_output.gpkg` (layers `blocks` and `boundaries`) to
`run.output_dir`. `natseg occupancy` writes the same file with one `buildings`
layer carrying `p_residential` and `hh_per_building`. Both need local files for
boundary features (`inputs.features.path`), and `occupancy` also for buildings
(`inputs.buildings.path`) and, with the default model, the population raster
(`inputs.population_raster`); fetching from OSM, Google, or WorldPop is not
implemented yet. `run`, `calibrate`, and `fetch` are defined but not yet
implemented.

## Data

Input data (building footprints, OSM extracts, population rasters, boundaries)
goes in `data/`, which is git-ignored. Never commit survey data, listing data, or
credentials to this repository.

## Licence

Apache-2.0. See [LICENSE](LICENSE).
