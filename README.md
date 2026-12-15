# natseg

Natural-boundary segmentation for survey sampling frames.

natseg builds small primary sampling units (PSUs) for household surveys. Each PSU
is a manageable size for listing, follows borders a field team can see on the
ground (roads, rivers, railways, paths) wherever they exist, and nests inside the
administrative units, strata, or enumeration areas supplied as constraints. Where
no visible feature exists, natseg falls back to an artificial border and flags
the PSU.

**Status:** early development (milestone M1, blocks). The config schema and CLI
exist, and the pipeline runs as far as atomic blocks. See [the spec](docs/spec.md)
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
```

`natseg blocks` writes `natseg_output.gpkg` (layers `blocks` and `boundaries`) to
`run.output_dir`. It needs boundary features in a local file
(`inputs.features.path`); fetching from OSM is not implemented yet. `run`,
`occupancy`, `calibrate`, and `fetch` are defined but not yet implemented.

## Data

Input data (building footprints, OSM extracts, population rasters, boundaries)
goes in `data/`, which is git-ignored. Never commit survey data, listing data, or
credentials to this repository.

## Licence

Apache-2.0. See [LICENSE](LICENSE).
