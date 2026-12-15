# natseg

Natural-boundary segmentation for survey sampling frames.

natseg builds small primary sampling units (PSUs) for household surveys. Each PSU
is a manageable size for listing, follows borders a field team can see on the
ground (roads, rivers, railways, paths) wherever they exist, and nests inside the
administrative units, strata, or enumeration areas supplied as constraints. Where
no visible feature exists, natseg falls back to an artificial border and flags
the PSU.

**Status:** early development (milestone M0, scaffold). The config schema and CLI
exist; the pipeline does not run yet. See [the spec](docs/spec.md) for the full
design and milestone plan.

## Install (development)

```
uv sync
uv run natseg --help
```

## Usage

```
uv run natseg validate configs/avrugo.yaml   # check a config and its input files
```

`run`, `blocks`, `occupancy`, `calibrate`, and `fetch` are defined but not yet
implemented.

## Data

Input data (building footprints, OSM extracts, population rasters, boundaries)
goes in `data/`, which is git-ignored. Never commit survey data, listing data, or
credentials to this repository.

## Licence

Apache-2.0. See [LICENSE](LICENSE).
