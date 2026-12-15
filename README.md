# natseg

Natural-boundary segmentation for survey sampling frames.

natseg builds small primary sampling units (PSUs) for household surveys. Each PSU
is a manageable size for listing, follows borders a field team can see on the
ground (roads, rivers, railways, paths) wherever they exist, and nests inside the
administrative units, strata, or enumeration areas supplied as constraints. Where
no visible feature exists, natseg falls back to an artificial border and flags
the PSU.

**Status:** early development (milestone M5, outputs). The pipeline
builds atomic blocks, estimates building occupancy, splits oversized blocks
(along footpaths and streams where it can, with flagged artificial borders
where it cannot), merges blocks into PSUs, and writes the PSU attribute
table, run summary, and manifest. Data fetchers and real-data pilots (M6) are
still to come. See [the spec](docs/spec.md) for the full design and milestone
plan.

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

`natseg run` writes four files to `run.output_dir`:

- `natseg_output.gpkg` with layers `psus` (one row per PSU with the
  attributes listed in spec Section 5.7), `blocks` (with each block's `psu_id`
  or `excluded_id`), `boundaries` (the classified feature lines), `excluded`
  when any empty land is excluded, and `buildings` when
  `outputs.write_buildings_layer` is true;
- `psu_attributes.csv`, the `psus` table without geometry for Stata or R
  (booleans as 0/1, missing values as empty cells);
- `run_summary.md`, the run-level summary (PSU size distribution, flags,
  excluded areas, building and population counts, notes);
- `run_manifest.json`, the resolved config, natseg version, input files with
  SHA-256 hashes, data sources and licences, seed, and timestamps.

From Python:

```python
import natseg

result = natseg.run(natseg.load_config("configs/avrugo.yaml"))
result.psus  # GeoDataFrame: the PSU attribute table with geometry
result.summary  # run_summary.md text
result.manifest  # run_manifest.json content
result.write()  # writes the four files; returns their paths
```

`natseg blocks` writes the same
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
