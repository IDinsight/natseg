# natseg: Specification

Natural-boundary segmentation for survey sampling frames.

**Status:** Draft v0.3 (December 2026)
**Owner:** Doug Johnson, IDinsight
**Audience:** Claude Code and human contributors building the initial repository

---

## 1. Purpose

natseg builds small primary sampling units (PSUs) for household surveys. Each PSU should:

1. **Be a manageable size for listing**: small enough that a field team can list every household in it without excessive effort. The user sets the target size, the acceptable range around it, and what size is measured in (Section 8).
2. **Follow natural boundaries**: borders run along features an enumerator can see on the ground (roads, rivers, railways, paths), wherever such features exist.
3. **Nest inside existing units**: never cross the boundaries of strata, administrative units, or census enumeration areas (EAs) supplied as constraints.

Grid-based approaches already produce PSUs of a workable size, but their borders are grid lines that cannot be seen on the ground, so surveyors struggle to work out where a PSU starts and ends. natseg aims for similar size control with borders that surveyors can find and follow. Where no visible feature exists, it falls back to an artificial border and flags the PSU so field teams know to take extra care there.

The main use case is constructing sampling frames for coverage and evaluation surveys in sub-Saharan Africa and South Asia (initially Nigeria, DRC, Cameroon, Zambia, and India) where census EA maps are outdated, missing, or too large for a single cluster. The first pilots are one sub-district in Uttar Pradesh, India and one ward in Kogi State, Nigeria (Section 12).

natseg assumes the only constraint units available are administrative boundaries (e.g. wards or LGAs). It accepts EA polygons or strata through the same input if a team has them, but nothing in the design depends on them.

## 2. Scope

### In scope (v1)

- Partitioning a study area into contiguous PSUs that nest within user-supplied constraint units, follow visible features where they exist, and fall within a user-defined size range.
- Estimating the size of each PSU from building footprints, using footprint area as well as building counts, through an occupancy module kept separate from the rest of the code. Where an external dataset of estimated occupancy per building is available, using it directly instead (Section 6.1).
- Falling back to artificial borders where no visible feature is available, and flagging the affected PSUs.
- User-selected handling of areas with no estimated households.
- Producing a GeoPackage of PSUs with their attributes (size estimates, boundary information, flags), a run summary, and a run manifest for reproducibility.
- A Python API and a command-line interface.

### Out of scope (v1)

- Sample selection itself (PPS draws, stratification). natseg produces the frame; selection happens in the user's own Stata, R, or Python workflow.
- Field listing apps or data collection.
- Printable field maps (planned for a later milestone, see Section 12).
- An R package wrapper (later milestone).
- Any processing of household-level survey data (see Section 10).
- Rules or guidance for splitting a PSU in the field when its listed count is far above the target. Field teams already have their own procedures for this.

## 3. Key terms

| Term | Meaning in natseg |
|---|---|
| Study area | The polygon(s) to be partitioned, e.g. an LGA, health zone, or set of EAs |
| Constraint units | Polygons PSUs must nest inside. Assumed to be admin units (wards, LGAs); strata or EAs also work. Treated as hard boundaries |
| Boundary features | Line or polygon features usable as PSU borders: roads, waterways, railways, paths |
| Atomic block | A face produced by polygonizing boundary features within one constraint unit. The smallest unit a PSU is built from |
| Dual graph | Graph with one node per atomic block and an edge between blocks sharing a border |
| Boundary strength | Weight on a dual-graph edge reflecting how visible and durable the shared feature is |
| Barrier | A feature PSUs must never straddle, meaning no PSU contains two blocks that the feature separates. A barrier line that dead-ends inside a block does not count. By default, rivers and major roads (motorway, trunk, primary) |
| Artificial boundary | A PSU border not on any natural feature, created by the fallback splitter |
| Size measure | The unit PSU size limits are set in: estimated households (default) or filtered building count |
| Residential filter | A step that estimates the probability a building is a home (Section 6.4) |
| Households-per-building model | A step that estimates how many households live in a building, given its footprint area, settlement type, and local population estimates (Section 6.5) |
| Empty block | A block whose estimated size is below `empty_blocks.below`, handled as in Section 5.6 |

## 4. Inputs

All vector inputs are read with `geopandas`/`pyogrio` and reprojected to a local projected CRS (UTM zone of the study area centroid, unless the user specifies one). Rasters are never resampled, because resampling a population count raster does not preserve its totals; they are sampled in their native CRS at building points instead. Nodata cells count as zero population in a population raster, and leave $p_i$ unchanged in a residential-share raster (no information); `run_summary.md` reports how many buildings fell in nodata cells. All distances and areas in the config are in meters and square meters.

### 4.1 Required

1. **Study area**: polygon layer (GeoPackage, Shapefile, GeoJSON, or Parquet).
2. **Buildings**: building footprint polygons. Default source is Google Open Buildings (use under CC BY 4.0). Must also accept Microsoft, Overture, Ecopia, or any user-supplied polygon layer through the same adapter interface. natseg computes footprint area from the projected geometry so every source is treated alike; Google's `area_in_meters` attribute, where present, is kept as a cross-check.
3. **Boundary features**: roads, waterways, and optionally railways. Default source is OpenStreetMap, via `osmnx` or a pre-downloaded Geofabrik extract. Users can also supply their own layers.

### 4.2 Optional

- **Constraint units**: if absent, the study area is the only constraint.
- **Residential classification**: a building-level probability of residential use, or a raster (e.g. WorldPop/GRID3 100 m residential classification, GHSL non-residential share) to be sampled at building centroids.
- **Population raster**: gridded population estimates, by default WorldPop's constrained 100 m product for the study area and year. Required by the default households-per-building model (Section 6.5).
- **Known non-residential sites**: points or polygons (OSM POIs, health facility lists, school lists) used to zero out matching buildings.
- **Calibration table** (later milestone): aggregated counts of listed households per area (one row per EA or block: `area_id`, `listed_households`, geometry). Used to fit the households-per-building model (Section 6.5). Must be area-level, never household-level.

### 4.3 Data acquisition

Data fetchers live in `natseg.data` and are optional conveniences. Every pipeline function must also accept local files, so the core pipeline runs offline. Fetchers must:

- cache downloads under a configurable directory,
- record source, version or download date, and license in the run manifest,
- never require API keys in code. If a source needs credentials, read them from environment variables and document them as `[API_KEY]` placeholders.

## 5. Pipeline

natseg builds PSUs from the bottom up. It cuts each constraint unit into atomic blocks along visible features, estimates the size of each block, splits blocks that are far too large, and then merges neighboring blocks into PSUs, choosing to keep the strongest features as PSU borders.

The pipeline runs independently within each constraint unit. This guarantees nesting and makes the work parallelizable.

```
study area + constraint units
        │
        ▼
1. prepare_features   → cleaned, noded boundary lines with class + strength
2. build_blocks       → atomic blocks per constraint unit
3. attach_occupancy  → p_residential and hh_per_building per building, summed to blocks
4. split_oversized    → blocks above split_above split (natural sub-features first, then artificial)
5. merge_blocks       → empty-block handling, then merge blocks into contiguous PSUs within the size range
6. describe_psus     → PSU attributes (sizes, sensitivity, boundaries, flags) + run summary
7. write_outputs      → GeoPackage, CSV, manifest
```

Sizes below ($\hat H_b$, $H_k$) are in the configured size measure: estimated households by default, or filtered building count when `target.measure: buildings`. The PSU attributes report this as `size_est`; household columns are reported only when size is measured in households. Size limits come from the `target` config (Section 8) and can differ by constraint unit through `target.overrides`.

Each stage is a pure function with typed inputs and outputs (GeoDataFrames plus a config object), so stages can be tested and rerun independently.

### 5.1 Prepare features

- Clip features to the study area (with a small buffer so features on the edge are kept).
- Classify each feature into a boundary class from OSM tags (see the default OSM tag map in Section 8). Unknown tags map to a configurable default class or are dropped.
- Clean topology: snap endpoints within `snap_tolerance_m` (default 2 m), node all intersections, remove duplicate segments, and remove dangles shorter than `min_dangle_m` after noding. Use `shapely` 2 vectorized operations; `momepy` utilities may be used where helpful.
- Waterways mapped as polygons (riverbanks, lakes) are converted to their boundary lines and also kept as polygons so buildings inside water can be dropped. The drop happens before occupancy is estimated, so a dropped building's share of its grid cell's population goes to the other buildings in that cell. Because OSM water polygons sometimes overlap real settlements, `run_summary.md` reports how many buildings were dropped this way.

### 5.2 Build atomic blocks

- Within each constraint unit, union the cleaned lines with the unit's boundary and polygonize.
- Drop slivers with area below `min_block_area_m2` by merging them into the neighbor with the longest shared non-barrier border. A sliver bounded only by barriers is kept as its own block, so sliver cleanup can never join blocks across a barrier.
- Each block records the boundary class of every border segment, so the PSU attributes can report what share of a PSU's perimeter is natural.
- Use only features at or above `block_feature_min_class` (Section 8) when building blocks. Lower-class features (footpaths, streams) are held back for the fallback splitter.

### 5.3 Attach occupancy

The two occupancy columns come either from the separate occupancy module or from an external column in the buildings layer (Section 6). This stage only assigns each building to a block and sums $\hat H_b$. Every building is assigned to exactly one block, grid cell, and constraint unit by its representative point (a point guaranteed to lie inside the footprint), so buildings that straddle a border are never double-counted. A compound is assigned by the representative point of its largest building.

### 5.4 Split oversized blocks

A block is oversized if $\hat H_b > \texttt{target.split\_above}$ (default 80). This threshold is deliberately well above the PSU maximum: a block a little over the maximum with visible borders on every side is usually easier to list than two blocks separated by a line nobody can see. Blocks between `target.max` and `target.split_above` are left whole and, if no merge applies, become PSUs flagged `oversize`. For each oversized block, in order:

1. **Natural sub-features**: re-polygonize using lower-class features inside the block (tracks, footpaths, streams). Keep the result if it reduces the maximum piece size. Any piece still above `split_above` goes on to step 2.
2. **Artificial split**: cluster buildings into $k = \max\bigl(2, \operatorname{round}(\hat H_b / \texttt{target.size})\bigr)$ groups, rounding halves up. Rounding rather than taking the ceiling keeps pieces near `target.size`; with the validation rule `split_above >= 2 * min` (Section 8), a two-way split never produces a piece below `target.min`. Groups are balanced on estimated size ($\sum p_i y_i$, or $\sum p_i$ under `measure: buildings`), not on building count, using recursive spatial bisection (simple and deterministic; balanced k-means may be added later). Draw borders as dissolved Voronoi cells around building representative points, clipped to the block. If a piece comes out in several parts (e.g. in a U-shaped block), each part becomes its own block; parts with no buildings go through empty-block handling (Section 5.6).

A single building cannot be split. If one building alone exceeds `split_above`, the rest of the block is still split as usual; bisection simply stops at the piece containing that building, which is left `oversize` and gets `flag_large_structures`.

Every border produced in step 2 is recorded as class `artificial`, and the resulting PSUs are flagged.

### 5.5 Merge blocks into PSUs

This step groups neighboring atomic blocks into PSUs. Every block ends up in exactly one PSU, so in graph terms the result is a partition of the block graph; that is why the algorithms below and the `natseg.partition` package use the word "partition".

Build the dual graph: nodes are blocks with weight $\hat H_b$, and edges join blocks sharing a border with length above `min_shared_border_m`. Let $s_{ij}$ be the strength of the strongest feature along the shared border (Section 8). Edges whose shared border includes a barrier class are removed from the graph entirely. That alone is not enough, because a barrier often stops partway across a unit (a primary road becoming secondary at the edge of town, a river becoming a stream upstream), and two blocks on opposite sides of it could still end up in the same PSU by a route around its end. So every merge in this section and in Section 5.6 (between components, into empty groups, through pass-through links, and when forming empty groups) is also rejected if any block on one side shares a barrier border with any block on the other. A PSU can therefore wrap around the end of a barrier only if no two of its blocks are separated by it.

**Edge-weight convention.** A PSU border along a strong feature is good; a border along a weak one is bad. So the cost of *cutting* an edge is its weakness:

$$
c_{ij} = s_{\max} + 1 - s_{ij},
$$

where $s_{\max}$ is the largest strength in the config. Cutting along a major road is cheap; cutting along a footpath or artificial line is expensive. This convention is defined in exactly one function (`natseg.graph.cut_cost`) and tested directly.

The target problem is

$$
\min_{\Pi} \sum_{(i,j) \in \text{cut}(\Pi)} c_{ij}
\quad \text{s.t.} \quad
\texttt{target.min} \le H_k \le \texttt{target.max} \;\; \forall k,
\quad \Pi_k \text{ connected},
$$

where $H_k = \sum_{b \in \Pi_k} \hat H_b$.

**Algorithms** behind a common interface `Partitioner.partition(graph, config) -> dict[node, psu_id]`:

1. **`greedy` (v1 default, build first).** Repeatedly take the smallest component below `target.min` and merge it with one allowed neighbor (one not separated by a barrier), chosen in this order: (a) among neighbors whose merged size stays at or below `target.max` and whose merged area stays at or below `target.max_area_km2` (if set), the one across the weakest boundary; (a′) if there are none, the same ignoring the area cap; (b) if there are still none, the neighbor across the weakest boundary regardless of size, giving an `oversize` PSU. Once components contain several blocks, the strength of the boundary between two components is the strongest $s_{ij}$ among the block edges they share, matching the block-level rule. Stop when no component is under-size, or when the only under-size components have no allowed neighbor; those become `undersize_isolated`. Greedy therefore never leaves a plain `undersize` PSU; that flag is for other partitioners. Deterministic given a seed for tie-breaking.
2. **`metis` (later).** Weighted graph partitioning with `pymetis`, with $k = \max\bigl(1, \text{round}(\sum \hat H_b / \texttt{target.size})\bigr)$ parts and a contiguity repair step afterward (reassign disconnected fragments to the adjacent part across the weakest boundary).
3. **`recom` (later).** Recombination moves via `gerrychain`, starting from the greedy solution, to improve balance.

Infeasible cases (e.g. an isolated island block below `target.min` with no allowed neighbor) are kept as their own PSU and flagged `undersize_isolated` rather than causing a failure.

### 5.6 Empty blocks

Blocks whose estimated size is below `empty_blocks.below` (default 0.5, in the size measure) are candidates. Connected candidates form a group, and the group is empty only if its *total* size is also below `below`; otherwise its blocks are treated as ordinary populated blocks. This stops a large area of farmland with scattered huts from being treated as empty. Groups, adjacency to populated blocks, and the pass-through links below all use the dual graph of Section 5.5, with barrier edges and short shared borders already removed, so empty-block handling can never join land across a barrier. The graph is therefore built before empty-block handling runs. Empty blocks are common: farmland, forest, water, industrial sites, and places where every building was filtered out as non-residential. Some do hold households the building data missed (new construction, buildings under tree cover), so how to treat them is a trade-off between listing cost and coverage. Empty-block handling runs before partitioning, and the user chooses one of three modes with `empty_blocks.mode`:

| Mode | What natseg does | Listing cost | Coverage and precision |
|---|---|---|---|
| `merge` (default) | Each connected group of empty blocks joins the adjacent populated block across the weakest boundary. Empty groups add less than `below` to size, so merging almost never changes a size flag. | PSUs cover more land, so listing teams walk further, including across empty ground. | Full coverage: every location can be selected. |
| `keep` | Each connected group of empty blocks becomes its own PSU, flagged `empty`, with measure of size `mos = max(hh_est, empty_blocks.floor_mos)` (`floor_mos` default 1). Under PPS selection these get a small, non-zero probability. | Rarely selected, but a selected empty PSU costs a full listing visit for few or no households. | Full coverage. Any households found in a selected empty PSU carry very large weights, which raises variance. |
| `exclude` | Empty blocks are dropped from the frame and written to an `excluded` layer. | Lowest. | Households in excluded areas have no chance of selection. The run summary reports excluded area and building counts so users can judge the coverage loss. |

In `merge` mode, a group of empty blocks with no allowed neighbor (e.g. a water body enclosed by barriers) cannot merge. It falls back to `empty_blocks.isolated` (`keep` or `exclude`, default `exclude`).

In `keep` and `exclude` modes, taking empty land out of the graph can cut villages off from each other, leaving each one `undersize_isolated`. To avoid this, two populated components that border the same empty group (across non-barrier borders) are treated as neighbors, but the partitioner uses these links only when a component has no direct allowed neighbor. Among such links it applies the same rules (a), (a′), (b), taking a link's strength as the strongest feature on either component's border with the empty group. A PSU formed this way is in several parts separated by empty land, and is flagged `flag_multipart`.

natseg does not select the sample (Section 2). In every mode it writes a `mos` column for the user's own PPS selection: equal to `size_est`, except for `keep`-mode empty PSUs, where it is `max(size_est, floor_mos)`.

### 5.7 PSU attributes and run summary

This step produces the main per-PSU output: one row per PSU with its estimated size, measure of size for selection, geometry facts, boundary information, and flags for field teams and analysts. The same columns are written to the `psus` layer and to `psu_attributes.csv` (Section 5.8). Per PSU, compute:

| Field | Description |
|---|---|
| `psu_id` | Stable ID: `{constraint_unit_id}-{sequence}` |
| `constraint_unit_id` | Parent unit |
| `size_est` | $H_k$ in the configured size measure (households or buildings) |
| `hh_est` | Estimated households under the central assumptions (blank under `measure: buildings`) |
| `hh_est_low`, `hh_est_high` | Estimated households under low and high households-per-building assumptions (Section 6.5; blank under `measure: buildings`) |
| `mos` | Measure of size for PPS selection (Section 5.6) |
| `n_buildings`, `n_buildings_filtered` | Raw and post-filter building counts |
| `n_blocks` | Atomic blocks in the PSU |
| `area_km2` | Area |
| `perim_natural_share` | Share of perimeter on non-artificial features |
| `perim_by_class` | JSON of perimeter length by boundary class |
| `polsby_popper` | Compactness, $4\pi A / P^2$, where $A$ is the PSU's area in m² and $P$ is the length of its perimeter in m (both summed over all parts for a multipart PSU). Ranges from 0 to 1: a circle scores 1, a square about 0.79, and long, thin, or jagged shapes score close to 0 |
| `flag_artificial` | Any artificial border |
| `flag_multipart` | PSU is in several parts separated by empty land (Section 5.6) |
| `flag_size` | `ok`, `undersize`, `oversize`, `undersize_isolated`, `empty` |
| `flag_large_structures` | The largest single building accounts for at least half of the PSU's `size_est` |
| `flag_institution` | Contains a known non-residential site |
| `flag_sensitive` | `hh_est_low` and `hh_est_high` fall on opposite sides of `target.min` or `target.max` (blank under `measure: buildings`) |

Run-level summary: number of PSUs, distribution of `size_est` (mean, SD, CV, quantiles), share of PSUs with artificial borders, share failing size limits, and, whenever any area is excluded (including the `merge`-mode fallback for isolated empty land), excluded area and building counts, overall and by constraint unit.

### 5.8 Outputs

Written to `output_dir`:

- `natseg_output.gpkg` with layers `psus`, `blocks`, `boundaries` (classified lines used), `excluded` (whenever any area is excluded), and optionally `buildings` (with residential probability, households per building, and PSU assignment).
- `psu_attributes.csv`: the PSU attribute table (Section 5.7) without geometry, for loading into Stata or R.
- `run_summary.md`: human-readable run-level summary (Section 5.7).
- `run_manifest.json`: full resolved config, natseg version, input file paths and SHA-256 hashes, data source versions and licenses, random seed, and timestamps.

## 6. Building occupancy module

### 6.1 Kept separate from the rest of natseg

Estimating how many households live in each building is a different problem from drawing PSU borders, and one we hope someone else will solve better. Ideally, someone develops a model for predicting building occupancy and publishes a complete dataset of footprints with estimated occupancy, which natseg can simply use. Until then, natseg needs its own estimates, but that code is kept apart from the rest of the package:

- **Own subpackage, one-way dependency.** Occupancy estimation lives in `natseg.occupancy`, which imports nothing from the rest of natseg. A test enforces this, so the module could later become a separate package without changes to the pipeline.
- **One output.** The module returns the buildings layer with two added columns: `p_residential` (probability the building is a home) and `hh_per_building` (expected households if it is). These two columns are the only occupancy information the pipeline uses.
- **Two sources for those columns.** With `occupancy.source: estimate`, natseg runs `natseg.occupancy`. With `occupancy.source: column`, it reads household counts from an existing column in the buildings layer, such as an external occupancy dataset, and `natseg.occupancy` is not run. If that column holds people rather than households, set `column_units: people` and natseg divides by `persons_per_household`, which must then be a single number (settlement types come from `natseg.occupancy`, which does not run). In column mode, `p_residential` is 1 for buildings with a positive value and 0 otherwise, on the assumption that the external values already reflect non-residential use. Missing values are an error by default; with `column_missing: zero` they are treated as 0 and their count is reported. Residential filters and compound mode belong to `natseg.occupancy` and do not apply: configured filters are ignored with a warning, and `count_unit: compound` with `source: column` fails validation.
- **Own command.** `natseg occupancy CONFIG.yaml` runs only this step and writes buildings with their occupancy columns, so estimates can be checked in QGIS, or replaced, before partitioning.

The methods below are deliberately simple. Building a sophisticated occupancy model is not a goal of this repository.

### 6.2 Model

Each building $i$ in block $b$ gets answers to two questions:

1. **Is this building a home?** *Residential filters* (Section 6.4) give a probability $p_i$ between 0 and 1 (`p_residential`).
2. **If it is a home, how many households live in it?** A *households-per-building model* (Section 6.5) gives an expected number $y_i \ge 0$ (`hh_per_building`), based on the building's footprint area $a_i$, its settlement type $s$ (e.g. urban, peri-urban, rural), and, for the default model, the estimated population of the grid cell around it.

A block's estimated household count is

$$
\hat H_b = \sum_{i \in b} p_i \, y_i .
$$

For example, a block with a 30 m² hut ($p = 1$, $y = 0.25$), a 150 m² house ($p = 1$, $y = 1$), and a 300 m² building next to a school ($p = 0$, $y = 2$) has $\hat H_b = 0.25 + 1 + 0 = 1.25$.

Footprint area matters because building size varies a lot within a district. A 15 m² single-room structure, a 120 m² house, and a 600 m² block of rooms around a courtyard are unlikely to hold the same number of households, but a plain building count treats them the same. A fixed buildings-per-household ratio $\rho$ is the special case $y_i = 1/\rho_s$ for every building.

When `target.measure: buildings`, the households-per-building model is not used and block size is $\sum_i p_i$, the filtered building (or compound) count.

Footprint area is not floor area, so multi-storey buildings are undercounted. Using building heights (e.g. from Google's Open Buildings 2.5D Temporal dataset) to estimate floor area is a later extension that fits the same interface.

### 6.3 Interfaces

Both steps are pluggable. natseg ships the built-in options in Sections 6.4 and 6.5, and users can write their own as long as they follow these interfaces:

```python
from typing import Protocol
import geopandas as gpd
import pandas as pd


class ResidentialFilter(Protocol):
    """Returns P(residential) in [0, 1] for each building, indexed like the input."""

    def residential_probability(self, buildings: gpd.GeoDataFrame) -> pd.Series: ...


class HouseholdsPerBuildingModel(Protocol):
    """Returns expected households per building (y_i >= 0), indexed like the input.

    Input buildings carry `footprint_area_m2`, `settlement_type`, and
    `p_residential` columns (residential filters run first).
    """

    def households(self, buildings: gpd.GeoDataFrame) -> pd.Series: ...
```

### 6.4 Built-in residential filters (v1)

Applied in sequence, each able to lower $p_i$:

1. **`AreaFilter`**: $p_i = 0$ below `min_building_area_m2` (default 12) and, if set, above `max_residential_area_m2` (default none). Large buildings are handled by the households-per-building model, which can give them several households, so the upper cutoff is off by default. Set it only where large footprints are known to be mostly non-residential.
2. **`ConfidenceFilter`**: drop Google buildings below `min_confidence` (default 0.70).
3. **`KnownSitesFilter`**: $p_i = 0$ for buildings intersecting known non-residential sites.
4. **`RasterFilter`**: multiply $p_i$ by the residential share from a raster (e.g. WorldPop/GRID3, GHSL) sampled at the building centroid.
5. **`KeepAllFilter`**: $p_i = 1$, for testing and as the default when no filter is configured.

A building-level machine-learning residential filter (in the spirit of Lloyd et al. 2020) is a later milestone and must follow the same `ResidentialFilter` interface.

### 6.5 Households-per-building models

v1 offers three models. The default spreads gridded population estimates over buildings; the other two take their values from config. All three can vary by settlement type, which comes from a user-supplied layer (e.g. GRID3 settlement extents) or a building-density rule; with neither, every building has the same type.

- **`PopulationRasterHouseholds` (default)**: spreads the estimated population of each grid cell (default WorldPop, 100 m) over the residential buildings in that cell, in proportion to footprint area, then converts people to households. For building $i$ in cell $c$,

  $$
  y_i = \frac{P_c}{m_s} \cdot \frac{a_i}{\sum_{j \in c} p_j \, a_j},
  $$

  where $P_c$ is the cell's estimated population and $m_s$ is persons per household for the settlement type (e.g. from the most recent DHS, NFHS, or census). Each cell keeps its population total ($\sum_{i \in c} p_i y_i m_{s_i} = P_c$, which reduces to $P_c / m$ households when the cell has one settlement type), and larger buildings get more households. If a cell has no residential building ($\sum_j p_j a_j = 0$), its buildings get $y_i = 0$. Points to handle:
  - **Allocate over whole cells.** Allocation runs once over the whole study area, not per constraint unit, and uses every building in every cell that touches the study area (buildings are loaded with a buffer of at least one cell). Buildings outside the study area are dropped only afterwards. Otherwise a cell cut by the study-area edge would give its whole population to the buildings inside, inflating estimates for PSUs along the edge.
  - **Use a constrained product.** Constrained grids place people only where buildings are. Unconstrained grids spread people into farmland, leaving much of the population with no building to attach to.
  - **Report mismatches.** Population in cells with no residential building cannot be attached to any building, and buildings in cells with zero population get $y_i = 0$. `run_summary.md` reports the share of population left unallocated and the share of buildings with zero population. Large shares mean the building and population layers disagree, usually because they come from different years or sources.
  - **Expect rough PSU estimates.** Gridded population is modelled from census projections and is imprecise at the scale of one cell. A PSU spans only a handful of cells, so its estimate inherits much of that error.
  - **Use published bounds where they exist.** Where the population product publishes lower and upper estimates, they feed `hh_est_low` and `hh_est_high` in place of the fixed factors below.
- **`AreaBinHouseholds`**: footprint areas are grouped into bins (default lower edges 12, 40, 100, 250 m², last bin open-ended), with one households-per-building value per bin and settlement type. Bins capture the non-linear pattern seen in practice: small structures (kitchens, stores, latrines) count for little, mid-sized buildings for about one household, and large buildings for several. Buildings below the first edge get $y_i = 0$, and `per_bin` must have one value per edge. A single bin with edge 0 is the same as `ConstantHouseholds`. Useful where no reliable population grid exists.
- **`ConstantHouseholds`**: $y_i = 1/\rho_s$, ignoring area. A simple baseline.

**Setting the values.** Listing data for calibration is not expected for some time. The default model needs only the population raster and persons per household, which are available for the pilot areas. The area-bin and constant models take their values from config, and those defaults are placeholders. Research teams should set them from whatever local information they have (e.g. typical dwelling sizes and household counts from a recent survey) and treat the resulting estimates as rough. The CLI states this in its output whenever estimates rest on config values.

**Sensitivity.** Unless the population product supplies bounds, `hh_est_low` and `hh_est_high` come from multiplying every households-per-building value by `low_factor` and `high_factor`.

**Calibration (later milestone).** Once area-level listing counts are available, natseg will fit the per-bin values instead of taking them from config. For each listed area $a$ and bin $k$, let $N_{ak} = \sum_{i \in a,\, i \in k} p_i$; the values $\beta_k$ are estimated from $\text{listed}_a \approx \sum_k \beta_k N_{ak}$ by non-negative least squares, by settlement type where there are enough areas, with bootstrap intervals (resampling areas) replacing the fixed sensitivity factors. For `PopulationRasterHouseholds` and `occupancy.source: column`, calibration would fit a single scaling factor per settlement type.

### 6.6 Optional compound mode

Config flag `count_unit: building | compound`. In compound mode, buildings within `compound_distance_m` (default 5 m) of each other are clustered (single-linkage on footprint-to-footprint distance), and the unit counted is the cluster. A compound's area is the summed footprint area of its buildings, and households-per-building values are expressed per compound. A compound is residential with the highest `p_residential` among its buildings. The output keeps one row per building and adds `compound_id`; the compound's `p_residential` and `hh_per_building` are stored on its largest building, and its other buildings get `p_residential = 0` and `hh_per_building = 0`, so summing over buildings counts each compound once, whether size is measured in households or in buildings (compounds). Include this because in many rural settings one household occupies several structures.

## 7. Package layout

```
natseg/
├── pyproject.toml
├── README.md
├── LICENSE                      # Apache-2.0
├── CLAUDE.md                    # imports @~/.claude/python.md; working notes for Claude Code (Section 13)
├── docs/
│   ├── spec.md                  # this document
│   └── methods.md               # statistical rationale, written as the code matures
├── src/natseg/
│   ├── __init__.py
│   ├── config.py                # pydantic models, YAML loading, validation
│   ├── crs.py                   # projected CRS selection
│   ├── data/
│   │   ├── buildings.py         # adapters: google, microsoft, overture, file
│   │   ├── features.py          # OSM via osmnx / Geofabrik, file
│   │   ├── population.py        # WorldPop rasters, file
│   │   └── cache.py
│   ├── features.py              # classification, cleaning, noding
│   ├── blocks.py                # polygonize, sliver merge, border classes
│   ├── occupancy/               # self-contained: imports nothing else from natseg (Section 6.1)
│   │   ├── filters.py           # residential filters
│   │   ├── per_building.py      # households-per-building models
│   │   ├── compounds.py         # compound mode
│   │   └── estimate.py          # adds p_residential and hh_per_building to buildings
│   ├── split.py                 # oversized block splitting
│   ├── graph.py                 # dual graph construction
│   ├── partition/
│   │   ├── base.py              # Partitioner protocol
│   │   ├── greedy.py
│   │   └── metis.py             # later milestone
│   ├── attributes.py            # PSU attribute table and run summary
│   ├── io.py                    # outputs, manifest
│   ├── pipeline.py              # orchestrates stages per constraint unit
│   └── cli.py                   # typer app
└── tests/
    ├── fixtures/                # synthetic geometries (generated in code, not binary blobs)
    ├── test_features.py
    ├── test_blocks.py
    ├── test_occupancy.py
    ├── test_split.py
    ├── test_partition.py
    ├── test_pipeline_invariants.py
    └── test_cli.py
```

### Dependencies

- Python 3.11+
- Core: `geopandas`, `shapely>=2`, `pyogrio`, `pyproj`, `numpy`, `pandas`, `networkx`, `scipy`, `pydantic>=2`, `pyyaml`, `typer`, `rasterio` (for the raster filter)
- Optional extras: `osmnx` and `momepy` (`[osm]`), `pymetis` (`[metis]`), `gerrychain` (`[recom]`), `overturemaps` (`[overture]`)
- Dev: `pytest`, `pytest-cov`, `hypothesis`, `ruff`, `mypy`

Use `uv` for the project and its dependencies (`uv init --package`, `uv add`, `uv run`), following the conventions imported into `CLAUDE.md`; no conda-only dependencies in the core install.

## 8. Configuration

A single YAML file validated by pydantic. Unknown keys are an error. Example with defaults:

```yaml
run:
  name: avrugo-pilot
  output_dir: outputs/avrugo-pilot
  seed: 20261214
  crs: auto                      # or an EPSG code

inputs:
  study_area: data/avrugo_ward.gpkg     # one ward from GRID3 NGA Operational Wards v4.0
  constraint_units: null                 # optional; admin units inside the study area
  constraint_id_field: null
  buildings:
    source: google               # google | microsoft | overture | ecopia | file
    path: null                   # required when source = file
  features:
    source: osm                  # osm | file
    path: null
  known_sites: data/facilities.gpkg      # optional
  population_raster: data/worldpop_constrained_100m.tif   # default households-per-building model
  residential_raster: null               # optional
  calibration: null                      # later milestone: area-level listing counts

target:
  measure: households            # households | buildings (filtered building or compound count)
  size: 40                       # ideal PSU size, in units of `measure`
  min: 30                        # PSUs below this are merged where possible
  max: 50                        # merges that would exceed this are avoided where possible
  split_above: 80                # blocks larger than this are split (Section 5.4)
  max_area_km2: null             # optional soft cap on PSU area, to limit walking in sparse areas
  overrides:                     # optional: different targets by constraint unit
    field: null                  # column in the constraint units layer, e.g. urban_rural
    values: {}                   # e.g. {rural: {size: 30, min: 20, max: 40, split_above: 60}}

empty_blocks:
  mode: merge                    # merge | keep | exclude (Section 5.6)
  below: 0.5                     # blocks with estimated size below this are empty
  floor_mos: 1                   # keep mode: measure of size given to empty PSUs
  isolated: exclude              # merge mode fallback when no neighbor is allowed: keep | exclude

boundaries:
  snap_tolerance_m: 2
  min_dangle_m: 25
  min_block_area_m2: 500
  min_shared_border_m: 10
  block_feature_min_class: minor_road
  classes:                       # strength: higher = stronger, preferred PSU border
    river:        {strength: 10, barrier: true}
    railway:      {strength: 9,  barrier: false}
    major_road:   {strength: 8,  barrier: true}    # motorway, trunk, primary
    canal:        {strength: 7,  barrier: false}
    secondary:    {strength: 6,  barrier: false}   # secondary, tertiary
    minor_road:   {strength: 4,  barrier: false}   # residential, unclassified
    stream:       {strength: 3,  barrier: false}
    track:        {strength: 2,  barrier: false}
    path:         {strength: 1,  barrier: false}
    artificial:   {strength: 0,  barrier: false}
  osm_tag_map: default           # or path to a YAML mapping of OSM tags to classes

occupancy:                       # Section 6
  source: estimate               # estimate (run natseg.occupancy) | column (use existing values)
  column: null                   # source = column: occupancy column in the buildings layer
  column_units: households       # source = column: households | people
  column_missing: error          # source = column: error | zero
  persons_per_household: null    # required when households are estimated with population_raster, or column_units: people; number or mapping by settlement type
  count_unit: building           # building | compound
  compound_distance_m: 5
  filters: [confidence, area, known_sites]   # residential filters (Section 6.4)
  min_confidence: 0.70
  min_building_area_m2: 12
  max_residential_area_m2: null  # optional upper cutoff (Section 6.4)
  households_per_building:       # Section 6.5
    model: population_raster     # population_raster | area_bins | constant
    settlement_types: null       # optional layer path, or "density" for the building-density rule
    area_bins_m2: [12, 40, 100, 250]     # area_bins model: lower bin edges; last bin is open-ended
    per_bin: [0.25, 0.75, 1.0, 2.0]      # area_bins model: households per building in each bin
    rho: 1.5                     # constant model: buildings per household
    low_factor: 0.8              # sensitivity bounds for hh_est_low/high
    high_factor: 1.25

partition:
  method: greedy                 # greedy (metis later)
  split_method: bisection

outputs:
  write_buildings_layer: false
```

The `rho` and `per_bin` defaults are placeholders, not recommendations. `persons_per_household` has no default; take it from a recent DHS, NFHS, or census for the study area. The CLI should say so in its output whenever household estimates rest on config values.

Validation rules for `target` (and each entry in `target.overrides.values`): `min <= size <= max <= split_above` and `split_above >= 2 * min`. Override entries inherit any key they leave out from the top-level `target`, and every value of `overrides.field` in the constraint layer must have an entry or fall back to the top-level target with a logged warning. `empty_blocks.below` must be less than `target.min`. Every class with `barrier: true` must be at or above `block_feature_min_class`, so that barriers always form block borders. `area_bins_m2` and `per_bin` must have the same length. `count_unit: compound` cannot be combined with `occupancy.source: column`. `persons_per_household` is required only when the population-raster model runs with `measure: households`, or when `column_units: people`.

### Default OSM tag map

`osm_tag_map: default` assigns classes as follows. A user-supplied YAML mapping replaces it.

| Class | OSM tags |
|---|---|
| `river` | `waterway=river`, `waterway=riverbank`, and the outlines of `natural=water` polygons (rivers, lakes, ponds, reservoirs) |
| `railway` | `railway=rail`, `light_rail`, `narrow_gauge` |
| `major_road` | `highway=motorway`, `trunk`, `primary`, and their `_link` roads |
| `canal` | `waterway=canal` |
| `secondary` | `highway=secondary`, `tertiary`, and their `_link` roads |
| `minor_road` | `highway=residential`, `unclassified`, `living_street`, `pedestrian`, `road` |
| `stream` | `waterway=stream`, `drain`, `ditch` |
| `track` | `highway=track`, `service` |
| `path` | `highway=path`, `footway`, `cycleway`, `bridleway`, `steps` |

Features that cannot be seen or followed on the ground are dropped before classification: anything tagged `tunnel=yes` or `covered=yes`, and roads, railways, or waterways tagged as proposed, under construction, abandoned, or disused.

`canal` sits between major roads and secondary roads in strength, but is not a barrier. Large irrigation canals (common in Uttar Pradesh) make clear, durable borders, but OSM uses the same tag for small distributaries that people cross easily. A user who knows the local canals are hard to cross can set `canal.barrier: true`. `service` roads (driveways, parking aisles, compound access roads) count as tracks, so they are held back for splitting large blocks rather than used to build blocks.

## 9. Interfaces

### Python API

```python
import natseg

cfg = natseg.load_config("configs/avrugo.yaml")
result = natseg.run(
    cfg
)  # returns a Result with .psus (geometry + attributes), .blocks, .summary, .manifest
result.write()  # writes outputs to cfg.run.output_dir
```

Each stage is also importable (`natseg.blocks.build_blocks`, `natseg.partition.greedy.GreedyPartitioner`, and so on) for users who want to run part of the pipeline.

### CLI

```
natseg run CONFIG.yaml            # full pipeline
natseg validate CONFIG.yaml       # check config and inputs without running
natseg blocks CONFIG.yaml         # stop after atomic blocks (for inspection in QGIS)
natseg occupancy CONFIG.yaml      # run only the occupancy module; write buildings with occupancy columns
natseg calibrate CONFIG.yaml      # later milestone: fit households-per-building values from listing counts
natseg fetch CONFIG.yaml          # download and cache configured data sources
```

Logging via the standard `logging` module; `--verbose` and `--quiet` flags. Long steps show progress per constraint unit.

## 10. Data handling, privacy, and licensing

- natseg never needs household-level records. Calibration takes **aggregated counts per area only**. The calibration loader must reject inputs that look household-level (point geometries, or more rows than a configurable threshold per km²) with a clear error.
- No respondent data, listing coordinates, or other PII may be committed to the repository, including in tests and examples. Test fixtures are synthetic and generated in code.
- No credentials in code or config files. Use environment variables, documented with placeholders like `[API_KEY]`.
- The run manifest records the license of each data source. Defaults: Google Open Buildings under CC BY 4.0; WorldPop under CC BY 4.0; OSM under ODbL; Microsoft under ODbL; Ecopia under its restricted humanitarian license (user must supply files and is responsible for compliance). When outputs include ODbL-derived data, `run_summary.md` should include a note that share-alike terms may apply to published derived databases.

## 11. Testing

### Synthetic fixtures (generated in `tests/fixtures/`)

1. **Grid town**: a 6 by 6 grid of minor roads with one major road and a river cutting across, with buildings placed so the correct partition is known.
2. **Roadless rural block**: one large block with 300 buildings and no internal features, to exercise the artificial splitter.
3. **Footpath settlement**: a dense block with internal footpaths, to check natural sub-feature splitting is preferred over artificial splitting.
4. **Island**: a small block surrounded by a barrier, to check `undersize_isolated` handling.
5. **Dirty topology**: roads with small gaps, overshoots, and duplicates, to test snapping and noding.
6. **Mixed footprints and empty land**: a unit with buildings in a range of footprint sizes, plus building-free blocks both connected to and cut off from populated blocks, to test households-per-building models and all three empty-block modes.

### Invariants (test on every fixture, with `hypothesis` where practical)

- PSUs within each constraint unit, together with any excluded areas, cover the unit exactly: union equals the unit (within tolerance), and pairwise overlaps have zero area.
- No PSU crosses a constraint unit boundary.
- No PSU straddles a barrier: no PSU (or empty group) contains two blocks whose shared border includes a barrier class. Test this on a fixture where a barrier ends partway across a unit.
- Every PSU is a single connected polygon unless flagged `flag_multipart`.
- Total $\hat H$ is preserved from buildings to blocks to PSUs plus the `excluded` layer, counting buildings that remain after buildings inside water polygons are dropped (Section 5.1).
- Results are identical across runs with the same seed and inputs.

### Behavioral tests

- On the grid town, the river and major road are PSU borders in the output.
- Greedy partitioning leaves no PSU below `target.min` unless flagged `undersize_isolated` or `empty`, and produces `oversize` PSUs only when no within-limit neighbor exists.
- Multiplying every households-per-building value and every size limit (`size`, `min`, `max`, `split_above`, `empty_blocks.below`) by the same constant changes no geometry and scales `hh_est` by that constant.
- `AreaBinHouseholds` with a single bin at edge 0 gives the same results as `ConstantHouseholds`.
- In compound mode, each compound counts once: summing `p_residential * hh_per_building` gives its households, and summing `p_residential` under `measure: buildings` gives one per compound.
- Buildings that straddle block borders are counted in exactly one block.
- `PopulationRasterHouseholds` preserves each cell's population (including cells that mix settlement types) when the cell has residential buildings, gives more households to larger footprints, and reports unallocated population when it has none.
- `occupancy.source: column` reproduces the column values, sets `p_residential` to 1 for positive values and 0 otherwise, errors on missing values unless `column_missing: zero`, converts correctly when `column_units: people`, and does not run `natseg.occupancy`.
- `natseg.occupancy` imports nothing from other natseg modules.
- Blocks between `max` and `split_above` are not split; blocks above `split_above` are.
- `target.overrides` applies the right limits to each constraint unit.
- Empty blocks: `merge` leaves no `empty` PSUs except isolated fallbacks; `keep` produces `empty` PSUs with `mos` equal to `floor_mos`; `exclude` writes them to the `excluded` layer and they appear in no PSU.

Target coverage of 85% or more on `src/natseg`, excluding data fetchers that require network access (those get mocked tests).

## 12. Milestones

Build in this order. Each milestone ends with passing tests and a short note in `CHANGELOG.md`.

1. **M0 Scaffold**: package layout, pyproject, config models with validation, CLI skeleton, CI (ruff, mypy, pytest).
2. **M1 Blocks**: feature classification, topology cleaning, polygonization, sliver merging, `natseg blocks` command. Test on fixtures 1 and 5.
3. **M2 Occupancy**: the separate `natseg.occupancy` module (residential filters, `PopulationRasterHouseholds`, `AreaBinHouseholds`, `ConstantHouseholds`, settlement types, compound mode), `natseg occupancy` command, column source, block aggregation.
4. **M3 Greedy partition**: dual graph, barrier removal, empty-block modes, target overrides, greedy partitioner, invariant tests. First end-to-end run on fixtures.
5. **M4 Splitting**: natural sub-feature splitting, recursive bisection fallback, artificial-border flags.
6. **M5 PSU attributes and outputs**: full PSU attribute table, sensitivity bounds, GeoPackage, CSV, summary, manifest.
7. **M6 Real-data pilots**: run with Google buildings and OSM on Malihabad sub-district (Lucknow district, Uttar Pradesh), using its Census 2011 sub-district boundary from SHRUG, and on Avrugo ward (Igalamela-Odolu LGA, Kogi State), using its boundary from GRID3 NGA Operational Wards v4.0 on HDX. Malihabad mixes a small town with villages; Avrugo is a rural ward of about 33 km². No listing data is expected, so check PSUs against satellite imagery and field team feedback. Document results in `docs/methods.md`.
8. **Later**: calibration against listing counts (`natseg calibrate`, Section 6.5), METIS and ReCom partitioners, machine-learning residential filter, height-based households-per-building model, switching the default to an external building occupancy dataset once a good one is published (Section 6.1), printable field maps (PDF/KML), R wrapper via `reticulate`.

## 13. Notes for Claude Code

- `CLAUDE.md` must begin with the line `@~/.claude/python.md`, which imports the owner's Python conventions (uv, ruff, type checking, testing). Follow them throughout.
- Start with M0 and stop for review after each milestone. Do not jump ahead to real data before the synthetic invariants pass.
- Comment code to explain *why* a step exists, not just what it does, especially for geometry cleaning and partitioning choices. Flag assumptions in comments with `# ASSUMPTION:`.
- Prefer vectorized `shapely` 2 and `geopandas` operations; avoid Python loops over geometries except in the partitioner.
- Keep the edge-weight convention (Section 5.5) in one place, with a docstring and a test.
- When a design decision is not covered here, choose the simplest option that keeps the invariants, note it in `docs/decisions.md`, and continue.
- Never add real survey data, listing data, or credentials to the repository.

## 14. Decisions and open questions

### Resolved

1. **License**: Apache-2.0.
2. **Pilot geographies**: Malihabad sub-district, Uttar Pradesh (boundary from SHRUG) and Avrugo ward, Kogi State (boundary from GRID3 via HDX).
3. **Constraint units**: assume only administrative boundaries are available. EAs are supported but not expected.
4. **Barriers**: rivers and major roads (motorway, trunk, primary) are barriers by default. Users can change this per class in config.
5. **Target defaults**: keep 40 (range 30 to 50). These are starting points; research teams are expected to test and adjust them for each survey.
6. **Field segmentation**: out of scope. natseg does not recommend how to split PSUs in the field (Section 2).
7. **Calibration data**: not expected for some time. v1 estimates households from WorldPop by default (Section 6.5), with config-based models as alternatives; calibration is a later milestone.
8. **Occupancy code**: kept in a separate, self-contained module (Section 6.1).

### Open

1. **Boundary data licenses**: confirm the license terms for SHRUG and GRID3 boundaries, and what they allow for published outputs, before sharing pilot results.
