# Plan: M3 Greedy partition

Spec: `docs/spec.md` Section 12, milestone M3: dual graph, barrier removal,
empty-block modes, target overrides, greedy partitioner, invariant tests, and
the first end-to-end run on fixtures. Relevant sections: 3 (barrier, dual
graph, empty block), 5 intro, 5.5, 5.6, 5.7 (only `psu_id`, `size_est`, `mos`,
`flag_size`, `flag_multipart`), 8 (`target`, `empty_blocks`, `partition`), 9,
11 (fixtures 1, 4, 6, the invariants, and the M3 behavioural tests), 13.

Out of scope: splitting oversized blocks (M4); the full PSU attribute table,
sensitivity bounds, `boundaries`/`buildings` output layers, CSV,
`run_summary.md`, and the manifest (M5); METIS and ReCom. No new config
options and no new config validation rules.

## Data flow

```
pipeline.run(cfg) -> Result
  run_blocks(cfg)                      (M1)  units, blocks, borders
  run_occupancy(cfg)                   (M2)  buildings with p_residential, hh_per_building
  attach.attach_occupancy(...)         (M2)  buildings + block_id, blocks + size_est
  merge.merge_blocks(blocks, borders, units, cfg) -> Merged          (new, stage 5)
      merge.unit_limits(units, cfg.target)           per-unit TargetLimits
      for each constraint unit, in units order:
          graph.build_graph(...)        -> DualGraph   (blocks, edges, barrier pairs)
          merge.handle_empty(...)       -> EmptyBlocks (partition graph, empty PSUs, excluded)
          GreedyPartitioner().partition(partition graph, cfg) -> {node: label}
      number PSUs, build `psus` and `excluded` tables, add psu_id/excluded_id to blocks
Result.write() -> natseg_output.gpkg with psus, blocks, excluded (when any)
cli.run -> pipeline.run + Result.write + a short report
```

`run` calls `run_blocks` and `run_occupancy` as they are, so the study area
and features are read twice. That costs little and avoids changing M1/M2
code.

Where code lives:

- `natseg/graph.py`: `cut_cost`, `DualGraph`, `build_graph`, `contract`,
  `tie_ranks`.
- `natseg/partition/base.py`: `Partitioner` protocol.
- `natseg/partition/greedy.py`: `GreedyPartitioner`.
- `natseg/merge.py` (new; stage 5 `merge_blocks` of spec Section 5): per-unit
  limits, empty-block handling (spec 5.6), running the partitioner, PSU
  numbering, the `psus` and `excluded` tables. Pure functions, no file access.
- `natseg/pipeline.py`: `Result`, `run`.
- `natseg/__init__.py`: export `run` and `Result`.
- `natseg/cli.py`: `natseg run`.

Within a unit every node id is a block id (an `int`). The graph never has an
edge between units: M1 builds blocks per unit, so a border on a unit edge
has a null `neighbor_id`. Running each unit on its own is therefore the same
as running on the whole study area, and it is how spec Section 5 describes
the pipeline. It also gives one place to look up each unit's target limits.

## 1. `natseg/graph.py` (spec 5.5)

Module docstring: the dual graph of one constraint unit, the barrier
adjacency kept beside it, and the cut-cost convention.

### `cut_cost`

```python
def cut_cost(strength: int, s_max: int) -> int:
    """Cost of cutting a dual-graph edge, c_ij = s_max + 1 - s_ij (spec 5.5).

    A PSU border along a strong feature (major road, river) is good, so
    cutting there is cheap; a border along a footpath or artificial line is
    bad, so cutting there is expensive. ``s_max`` is the largest strength in
    the config (``BoundariesConfig.max_strength``), so every cost is >= 1.
    This is the only place the convention is defined: every "weakest
    boundary" choice in natseg ranks by the highest cut cost.
    """
    return s_max + 1 - strength
```

### `DualGraph`

```python
@dataclass(frozen=True)
class DualGraph:
    """The dual graph of one constraint unit, as one partitioning problem (spec 5.5).

    graph: networkx.Graph. Node = block id (after `contract`, the id of one
        block standing for a group of blocks). Node attributes:
        ``blocks`` (tuple[int, ...], sorted block ids the node stands for),
        ``size`` (float, sum of size_est in the configured measure),
        ``area_m2`` (float). Edge attributes: ``strength`` (int, s_ij, the
        strongest feature on the shared border) and ``length_m`` (float).
    barrier_nbrs: node -> nodes it shares a barrier border with. Barrier
        pairs have no edge; they are kept here so merges of multi-block
        components can be checked (spec 5.5: a barrier may end partway
        across a unit).
    links: pass-through links (spec 5.6), (lo, hi) node pair -> strength.
        Empty except in keep and exclude modes.
    """

    unit_id: str
    limits: TargetLimits
    graph: nx.Graph
    barrier_nbrs: Mapping[int, frozenset[int]]
    links: Mapping[tuple[int, int], int] = field(default_factory=dict)

    def separated(self, a: Iterable[int], b: Collection[int]) -> bool:
        """Whether any node in ``a`` shares a barrier border with any node in ``b``."""
        return any(not self.barrier_nbrs.get(x, frozenset()).isdisjoint(b) for x in a)
```

`limits` lives on the graph because the partitioner protocol only receives
`(graph, config)` and target limits can differ by unit (`target.overrides`).
Nobody mutates `graph` after construction (convention; documented).

### `build_graph`

```python
def build_graph(
    unit_id: str,
    blocks: pd.DataFrame,      # one unit's blocks: block_id, size_est, area_m2
    borders: pd.DataFrame,     # that unit's border rows (blocks.BORDER_COLUMNS)
    limits: TargetLimits,
    min_shared_border_m: float,
) -> DualGraph:
```

Vectorised with pandas, no geometry:

1. `inner = borders[borders.neighbor_id.notna()]`, then keep rows with
   `block_id < neighbor_id`. M1 records every internal segment once from
   each side, so this keeps each segment once.
2. `pairs = inner.groupby(["block_id", "neighbor_id"]).agg(barrier=("barrier",
   "any"), strength=("strength", "max"), length_m=("length_m", "sum"))`.
   An internal row always has a class (internal edges lie on feature
   lines, M1); `assert` that `strength` has no nulls, with that reason in
   the message.
3. Pairs with `barrier`: no edge, whatever their length; add both
   directions to `barrier_nbrs`.
4. Other pairs with `length_m > min_shared_border_m` (strictly above,
   "length above" in spec 5.5): edge with `strength` (int) and `length_m`.
   Shorter pairs: no edge and no record.
5. Add every block as a node, sorted by `block_id`, including blocks with no
   edges (`blocks=(b,)`, `size=float(size_est)`, `area_m2`).

### `contract`

```python
def contract(
    dg: DualGraph,
    groups: Mapping[int, Collection[int]],
    links: Mapping[tuple[int, int], int] | None = None,
) -> DualGraph:
    """A graph whose node ``h`` stands for the nodes ``groups[h]`` (h in groups[h]).

    Nodes in no group are dropped with their edges. Sizes and areas add up,
    ``blocks`` are concatenated and sorted, edges between groups keep the
    strongest strength and the summed length, and barrier pairs are carried
    over to the groups (so a merged node is separated from everything any
    of its members was separated from). ``links`` (already keyed by group
    ids) replaces the links.
    """
```

Used by `handle_empty` for every mode: in merge mode a group is a populated
block plus the empty groups that joined it; in keep and exclude modes every
populated block is its own group and the empty blocks are dropped. Edge
order: iterate `dg.graph.edges` and map both ends; skip self-loops.

### `tie_ranks`

```python
def tie_ranks(nodes: Iterable[int], seed: int) -> dict[int, int]:
    """A random rank per node, fixed by ``seed``, for breaking ties (spec 5.5).

    order = sorted(nodes); perm = numpy.random.default_rng(seed).permutation(len(order)).
    """
```

Ranks depend only on the seed and the node ids, so results are identical
across runs with the same seed and inputs.

## 2. `natseg/partition/` (spec 5.5)

### `base.py`

```python
class Partitioner(Protocol):
    """Groups the nodes of one unit's dual graph into PSUs (spec 5.5).

    Returns node -> label. Nodes with the same label form one PSU. Labels
    are only meaningful within the call; `merge.merge_blocks` turns them into
    the `{constraint_unit_id}-{sequence}` ids. Every node of
    ``graph.graph`` must get a label.
    """

    def partition(self, graph: DualGraph, config: NatsegConfig) -> dict[int, int]: ...
```

`config` gives `run.seed` and `boundaries.max_strength`; limits come from
`graph.limits`. `natseg/partition/__init__.py` keeps its docstring and
re-exports nothing (spec 9 imports `natseg.partition.greedy.GreedyPartitioner`).

### `greedy.py`: `GreedyPartitioner`

A plain class with no state (`partition` builds everything locally). Loops
in Python are fine here (spec 13). Docstring states the rules (a), (a′),
(b) and the stopping rule in spec words.

State, all keyed by the component's root node:

- `members: dict[int, set[int]]`; a node is a root iff it is a key.
- `size: dict[int, float]`, `area: dict[int, float]`.
- `nbr: dict[int, dict[int, int]]`: root -> neighbouring root -> strength of
  the boundary between them, which is the strongest `s_ij` over the edges
  they share (spec 5.5). Initialised from graph edges.
- `link: dict[int, dict[int, int]]`: the same for pass-through links,
  initialised from `graph.links`.
- `bar: dict[int, set[int]]`: root -> roots it is barrier-separated from,
  initialised from `graph.barrier_nbrs`. Kept per component so the
  barrier check is one set lookup.
- `rank = tie_ranks(graph.graph.nodes, config.run.seed)`.
- `s_max = config.boundaries.max_strength`, `lim = graph.limits`.

Loop:

```
heap = [(size[v], rank[v], v) for v in nodes if size[v] < lim.min]; heapify
while heap:
    s, _, a = heappop(heap)
    if a not in members or size[a] != s:      # stale entry: merged or grown since
        continue
    cands = {c: st for c, st in nbr[a].items() if c not in bar[a]}
    if not cands:                               # spec 5.6: links only without a direct neighbour
        cands = {c: st for c, st in link[a].items() if c not in bar[a]}
    if not cands:
        continue                                # undersize_isolated; permanent (see below)
    c = choose(a, cands)
    r = merge(a, c)
    if size[r] < lim.min:
        heappush(heap, (size[r], rank[r], r))
return {v: root for root, ms in members.items() for v in ms}
```

The heap always yields the smallest undersize component (ties: lowest rank).
An entry is stale when its root has merged (no longer a key) or grown (sizes
only grow, and the grown root was pushed again). Isolation is permanent:
merges elsewhere only relabel `a`'s neighbours and links, and a relabelled
barrier-separated neighbour stays in `bar[a]`, so nothing new becomes
allowed. Components at or above `min` are never taken from the heap, but can
receive a merge under rule (b).

`choose(a, cands)`:

```
key = lambda c: (-cut_cost(cands[c], s_max), rank[c])     # weakest boundary, then rank
fits = [c for c in cands if size[a] + size[c] <= lim.max]
fits_area = fits if lim.max_area_km2 is None else \
    [c for c in fits if area[a] + area[c] <= lim.max_area_km2 * 1e6]
pool = fits_area or fits or list(cands)       # rules (a), (a′), (b)
return min(pool, key=key)
```

`merge(a, c)`: the root is whichever of `a`, `c` has the lower rank (so a
component's rank is the lowest rank of its members), the other is `o`.
Move `members`, add `size` and `area`. For `nbr` and `link` alike: pop
`o`'s table, drop `o` from `r`'s table, and for each `(d, st)` in `o`'s old
table with `d != r`: `t[r][d] = max(t[r].get(d, st), st)`, then in `d`'s
table replace `o` with `r` at that value. For `bar`: union `o`'s set into
`r`'s and replace `o` with `r` in each of those neighbours' sets. A
pass-through merge also updates `nbr` normally, so the merged component's
direct neighbours are the union of both sides'.

Link strengths merge with `max`, which matches spec 5.6: a link's strength
is the strongest feature on either component's border with the empty group,
and a merged component's border is the union of its members' borders.

Comparisons: undersize means `size < min`; a merge fits when the merged
size is `<= max` (spec: "stays at or below"). No tolerance; float sums are
compared as they are.

## 3. `natseg/merge.py` (stage 5: spec 5.5, 5.6)

Module docstring: stage 5, `merge_blocks`. Per constraint unit: build the
dual graph, handle empty blocks, run the partitioner, then number the PSUs and
build the `psus` and `excluded` tables.

### `unit_limits`

```python
def unit_limits(units: gpd.GeoDataFrame, target: TargetConfig) -> dict[str, TargetLimits]:
```

- `target.overrides.field` is None: every unit gets `target.limits_for(None)`.
- Field set but not a column of `units` (also when there is no constraint
  layer, as `prepare_units` then has only `constraint_unit_id`): raise
  `InputError(f"target.overrides.field {field!r} is not a column of the
  constraint units layer")`.
- Otherwise `target.limits_for(None if pd.isna(v) else v)` per unit. A value
  with no override entry falls back with the warning `limits_for` already
  logs (spec 8). A null value uses the top-level target.

### `handle_empty` (spec 5.6)

```python
@dataclass(frozen=True)
class EmptyBlocks:
    graph: DualGraph                       # what the partitioner sees
    empty_psus: list[tuple[int, ...]]      # block ids of each `empty` PSU
    excluded: list[tuple[int, ...]]        # block ids of each excluded group

def handle_empty(dg: DualGraph, cfg: EmptyBlocksConfig, seed: int, s_max: int) -> EmptyBlocks:
```

Works on `dg` as built by `build_graph`: barrier edges and short borders are
already gone, so empty-block handling never joins land across a barrier.
`rank = tie_ranks(dg.graph.nodes, seed)`.

1. **Candidates**: nodes with `size < cfg.below`.
2. **Groups**: start with each candidate alone. Go through edges with both
   ends candidates, sorted by `(strength, lo, hi)` (weakest first). Join the
   two groups unless they are the same or `dg.separated(group_u, group_v)`.
   The check means a group cannot wrap around the end of a barrier (spec
   5.5: "and when forming empty groups"). Sort the groups by lowest block id.
3. **Group totals**: a group is empty only if the sum of its sizes is
   `< cfg.below`. The blocks of other groups are populated blocks from here
   on, each a node of its own. `populated` = every node not in an empty group.
4. **Mode `merge`**: `host = {p: {p} for p in populated}`. For each empty
   group `G` in order:
   - `s[p]` = strongest edge strength between `G` and populated block `p`,
     over the edges of `dg.graph`.
   - Allowed hosts: `p` with `not dg.separated(G, host[p])`. The check is
     against the block plus the groups that have already joined it, so two
     groups that share a barrier border cannot both join it.
   - If any host is allowed, pick `min(allowed, key=lambda p: (-cut_cost(s[p], s_max), rank[p]))`
     (the weakest boundary) and add `G` to `host[p]`.
   - Otherwise fall back to `cfg.isolated`: `keep` -> `empty_psus`,
     `exclude` -> `excluded`.
   - Partition graph: `contract(dg, host)`, no links.
5. **Modes `keep` and `exclude`**: every empty group goes to `empty_psus`
   (`keep`) or `excluded` (`exclude`). Pass-through links: for each group
   `G`, `s[p]` as above for the populated blocks next to `G`; for each pair
   `p < q` of them, `links[(p, q)] = max(links.get((p, q), -1), max(s[p], s[q]))`.
   Partition graph: `contract(dg, {p: {p} for p in populated}, links)`.
   The barrier check is not done here: links connect populated components,
   and the partitioner checks them when it uses one ("through pass-through
   links", spec 5.5).

A unit with no populated block leaves an empty partition graph; in merge
mode every group then takes the isolated fallback.

### `merge_blocks`

```python
@dataclass(frozen=True)
class Merged:
    blocks: gpd.GeoDataFrame     # input blocks + psu_id, excluded_id
    psus: gpd.GeoDataFrame       # see "PSU table"
    excluded: gpd.GeoDataFrame   # see "Excluded table"; zero rows if nothing excluded

def merge_blocks(blocks: gpd.GeoDataFrame, borders: gpd.GeoDataFrame,
                 units: gpd.GeoDataFrame, config: NatsegConfig) -> Merged:
```

`blocks` must carry `size_est` (from `attach.attach_occupancy`). Steps:

1. `limits = unit_limits(units, config.target)`.
2. Log at INFO the number of blocks above their unit's `split_above`, with
   "left whole until splitting is implemented (M4)". Such blocks are ordinary
   nodes: never undersize, possibly the target of rule (b), and their PSU is
   flagged `oversize` (it is above `max`).
3. For each unit (in `units` order, index `i`): select its blocks and border
   rows by `constraint_unit_id`; `build_graph`; `handle_empty(dg,
   config.empty_blocks, config.run.seed, config.boundaries.max_strength)`;
   `labels = GreedyPartitioner().partition(empty.graph, config)` (the only
   method `partition.method` allows). Expand each label to its blocks
   through the nodes' `blocks` attribute. PSU block sets = the partition
   groups plus `empty.empty_psus` (marked empty). Sort them by lowest block id
   and number them `f"{unit_id}-{k}"`, `k` from 1 (spec 5.7). Log at INFO:
   `"Constraint unit %s (%d/%d): %d blocks, %d PSUs, %d excluded areas"`.
4. Excluded groups get `excluded_id` 1, 2, ... across the run, in unit order,
   then lowest block id.
5. Blocks get `psu_id` (pandas `string` dtype, NA when excluded) and
   `excluded_id` (`Int64`, NA otherwise). Every block gets exactly one of
   the two.

#### PSU table

`blocks[psu_id.notna()].dissolve(by="psu_id", aggfunc={"constraint_unit_id":
"first", "size_est": "sum"})`, then columns in this order:

| Column | Value |
|---|---|
| `psu_id` | `{constraint_unit_id}-{k}` |
| `constraint_unit_id` | the unit |
| `size_est` | sum of block `size_est` |
| `mos` | `size_est`; for `empty` PSUs `max(size_est, empty_blocks.floor_mos)` (spec 5.6) |
| `flag_size` | `empty` for groups from `empty_psus`; else `undersize_isolated` if `size_est < min`; `oversize` if `> max`; else `ok`, with the unit's limits |
| `flag_multipart` | dissolved geometry has more than one polygon (`shapely.get_num_geometries(...) > 1`) |
| `geometry` | dissolved blocks |

`undersize_isolated` is right for every undersize greedy PSU, because
greedy stops only when the undersize components left have no allowed
neighbour (spec 5.5; comment this). Rows sorted by unit order, then `k`.
(Dissolve sorts `"1-10"` before `"1-2"`, so sort explicitly.)

Only pass-through merges put blocks that do not share a border into one
PSU, so `flag_multipart` is set exactly for PSUs "in several parts separated
by empty land" (spec 5.7).

#### Excluded table

`blocks[excluded_id.notna()].dissolve(by="excluded_id", aggfunc=
{"constraint_unit_id": "first", "size_est": "sum"})`. Columns
`excluded_id`, `constraint_unit_id`, `size_est`, `geometry`; one row per
excluded group (keep-mode groups are PSUs, not rows here). With nothing
excluded: a zero-row GeoDataFrame with those columns and the blocks' CRS.
M5 adds excluded area and building counts to `run_summary.md`.

## 4. `natseg/pipeline.py`

Module docstring: M3 adds `run`, the full pipeline up to PSUs.

```python
@dataclass(frozen=True)
class Result:
    """Output of :func:`run` (spec 9), all in ``crs``. M5 adds the summary and manifest."""

    config: NatsegConfig
    crs: pyproj.CRS
    units: gpd.GeoDataFrame
    blocks: gpd.GeoDataFrame  # + size_est, psu_id, excluded_id
    borders: gpd.GeoDataFrame  # M1 border records (M5 needs them for perimeters)
    buildings: gpd.GeoDataFrame  # + block_id
    psus: gpd.GeoDataFrame
    excluded: gpd.GeoDataFrame
    occupancy: OccupancySummary

    def write(self) -> Path:
        """Write natseg_output.gpkg to run.output_dir and return its path.

        Layers: psus, blocks, and excluded when anything is excluded (spec 5.8).
        Replaces any existing file (write_layers).
        """


def run(cfg: NatsegConfig) -> Result:
    """Run the pipeline from inputs to PSUs (stages 1-5; splitting comes in M4)."""
```

`run`: `blocks_run = run_blocks(cfg)`; `occ = run_occupancy(cfg)`;
`buildings, blocks = attach.attach_occupancy(occ.buildings,
blocks_run.blocks.blocks, cfg.target.measure)`; `merged =
merge.merge_blocks(blocks, blocks_run.blocks.borders, blocks_run.units, cfg)`;
return the `Result`.

`natseg/__init__.py`: `from natseg.pipeline import Result, run` and add both
to `__all__`. Import order needs no care: nothing in `pipeline`'s imports
reads `natseg.__version__`.

## 5. `natseg/cli.py`: `natseg run CONFIG.yaml`

```python
from natseg.pipeline import run as run_pipeline  # the command itself is named `run`


@app.command()
def run(config: ConfigArg) -> None:
    """Run the full pipeline."""
```

Load the config; `run_pipeline(cfg)`, turning `InputError` and
`OccupancyInputError` into `Error: ...` and exit 1 (as `occupancy` does);
`path = result.write()`. Print:

```
Wrote <n> PSUs in <u> constraint units to <path>
PSU size flags: ok <a>, oversize <b>, undersize_isolated <c>, empty <d>
Excluded <k> empty areas (layer `excluded`).          # only when k > 0
<the _config_values_note, when it applies>
```

Module docstring: `run` now works; `calibrate` and `fetch` still report
their milestone.

## 6. Tests

All synthetic, generated in code, no network.

### Fixture changes (`tests/fixtures/`)

- `Fixture` gains `config: dict[str, dict[str, Any]] | None = None`:
  config sections the fixture needs. `write_fixture(name, directory, config:
  Mapping[str, Mapping[str, Any]] | None = None)` updates each section of the
  default config with `fixture.config`, then with `config`
  (`data.setdefault(section, {}).update(values)`, so a section the default
  config lacks, such as `empty_blocks`, is created).
- **Grid town (fixture 1)**: buildings. One `box(x0 + 15, y0 + 15, x0 + 25,
  y0 + 25)` per block, with `(x0, y0)` the block's lower-left corner over
  `x0 in (0, 100, 200, 250, 300, 400, 500)`, `y0 in (0, 100, 200, 300, 350,
  400, 500)`, column `hh = 10.0` (49 buildings; none in the pond at
  [40, 60]^2). `config = {"occupancy": {"source": "column", "column": "hh"}}`.
  Without units the [200, 300] column is one block with two buildings (20).
  Update the docstring with the known answers below.
- **New `tests/fixtures/barriers.py`**, registered in `_builders`:
  - `island()` (fixture 4). Study area `box(0, 0, 400, 400)`, no constraint
    layer; `highway=residential` at x = 200 and y = 200 (running `EXT` past
    the edges); a `highway=primary` ring as a closed **LineString**
    (250, 250) -> (350, 250) -> (350, 350) -> (250, 350) -> (250, 250).
    (`to_lines` keeps LineStrings only, so a `LinearRing` would be
    dropped.) Buildings with `hh`: 20 in each of the four outer blocks
    (`box(90, 90, 100, 100)`, `box(290, 90, 300, 100)`, `box(90, 290, 100,
    300)`, `box(210, 210, 220, 220)`), 5 on the island (`box(295, 295, 305,
    305)`). Blocks (checked): SW, SE, NW 40 000 m2, NE 30 000 m2 (with the
    island as a hole), island 10 000 m2; one barrier pair (NE, island).
    Known answer with the default target: three PSUs, two of 40 (`ok`) and
    the island alone at 5 (`undersize_isolated`).
  - `barrier_end()`: a barrier that ends partway across the unit. Study area
    `box(0, 0, 300, 200)`; `highway=residential` at x = 100 and x = 200;
    `highway=primary` from (-EXT, 100) to (150, 100), continuing as
    `highway=tertiary` from (150, 100) to (300 + EXT, 100). Six 100 x 100
    blocks (checked): the border between the middle pair is half major
    road, half secondary, so both the west and middle pairs are barrier
    pairs, and the east pair has an ordinary secondary edge. Blocks on
    opposite sides of the primary road are joined by a path round its end.
    One building per block at its centre, `hh = 10`.
  Both set `config = {"occupancy": {"source": "column", "column": "hh"}}`.
- Fixture 6 is reused as it is (block sizes with the fixture config, checked:
  SE 0, SW 52, NW 24, NE 16, pond 0, corner 0).

Test helpers (in `tests/conftest.py` or a `tests/helpers.py` module):

- `dual_graph(sizes, edges, barriers=(), links=None, limits=TargetLimits(),
  areas=None) -> DualGraph`: builds a graph by hand, without geometry.
- `blocks_of(fx: Fixture) -> tuple[units, blocks, borders]` built in memory
  (`prepare_units`, `prepare_features`, `build_blocks`), as in
  `test_blocks.run`.
- `check_invariants(units, blocks, borders, psus, excluded, min_shared_border_m)`:
  asserts the spec 11 invariants (below). Used by the pipeline tests and the
  hypothesis tests.

`check_invariants`:

1. Coverage: per unit, the union of its PSUs and excluded areas equals the
   unit (symmetric difference area <= 1e-6 x unit area), and the pieces'
   areas add up to the union's area within the same tolerance (no overlaps).
2. No unit crossing: every PSU's blocks share one `constraint_unit_id`, and
   `psu.difference(unit).area <= 1e-6 * psu.area`.
3. No barrier straddling: for every border row with `barrier` and a
   neighbour, the two blocks have different `psu_id` (or either is NA)
   and different `excluded_id` (or either is NA).
4. Connectivity: every PSU without `flag_multipart` is one Polygon, and its
   blocks are connected through borders of non-barrier length >
   `min_shared_border_m` (computed from the border rows, not from
   `build_graph`). (No fixture has a border shorter than that, so a
   single-polygon PSU is always connected in the graph as well.)
5. Every block has exactly one of `psu_id`, `excluded_id`.
6. Size: `psus.size_est.sum() + excluded.size_est.sum() ==
   blocks.size_est.sum()` (rel 1e-9).

### `tests/test_graph.py`

- `cut_cost`: `cut_cost(10, 10) == 1`, `cut_cost(0, 10) == 11`; strictly
  decreasing in strength; with the default config, major road (8) costs 3,
  path (1) costs 10.
- `build_graph` on hand-made border frames: strength is the max over a
  pair's rows; lengths add up; a border exactly `min_shared_border_m` long
  gives no edge, one just above does; a barrier row anywhere in a pair
  removes the edge and records the pair even when short; outer-edge rows
  (null neighbour) are ignored; a block with no borders is still a node;
  node attributes.
- `build_graph` on grid town blocks (per unit, summed): 50 nodes, 63 edges,
  15 barrier pairs (river 3 + 4, major road 7, pond 1); no edge between
  blocks whose centroids lie on opposite sides of x = 300 (east unit) or
  y = 350.
- `contract`: sizes and areas add, strength is the max, length the sum,
  barrier pairs carried to group ids, ungrouped nodes dropped, `links`
  replaced.
- `tie_ranks`: the same seed gives the same ranks; it is a permutation of
  `range(n)`.

### `tests/test_partition.py` (`GreedyPartitioner` on hand-built graphs)

Limits `min 30, size 40, max 50` unless stated. Only the final labels are
observable, so in every choice test the neighbours that A chooses between
are at or above `min` (they are never popped themselves and the losing
neighbour stays a PSU of its own) unless the test says otherwise. Without
this, a losing undersize neighbour would later merge in by rule (b) and
every node would share one label.

- All nodes at or above `min`: no merges.
- Rule (a): A = 10 with neighbours B (30, strength 4) and C (30, strength
  1): labels {A, C}, {B}.
- Rule (a) skips neighbours over `max`: B (45, strength 1), C (25,
  strength 4) -> C.
- Area cap: with `max_area_km2` set, the weakest neighbour that breaks the
  cap is passed over for one within it; when every neighbour breaks it, rule
  (a′) takes the weakest within `max`.
- Rule (b): every neighbour gives more than `max` -> the weakest, and
  `merge_blocks` would flag it `oversize` (checked in `test_merge.py`).
- Component boundary strength: A = 5 and X = 5 joined by strength 0; C =
  30 touches A at strength 1 and X at 8; D = 25 touches X at 5. A and X
  merge first (strength 0 is the weakest for either), then {A, X} (10) is
  popped before D (25) and merges with D, because its boundary with C is
  8 (the strongest), not 1. Labels {A, X, D}, {C}. (A rule that took the
  weakest edge, 1, would give {A, X, C}.)
- Barrier across components: path A - B - C, sizes 10 each, barrier pair
  (A, C). Whatever the seed (0 to 19), no label is shared by A and C, and
  the components left below `min` have no allowed neighbour.
- Isolated node (no edges) stays alone.
- Links (A = 10, other nodes 30): used only when there is no direct allowed
  neighbour (A with a direct neighbour B and a weaker link to C merges with
  B); without one, the
  link is used and rules (a), (a′), (b) apply to links (two links, the
  weaker wins); a barrier-separated link is not used.
- Ties are seeded: a centre node A = 10 with two identical neighbours (30
  each, same strength), so A joins exactly one of them. The
  result is the same for repeated calls with one seed, and over seeds 0 to
  19 both outcomes occur (deterministic, since the seeds are fixed).
- Property (`hypothesis`, `max_examples=50`, `deadline=None`): random grid
  graphs (2 to 6 by 2 to 6), sizes from `st.floats(0, 70)`, strengths 0 to
  10, some edges turned into barrier pairs, random seed. Checks: every node
  labelled; each label's nodes are connected in the graph; every component
  below `min` has no neighbouring component that is not barrier-separated;
  no component contains a barrier pair; same result on a second call.

### `tests/test_merge.py`

`handle_empty` on hand-built graphs:

- Group totals: two adjacent candidates of 0.3 are populated (0.6 >=
  0.5); two of 0.2 are an empty group.
- Group formation around a barrier end: candidates E1 - E3 - E2 with
  barrier pair (E1, E2) give two groups, not one.
- Merge: the group joins the populated neighbour across the weakest boundary
  (strongest edge per neighbour, then the lowest); a barrier-separated
  neighbour is passed over; two groups that share a barrier border cannot
  both join the same block (the second goes to its other neighbour, or the
  isolated fallback).
- Merge fallback: a group with no allowed neighbour goes to `excluded` with
  `isolated: exclude` and to `empty_psus` with `isolated: keep`.
- Keep and exclude: groups go to `empty_psus` / `excluded`; the partition
  graph has only populated nodes; links between every pair of populated
  blocks next to a group, with strength the max of their two borders with it.

`unit_limits`: no field -> top-level for every unit; grid town units with
`overrides: {field: unit_name, values: {W: {...}}}` -> W gets the override,
E the top-level target with the warning in `caplog`; a field that is not a
column -> `InputError`; no constraint layer with a field set -> `InputError`.

`merge_blocks` on in-memory fixture blocks with sizes set directly:

- Pass-through (spec 5.6): three blocks in a row (lines at x = 100 and
  x = 200 in `box(0, 0, 300, 100)`, `minor_road`), sizes 20, 0, 20. `exclude`:
  one PSU of 40 with `flag_multipart`, and one excluded row. `keep`: that PSU
  plus an `empty` PSU with `mos == floor_mos`. `merge`: one PSU of 40, not
  multipart.
- An oversized block (size 100 > `split_above` 80) stays whole: its PSU's
  geometry equals the block's, flagged `oversize`; the INFO message is logged.
- Rule (b) end to end: the oversize flag appears.
- PSU ids: `{unit}-{k}` numbered by lowest block id; `excluded_id` from 1.
- Overrides on grid town (W `{size: 10, min: 5, max: 15, split_above: 30}`,
  blocks 10 each): every W PSU is one block flagged `ok`; every E PSU has at
  least 30 and is not `undersize_isolated`.
- Scaling invariance (spec 11; holds without splitting): sizes from
  `hypothesis` on grid town blocks, run once as they are and once with every
  size and `size`, `min`, `max`, `split_above`, `empty_blocks.below`
  multiplied by 2. Same `psu_id` per block and same excluded blocks;
  `size_est` doubled. (Factor 2 so float sums scale exactly and no
  comparison flips; comment this.)

### `tests/test_pipeline_invariants.py` (end to end, spec 11)

Each fixture written with `write_fixture` into `tmp_path`, run with
`natseg.run(load_config(path))`, then `check_invariants`. Also:

- Total size from buildings: `sum(p_residential * hh_per_building)` over
  buildings (all have a `block_id`) equals `psus.size_est.sum() +
  excluded.size_est.sum()` (rel 1e-9), counting only buildings left after
  the water drop.
- Determinism: two runs of the same config give equal `psus`, `excluded`
  (`geopandas.testing.assert_geodataframe_equal`) and block `psu_id`s.

Fixture tests:

- Grid town, default target: the river and major road are PSU borders: in
  every PSU, block centroids all lie on one side of y = 350, and in unit E
  on one side of x = 300. The pond is the only excluded row (merge-mode
  isolated fallback). No PSU has `flag_multipart`.
- Grid town, known partition: target `{size: 250, min: 200, max: 300,
  split_above: 600}` makes every component undersize, so each region
  bounded by the river, the major road, and the unit edge becomes one
  `undersize_isolated` PSU, whatever the seed. Six PSUs: unit W south of
  the river 120 (12 blocks; the pond is excluded) and north 90 (9); unit E
  west of the major road south 40 (4) and north 30 (3), east of it south
  120 (12) and north 90 (9). The test identifies each by its blocks'
  centroids.
- Grid town with `empty_blocks.isolated: keep`: the pond is an `empty` PSU
  with `mos == 1`; no `excluded` rows.
- Island: three PSUs as in the fixture docstring.
- Barrier end: invariants for seeds 0 to 19 with the default target. With
  the default target some seeds never try a merge across the barrier's
  end, so also run seeds 0 to 19 with target `{size: 250, min: 200, max:
  300, split_above: 600}`, where every component is undersize and greedy
  keeps merging until blocked. Known answer for every seed (blocks
  identified by centroid; WS/WN, MS/MN, ES/EN = west, middle, east,
  south/north): exactly two PSUs, both `undersize_isolated`, one holding
  WS and MS and the other WN and MN (ES and EN fall on either side,
  depending on the seed). Without the cross-component barrier check all
  six blocks (60 < 200) would end in one PSU along the path WS-MS-ES-EN-
  MN-WN.
- Fixture 6 in each mode (spec 11 empty-block test):
  - `merge`: the SE block is in a PSU; pond and corner are the two excluded
    rows; no `empty` PSU; NE (16, the smallest) merges with NW (24) into 40
    `ok`, because 16 + 52 would exceed `max`; SW (52) is above `max` but
    never undersize, so it stays alone, `oversize`.
  - `merge` + `isolated: keep`: pond and corner are `empty` PSUs.
  - `keep`: SE, pond, corner are `empty` PSUs with `mos == floor_mos`.
  - `exclude`: those three are the excluded rows and in no PSU.
- Hypothesis (`max_examples=25`, `deadline=None`) on `merge_blocks` with
  grid town and barrier-end blocks built once per module: sizes per block
  from `st.sampled_from([0.0, 0.2, 5.0, 10.0, 25.0, 60.0, 100.0])`, mode,
  `isolated`, and seed drawn; `check_invariants`, plus a second call with the
  same inputs gives the same result.

### `tests/test_cli.py`

- Drop `run` from `test_unimplemented_commands` (keep
  `test_unimplemented_command_still_validates_config`, which fails on
  config loading first).
- `natseg run` on grid town: exit 0; layers `{"psus", "blocks", "excluded"}`
  (`pyogrio.list_layers`); `psus` columns as in the PSU table; output has
  "Wrote <n> PSUs in 2 constraint units" and the flag line.
- With `empty_blocks.isolated: keep`: no `excluded` layer.
- Missing buildings path -> exit 1 with `Error:`.

## 7. Docs

- `docs/decisions.md`: new `## M3` section (below).
- `CHANGELOG.md`: M3 entry (spec 12), listing what M5 will add (the full
  attribute table, sensitivity bounds, `boundaries` and `buildings` layers,
  CSV, `run_summary.md`, `run_manifest.json`, `Result.summary` and
  `.manifest`).
- `README.md`: status M3; `natseg run` in Usage with its output layers;
  `run` removed from the "not yet implemented" list.
- Docstrings: `graph.py`, `partition/base.py`, `partition/greedy.py`,
  `merge.py`, `pipeline.py`, `cli.py`, `io.py` (it now writes the `natseg run`
  GeoPackage). `split.py` and `attributes.py` stay as they are.

## Decisions to record in docs/decisions.md

1. **Dual graph per constraint unit.** Two blocks are adjacent when the
   summed length of all their shared border segments is above
   `min_shared_border_m` (strictly) and none of it is a barrier. `s_ij` is
   the strongest class on any of those segments. A pair with any barrier
   segment is a barrier pair whatever its length. Blocks touching at a
   point only are not adjacent.
2. **Seeded tie-breaking.** Each node gets a random rank from
   `numpy.random.default_rng(run.seed)` (a permutation over the unit's
   sorted node ids). Ties in size (smallest component first), in boundary
   strength (neighbour choice, empty-group host choice) go to the lowest
   rank; a merged component keeps the lower of its two ranks.
3. **Empty groups** are built by joining candidate pairs along graph edges,
   weakest first, skipping any join that would put two barrier-separated
   blocks in one group, so a group cannot wrap around a barrier's end.
4. **Merge mode** handles groups in order of their lowest block id. A group
   joins the adjacent populated block whose strongest shared border is the
   weakest, checked for barriers against that block and the groups already
   joined to it. A group whose neighbours are all barrier-separated or
   empty takes the `isolated` fallback.
5. **Pass-through links** exist only in `keep` and `exclude` modes. When two
   components share several empty groups, the link takes the strongest of
   them. A merged PSU's area for `max_area_km2` leaves out the empty land.
   `flag_multipart` is set when the dissolved PSU has more than one polygon.
6. **Target overrides**: `target.overrides.field` must be a column of the
   constraint units layer (an input error otherwise, including when there is
   no constraint layer). A unit with a null value uses the top-level target.
7. **M3 output.** `natseg run` writes `natseg_output.gpkg` with `psus`
   (`psu_id`, `constraint_unit_id`, `size_est`, `mos`, `flag_size`,
   `flag_multipart`), `blocks` (with `size_est`, `psu_id`, `excluded_id`),
   and `excluded` when anything is excluded (one row per excluded group:
   `excluded_id`, `constraint_unit_id`, `size_est`), replacing any existing
   file. PSU sequence numbers follow each PSU's lowest block id within its
   unit, `empty` PSUs included; `excluded_id` counts from 1 across the run.
8. **Oversized blocks stay whole until M4.** A block above `split_above` is an
   ordinary node; its PSU is flagged `oversize`, and the run logs how many
   there are.

## Verification

```
uv run ruff check .
uv run ruff format --check .
uv run mypy
uv run pytest --cov            # 85% floor, already configured
# CLI smoke runs (outputs/ is git-ignored)
uv run python -c "import sys; sys.path.insert(0, 'tests'); from fixtures import write_fixture; from pathlib import Path; print(write_fixture('grid_town', Path('outputs/smoke-m3')))"
uv run natseg run outputs/smoke-m3/config.yaml
uv run python -c "import geopandas as gpd; p = gpd.read_file('outputs/smoke-m3/out/natseg_output.gpkg', layer='psus'); print(p.drop(columns='geometry').to_string())"
uv run python -c "import sys; sys.path.insert(0, 'tests'); from fixtures import write_fixture; from pathlib import Path; print(write_fixture('mixed_footprints', Path('outputs/smoke-m3-f6'), {'empty_blocks': {'mode': 'exclude'}}))"
uv run natseg run outputs/smoke-m3-f6/config.yaml
uv run python -c "import geopandas as gpd; e = gpd.read_file('outputs/smoke-m3-f6/out/natseg_output.gpkg', layer='excluded'); print(e.drop(columns='geometry').to_string())"
```

Show the output of each before calling M3 done.
