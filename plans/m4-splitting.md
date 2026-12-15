# Plan: M4 Splitting

Spec: `docs/spec.md` Section 12, milestone M4: natural sub-feature splitting,
recursive bisection fallback, artificial-border flags. Relevant sections: 5
intro (stage 4 `split_oversized`, between occupancy and merging), 5.2
(lower-class features held back for the splitter; border class records), 5.3
(representative points; a building on a border is counted once), 5.4 (all),
5.5 and 5.6 (barrier rules and empty blocks must keep working on split
blocks), 5.7 (`flag_artificial`, `flag_large_structures`), 8
(`target.split_above`, `partition.split_method: bisection`,
`boundaries.classes.artificial`), 11 (fixtures 2 and 3, the split behavioural
test, scaling invariance, invariants, determinism), 13.

Out of scope: the full PSU attribute table, `perim_by_class`,
`perim_natural_share`, CSV, `run_summary.md`, manifest (M5); balanced k-means;
METIS and ReCom. No new config options and no new config validation rules.
`partition.split_method` already accepts only `bisection` (M0), so nothing
dispatches on it.

## Data flow

```
pipeline.run(cfg) -> Result
  run_blocks(cfg)                       (M1)  units, blocks, borders, features.lines
  run_occupancy(cfg)                    (M2)  buildings with p_residential, hh_per_building
  build_psus(units, blocks, borders, lines, buildings, cfg) -> Psus     (new, pure)
      attach.attach_occupancy(buildings, blocks, measure)        (M2)  block_id, size_est
      split.split_oversized(blocks, borders, buildings, lines, units, cfg) -> Blocks  (new, stage 4)
      attach.attach_occupancy(buildings, split.blocks, measure)  (M2, again) re-assign buildings
      merge.merge_blocks(blocks, split.borders, units, cfg)      (M3)
      attributes.add_flags(psus, blocks, split.borders, buildings, measure)   (new)
```

Where code lives:

- `natseg/split.py` (stage 4): `n_pieces`, `bisect_groups`, `voronoi_lines`,
  `Cut`, `cut_block`, `replace_block`, `split_oversized`. Pure, no file access.
- `natseg/blocks.py`: `_unit_faces` becomes public `polygonize_faces` with an
  optional `boundary` argument (M4 reuses it to re-polygonize one block).
- `natseg/attach.py`: new `contributions` helper (one place for "p_i * y_i, or
  p_i under `measure: buildings`"), used by `attach_occupancy` and `split`.
- `natseg/attributes.py`: `add_flags` (the two M4 flags; M5 builds the rest of
  the table here).
- `natseg/merge.py`: log message only.
- `natseg/pipeline.py`: `build_psus`, `Psus`, `run` uses them.

The M3 graph, empty-block handling, greedy partitioner and invariant checks
are unchanged. They keep working because `split_oversized` returns blocks and
border records with exactly the M1 shape and rules: one row per border segment
per side, internal rows always classed, barrier status kept on every inherited
segment, ids unique integers.

## 1. `natseg/blocks.py`: `polygonize_faces`

Rename `_unit_faces` to `polygonize_faces` and add one keyword argument:

```python
def polygonize_faces(
    area: shapely.Geometry,
    lines: gpd.GeoDataFrame,
    rank: dict[str, int],
    boundary: npt.NDArray[np.object_] | None = None,
) -> tuple[npt.NDArray[np.object_], npt.NDArray[np.object_], pd.DataFrame]:
    """Polygonize ``lines`` inside ``area``; return faces, edges, and the edge-side table.

    ``boundary`` is the linework of the area's outline, noded together with
    ``lines``. Default ``[shapely.boundary(area)]`` (M1: a constraint unit).
    M4 passes a block's border-row geometries instead: ``union_all`` keeps
    every input endpoint as a node, so each outline edge then lies on exactly
    one of the block's border rows and can inherit its class and neighbour.
    """
```

Body unchanged except `[shapely.boundary(unit_geom)]` becomes `boundary if
boundary is not None else [shapely.boundary(area)]`. `build_blocks` calls it
without `boundary`, so M1 output does not change. Verified in a prototype:
the south block of fixture 3 re-polygonized with its two footpaths and its
own border rows gives three 20 000 m2 faces, and each of the seven outline
sides matches exactly one parent row.

## 2. `natseg/attach.py`: `contributions`

```python
def contributions(
    buildings: pd.DataFrame, measure: Literal["households", "buildings"]
) -> npt.NDArray[np.float64]:
    """Each building's share of its block's size (spec 6.2): p_i * y_i, or p_i
    under ``measure: buildings``. In compound mode the compound's values sit on
    its largest building and the others contribute 0 (spec 6.6)."""
```

`attach_occupancy` uses it in place of its inline computation (no behaviour
change). `split` and `attributes` use it too.

## 3. `natseg/split.py` (stage 4: spec 5.4)

Module docstring: stage 4, splitting blocks above `target.split_above`:
natural sub-features first, then artificial bisection; what is recorded for
the borders; why buildings are re-assigned afterwards (Section 3.7).

Constants: `ARTIFICIAL = "artificial"` (the class name for every border made
in step 2; config guarantees the class exists, decision M0-2).

### 3.1 `n_pieces`

```python
def n_pieces(size: float, target_size: float) -> int:
    """k = max(2, round(size / target_size)), halves rounded up (spec 5.4)."""
    return max(2, math.floor(size / target_size + 0.5))
```

Not Python's `round`, which rounds halves to even (6.5 -> 6). Doubling `size`
and `target_size` gives the same quotient exactly, so k is scale-invariant.

### 3.2 `bisect_groups` (recursive spatial bisection)

```python
def bisect_groups(
    xy: npt.NDArray[np.float64], weight: npt.NDArray[np.float64], k: int
) -> npt.NDArray[np.intp]:
    """Group sites into at most k groups balanced on weight (spec 5.4).

    ``xy`` (n, 2) are distinct site coordinates, ``weight`` their estimated
    sizes (>= 0). Returns a group label 0..g-1 per site, numbered in the
    order groups are produced (depth first, lower part first); g <= k.
    """
```

Recursive helper on an index array `idx` and a count `k`:

1. **Stop** when `k == 1` or fewer than two sites in `idx` have positive
   weight: all of `idx` is one group. The second rule is spec 5.4's "a single
   building cannot be split": a site carrying all the weight is never cut off
   from the zero-weight sites around it, and bisection stops there.
2. **Axis**: the longer side of the bounding box of `xy[idx]`
   (`np.ptp` per column); x when they are equal.
3. **Order**: `np.lexsort((idx, other_coord, axis_coord))`: by axis
   coordinate, then the other coordinate, then site index (sites are
   distinct, so the last key never decides; it is there so the order is
   total by construction).
4. **Counts and target**: `k1 = k // 2`, `k2 = k - k1`; target weight for the
   first part `t = W * k1 / k`, with `W` the total weight of `idx`
   (`c = np.cumsum(weight[s])`, `W = c[-1]`).
5. **Cut**: the first part is the first `j` sites in that order. Allowed `j`
   keep positive weight on both sides: `j` from `pos[0] + 1` to `pos[-1]`,
   where `pos` are the positions of positive-weight sites in the order.
   Choose `j` minimising `|c[j - 1] - t|`; ties go to the smallest `j`
   (`np.argmin` returns the first).
6. Recurse on the first part with `k1`, then on the second with `k2`.

Balancing uses weights (spec: "not on building count"). Doubling every weight
doubles `c` and `t` exactly, so every comparison and every cut is unchanged
(scale invariance).

### 3.3 `voronoi_lines`

```python
def voronoi_lines(
    xy: npt.NDArray[np.float64], group: npt.NDArray[np.intp], block: shapely.Geometry
) -> npt.NDArray[np.object_]:
    """Outlines of the dissolved Voronoi cells of each group, as LineStrings (spec 5.4)."""
```

1. Extent: the block's bounding box grown by its longest side on every side
   (`d = max(width, height)`), so the diagram covers the block with margin
   and no cell edge runs along the block's outline.
2. `cells = shapely.get_parts(shapely.voronoi_polygons(shapely.multipoints(xy),
   extend_to=extent))`. Sites are distinct (Section 3.6), which GEOS needs
   (duplicate points raise with `ordered=True` and merge cells otherwise).
   Two sites, and collinear sites, work (checked with shapely 2.2 / GEOS
   3.14). `voronoi_lines` is called only with at least two groups, so at
   least two sites.
3. Cell to site: `pt, cell = shapely.STRtree(cells).query(shapely.points(xy),
   predicate="within")`; assert every site appears exactly once (a site lies
   inside its own cell). This avoids `ordered=True`, which needs shapely 2.1
   and GEOS 3.12 while `pyproject.toml` only requires `shapely>=2`.
4. Dissolve: for each group `g`, `shapely.union_all(cells[cell_group == g])`.
5. Return `shapely.get_parts(shapely.get_parts(shapely.boundary(dissolved)))`
   (each between-group edge appears twice, once per side; the union inside
   `polygonize_faces` merges them). The parts on the extent's edge lie
   outside the block and make no face inside it.

### 3.4 `Cut` and `cut_block`

```python
@dataclass(frozen=True)
class Cut:
    """A block re-polygonized into pieces, with border rows keyed by piece index.

    pieces: Polygons, ordered by each piece's lowest face index.
    rows: one row per border segment per side of each piece:
        ``piece`` (int), ``nbr_piece`` (Int64: the piece on the other side,
        NA on the block's outline), ``neighbor_id`` (Int64: on the outline,
        the parent row's neighbour, NA on a unit edge; NA inside the block),
        ``boundary_class``, ``strength`` (Int64), ``barrier`` (bool),
        ``length_m``, ``geometry`` (the edge).
    """

    pieces: npt.NDArray[np.object_]
    rows: pd.DataFrame


def cut_block(
    geom: shapely.Geometry,
    parent: gpd.GeoDataFrame,     # the block's own border rows (block_id == it)
    lines: gpd.GeoDataFrame,      # boundary_class, geometry (strength/barrier not read)
    boundaries: BoundariesConfig,
) -> Cut:
```

Used by both steps; only `lines` differs (lower-class features in step 1,
Voronoi outlines classed `artificial` in step 2).

1. `faces, edges, sides = polygonize_faces(geom, lines,
   class_rank(boundaries.classes), boundary=geom_array(parent))`.
2. **Outline sides** (`neighbor` NA): `mid = line_interpolate_point(edge, 0.5,
   normalized=True)`; `q, r = STRtree(parent geoms).query(mid,
   predicate="dwithin", distance=EPS)`; per `q` keep the `r` with the smallest
   distance (ties: lowest `r`), the M1 nearest-first rule. Assert every
   outline side matched ("an outline edge lies on no border row of its
   block"). Copy `boundary_class`, `strength`, `barrier`, `neighbor_id` from
   the parent row: the piece inherits the parent's outer border exactly,
   including barriers and null-class unit edges.
3. **Inner sides**: class from `polygonize_faces`; assert not null (inner
   edges lie on `lines`); `strength`, `barrier` from `boundaries.classes`.
4. **Slivers**: `group = merge_slivers(shapely.area(faces), sides,
   boundaries.min_block_area_m2)` with `sides` carrying `face`, `neighbor`,
   `barrier`, `length_m`. Same rule as M1 (spec 5.2): a face below
   `min_block_area_m2` joins the neighbour across its longest shared
   non-barrier border. Outline rows have no neighbour face, so they never
   take part.
5. **Pieces**: groups ordered by lowest face index; `piece_of_face`;
   `pieces[p] = shapely.union_all(faces[piece_of_face == p])`. A merged group
   is joined by shared edges, so each piece is one Polygon. Faces are never
   joined otherwise, so in step 2 each part of a group's cell inside the block
   is its own piece (spec: "each part becomes its own block").
6. **Rows**: `piece = piece_of_face[face]`; inner rows get `nbr_piece =
   piece_of_face[neighbor]` and rows with `piece == nbr_piece` (inside a
   merged sliver group) are dropped, as in M1.

### 3.5 `replace_block`

```python
def replace_block(
    blocks: gpd.GeoDataFrame, borders: gpd.GeoDataFrame, block_id: int, cut: Cut, first_id: int
) -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame, npt.NDArray[np.int64]]:
    """Replace one block by the pieces of ``cut``, with ids first_id, first_id + 1, ...

    Returns the new tables and the new ids (in piece order).
    """
```

1. `ids = first_id + arange(len(cut.pieces))`.
2. Blocks: drop the row of `block_id`; append rows `block_id = ids`,
   `constraint_unit_id` of the parent, `area_m2 = shapely.area(pieces)`,
   `geometry = pieces`.
3. New border rows (columns `BORDER_COLUMNS` + `geometry`, M1 dtypes:
   `neighbor_id` and `strength` Int64, `barrier` bool, `boundary_class`
   object with nulls): `block_id = ids[piece]`; `neighbor_id = ids[nbr_piece]`
   for inner rows, the inherited `neighbor_id` for outline rows;
   `constraint_unit_id` of the parent.
4. Mirror rows: every outline row with a non-null `neighbor_id`, with
   `block_id` and `neighbor_id` swapped (same class, barrier, length,
   geometry). These replace the neighbour's rows that pointed at the parent:
   the parent's outline rows and the neighbour's rows facing it were the same
   segments, and the new outline edges partition them.
5. Borders: drop rows with `block_id == block_id` or `neighbor_id ==
   block_id` (NA counts as not equal); append new rows and mirror rows.

Every internal segment is again recorded once from each side, and internal
rows always have a class, which `graph.build_graph` asserts.

### 3.6 Sites, sizes and ownership inside the split

Computed once in `split_oversized`:

- `w = attach.contributions(buildings, measure)`.
- `pts = occupancy.representative_points(buildings)`; `xy =
  shapely.get_coordinates(pts)` (the point every stage locates a building by,
  spec 5.3; in compound mode the compound's weight sits on its largest
  building, so it is located by that building's point).

For a block or piece `T` with buildings `m` (a boolean mask over the
buildings):

- **Sites**: `np.unique(xy[m], axis=0, return_inverse=True)`; site weight =
  `np.bincount(inverse, w[m])`. All of `T`'s buildings are sites, zero-weight
  ones included (spec: "Voronoi cells around building representative points";
  `# ASSUMPTION:` comment). Distinct coordinates make Voronoi cells well
  defined; buildings sharing a point stay together.
- **Ownership**: an array `owner` (block id per building) starts as the
  `block_id` from the first `attach_occupancy`. After a cut of `T`, its
  buildings are re-assigned with the M2 rule: the piece whose polygon
  intersects the point, lowest piece index (= lowest new id) on ties
  (`STRtree(pieces).query(pts[m], predicate="intersects")`). A point in no
  piece (only possible through float noise at the outline) keeps no owner.
- **In-split size** of a block or piece: `math.fsum` of `w` over the
  buildings it owns. Used only for the split decisions; final sizes come
  from re-running `attach_occupancy` (Section 3.7). Every comparison inside
  the split uses in-split sizes on both sides, including `H_B` for the
  oversized block itself (the `fsum` over the buildings it owns before any
  cut). Do not compare against `size_est`: `attach_occupancy` sums with
  pandas, which can differ from `fsum` in the last bit, so a step-1 cut that
  leaves every building in one piece could look like a reduction (or a real
  one could be missed). With `H_B` from `fsum`, a piece holding all of
  `B`'s buildings has exactly `H_B`.

### 3.7 `split_oversized`

```python
def split_oversized(
    blocks: gpd.GeoDataFrame,  # M1 blocks + size_est (attach_occupancy)
    borders: gpd.GeoDataFrame,  # M1 border records
    buildings: gpd.GeoDataFrame,  # + block_id, p_residential, hh_per_building
    lines: gpd.GeoDataFrame,  # prepared feature lines, every class (features.prepare_features)
    units: gpd.GeoDataFrame,
    config: NatsegConfig,
) -> Blocks:
    """Stage 4: split every block above its unit's split_above (spec 5.4).

    Returns ``natseg.blocks.Blocks``: blocks with ``block_id``,
    ``constraint_unit_id``, ``area_m2``, ``geometry`` (no ``size_est``: call
    ``attach_occupancy`` again), and border records in the M1 format.
    """
```

1. `limits = merge.unit_limits(units, config.target)` (per-unit `size` and
   `split_above`, spec 8 overrides). `lower = lines[strength < floor]`
   (reset index), where `floor` is the strength of
   `block_feature_min_class`: exactly the lines M1 held back (spec 5.2).
2. Oversized: blocks with `size_est > split_above` of their unit (strictly
   above, spec 5.4), in ascending `block_id`. None: return the input tables
   (blocks without `size_est`).
3. `next_id = max(block_id) + 1`. For each oversized block `B` (the loop is
   over oversized blocks only, like M1's loop over units; each iteration is
   vectorised; comment this against spec 13):
   - **Step 1, natural sub-features**: `cut = cut_block(geom_B, rows of B,
     lower, cfg.boundaries)`. If it has at least two pieces, compute their
     in-split sizes. Keep it if the largest piece is strictly smaller than
     `H_B`, `B`'s own in-split size (Section 3.6; "keep the result if it
     reduces the maximum piece size"): `replace_block`, advance `next_id`,
     re-assign ownership. Step-2
     targets: the kept pieces whose in-split size is `> split_above`, in
     piece order. Otherwise (one piece, or not kept) the target is `B`
     itself.
   - **Step 2, artificial**: for each target `T` with in-split size `H_T`
     (`H_B` for `B`): sites of `T`'s buildings; `k = n_pieces(H_T,
     limits.size)`; `group = bisect_groups(sites, site_weights, k)`. With one
     group (a single positive-weight site), `T` stays whole. Otherwise
     `art = voronoi_lines(...)` as a GeoDataFrame with `boundary_class =
     "artificial"` (and the class's strength/barrier, for a uniform lines
     frame), `cut = cut_block(geom_T, rows of T, art, cfg.boundaries)`,
     `replace_block`, re-assign ownership. With one piece after sliver
     merging, `T` stays whole.
   - Step 2 runs once per target. A piece still above `split_above`
     afterwards (bisection stopped at a single building) stays a block; M3
     flags its PSU `oversize`, and `add_flags` gives it
     `flag_large_structures` (Section 4).
4. **Ids**: ids of step-1 pieces that step 2 replaced are gone. Renumber the
   surviving new ids, ascending, to `max(original id) + 1, + 2, ...` in
   `blocks.block_id`, `borders.block_id` and `borders.neighbor_id`, so ids
   stay consecutive and depend only on the inputs. Sort blocks by
   `block_id`, reset the index.
5. Log at INFO per run: `"Split %d oversized blocks into %d blocks: %d along
   lower-class features, %d with artificial borders; %d blocks left above
   split_above"`. A `T` left whole is also logged at DEBUG with its id.

Blocks processed earlier change their neighbours' rows (mirrors), so a later
oversized block's own rows already point at the earlier block's pieces. That
is why replacements are applied to the tables one block at a time rather than
collected and applied at the end.

**Why re-run `attach_occupancy`.** Each building must be in exactly one block,
and a point on a shared border goes to the lower `block_id` (decision M2-4).
New pieces get the highest ids, so a building on the parent's outline that
went to the parent now goes to the neighbour. Re-running the M2 function on
the split blocks applies that rule everywhere and gives sizes that the
invariants (total preserved, each building counted once) hold for by
construction. In-split sizes can differ from these only for such border
points.

## 4. `natseg/attributes.py`: `add_flags` (spec 5.4, 5.7)

Module docstring: PSU attributes (spec 5.7). M4 adds the two flags splitting
produces; M5 builds the full table and run summary here.

```python
FLAG_COLUMNS = ["flag_artificial", "flag_large_structures"]


def add_flags(
    psus: gpd.GeoDataFrame,  # merge.Merged.psus
    blocks: gpd.GeoDataFrame,  # merge.Merged.blocks (with psu_id)
    borders: gpd.GeoDataFrame,  # after splitting
    buildings: gpd.GeoDataFrame,  # with block_id (attach after splitting)
    measure: Literal["households", "buildings"],
) -> gpd.GeoDataFrame:
    """The PSU table with flag_artificial and flag_large_structures inserted before geometry."""
```

- **`flag_artificial`** ("any artificial border", spec 5.7): the PSU's
  perimeter includes a border row of class `artificial`. A row counts for
  the PSU of its `block_id` when the block on the other side is in another
  PSU or in no PSU (excluded). An artificial border between two pieces that
  end up in the same PSU is not one field teams need to find, so it does not
  count.
- **`flag_large_structures`** (spec 5.7's definition): with `c =
  attach.contributions(buildings, measure)` and each building's PSU through
  its block, the largest `c` in the PSU is at least half of the PSU's
  `size_est`, and `size_est > 0`. The piece that bisection leaves oversize
  around one building (spec 5.4) gets it through this rule, because that
  building alone is above `split_above`.

Columns of `Result.psus`: `psu_id, constraint_unit_id, size_est, mos,
flag_size, flag_multipart, flag_artificial, flag_large_structures, geometry`.
`merge.PSU_COLUMNS` (merge's own output) is unchanged.

## 5. `natseg/merge.py`

Only the log message in `merge_blocks`: `"%d blocks are above split_above
after splitting"` (still contains `"blocks are above split_above"`, which
`test_oversized_block_stays_whole` checks). Remove "until M4" wording from
the docstring and comment there.

## 6. `natseg/pipeline.py`

```python
@dataclass(frozen=True)
class Psus:
    """Output of :func:`build_psus`, all in the blocks' CRS."""

    blocks: gpd.GeoDataFrame  # split blocks + size_est, psu_id, excluded_id
    borders: gpd.GeoDataFrame  # border records after splitting
    buildings: gpd.GeoDataFrame  # + block_id (after splitting)
    psus: gpd.GeoDataFrame  # merge columns + FLAG_COLUMNS
    excluded: gpd.GeoDataFrame


def build_psus(
    units: gpd.GeoDataFrame,
    blocks: gpd.GeoDataFrame,
    borders: gpd.GeoDataFrame,
    lines: gpd.GeoDataFrame,
    buildings: gpd.GeoDataFrame,
    cfg: NatsegConfig,
) -> Psus:
    """Stages 3 to 5 and the M4 flags on in-memory inputs (no file access)."""
```

Body as in the data-flow diagram. `run` calls `run_blocks`, `run_occupancy`,
then `build_psus(blocks_run.units, blocks_run.blocks.blocks,
blocks_run.blocks.borders, blocks_run.features.lines, occ.buildings, cfg)`
and fills `Result` from it (`borders` is now the post-split table; update the
field comment). Module docstring: M4 adds splitting (stage 4) and the two
flags. Tests use `build_psus` to run the pipeline on in-memory fixtures.

`merge.unit_limits` is called by both `split_oversized` and `merge_blocks`,
so a missing override entry logs its warning twice. Accepted: it keeps both
stage signatures self-contained.

## 7. CLI, io

No change in behaviour. `natseg run` writes the extra PSU columns through
`Result.write()`. `natseg blocks` still stops before splitting (atomic
blocks, spec 9).

## 8. Tests

All synthetic, generated in code, no network.

### Fixtures: new `tests/fixtures/splitting.py`, registered in `_builders`

Both read `hh` with `occupancy.source: column` (reuse `COLUMN_CONFIG` from
`fixtures.barriers`, or move it to `fixtures/__init__.py`). Buildings are
6 x 6 m boxes centred on the listed points (their representative point is the
centre). Docstring states the known answers below.

- **`roadless_rural()` (fixture 2).** Study area `box(0, 0, 400, 400)`; one
  `highway=primary` line from `(-EXT, 300)` to `(400 + EXT, 300)`. Blocks:
  south `[0, 400] x [0, 300]` (120 000 m2, no internal features) and north
  `[0, 400] x [300, 400]` (empty), a barrier pair. 300 buildings at `(10 +
  20i, 10 + 20j)`, `i` in 0..19, `j` in 0..14, `hh = 1.0`. Known answer
  (checked with a prototype of Section 3): `H = 300`, `k = 8`; eight pieces
  with sizes 37, 38, 37, 38, 37, 38, 37, 38 (DFS order; the first cut falls
  exactly between columns 9 and 10), areas 14 800 / 15 200 m2. Default
  target: eight `ok` PSUs (all within 30 to 50, so no merges), each
  `flag_artificial`, none `flag_large_structures`; the north block is the
  one excluded row (barrier-bounded and empty: merge-mode isolated
  fallback).
- **`footpath_settlement()` (fixture 3).** Study area `box(0, 0, 300, 300)`;
  `highway=residential` from `(-EXT, 200)` to `(300 + EXT, 200)`;
  `highway=footway` from `(x, -EXT)` to `(x, 200)` for `x = 100, 200`
  (ending on the road, so they are noded with it). Blocks: south `[0, 300] x
  [0, 200]` and north (empty). 120 buildings: 40 per strip at `(x0 + 10 +
  20i, 12.5 + 25j)`, `x0` in (0, 100, 200), `i` in 0..4, `j` in 0..7, `hh =
  1.0`. Known answer: `H = 120 > 80`; step 1 gives three 100 x 200 strips of
  40 (max 40 < 120: kept), none above `split_above`, so no step 2. Three
  `ok` PSUs of 40 (plus the empty north block merged into one of them), no
  `artificial` border row anywhere, borders between the strips classed
  `path`. (A whole-block bisection of the same buildings would also cut at
  x = 100 and 200, so the test tells the steps apart by border class.)

### `tests/helpers.py`

- `blocks_and_lines(fx, boundaries=None) -> (units, blocks, borders,
  lines)`: as `blocks_of`, also returning `prepared.lines`. `blocks_of`
  calls it and drops `lines`.
- `buildings_at(points, weights) -> GeoDataFrame`: 2 x 2 m boxes centred on
  local points (shifted like every fixture), `p_residential = 1.0`,
  `hh_per_building = weights`.
- `in_memory(fx, buildings, cfg) -> Psus`: `blocks_and_lines(fx,
  cfg.boundaries)` then `pipeline.build_psus`.
- `check_borders(blocks, borders)`: border records are consistent:
  every `block_id` and non-null `neighbor_id` is a block of the same unit;
  no row has `block_id == neighbor_id`; per block, summed `length_m` equals
  the block's perimeter (rel 1e-9); per ordered pair, summed length equals
  the reverse pair's and the set of classes is the same; no internal row has
  a null class. Holds for M1 output too.

### `tests/test_split.py`

Unit tests:

- `n_pieces`: (300, 40) -> 8; (260, 40) -> 7 (6.5 rounds up; `round` gives
  6); (100, 40) -> 3; (81, 40) -> 2; (50, 40) -> 2 (the max(2, .) floor);
  (520, 80) -> 7.
- `bisect_groups`:
  - four equal sites on a horizontal line, k = 2 -> labels `[0, 0, 1, 1]`;
  - axis: sites spread more in y than x are cut by y;
  - weight not count: weights `[3, 1, 1, 1]` along x, k = 2 -> `[0, 1, 1,
    1]`;
  - k = 3 on six equal sites -> group sizes 2, 2, 2 (target share 1/3);
  - ties: four equal sites, k = 3 -> sizes 1, 1, 2 (smallest cut wins);
  - one positive site: weights `[0, 5, 0]`, k = 3 -> one group;
  - zero-weight sites never form a group alone: weights `[0, 0, 1, 1, 0,
    0]` along x, k = 2 -> `[0, 0, 0, 1, 1, 1]`;
  - property (`hypothesis`, `max_examples=50`): random distinct points,
    weights from `[0, 0.5, 1, 3, 100]`, k from 2 to 10: at most k groups,
    every group has positive weight (when any weight is positive), labels
    unchanged when every weight is doubled.
- `voronoi_lines` (block `box(0, 0, 100, 100)`): sites `(25, 50)`, `(75,
  50)` in two groups -> `union_all(lines) ∩ block` is the segment x = 50,
  length 100 (the parts on the grown extent lie outside the block); three
  collinear sites `(10, 50)`, `(50, 50)`, `(90, 50)` with groups `[0, 0, 1]`
  -> the segment x = 70.

`split_oversized` through `in_memory` / directly, each followed by
`check_borders` and `check_invariants`:

- **Left whole between max and split_above**: fixture 3 with target
  `{split_above: 120}` (H = 120 is not above): blocks and borders equal to
  M1's (ids, geometry, rows); one PSU of 120 flagged `oversize`; no
  `artificial` row.
- **Fixture 2**: eight pieces with the sizes above; new ids are `3..10`
  (consecutive after the M1 ids 1, 2); the north block's rows now point at
  the top pieces, total length 400, all `major_road` and barrier, mirrored
  on the pieces; every inner row between pieces is `artificial`.
- **Fixture 3**: three strips, rows between them `path`, no `artificial`.
- **Step 1 then step 2**: fixture 3's geometry with 100 buildings in the
  west strip (a 5 x 20 lattice at `(10 + 20i, 5 + 10j)`), 10 in each other
  strip at `(x0 + 50, 10 + 20j)`, `j` in 0..9 (`hh = 1`). H = 120; step 1 kept (max 100 < 120); the west strip
  (100 > 80) gets `k = 3` (2.5 rounds up) and splits into artificial pieces
  of 33, 33, 34; the other strips stay whole; `path` rows remain between
  the strips.
- **Step 1 rejected**: fixture 3's road plus one footway from `(250, 210)`
  to `(310, 150)` cutting an empty 800 m2 corner off the south block, no
  strip paths; 120 buildings at `(10 + 20i, 10 + 20j)`, `i` in 0..11, `j` in
  0..9. Step 1's pieces are 0 and 120, which does not lower the max, so it
  is dropped: no `path` row in the borders; step 2 gives three pieces of 40
  (areas 16 000, 22 000, 22 000 m2).
- **Sliver**: fixture 3 plus a footway from `(-10, 30)` to `(30, -10)`
  (cuts a 200 m2 corner): still three strips of 20 000 m2 (the corner
  merges back into the west strip); no row lies on the corner path.
- **U-shaped block (multipart)**: study area `box(0, 0, 300, 300)`,
  `highway=residential` along `(100, 350) -> (100, 100) -> (200, 100) ->
  (200, 350)`: a U block (70 000 m2) and the notch block. (a) Buildings
  (weight 7 each) at `(25..275 step 50, 20)` and `(20, 290)`, `(50, 290)`,
  `(80, 290)`, `(220, 290)`, `(250, 290)`, `(280, 290)`: H = 84, k = 2, cut
  by y; the upper group's cell meets the U in both arms, so three pieces of
  42, 21, 21 (one per arm). (b) Same bottom row, left arm only at weight 14:
  pieces of 42, 42, and 0 (the top of the right arm, no buildings). With
  `empty_blocks.mode: exclude` the 0 piece (with the empty notch) is
  excluded; with `merge` it is in a PSU. Checked with a prototype.
- **Single large building**: fixture 2's study area and road (so the south
  block is `box(0, 0, 400, 300)`; a features layer with no rows is not a
  tested input of `prepare_features`), with its buildings replaced by 24 of
  weight 1 at `(25 + 50i, 50 + 100j)`, `i` in 0..7, `j` in 0..2, and one of
  weight 100 at `(210, 160)`. H = 124, k = 3, pieces 12, 8, 104. Exactly one block is
  above `split_above`, and it holds the big building; its PSU is `oversize`
  and `flag_large_structures`; no other PSU has `flag_large_structures`.
- **One building only**: the same geometry with just the weight-100
  building: `k = 3` but one group, so the block stays whole (same id and
  geometry), its PSU `oversize` with `flag_large_structures`, no
  `artificial` row.
- **Determinism**: two `split_oversized` calls on fixture 2 give equal
  blocks and borders (`assert_geodataframe_equal`).
- **Property** (`hypothesis`, `max_examples=10`, `deadline=None`): fixture
  2's blocks with random weights per building from `[0.0, 0.5, 1.0, 2.0,
  90.0]`, random seed, mode: `check_borders`, `check_invariants`, total size
  from buildings preserved, and a second run gives equal output.

### `tests/test_attributes.py`

On hand-built tables (no geometry work):

- `flag_artificial`: two PSUs separated by an artificial row -> both
  flagged; two pieces with an artificial row between them in one PSU and
  only `minor_road` rows outward -> not flagged; an artificial row facing an
  excluded block -> the PSU is flagged.
- `flag_large_structures`: largest 30 in a PSU of 50 -> True; 20 of 50 ->
  False; exactly 25 of 50 -> True; a PSU of size 0 -> False; under
  `measure: buildings` the largest `p_residential` is used.

### `tests/test_pipeline_invariants.py`

- `check()` also runs `check_borders(m.blocks, result.borders)`, so every
  existing fixture checks the border records.
- Fixture 2 and 3 end to end (`run_fixture`): invariants, total size from
  buildings preserved, determinism (`psus`, `excluded`, `blocks`, `borders`
  equal across two runs), and the known answers above (8 PSUs, 37/38,
  `flag_artificial` all True, one excluded row; three PSUs of 40, no
  artificial flag).
- Scaling invariance (spec 11), parametrised over fixtures 2 and 3: write
  the fixture twice; in the second copy double `hh` in `buildings.gpkg`
  (read, multiply, write) and run with target `{size: 80, min: 60, max: 100,
  split_above: 160}` and `empty_blocks.below: 1.0`. Same block geometries
  (`assert_geoseries_equal` on blocks sorted by id), same border rows (ids,
  classes), same `psu_id` per block, same flags, `size_est` doubled exactly.
  (Factor 2 so float arithmetic scales exactly; comment this.)

### `tests/test_cli.py`

- `test_run_grid_town`: expected `psus` columns gain `flag_artificial`,
  `flag_large_structures` before `geometry`.
- New `test_run_roadless_rural`: exit 0; "Wrote 8 PSUs in 1 constraint
  units"; "Excluded 1 empty areas"; layers `psus`, `blocks`, `excluded`;
  `psus.flag_artificial` all True.

### `tests/test_blocks.py`

No change needed (`_unit_faces` is not imported by tests). M1 known answers
must still pass after the rename.

## 9. Docs

- `docs/decisions.md`: new `## M4` section with the decisions below.
- `CHANGELOG.md`: M4 entry (spec 12), e.g.:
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
  - Still to come in M5: as listed in the M3 entry.
- `README.md`: status M4; the `psus` column list gains the two flags; drop
  "splitting oversized blocks (M4)" from what is still to come.
- Docstrings: `split.py`, `attributes.py`, `pipeline.py`, `blocks.py`
  (`polygonize_faces`), `merge.py` (log wording).

## Decisions to record in docs/decisions.md

1. **Natural sub-features** are the prepared lines weaker than
   `block_feature_min_class` (the ones M1 holds back), used together in one
   re-polygonization of the block. Slivers merge as in M1. The result is
   kept when its largest piece is strictly smaller than the block, with
   pieces sized by the buildings' representative points.
2. **Bisection.** Sites are the distinct representative points of the
   block's buildings, zero-weight ones included, weighted by `p_i * y_i` (or
   `p_i`). Each cut is along the longer side of the sites' bounding box (x on
   ties), splits k into `k // 2` and the rest, and aims the first part at
   that share of the weight; the cut nearest the target wins (the earlier
   cut on ties), and a cut must leave positive weight on both sides.
   Bisection stops at k = 1 or when fewer than two sites carry weight. Step 2
   runs once; a piece still above `split_above` stays.
3. **Voronoi borders.** The diagram covers the block's bounding box grown by
   its longest side. Cells are dissolved per group and their outlines
   polygonized with the block's border; each resulting face is a block
   (slivers merged as in M1), so a group in several parts gives several
   blocks.
4. **Border records and ids.** A piece's border on its parent's outline
   inherits the parent row's class, barrier status, and neighbour, and the
   neighbour gets matching rows. New blocks get ids after the largest M1 id,
   consecutive, in order of the parent's id.
5. **Buildings are re-assigned after splitting** with the M2 rule (the
   `attach_occupancy` step runs again), so a building on a split block's
   outline can move to the neighbour with the lower id. Sizes computed during
   splitting only decide the splits.
6. **M4 flags.** `flag_artificial`: the PSU's perimeter includes an
   `artificial` border (one whose other side is another PSU or excluded
   land). `flag_large_structures`: spec 5.7's rule, largest building at least
   half of a positive `size_est`. Both are added to `psus` by
   `natseg.attributes.add_flags`; M5 builds the rest of the table.

## Verification

```
uv run ruff check .
uv run ruff format --check .
uv run mypy
uv run pytest --cov            # 85% floor, already configured
# CLI smoke run on fixture 2 (outputs/ is git-ignored)
uv run python -c "import sys; sys.path.insert(0, 'tests'); from fixtures import write_fixture; from pathlib import Path; print(write_fixture('roadless_rural', Path('outputs/smoke-m4')))"
uv run natseg run outputs/smoke-m4/config.yaml
uv run python -c "import geopandas as gpd; p = gpd.read_file('outputs/smoke-m4/out/natseg_output.gpkg', layer='psus'); print(p.drop(columns='geometry').to_string())"
uv run python -c "import sys; sys.path.insert(0, 'tests'); from fixtures import write_fixture; from pathlib import Path; print(write_fixture('footpath_settlement', Path('outputs/smoke-m4-f3')))"
uv run natseg run outputs/smoke-m4-f3/config.yaml
uv run python -c "import geopandas as gpd; p = gpd.read_file('outputs/smoke-m4-f3/out/natseg_output.gpkg', layer='psus'); print(p.drop(columns='geometry').to_string())"
```

Expected: fixture 2 prints "Wrote 8 PSUs in 1 constraint units", flags `ok
8`, "Excluded 1 empty areas", and a `psus` table with sizes 37/38 and
`flag_artificial` True; fixture 3 prints three PSUs of 40 with
`flag_artificial` False. Show the output of each before calling M4 done.
