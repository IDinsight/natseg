"""Fixture 6, mixed footprints and empty land (spec Section 11), occupancy part.

Local coordinates (shifted into EPSG:32632 like every fixture). Study area
``box(0, 0, 400, 300)``. Minor roads at x = 200 and y = 150; a primary road
(barrier) runs from (320, 220) up past the top and right past the east edge,
cutting off the empty corner block [320, 400] x [220, 300]. The SE block
[200, 400] x [0, 150] has no buildings but is connected (both for M3). A pond
(``natural=water``) at ``box(60, 200, 90, 230)``.

Population raster: 100 m cells, origin x = -50, top y = 350, 5 x 5, so cell
(row r, col c) covers x in [-50 + 100c, 50 + 100c], y in [250 - 100r,
350 - 100r]. Rows 0-3 touch the study area, row 4 does not.

Cells and buildings (``name`` column; footprint m2; P = cell population):

- (2, 0), edge cell cut by x = 0, P = 50: ``edge_in`` (100, x = 20) and
  ``edge_out`` (150, x = -30, outside the study area). Whole-cell share with
  m = 5: ``edge_in`` gets 50 / 5 * 100 / 250 = 4, not 10.
- (2, 1), P = 200, all rural under the settlement layer: ``a9``, ``a25``,
  ``a60``, ``a150``, ``a400`` (footprints 9 to 400 m2). ``a9`` fails the area
  filter, so D = 635.
- (3, 0), P = 40: ``conf_ok`` (100) and ``conf_low`` (100, confidence 0.5).
- (3, 1), nodata: ``nodata`` (100).
- (2, 2), P = 0: ``zero_pop`` (100).
- (3, 2), P = 30: only ``tiny`` (9 m2), so D = 0 and P is unallocated.
- (2, 3), P = 60, in the SE block: no building, unallocated.
- (1, 1), P = 100, mixed cell: ``urban`` (100, x < 100) and ``rural`` (150,
  x > 100), plus ``pond`` (100) inside the pond. With persons per household
  {urban: 4, rural: 6} and the pond building dropped, each gets y = 10.
- (1, 2), P = 20: ``road`` (100), centred on the x = 200 road, so its
  representative point lies on the border between the two northern blocks.
- (1, 3), P = 80: compounds in the NE block. ``c1`` (100), ``c2`` (100,
  3 m from c1), ``c3`` (36, 4 m from c2): one compound at 5 m; ``c4`` (100,
  6 m from c3) on its own.
- (4, 1), P = 999: outside the cells touching the study area.

Every other pair of buildings is more than 5 m apart.

Expected with the fixture config (filters confidence, area, known_sites
skipped; population raster, m = 5; no settlement types):

- 20 buildings loaded, 1 dropped in water, 1 outside the study area, 18 kept.
- population_total = 580; unallocated = 30 + 60 = 90 (share 90 / 580).
- zero_population: ``zero_pop`` and ``nodata`` (2 of 18); 1 in nodata.
"""

from __future__ import annotations

import geopandas as gpd
import numpy as np
from rasterio.transform import from_origin
from shapely import LineString, box
from shapely.geometry import Polygon

from fixtures import CRS, X0, Y0, Fixture, Population, features_frame, polygons

STUDY_AREA = box(0, 0, 400, 300)
EXT = 50.0
ROAD_X = 200.0
ROAD_Y = 150.0
POND = box(60, 200, 90, 230)
CELL = 100.0
ORIGIN_X, TOP_Y = -50.0, 350.0
NODATA = -9999.0
PERSONS_PER_HOUSEHOLD = 5.0

# Population by (row, col); every other cell is 0.
POPULATION = {
    (2, 0): 50.0,
    (2, 1): 200.0,
    (3, 0): 40.0,
    (3, 1): NODATA,
    (3, 2): 30.0,
    (2, 3): 60.0,
    (1, 1): 100.0,
    (1, 2): 20.0,
    (1, 3): 80.0,
    (4, 1): 999.0,
}
POPULATION_TOTAL = 580.0
POPULATION_UNALLOCATED = 90.0

# name -> (footprint, confidence, hh_external)
BUILDINGS: dict[str, tuple[Polygon, float, float]] = {
    "edge_in": (box(15, 95, 25, 105), 0.9, 1.0),
    "edge_out": (box(-35, 95, -25, 110), 0.9, 1.0),
    "a9": (box(105, 60, 108, 63), 0.9, 0.0),
    "a25": (box(120, 60, 125, 65), 0.9, 0.5),
    "a60": (box(105, 80, 111, 90), 0.9, 1.0),
    "a150": (box(120, 80, 130, 95), 0.9, 1.5),
    "a400": (box(105, 110, 125, 130), 0.9, 3.0),
    "conf_ok": (box(5, 30, 15, 40), 0.9, 1.0),
    "conf_low": (box(25, 5, 35, 15), 0.5, 1.0),
    "nodata": (box(80, 10, 90, 20), 0.9, 1.0),
    "zero_pop": (box(160, 100, 170, 110), 0.9, 1.0),
    "tiny": (box(160, 20, 163, 23), 0.9, 0.0),
    "urban": (box(80, 160, 90, 170), 0.9, 1.0),
    "rural": (box(110, 160, 125, 170), 0.9, 2.0),
    "pond": (box(70, 210, 80, 220), 0.9, 1.0),
    "road": (box(195, 175, 205, 185), 0.9, 1.0),
    "c1": (box(250, 170, 260, 180), 0.9, 1.0),
    "c2": (box(263, 170, 273, 180), 0.9, 0.0),
    "c3": (box(277, 170, 283, 176), 0.9, 0.0),
    "c4": (box(289, 170, 299, 180), 0.9, 1.0),
}


def population_grid() -> np.ndarray:
    values = np.zeros((5, 5), dtype="float32")
    for (r, c), v in POPULATION.items():
        values[r, c] = v
    return values


def population() -> Population:
    transform = from_origin(X0 + ORIGIN_X, Y0 + TOP_Y, CELL, CELL)
    return Population(population_grid(), transform, CRS, NODATA)


def buildings() -> gpd.GeoDataFrame:
    names = list(BUILDINGS)
    return polygons(
        [BUILDINGS[n][0] for n in names],
        name=names,
        confidence=[BUILDINGS[n][1] for n in names],
        hh_external=[BUILDINGS[n][2] for n in names],
    )


def settlement_layer() -> gpd.GeoDataFrame:
    """Two polygons, urban west of x = 100 and rural east of it, covering the
    whole raster extent so no fixture building gets ``"other"``."""
    return polygons(
        [box(-50, -150, 100, 350), box(100, -150, 450, 350)],
        settlement_type=["urban", "rural"],
    )


def mixed_footprints() -> Fixture:
    rows = [
        (LineString([(ROAD_X, -EXT), (ROAD_X, 300 + EXT)]), {"highway": "residential"}),
        (LineString([(-EXT, ROAD_Y), (400 + EXT, ROAD_Y)]), {"highway": "residential"}),
        (LineString([(320, 220), (320, 300 + EXT)]), {"highway": "primary"}),
        (LineString([(320, 220), (400 + EXT, 220)]), {"highway": "primary"}),
        (POND, {"natural": "water"}),
    ]
    return Fixture(
        study_area=polygons([STUDY_AREA]),
        constraint_units=None,
        features=features_frame(rows),
        buildings=buildings(),
        population=population(),
    )
