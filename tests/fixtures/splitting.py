"""Splitting fixtures: fixture 2 (roadless rural block) and fixture 3 (footpath settlement).

Both are single-unit study areas read with ``occupancy.source: column`` from
``hh``. Buildings are 6 x 6 m boxes centred on the listed points, so each
building's representative point is its centre.

``roadless_rural()`` (spec 11, fixture 2). Study area ``box(0, 0, 400, 400)``;
one primary road (a barrier) along y = 300. Blocks: south ``[0, 400] x
[0, 300]`` (120 000 m2, no internal features) and north ``[0, 400] x
[300, 400]`` (empty). 300 buildings at ``(10 + 20i, 10 + 20j)``, i in 0..19,
j in 0..14, ``hh = 1``. Known answer: H = 300 > 80, k = round(300 / 40) = 8;
step 2 gives eight pieces of 37, 38, 37, 38, 37, 38, 37, 38 (depth-first
order; the first cut falls between columns 9 and 10), areas 14 800 and
15 200 m2. With the default target: eight ``ok`` PSUs, each with
``flag_artificial`` and none with ``flag_large_structures``; the north
block is the one excluded row (barrier-bounded and empty: the merge-mode
isolated fallback).

``footpath_settlement()`` (spec 11, fixture 3). Study area ``box(0, 0, 300,
300)``; a residential road along y = 200; footways along x = 100 and
x = 200 from below the study area up to the road. Blocks: south ``[0, 300]
x [0, 200]`` and north (empty). 120 buildings, 40 in each 100 m strip at
``(x0 + 10 + 20i, 12.5 + 25j)``, x0 in (0, 100, 200), i in 0..4, j in 0..7,
``hh = 1``. Known answer: H = 120 > 80; step 1 cuts three 100 x 200 strips
of 40 (largest 40 < 120: kept), none above ``split_above``, so no step 2.
Three ``ok`` PSUs of 40 (the empty north block merged into one of them), no
``artificial`` border, ``path`` borders between the strips.
"""

from __future__ import annotations

from shapely import LineString, Polygon, box

from fixtures import Fixture, features_frame, polygons
from fixtures.barriers import COLUMN_CONFIG, EXT

HALF = 3.0  # half the side of a building box


def _boxes(points: list[tuple[float, float]]) -> list[Polygon]:
    return [box(x - HALF, y - HALF, x + HALF, y + HALF) for x, y in points]


def roadless_rural() -> Fixture:
    rows = [(LineString([(-EXT, 300), (400 + EXT, 300)]), {"highway": "primary"})]
    points = [(10.0 + 20 * i, 10.0 + 20 * j) for i in range(20) for j in range(15)]
    return Fixture(
        study_area=polygons([box(0, 0, 400, 400)]),
        constraint_units=None,
        features=features_frame(rows),
        buildings=polygons(_boxes(points), hh=[1.0] * len(points)),
        config=COLUMN_CONFIG,
    )


def footpath_settlement() -> Fixture:
    rows = [
        (LineString([(-EXT, 200), (300 + EXT, 200)]), {"highway": "residential"}),
        # Footways end on the road, so they are noded with it.
        (LineString([(100, -EXT), (100, 200)]), {"highway": "footway"}),
        (LineString([(200, -EXT), (200, 200)]), {"highway": "footway"}),
    ]
    points = [
        (x0 + 10.0 + 20 * i, 12.5 + 25 * j)
        for x0 in (0, 100, 200)
        for i in range(5)
        for j in range(8)
    ]
    return Fixture(
        study_area=polygons([box(0, 0, 300, 300)]),
        constraint_units=None,
        features=features_frame(rows),
        buildings=polygons(_boxes(points), hh=[1.0] * len(points)),
        config=COLUMN_CONFIG,
    )
