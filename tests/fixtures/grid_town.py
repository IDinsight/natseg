"""Fixture 1, grid town (spec Section 11).

A 600 m square town crossed by minor roads, one major road (x = 300), and a
river (y = 350), with a 400 m2 pond in the south-west cell. All lines run 50 m
past the study area so clipping is exercised. Two constraint units split at
x = 250 (``unit_name`` W and E).

Known answer, blocks: with the two units, 7 columns x 7 rows = 49 blocks plus
the pond = 50 (west 22, east 28). Without units, 6 x 7 + 1 = 43.

Buildings: one 10 x 10 m building with ``hh = 10`` in every block except the
pond (49 buildings, read with ``occupancy.source: column``). Without units
the [200, 300] column is one block with two buildings (20).

Known answers, partition (with units):

- Default target (min 30, max 50): the river and the major road are PSU
  borders; the pond is barrier-bounded and empty, so it is the only excluded
  area (merge-mode isolated fallback).
- Target ``{size: 250, min: 200, max: 300, split_above: 600}``: every
  component is undersize, so each region bounded by the river, the major road,
  and the unit edge becomes one ``undersize_isolated`` PSU whatever the seed.
  Six PSUs: W south 120 (12 blocks, pond excluded), W north 90 (9); E west of
  the road south 40 (4) and north 30 (3); E east of it south 120 (12) and
  north 90 (9).
"""

from __future__ import annotations

from shapely import LineString, Point, box

from fixtures import Fixture, features_frame, polygons

SIZE = 600.0
EXT = 50.0  # how far lines run past the study area
MINOR_X = (100.0, 200.0, 400.0, 500.0)
MINOR_Y = (100.0, 200.0, 300.0, 400.0, 500.0)
MAJOR_X = 300.0
RIVER_Y = 350.0
UNIT_SPLIT_X = 250.0
POND = box(40, 40, 60, 60)
# Lower-left corners of the blocks' columns and rows (with units).
BLOCK_X0 = (0.0, 100.0, 200.0, 250.0, 300.0, 400.0, 500.0)
BLOCK_Y0 = (0.0, 100.0, 200.0, 300.0, 350.0, 400.0, 500.0)
HH = 10.0


def vline(x: float) -> LineString:
    return LineString([(x, -EXT), (x, SIZE + EXT)])


def hline(y: float) -> LineString:
    return LineString([(-EXT, y), (SIZE + EXT, y)])


def grid_town(with_units: bool = True) -> Fixture:
    rows = [(vline(x), {"highway": "residential"}) for x in MINOR_X]
    rows += [(hline(y), {"highway": "residential"}) for y in MINOR_Y]
    rows += [
        (vline(MAJOR_X), {"highway": "primary"}),
        (hline(RIVER_Y), {"waterway": "river"}),
        (POND, {"natural": "water"}),
    ]
    # Features that must be dropped. Each would add blocks if it were kept.
    diagonal = LineString([(-EXT, -EXT), (SIZE + EXT, SIZE + EXT)])
    rows += [
        (diagonal, {"highway": "primary", "tunnel": "yes"}),
        (LineString([(-EXT, 150), (SIZE + EXT, 150)]), {"highway": "construction"}),
        (LineString([(150, -EXT), (150, SIZE + EXT)]), {"railway": "abandoned"}),
        (
            LineString([(-EXT, 450), (SIZE + EXT, 450)]),
            {"highway": "residential", "covered": "yes"},
        ),
        (box(420, 420, 480, 480), {"amenity": "school"}),
        (Point(10, 10), {"highway": "residential"}),
    ]

    # One building per block, clear of the pond at [40, 60]^2.
    buildings = polygons(
        [box(x0 + 15, y0 + 15, x0 + 25, y0 + 25) for x0 in BLOCK_X0 for y0 in BLOCK_Y0],
        hh=[HH] * (len(BLOCK_X0) * len(BLOCK_Y0)),
    )
    study_area = polygons([box(0, 0, SIZE, SIZE)])
    units = (
        polygons(
            [box(0, 0, UNIT_SPLIT_X, SIZE), box(UNIT_SPLIT_X, 0, SIZE, SIZE)],
            unit_name=["W", "E"],
        )
        if with_units
        else None
    )
    return Fixture(
        study_area,
        units,
        features_frame(rows),
        buildings=buildings,
        config={"occupancy": {"source": "column", "column": "hh"}},
    )
