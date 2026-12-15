"""Barrier fixtures: fixture 4 (island) and a barrier that ends partway across a unit.

Both are single-unit study areas with one building per populated block, read
with ``occupancy.source: column`` from ``hh``.

``island()`` (spec 11, fixture 4). Study area ``box(0, 0, 400, 400)``; minor
roads at x = 200 and y = 200; a primary-road ring (a barrier) around
[250, 350]^2 inside the NE block. Blocks: SW, SE, NW 40 000 m2, NE 30 000 m2
(with the island as a hole), island 10 000 m2; one barrier pair (NE,
island). 20 households in each outer block, 5 on the island. Known answer
with the default target: three PSUs, two of 40 (``ok``) and the island alone
at 5 (``undersize_isolated``).

``barrier_end()``. Study area ``box(0, 0, 300, 200)``; minor roads at
x = 100 and x = 200; a primary road from the west edge to (150, 100), going
on as a tertiary road to the east edge. Six 100 x 100 blocks (WS, WN, MS, MN,
ES, EN: west/middle/east, south/north). The WS-WN and MS-MN borders include
the primary road, so both are barrier pairs; ES-EN is an ordinary secondary
edge. WS and WN are joined by the path WS-MS-ES-EN-MN-WN round the barrier's
end. 10 households per block. Known answer with target ``{size: 250,
min: 200, max: 300, split_above: 600}``, any seed: two ``undersize_isolated``
PSUs, one holding WS and MS and the other WN and MN.
"""

from __future__ import annotations

from typing import Any

from shapely import LineString, box

from fixtures import Fixture, features_frame, polygons

EXT = 50.0  # how far lines run past the study area
COLUMN_CONFIG: dict[str, dict[str, Any]] = {"occupancy": {"source": "column", "column": "hh"}}
MINOR = {"highway": "residential"}


def island() -> Fixture:
    rows = [
        (LineString([(200, -EXT), (200, 400 + EXT)]), MINOR),
        (LineString([(-EXT, 200), (400 + EXT, 200)]), MINOR),
        # A closed LineString, not a LinearRing: feature preparation keeps
        # LineStrings only.
        (
            LineString([(250, 250), (350, 250), (350, 350), (250, 350), (250, 250)]),
            {"highway": "primary"},
        ),
    ]
    buildings = polygons(
        [
            box(90, 90, 100, 100),  # SW
            box(290, 90, 300, 100),  # SE
            box(90, 290, 100, 300),  # NW
            box(210, 210, 220, 220),  # NE, outside the island
            box(295, 295, 305, 305),  # island
        ],
        hh=[20.0, 20.0, 20.0, 20.0, 5.0],
    )
    return Fixture(
        study_area=polygons([box(0, 0, 400, 400)]),
        constraint_units=None,
        features=features_frame(rows),
        buildings=buildings,
        config=COLUMN_CONFIG,
    )


def barrier_end() -> Fixture:
    rows = [
        (LineString([(100, -EXT), (100, 200 + EXT)]), MINOR),
        (LineString([(200, -EXT), (200, 200 + EXT)]), MINOR),
        (LineString([(-EXT, 100), (150, 100)]), {"highway": "primary"}),
        (LineString([(150, 100), (300 + EXT, 100)]), {"highway": "tertiary"}),
    ]
    centres = [(x, y) for x in (50, 150, 250) for y in (50, 150)]
    buildings = polygons(
        [box(x - 5, y - 5, x + 5, y + 5) for x, y in centres],
        hh=[10.0] * len(centres),
    )
    return Fixture(
        study_area=polygons([box(0, 0, 300, 200)]),
        constraint_units=None,
        features=features_frame(rows),
        buildings=buildings,
        config=COLUMN_CONFIG,
    )
