"""Fixture 5, dirty topology (spec Section 11): gaps, overshoots, and duplicates.

Study area [0, 300]^2. The clean version has minor roads at x = 100, 200 and
y = 100, 200, a road from (150, 350) down to (150, 200) ending exactly on
y = 200, and a 60 m dead end from (250, 100) to (250, 160): 10 blocks.

The dirty version draws the same roads with defects that cleaning must undo
(with the default snap_tolerance_m = 2 and min_dangle_m = 25):

- T-gap: x = 100 in two pieces ending 1.5 m and 1 m short of y = 200;
- end-to-end gap: y = 100 in two pieces whose ends are 1.2 m apart at x = 150;
- overshoot: the x = 150 road runs on to (150, 190), 10 m past y = 200;
- duplicates: y = 200 also as an exact copy, a reversed copy, and a partial
  copy over x in [50, 250];
- the 60 m dead end, longer than min_dangle_m, which must be kept.
"""

from __future__ import annotations

from shapely import LineString, box

from fixtures import Fixture, features_frame, polygons

SIZE = 300.0
LO, HI = -50.0, 350.0  # lines run 50 m past the study area
ROAD = {"highway": "residential"}


def _fixture(lines: list[LineString]) -> Fixture:
    return Fixture(
        polygons([box(0, 0, SIZE, SIZE)]), None, features_frame([(g, ROAD) for g in lines])
    )


def clean_topology() -> Fixture:
    return _fixture(
        [
            LineString([(100, LO), (100, HI)]),
            LineString([(200, LO), (200, HI)]),
            LineString([(LO, 100), (HI, 100)]),
            LineString([(LO, 200), (HI, 200)]),
            LineString([(150, HI), (150, 200)]),
            LineString([(250, 100), (250, 160)]),
        ]
    )


def dirty_topology() -> Fixture:
    y200 = LineString([(LO, 200), (HI, 200)])
    return _fixture(
        [
            # T-gap on x = 100.
            LineString([(100, LO), (100, 198.5)]),
            LineString([(100, 201), (100, HI)]),
            LineString([(200, LO), (200, HI)]),
            # End-to-end gap on y = 100.
            LineString([(LO, 100), (149.4, 100)]),
            LineString([(150.6, 100), (HI, 100)]),
            # y = 200 and its duplicates.
            y200,
            LineString(y200.coords),
            y200.reverse(),
            LineString([(50, 200), (250, 200)]),
            # Overshoot.
            LineString([(150, HI), (150, 190)]),
            # Dead end to keep.
            LineString([(250, 100), (250, 160)]),
        ]
    )
