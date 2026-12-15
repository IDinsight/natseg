"""Feature classification and topology cleaning (spec Section 5.1)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import pytest
import shapely
import yaml
from shapely import LineString, box

from natseg.config import BoundariesConfig
from natseg.features import (
    DEFAULT_OSM_TAG_MAP,
    LIFECYCLE_VALUES,
    class_rank,
    classify,
    clip_lines,
    drop_invisible,
    load_tag_map,
    node_lines,
    prepare_features,
    remove_dangles,
    snap_endpoints,
)
from natseg.io import InputError

CRS = "EPSG:32632"
CLASSES = BoundariesConfig().classes


def feats(rows: list[tuple[Any, dict[str, str]]]) -> gpd.GeoDataFrame:
    """Features layer from (geometry, tags), with only the tag columns the rows use."""
    keys = sorted({k for _, tags in rows for k in tags})
    data = {k: [tags.get(k) for _, tags in rows] for k in keys}
    return gpd.GeoDataFrame(data, geometry=[g for g, _ in rows], crs=CRS)


def lines(rows: list[tuple[LineString, str]]) -> gpd.GeoDataFrame:
    """Classified lines from (geometry, class) rows."""
    return gpd.GeoDataFrame(
        {
            "boundary_class": [c for _, c in rows],
            "strength": np.array([CLASSES[c].strength for _, c in rows], dtype="int64"),
            "barrier": np.array([CLASSES[c].barrier for _, c in rows], dtype=bool),
        },
        geometry=[g for g, _ in rows],
        crs=CRS,
    )


ROAD = LineString([(0, 0), (100, 0)])

# --------------------------------------------------------------------------
# classification
# --------------------------------------------------------------------------

# Every row of the Section 8 default tag map, written out independently of
# DEFAULT_OSM_TAG_MAP so the test checks the table.
SECTION_8 = [
    ("waterway", "river", "river"),
    ("waterway", "riverbank", "river"),
    ("natural", "water", "river"),
    ("railway", "rail", "railway"),
    ("railway", "light_rail", "railway"),
    ("railway", "narrow_gauge", "railway"),
    *[
        ("highway", v, "major_road")
        for v in ("motorway", "trunk", "primary", "motorway_link", "trunk_link", "primary_link")
    ],
    ("waterway", "canal", "canal"),
    *[
        ("highway", v, "secondary")
        for v in ("secondary", "tertiary", "secondary_link", "tertiary_link")
    ],
    *[
        ("highway", v, "minor_road")
        for v in ("residential", "unclassified", "living_street", "pedestrian", "road")
    ],
    *[("waterway", v, "stream") for v in ("stream", "drain", "ditch")],
    ("highway", "track", "track"),
    ("highway", "service", "track"),
    *[("highway", v, "path") for v in ("path", "footway", "cycleway", "bridleway", "steps")],
]


@pytest.mark.parametrize(("key", "value", "expected"), SECTION_8)
def test_default_tag_map(key: str, value: str, expected: str) -> None:
    out = classify(feats([(ROAD, {key: value})]), DEFAULT_OSM_TAG_MAP, CLASSES)
    assert out["boundary_class"].tolist() == [expected]
    assert out["strength"].tolist() == [CLASSES[expected].strength]
    assert out["barrier"].tolist() == [CLASSES[expected].barrier]


def test_default_tag_map_has_no_extra_entries() -> None:
    entries = {
        (k, v, cls)
        for cls, keys in DEFAULT_OSM_TAG_MAP.items()
        for k, values in keys.items()
        for v in values
    }
    assert entries == set(SECTION_8)


def test_multiple_matches_keep_rank_winner() -> None:
    out = classify(
        feats([(ROAD, {"highway": "residential", "railway": "rail"})]),
        DEFAULT_OSM_TAG_MAP,
        CLASSES,
    )
    assert out["boundary_class"].tolist() == ["railway"]


def test_class_rank_barrier_beats_stronger_non_barrier() -> None:
    classes = BoundariesConfig.model_validate({"classes": {"canal": {"barrier": True}}}).classes
    rank = class_rank(classes)
    assert classes["railway"].strength > classes["canal"].strength
    assert rank["canal"] < rank["railway"]
    out = classify(
        feats([(ROAD, {"waterway": "canal", "railway": "rail"})]), DEFAULT_OSM_TAG_MAP, classes
    )
    assert out["boundary_class"].tolist() == ["canal"]


def test_unknown_tags_dropped() -> None:
    f = feats([(ROAD, {"highway": "bus_guideway"}), (ROAD, {"amenity": "school"})])
    assert classify(f, DEFAULT_OSM_TAG_MAP, CLASSES).empty


def test_missing_tag_columns_are_null() -> None:
    # Only a highway column: no railway/waterway/tunnel/... columns at all.
    f = feats([(ROAD, {"highway": "residential"})])
    assert list(f.columns) == ["highway", "geometry"]
    visible = drop_invisible(f)
    assert len(visible) == 1
    assert classify(visible, DEFAULT_OSM_TAG_MAP, CLASSES)["boundary_class"].tolist() == [
        "minor_road"
    ]


DROP_CASES = [
    {"highway": "residential", "tunnel": "yes"},
    {"highway": "residential", "covered": "yes"},
    {"highway": "residential", "disused": "yes"},
    {"railway": "rail", "abandoned": "yes"},
    *[{key: value} for key in ("highway", "railway", "waterway") for value in LIFECYCLE_VALUES],
]


@pytest.mark.parametrize("tags", DROP_CASES)
def test_invisible_features_dropped(tags: dict[str, str]) -> None:
    f = feats([(ROAD, tags), (ROAD, {"highway": "residential"})])
    assert len(drop_invisible(f)) == 1


def test_other_tunnel_values_kept() -> None:
    f = feats([(ROAD, {"waterway": "stream", "tunnel": "culvert"})])
    assert len(drop_invisible(f)) == 1


# --------------------------------------------------------------------------
# tag map loading
# --------------------------------------------------------------------------


def test_load_tag_map_default() -> None:
    assert load_tag_map("default", CLASSES) is DEFAULT_OSM_TAG_MAP


def test_user_tag_map_replaces_default(tmp_path: Path) -> None:
    path = tmp_path / "tags.yaml"
    path.write_text(yaml.safe_dump({"minor_road": {"highway": ["track"]}}), encoding="utf-8")
    tag_map = load_tag_map(path, CLASSES)
    assert tag_map == {"minor_road": {"highway": ("track",)}}
    f = feats([(ROAD, {"highway": "track"}), (ROAD, {"highway": "residential"})])
    assert classify(f, tag_map, CLASSES)["boundary_class"].tolist() == ["minor_road"]


def test_user_tag_map_unknown_class(tmp_path: Path) -> None:
    path = tmp_path / "tags.yaml"
    path.write_text(yaml.safe_dump({"motorway": {"highway": ["motorway"]}}), encoding="utf-8")
    with pytest.raises(InputError, match="motorway"):
        load_tag_map(path, CLASSES)


# --------------------------------------------------------------------------
# water, clipping
# --------------------------------------------------------------------------


def test_water_polygons_and_outlines() -> None:
    lake, bank = box(10, 10, 30, 30), box(50, 10, 90, 20)
    f = feats(
        [
            (lake, {"natural": "water"}),
            (bank, {"waterway": "riverbank"}),
            (LineString([(0, 50), (100, 50)]), {"highway": "residential"}),
        ]
    )
    area = gpd.GeoDataFrame(geometry=[box(0, 0, 100, 100)], crs=CRS)
    out = prepare_features(f, area, BoundariesConfig())
    assert len(out.water) == 2
    assert out.water.geometry.union_all().equals(shapely.union_all([lake, bank]))
    river = out.lines.loc[out.lines["boundary_class"] == "river"].union_all()
    expected = shapely.union_all([lake.boundary, bank.boundary])
    assert river.symmetric_difference(expected).length < 1e-9
    assert out.lines.loc[out.lines["boundary_class"] == "river", "barrier"].all()


def test_clip_keeps_line_on_study_area_edge() -> None:
    area = gpd.GeoDataFrame(geometry=[box(0, 0, 100, 100)], crs=CRS)
    edge = LineString([(0, 0), (100, 0)])
    far = LineString([(0, 500), (100, 500)])
    out = clip_lines(lines([(edge, "minor_road"), (far, "minor_road")]), area, 54)
    assert len(out) == 1
    assert out.geometry.iloc[0].equals(edge)


# --------------------------------------------------------------------------
# snapping, noding, duplicates
# --------------------------------------------------------------------------


def test_snap_closes_t_gap() -> None:
    main = LineString([(0, 0), (100, 0)])
    stub = LineString([(50, 1.5), (50, 100)])
    out = snap_endpoints(lines([(main, "minor_road"), (stub, "minor_road")]), 2)
    new_main, new_stub = out.geometry
    end = shapely.Point(new_stub.coords[0])
    assert shapely.distance(end, new_main) == 0
    assert (50.0, 0.0) in list(new_main.coords)
    assert end.equals(shapely.Point(50, 0))


def test_snap_closes_end_to_end_gap() -> None:
    a = LineString([(0, 0), (49.4, 0)])
    b = LineString([(50.6, 0), (100, 0)])
    out = snap_endpoints(lines([(a, "minor_road"), (b, "minor_road")]), 2)
    new_a, new_b = out.geometry
    assert new_a.coords[-1] == new_b.coords[0]


def test_snap_leaves_wide_gap_open() -> None:
    main = LineString([(0, 0), (100, 0)])
    stub = LineString([(50, 5), (50, 100)])
    a = LineString([(0, 50), (45, 50)])
    out = snap_endpoints(lines([(main, "minor_road"), (stub, "minor_road"), (a, "minor_road")]), 2)
    assert out.geometry.iloc[0].equals(main)
    assert out.geometry.iloc[1].equals(stub)
    assert out.geometry.iloc[2].equals(a)


def test_snap_insert_keeps_corner() -> None:
    # Snapping the end at (99.5, -1.5) onto the bent line inserts (99.5, 0).
    # It must not move the corner at (101, 0), 1.5 m away, where another
    # line ends (a 2 m insertion tolerance would). The end is 2.1 m from that
    # line's end, so pass a leaves it alone.
    bent = LineString([(0, 0), (101, 0), (101, 100)])
    other = LineString([(101, 0), (200, 0)])
    stub = LineString([(99.5, -1.5), (99.5, -100)])
    out = snap_endpoints(
        lines([(bent, "minor_road"), (other, "minor_road"), (stub, "minor_road")]), 2
    )
    assert (101.0, 0.0) in list(out.geometry.iloc[0].coords)
    assert (99.5, 0.0) in list(out.geometry.iloc[0].coords)
    assert out.geometry.iloc[2].coords[0] == (99.5, 0.0)


def test_snap_drops_collapsed_line() -> None:
    tiny = LineString([(0, 0), (1, 0)])
    out = snap_endpoints(lines([(tiny, "minor_road"), (ROAD.offset_curve(50), "minor_road")]), 2)
    assert len(out) == 1


def test_noding_crossing_lines() -> None:
    a = LineString([(0, 50), (100, 50)])
    b = LineString([(50, 0), (50, 100)])
    out = node_lines(lines([(a, "minor_road"), (b, "major_road")]), CLASSES)
    assert len(out) == 4
    ends = [c for g in out.geometry for c in (g.coords[0], g.coords[-1])]
    assert ends.count((50.0, 50.0)) == 4
    assert sorted(out["boundary_class"]) == ["major_road"] * 2 + ["minor_road"] * 2


def test_duplicates_dissolved() -> None:
    y = LineString([(-50, 200), (350, 200)])
    partial = LineString([(50, 200), (250, 200)])
    rows = [
        (y, "minor_road"),
        (LineString(y.coords), "minor_road"),
        (y.reverse(), "minor_road"),
        (partial, "major_road"),
    ]
    out = node_lines(lines(rows), CLASSES)
    segs = out.geometry
    left, right = segs.sindex.query(segs, predicate="intersects")
    pairs = left != right
    overlaps = shapely.intersection(segs.values[left[pairs]], segs.values[right[pairs]])
    assert np.allclose(shapely.length(overlaps), 0)
    assert segs.length.sum() == pytest.approx(y.length)
    on_partial = out.loc[segs.within(partial.buffer(1e-6)), "boundary_class"]
    assert set(on_partial) == {"major_road"}
    assert set(out.loc[~segs.within(partial.buffer(1e-6)), "boundary_class"]) == {"minor_road"}


# --------------------------------------------------------------------------
# dangles
# --------------------------------------------------------------------------

LOOP = [
    LineString([(0, 0), (200, 0)]),
    LineString([(200, 0), (200, 200)]),
    LineString([(200, 200), (0, 200)]),
    LineString([(0, 200), (0, 0)]),
]


def _cleaned(extra: list[LineString]) -> gpd.GeoDataFrame:
    noded = node_lines(lines([(g, "minor_road") for g in [*LOOP, *extra]]), CLASSES)
    return remove_dangles(noded, 25)


def _loop_length() -> float:
    return float(sum(g.length for g in LOOP))


def test_short_overshoot_removed() -> None:
    out = _cleaned([LineString([(100, 0), (100, -10)])])
    assert out.geometry.length.sum() == pytest.approx(_loop_length())


def test_long_dead_end_kept() -> None:
    out = _cleaned([LineString([(100, 0), (100, 60)])])
    assert out.geometry.length.sum() == pytest.approx(_loop_length() + 60)


def test_long_dead_end_in_short_pieces_kept() -> None:
    pieces = [LineString([(100, y), (100, y + 20)]) for y in (0, 20, 40)]
    out = _cleaned(pieces)
    assert out.geometry.length.sum() == pytest.approx(_loop_length() + 60)


def test_stub_with_whiskers_removed_entirely() -> None:
    stub = LineString([(100, 0), (100, 20)])
    whiskers = [LineString([(100, 20), (95, 20)]), LineString([(100, 20), (105, 20)])]
    out = _cleaned([stub, *whiskers])
    assert out.geometry.length.sum() == pytest.approx(_loop_length())


def test_remove_dangles_empty() -> None:
    assert remove_dangles(lines([]), 25).empty


# --------------------------------------------------------------------------
# stage output
# --------------------------------------------------------------------------


def test_prepare_features_schema() -> None:
    f = feats(
        [
            (LineString([(-10, 50), (110, 50)]), {"highway": "residential"}),
            (LineString([(50, -10), (50, 110)]), {"waterway": "river"}),
            (shapely.Point(5, 5), {"highway": "residential"}),
        ]
    )
    area = gpd.GeoDataFrame(geometry=[box(0, 0, 100, 100)], crs=CRS)
    out = prepare_features(f, area, BoundariesConfig())
    assert list(out.lines.columns) == ["boundary_class", "strength", "barrier", "geometry"]
    assert out.lines["strength"].dtype == np.int64
    assert out.lines["barrier"].dtype == np.bool_
    assert (out.lines.geometry.geom_type == "LineString").all()
    assert out.lines.crs == area.crs
    assert len(out.lines) == 4
    assert list(out.water.columns) == ["geometry"]
    assert out.water.empty


def test_tiny_segments_keep_their_own_class() -> None:
    # Two minor roads and a river cross within a fraction of a millimetre,
    # leaving segments far shorter than EPS. Each keeps the class of the line
    # it lies on; the river passing near its end does not make it a barrier.
    rows = [
        (LineString([(-10, 50), (110, 50.0003)]), "minor_road"),
        (LineString([(50.0002, -10), (50, 110)]), "minor_road"),
        (LineString([(-10, -10.0004), (110, 110)]), "river"),
    ]
    out = node_lines(lines(rows), CLASSES)
    tiny = out.loc[out.geometry.length < 0.01]
    assert len(tiny) == 3
    assert sorted(tiny["boundary_class"]) == ["minor_road", "minor_road", "river"]
