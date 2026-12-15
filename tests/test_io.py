"""Output helpers (spec 5.8, 4.3, 10): hashes, input files, data sources, manifest, CSV."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import geopandas as gpd
import pandas as pd
import pyproj
from helpers import config
from shapely import Point

import natseg
from natseg.attributes import PSU_ATTRIBUTE_COLUMNS
from natseg.config import NatsegConfig
from natseg.io import build_manifest, data_sources, input_files, sha256, write_csv


def test_sha256_known_answer(tmp_path: Path) -> None:
    path = tmp_path / "abc.txt"
    path.write_bytes(b"abc")
    assert sha256(path) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"


def test_input_files_shapefile_sidecars(tmp_path: Path) -> None:
    gdf = gpd.GeoDataFrame({"a": [1, 2]}, geometry=[Point(0, 0), Point(1, 1)], crs=32632)
    gdf.to_file(tmp_path / "x.shp", engine="pyogrio")
    gdf.to_file(tmp_path / "y.shp", engine="pyogrio")
    files = input_files(tmp_path / "x.shp")
    names = [f.name for f in files]
    assert {"x.shp", "x.shx", "x.dbf", "x.prj"} <= set(names)
    assert all(n.startswith("x.") for n in names)
    assert files == sorted(files, key=str)
    assert all(f.is_absolute() for f in files)


def test_input_files_directory_and_missing(tmp_path: Path) -> None:
    (tmp_path / "d" / "sub").mkdir(parents=True)
    (tmp_path / "d" / "a.txt").write_text("a")
    (tmp_path / "d" / "sub" / "b.txt").write_text("b")
    assert [f.name for f in input_files(tmp_path / "d")] == ["a.txt", "b.txt"]
    assert input_files(tmp_path / "missing.gpkg") == []


def test_data_sources() -> None:
    def sources(**inputs: object) -> dict[str, dict[str, str | None]]:
        return data_sources(config(inputs={"study_area": "s.gpkg", **inputs}))

    d = sources()  # defaults: google buildings, osm features
    assert d == {
        "buildings": {"source": "google", "version": None, "license": "CC BY 4.0"},
        "features": {"source": "osm", "version": None, "license": "ODbL"},
    }
    d = sources(
        buildings={"source": "microsoft"},
        features={"source": "file", "path": "f.gpkg"},
        population_raster="pop.tif",
    )
    assert d["buildings"]["license"] == "ODbL"
    assert d["features"] == {"source": "file", "version": None, "license": None}
    assert d["population"] == {"source": "worldpop", "version": None, "license": "CC BY 4.0"}


def manifest_config(tmp_path: Path) -> NatsegConfig:
    for name, content in [("s.gpkg", b"study"), ("b.gpkg", b"buildings"), ("p.tif", b"pop")]:
        (tmp_path / name).write_bytes(content)
    return config(
        run={"name": "t", "output_dir": str(tmp_path / "out"), "seed": 7},
        inputs={
            "study_area": str(tmp_path / "s.gpkg"),
            "buildings": {"source": "file", "path": str(tmp_path / "b.gpkg")},
            "population_raster": str(tmp_path / "p.tif"),
            "calibration": str(tmp_path / "missing.csv"),
        },
    )


def test_build_manifest(tmp_path: Path) -> None:
    cfg = manifest_config(tmp_path)
    crs = pyproj.CRS.from_epsg(32632)
    m = build_manifest(cfg, crs, "2026-12-15T10:00:00+00:00", "2026-12-15T10:00:05+00:00")
    assert list(m) == [
        "natseg_version",
        "started_at",
        "finished_at",
        "seed",
        "working_crs",
        "config",
        "inputs",
        "data_sources",
    ]
    assert m["natseg_version"] == natseg.__version__
    assert m["seed"] == 7
    assert m["working_crs"] == "EPSG:32632"
    assert NatsegConfig.model_validate(m["config"]) == cfg
    assert list(m["inputs"]) == list(cfg.local_input_paths())
    for entry in m["inputs"].values():
        assert Path(entry["path"]).is_absolute()
        for f in entry["files"]:
            assert f["sha256"] == hashlib.sha256(Path(f["path"]).read_bytes()).hexdigest()
    assert m["inputs"]["inputs.calibration"]["files"] == []
    assert len(m["inputs"]["inputs.study_area"]["files"]) == 1
    json.dumps(m)


def test_write_csv(tmp_path: Path) -> None:
    row: dict[str, object] = dict.fromkeys(PSU_ATTRIBUTE_COLUMNS, 1.5)
    row.update(psu_id="1-1", constraint_unit_id="1", flag_size="ok", perim_by_class="{}")
    df = pd.DataFrame([row, row])
    for c in ("flag_artificial", "flag_multipart", "flag_large_structures", "flag_institution"):
        df[c] = [True, False]
    df["flag_sensitive"] = pd.array([True, pd.NA], dtype="boolean")
    df["hh_est"] = [float("nan"), 2.0]
    path = tmp_path / "psus.csv"
    write_csv(df, path)
    lines = path.read_text(encoding="utf-8").splitlines()
    assert lines[0] == ",".join(PSU_ATTRIBUTE_COLUMNS)
    back = pd.read_csv(path, dtype={"psu_id": str, "constraint_unit_id": str})
    assert back["flag_artificial"].tolist() == [1, 0]
    assert back["flag_sensitive"].iloc[0] == 1
    assert pd.isna(back["flag_sensitive"].iloc[1])
    assert pd.isna(back["hh_est"].iloc[0])
    # Missing values are empty cells.
    cells = lines[2].split(",")
    assert cells[PSU_ATTRIBUTE_COLUMNS.index("flag_sensitive")] == ""
    assert lines[1].split(",")[PSU_ATTRIBUTE_COLUMNS.index("hh_est")] == ""
