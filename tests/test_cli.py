"""CLI skeleton (spec Section 9)."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import geopandas as gpd
import pyogrio
import pytest
import yaml
from fixtures import write_fixture
from typer.testing import CliRunner

from natseg import __version__
from natseg.attributes import PSU_ATTRIBUTE_COLUMNS
from natseg.cli import app

runner = CliRunner()

WriteYaml = Callable[[dict[str, Any]], Path]


def test_help_lists_all_commands() -> None:
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    for command in ("run", "validate", "blocks", "occupancy", "calibrate", "fetch"):
        assert command in result.output


def test_version() -> None:
    result = runner.invoke(app, ["--version"])
    assert result.exit_code == 0
    assert __version__ in result.output


def test_validate_ok(minimal: dict[str, Any], write_yaml: WriteYaml, tmp_path: Path) -> None:
    study_area = tmp_path / "study_area.gpkg"
    study_area.touch()
    minimal["inputs"]["study_area"] = str(study_area)
    result = runner.invoke(app, ["validate", str(write_yaml(minimal))])
    assert result.exit_code == 0, result.output
    assert "config and inputs OK" in result.output


def test_validate_reports_missing_inputs(minimal: dict[str, Any], write_yaml: WriteYaml) -> None:
    result = runner.invoke(app, ["validate", str(write_yaml(minimal))])
    assert result.exit_code == 1
    assert "inputs.study_area" in result.output


def test_validate_reports_schema_errors(minimal: dict[str, Any], write_yaml: WriteYaml) -> None:
    minimal["target"] = {"min": 45, "colour": "red"}
    result = runner.invoke(app, ["validate", str(write_yaml(minimal))])
    assert result.exit_code == 1
    assert "not a valid natseg config" in result.output
    assert "target.colour" in result.output


def test_validate_missing_config(tmp_path: Path) -> None:
    result = runner.invoke(app, ["validate", str(tmp_path / "nope.yaml")])
    assert result.exit_code == 1
    assert "not found" in result.output


@pytest.mark.parametrize("command", ["calibrate", "fetch"])
def test_unimplemented_commands(
    command: str, minimal: dict[str, Any], write_yaml: WriteYaml
) -> None:
    result = runner.invoke(app, [command, str(write_yaml(minimal))])
    assert result.exit_code == 1
    assert "not implemented yet" in result.output


def test_unimplemented_command_still_validates_config(
    minimal: dict[str, Any], write_yaml: WriteYaml
) -> None:
    del minimal["run"]
    result = runner.invoke(app, ["run", str(write_yaml(minimal))])
    assert result.exit_code == 1
    assert "not a valid natseg config" in result.output


@pytest.mark.parametrize("flag", ["--verbose", "--quiet", "-v", "-q"])
def test_logging_flags(flag: str, minimal: dict[str, Any], write_yaml: WriteYaml) -> None:
    result = runner.invoke(app, [flag, "validate", str(write_yaml(minimal))])
    assert result.exit_code == 1  # study area missing, but the flag was accepted


def test_verbose_and_quiet_conflict(minimal: dict[str, Any], write_yaml: WriteYaml) -> None:
    result = runner.invoke(app, ["-v", "-q", "validate", str(write_yaml(minimal))])
    assert result.exit_code != 0


def test_blocks_grid_town(tmp_path: Path) -> None:
    config = write_fixture("grid_town", tmp_path)
    result = runner.invoke(app, ["blocks", str(config)])
    assert result.exit_code == 0, result.output
    out = tmp_path / "out" / "natseg_output.gpkg"
    assert f"Wrote 50 blocks in 2 constraint units to {out}" in result.output
    assert {name for name, _ in pyogrio.list_layers(out)} == {"blocks", "boundaries"}
    assert len(gpd.read_file(out, layer="blocks")) == 50
    # A second run replaces the file instead of failing or appending.
    result = runner.invoke(app, ["blocks", str(config)])
    assert result.exit_code == 0, result.output
    assert len(gpd.read_file(out, layer="blocks")) == 50


def test_blocks_osm_without_path(tmp_path: Path) -> None:
    config = write_fixture("grid_town", tmp_path)
    data = yaml.safe_load(config.read_text(encoding="utf-8"))
    data["inputs"]["features"] = {"source": "osm", "path": None}
    config.write_text(yaml.safe_dump(data), encoding="utf-8")
    result = runner.invoke(app, ["blocks", str(config)])
    assert result.exit_code == 1
    assert "fetching OSM data is not implemented yet" in result.output


def test_blocks_missing_study_area(minimal: dict[str, Any], write_yaml: WriteYaml) -> None:
    result = runner.invoke(app, ["blocks", str(write_yaml(minimal))])
    assert result.exit_code == 1
    assert "Error:" in result.output
    assert "study_area.gpkg" in result.output


def _fixture6(tmp_path: Path, **occupancy: Any) -> Path:
    config = write_fixture("mixed_footprints", tmp_path)
    data = yaml.safe_load(config.read_text(encoding="utf-8"))
    data["occupancy"].update(occupancy)
    config.write_text(yaml.safe_dump(data), encoding="utf-8")
    return config


def test_occupancy_mixed_footprints(tmp_path: Path) -> None:
    config = _fixture6(tmp_path)
    result = runner.invoke(app, ["occupancy", str(config)])
    assert result.exit_code == 0, result.output
    out = tmp_path / "out" / "natseg_output.gpkg"
    assert f"Wrote 18 buildings to {out}" in result.output
    assert "Dropped 1 buildings inside water polygons and 1 outside the study area." in (
        result.output
    )
    assert "Population: 580 in cells touching the study area; 15.5% unallocated" in result.output
    assert "occupancy.persons_per_household" in result.output
    assert {name for name, _ in pyogrio.list_layers(out)} == {"buildings"}
    buildings = gpd.read_file(out, layer="buildings")
    assert len(buildings) == 18
    assert {"footprint_area_m2", "settlement_type", "p_residential", "hh_per_building"} <= set(
        buildings.columns
    )


def test_occupancy_area_bins_note(tmp_path: Path) -> None:
    config = _fixture6(tmp_path, households_per_building={"model": "area_bins"})
    result = runner.invoke(app, ["occupancy", str(config)])
    assert result.exit_code == 0, result.output
    assert "occupancy.households_per_building.per_bin" in result.output
    assert "Population:" not in result.output


def test_occupancy_measure_buildings_has_no_note(tmp_path: Path) -> None:
    config = _fixture6(tmp_path)
    data = yaml.safe_load(config.read_text(encoding="utf-8"))
    data["target"] = {"measure": "buildings"}
    config.write_text(yaml.safe_dump(data), encoding="utf-8")
    result = runner.invoke(app, ["occupancy", str(config)])
    assert result.exit_code == 0, result.output
    assert "Note:" not in result.output


def test_occupancy_column_missing_reported(tmp_path: Path) -> None:
    config = _fixture6(
        tmp_path,
        source="column",
        column="hh_external",
        column_units="people",
        column_missing="zero",
        filters=[],
    )
    path = tmp_path / "buildings.gpkg"
    buildings = gpd.read_file(path)
    buildings.loc[buildings["name"].isin(["a25", "a60"]), "hh_external"] = None
    buildings.to_file(path, engine="pyogrio")
    result = runner.invoke(app, ["occupancy", str(config)])
    assert result.exit_code == 0, result.output
    assert "2 buildings had no value in 'hh_external' and were counted as 0." in result.output
    assert "Note: household estimates rest on config values (occupancy.persons_per_household)" in (
        result.output
    )


def test_occupancy_google_without_path(tmp_path: Path) -> None:
    config = write_fixture("mixed_footprints", tmp_path)
    data = yaml.safe_load(config.read_text(encoding="utf-8"))
    data["inputs"]["buildings"] = {"source": "google", "path": None}
    config.write_text(yaml.safe_dump(data), encoding="utf-8")
    result = runner.invoke(app, ["occupancy", str(config)])
    assert result.exit_code == 1
    assert "not implemented yet" in result.output


def test_occupancy_raster_error(tmp_path: Path) -> None:
    config = write_fixture("mixed_footprints", tmp_path)
    (tmp_path / "population.tif").write_text("not a raster", encoding="utf-8")
    result = runner.invoke(app, ["occupancy", str(config)])
    assert result.exit_code == 1
    assert "Error: cannot open raster" in result.output


OUTPUT_FILES = ("natseg_output.gpkg", "psu_attributes.csv", "run_summary.md", "run_manifest.json")


def test_run_grid_town(tmp_path: Path) -> None:
    config = write_fixture("grid_town", tmp_path)
    result = runner.invoke(app, ["run", str(config)])
    assert result.exit_code == 0, result.output
    out_dir = tmp_path / "out"
    out = out_dir / "natseg_output.gpkg"
    assert {name for name, _ in pyogrio.list_layers(out)} == {
        "psus",
        "blocks",
        "boundaries",
        "excluded",
    }
    psus = gpd.read_file(out, layer="psus")
    assert list(psus.columns) == [*PSU_ATTRIBUTE_COLUMNS, "geometry"]
    assert f"Wrote {len(psus)} PSUs in 2 constraint units to {out_dir}:" in result.output
    for name in OUTPUT_FILES:
        assert (out_dir / name).exists()
        assert f"  {out_dir / name}\n" in result.output
    assert "PSU size flags: ok " in result.output
    assert "Excluded 1 empty areas (layer `excluded`)." in result.output
    blocks = gpd.read_file(out, layer="blocks")
    assert {"size_est", "psu_id", "excluded_id"} <= set(blocks.columns)


def test_run_roadless_rural(tmp_path: Path) -> None:
    config = write_fixture("roadless_rural", tmp_path)
    result = runner.invoke(app, ["run", str(config)])
    assert result.exit_code == 0, result.output
    out = tmp_path / "out" / "natseg_output.gpkg"
    assert f"Wrote 8 PSUs in 1 constraint units to {tmp_path / 'out'}:" in result.output
    assert "Excluded 1 empty areas" in result.output
    assert {name for name, _ in pyogrio.list_layers(out)} == {
        "psus",
        "blocks",
        "boundaries",
        "excluded",
    }
    psus = gpd.read_file(out, layer="psus")
    assert psus["flag_artificial"].all()


def test_run_isolated_keep_has_no_excluded_layer(tmp_path: Path) -> None:
    config = write_fixture("grid_town", tmp_path, {"empty_blocks": {"isolated": "keep"}})
    result = runner.invoke(app, ["run", str(config)])
    assert result.exit_code == 0, result.output
    out = tmp_path / "out" / "natseg_output.gpkg"
    assert {name for name, _ in pyogrio.list_layers(out)} == {"psus", "blocks", "boundaries"}
    assert f"PSUs in 2 constraint units to {tmp_path / 'out'}:" in result.output
    assert "empty 1" in result.output
    assert "Excluded" not in result.output


def test_run_missing_buildings(tmp_path: Path) -> None:
    config = write_fixture("grid_town", tmp_path)
    (tmp_path / "buildings.gpkg").unlink()
    result = runner.invoke(app, ["run", str(config)])
    assert result.exit_code == 1
    assert "Error:" in result.output
    assert "buildings.gpkg" in result.output
