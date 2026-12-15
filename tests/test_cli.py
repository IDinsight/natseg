"""CLI skeleton (spec Section 9)."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from natseg import __version__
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


@pytest.mark.parametrize("command", ["run", "blocks", "occupancy", "calibrate", "fetch"])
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
