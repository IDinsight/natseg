"""Shared test helpers. All test inputs are synthetic (spec Section 10)."""

from __future__ import annotations

import copy
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]

# The smallest config that validates: only the required keys, plus
# persons_per_household because the default population_raster model needs it.
MINIMAL: dict[str, Any] = {
    "run": {"name": "test", "output_dir": "out"},
    "inputs": {"study_area": "study_area.gpkg"},
    "occupancy": {"persons_per_household": 5.0},
}


@pytest.fixture
def minimal() -> dict[str, Any]:
    """A fresh deep copy of the minimal config dict, safe to mutate."""
    return copy.deepcopy(MINIMAL)


@pytest.fixture
def write_yaml(tmp_path: Path) -> Callable[[dict[str, Any]], Path]:
    """Write a config dict to a YAML file in tmp_path and return its path."""

    def _write(data: dict[str, Any], name: str = "config.yaml") -> Path:
        path = tmp_path / name
        path.write_text(yaml.safe_dump(data), encoding="utf-8")
        return path

    return _write
