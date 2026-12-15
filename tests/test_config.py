"""Config models and the validation rules of spec Section 8."""

from __future__ import annotations

import logging
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import yaml
from pydantic import ValidationError

from natseg.config import (
    DEFAULT_CLASSES,
    ConfigError,
    NatsegConfig,
    load_config,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _set(data: dict[str, Any], dotted: str, value: Any) -> dict[str, Any]:
    """Set a nested key such as 'target.min' in a config dict, creating levels."""
    *parents, leaf = dotted.split(".")
    node = data
    for key in parents:
        node = node.setdefault(key, {})
    node[leaf] = value
    return data


def _invalid(data: dict[str, Any], match: str) -> None:
    with pytest.raises(ValidationError, match=match):
        NatsegConfig.model_validate(data)


# --- defaults and loading -------------------------------------------------


def test_minimal_config_gets_spec_defaults(minimal: dict[str, Any]) -> None:
    cfg = NatsegConfig.model_validate(minimal)
    assert cfg.run.seed == 0
    assert cfg.run.crs == "auto"
    assert (cfg.target.size, cfg.target.min, cfg.target.max, cfg.target.split_above) == (
        40,
        30,
        50,
        80,
    )
    assert cfg.target.measure == "households"
    assert cfg.empty_blocks.mode == "merge"
    assert cfg.empty_blocks.isolated == "exclude"
    assert cfg.boundaries.block_feature_min_class == "minor_road"
    assert {k: v.model_dump() for k, v in cfg.boundaries.classes.items()} == DEFAULT_CLASSES
    assert cfg.boundaries.max_strength == 10
    assert cfg.occupancy.filters == ["confidence", "area", "known_sites"]
    assert cfg.occupancy.households_per_building.model == "population_raster"
    assert cfg.partition.method == "greedy"
    assert cfg.outputs.write_buildings_layer is False


def test_example_config_loads() -> None:
    cfg = load_config(REPO_ROOT / "configs" / "avrugo.yaml")
    assert cfg.run.name == "avrugo-pilot"
    assert cfg.run.seed == 20261214


def test_spec_example_matches_models() -> None:
    """The Section 8 YAML in docs/spec.md must stay in step with the models.

    As written it leaves persons_per_household null, which the spec says has no
    default, so it fails on exactly that rule and passes once it is set.
    """
    spec = (REPO_ROOT / "docs" / "spec.md").read_text(encoding="utf-8")
    section8 = spec.split("## 8. Configuration", 1)[1]
    block = re.search(r"```yaml\n(.*?)```", section8, re.DOTALL)
    assert block is not None
    data = yaml.safe_load(block.group(1))
    with pytest.raises(ValidationError, match="persons_per_household is required"):
        NatsegConfig.model_validate(data)
    data["occupancy"]["persons_per_household"] = 5.0
    NatsegConfig.model_validate(data)


def test_load_config_errors(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="not found"):
        load_config(tmp_path / "missing.yaml")
    bad = tmp_path / "bad.yaml"
    bad.write_text("run: [unclosed", encoding="utf-8")
    with pytest.raises(ConfigError, match="not valid YAML"):
        load_config(bad)
    scalar = tmp_path / "scalar.yaml"
    scalar.write_text("just a string", encoding="utf-8")
    with pytest.raises(ConfigError, match="mapping"):
        load_config(scalar)


def test_config_is_frozen(minimal: dict[str, Any]) -> None:
    cfg = NatsegConfig.model_validate(minimal)
    with pytest.raises(ValidationError):
        cfg.run.seed = 1  # type: ignore[misc]


# --- unknown keys and required keys ---------------------------------------


@pytest.mark.parametrize(
    "dotted",
    ["unknown_section", "target.spilt_above", "boundaries.classes.river.colour", "run.extra"],
)
def test_unknown_keys_are_errors(minimal: dict[str, Any], dotted: str) -> None:
    _invalid(_set(minimal, dotted, 1), "Extra inputs are not permitted")


@pytest.mark.parametrize("section", ["run", "inputs"])
def test_required_sections(minimal: dict[str, Any], section: str) -> None:
    del minimal[section]
    _invalid(minimal, "Field required")


# --- target -----------------------------------------------------------------


@pytest.mark.parametrize(
    ("updates", "match"),
    [
        ({"min": 45}, "min <= size"),
        ({"size": 55}, "size <= max"),
        ({"max": 90}, "max <= split_above"),
        ({"split_above": 55}, "at least 2 \\* target.min"),
        ({"min": 0}, "greater than 0"),
    ],
)
def test_target_rules(minimal: dict[str, Any], updates: dict[str, Any], match: str) -> None:
    minimal["target"] = updates
    _invalid(minimal, match)


def test_overrides_inherit_and_resolve(
    minimal: dict[str, Any], caplog: pytest.LogCaptureFixture
) -> None:
    minimal["target"] = {
        "max_area_km2": 2.0,
        "overrides": {
            "field": "urban_rural",
            "values": {
                "rural": {"size": 30, "min": 20, "max": 40, "split_above": 60},
                1: {"max_area_km2": None},  # int key from YAML; explicit null drops the cap
            },
        },
    }
    target = NatsegConfig.model_validate(minimal).target
    rural = target.limits_for("rural")
    assert (rural.size, rural.min, rural.max, rural.split_above) == (30, 20, 40, 60)
    assert rural.max_area_km2 == 2.0  # inherited
    assert target.limits_for(1).max_area_km2 is None
    assert target.limits_for(1).size == 40
    with caplog.at_level(logging.WARNING):
        fallback = target.limits_for("peri_urban")
    assert fallback.size == 40
    assert "No target override" in caplog.text


def test_override_is_validated_after_merge(minimal: dict[str, Any]) -> None:
    # min 45 alone looks fine but breaks min <= size once merged with size 40.
    minimal["target"] = {"overrides": {"field": "f", "values": {"x": {"min": 45}}}}
    _invalid(minimal, "overrides.values\\['x'\\]")


# --- empty blocks -----------------------------------------------------------


def test_empty_below_must_be_less_than_min(minimal: dict[str, Any]) -> None:
    _invalid(_set(minimal, "empty_blocks.below", 30), "must be less than target.min")


def test_empty_below_checked_against_overrides(minimal: dict[str, Any]) -> None:
    minimal["target"] = {
        "overrides": {
            "field": "f",
            "values": {"tiny": {"size": 2, "min": 1, "max": 3, "split_above": 4}},
        }
    }
    _set(minimal, "empty_blocks.below", 1)
    _invalid(minimal, "overrides.values\\['tiny'\\].min")


# --- boundaries -------------------------------------------------------------


def test_classes_merge_over_defaults(minimal: dict[str, Any]) -> None:
    _set(minimal, "boundaries.classes", {"canal": {"barrier": True}, "dam": {"strength": 5}})
    classes = NatsegConfig.model_validate(minimal).boundaries.classes
    assert classes["canal"].barrier is True
    assert classes["canal"].strength == 7  # kept from defaults
    assert classes["dam"].strength == 5
    assert classes["river"].barrier is True  # untouched default


def test_new_class_needs_strength(minimal: dict[str, Any]) -> None:
    _invalid(_set(minimal, "boundaries.classes", {"dam": {"barrier": True}}), "strength")


def test_barrier_below_block_feature_class(minimal: dict[str, Any]) -> None:
    _set(minimal, "boundaries.classes", {"stream": {"barrier": True}})
    _invalid(minimal, "weaker than block_feature_min_class")


def test_block_feature_class_must_exist(minimal: dict[str, Any]) -> None:
    _invalid(_set(minimal, "boundaries.block_feature_min_class", "highway"), "not one of")


# --- inputs -----------------------------------------------------------------


@pytest.mark.parametrize(
    ("dotted", "source"),
    [
        ("inputs.buildings", "file"),
        ("inputs.features", "file"),
    ],
)
def test_file_sources_need_path(minimal: dict[str, Any], dotted: str, source: str) -> None:
    _invalid(_set(minimal, dotted, {"source": source}), "path is required")


def test_local_input_paths(minimal: dict[str, Any]) -> None:
    _set(minimal, "inputs.known_sites", "sites.gpkg")
    _set(minimal, "occupancy.households_per_building.settlement_types", "settlements.gpkg")
    _set(minimal, "boundaries.osm_tag_map", "tags.yaml")
    paths = NatsegConfig.model_validate(minimal).local_input_paths()
    assert paths == {
        "inputs.study_area": Path("study_area.gpkg"),
        "inputs.known_sites": Path("sites.gpkg"),
        "occupancy.households_per_building.settlement_types": Path("settlements.gpkg"),
        "boundaries.osm_tag_map": Path("tags.yaml"),
    }


# --- occupancy --------------------------------------------------------------


def test_persons_per_household_required_for_raster_households(
    minimal: dict[str, Any],
) -> None:
    del minimal["occupancy"]
    _invalid(minimal, "persons_per_household is required")


@pytest.mark.parametrize(
    "dotted_value",
    [
        ("target.measure", "buildings"),
        ("occupancy.households_per_building", {"model": "area_bins"}),
        ("occupancy.households_per_building", {"model": "constant"}),
    ],
)
def test_persons_per_household_not_required_otherwise(
    minimal: dict[str, Any], dotted_value: tuple[str, Any]
) -> None:
    del minimal["occupancy"]
    NatsegConfig.model_validate(_set(minimal, *dotted_value))


def test_column_source_rules(minimal: dict[str, Any], caplog: pytest.LogCaptureFixture) -> None:
    minimal["occupancy"] = {"source": "column"}
    _invalid(minimal, "occupancy.column is required")

    minimal["occupancy"] = {"source": "column", "column": "hh", "count_unit": "compound"}
    _invalid(minimal, "cannot be combined")

    minimal["occupancy"] = {"source": "column", "column": "pop", "column_units": "people"}
    _invalid(minimal, "persons_per_household is required when column_units")

    minimal["occupancy"] |= {"persons_per_household": {"urban": 4.0}}
    _invalid(minimal, "must be a single number")

    minimal["occupancy"] |= {"persons_per_household": 4.5}
    NatsegConfig.model_validate(minimal)

    # Filters do not apply in column mode: ignored with a warning, not an error.
    minimal["occupancy"] |= {"filters": ["area"]}
    with caplog.at_level(logging.WARNING):
        NatsegConfig.model_validate(minimal)
    assert "are ignored" in caplog.text


@pytest.mark.parametrize(
    ("hpb", "match"),
    [
        ({"area_bins_m2": [12, 40], "per_bin": [0.5]}, "same length"),
        ({"model": "neural_net"}, "Input should be"),
    ],
)
def test_households_per_building_rules(
    minimal: dict[str, Any], hpb: dict[str, Any], match: str
) -> None:
    _invalid(_set(minimal, "occupancy.households_per_building", hpb), match)


def test_unimplemented_partitioner_rejected(minimal: dict[str, Any]) -> None:
    _invalid(_set(minimal, "partition.method", "metis"), "Input should be 'greedy'")


def test_write_yaml_roundtrip(
    minimal: dict[str, Any], write_yaml: Callable[[dict[str, Any]], Path]
) -> None:
    cfg = load_config(write_yaml(minimal))
    # A dumped config validates back to the same object, which the run
    # manifest will rely on.
    assert NatsegConfig.model_validate(cfg.model_dump()) == cfg
