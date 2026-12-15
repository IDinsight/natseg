"""Configuration models, YAML loading, and validation (spec Section 8).

The whole run is driven by one YAML file. Every model forbids unknown keys, so
a typo such as ``spilt_above`` fails loudly instead of silently falling back to
a default. Cross-field rules from spec Section 8 live in ``model_validator``s
on the smallest model that holds all the fields involved.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Literal, Self

import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    NonNegativeFloat,
    NonNegativeInt,
    PositiveFloat,
    PositiveInt,
    field_validator,
    model_validator,
)

logger = logging.getLogger(__name__)


class _Model(BaseModel):
    # extra="forbid": unknown keys are an error (spec Section 8).
    # frozen=True: a config is fixed once validated, so the manifest written at
    # the end of a run describes exactly what the run used. Use
    # ``model_copy(update=...)`` followed by re-validation to derive variants.
    model_config = ConfigDict(extra="forbid", frozen=True)


# --------------------------------------------------------------------------
# run
# --------------------------------------------------------------------------


class RunConfig(_Model):
    name: str
    output_dir: Path
    seed: int = 0
    crs: Literal["auto"] | PositiveInt = "auto"


# --------------------------------------------------------------------------
# inputs
# --------------------------------------------------------------------------


class BuildingsInput(_Model):
    source: Literal["google", "microsoft", "overture", "ecopia", "file"] = "google"
    path: Path | None = None

    @model_validator(mode="after")
    def _path_when_needed(self) -> Self:
        if self.source == "file" and self.path is None:
            raise ValueError("inputs.buildings.path is required when source is 'file'")
        return self


class FeaturesInput(_Model):
    # With source `osm`, `path` may point at a pre-downloaded Geofabrik extract;
    # if it is null the features are fetched with osmnx.
    source: Literal["osm", "file"] = "osm"
    path: Path | None = None

    @model_validator(mode="after")
    def _path_when_needed(self) -> Self:
        if self.source == "file" and self.path is None:
            raise ValueError("inputs.features.path is required when source is 'file'")
        return self


class InputsConfig(_Model):
    study_area: Path
    constraint_units: Path | None = None
    # ASSUMPTION: if null, constraint units are identified by row number.
    constraint_id_field: str | None = None
    buildings: BuildingsInput = Field(default_factory=BuildingsInput)
    features: FeaturesInput = Field(default_factory=FeaturesInput)
    known_sites: Path | None = None
    population_raster: Path | None = None
    residential_raster: Path | None = None
    calibration: Path | None = None  # later milestone


# --------------------------------------------------------------------------
# target
# --------------------------------------------------------------------------


class TargetLimits(_Model):
    """Size limits for PSUs in one constraint unit, in units of ``target.measure``."""

    size: PositiveFloat = 40
    min: PositiveFloat = 30
    max: PositiveFloat = 50
    split_above: PositiveFloat = 80
    max_area_km2: PositiveFloat | None = None

    @model_validator(mode="after")
    def _ordered(self) -> Self:
        if not (self.min <= self.size <= self.max <= self.split_above):
            raise ValueError(
                "target limits must satisfy min <= size <= max <= split_above "
                f"(got min={self.min}, size={self.size}, max={self.max}, "
                f"split_above={self.split_above})"
            )
        # A two-way split of a block just above split_above must not produce a
        # piece below min (spec Section 5.4).
        if self.split_above < 2 * self.min:
            raise ValueError(
                f"target.split_above ({self.split_above}) must be at least "
                f"2 * target.min ({2 * self.min})"
            )
        return self


class TargetOverride(_Model):
    """A partial set of limits; keys left out are inherited from the top-level target."""

    size: PositiveFloat | None = None
    min: PositiveFloat | None = None
    max: PositiveFloat | None = None
    split_above: PositiveFloat | None = None
    max_area_km2: PositiveFloat | None = None


class TargetOverrides(_Model):
    field: str | None = None
    values: dict[str, TargetOverride] = Field(default_factory=dict)

    @field_validator("values", mode="before")
    @classmethod
    def _stringify_keys(cls, v: Any) -> Any:
        # YAML reads `1: {...}` with an int key; constraint-layer values are
        # compared as strings, so normalise keys here.
        if isinstance(v, dict):
            return {str(k): val for k, val in v.items()}
        return v


class TargetConfig(TargetLimits):
    measure: Literal["households", "buildings"] = "households"
    overrides: TargetOverrides = Field(default_factory=TargetOverrides)

    def _merged(self, override: TargetOverride) -> TargetLimits:
        base = self.model_dump(include=set(TargetLimits.model_fields))
        # exclude_unset (not exclude_none) so an override can explicitly set
        # max_area_km2: null to drop the area cap for that unit.
        return TargetLimits(**{**base, **override.model_dump(exclude_unset=True)})

    @model_validator(mode="after")
    def _overrides_valid(self) -> Self:
        # Each override must satisfy the same rules once merged with the
        # top-level target; report which entry failed.
        for key, override in self.overrides.values.items():
            try:
                self._merged(override)
            except ValueError as e:
                raise ValueError(f"target.overrides.values[{key!r}]: {e}") from e
        return self

    def all_limits(self) -> dict[str | None, TargetLimits]:
        """Top-level limits (key ``None``) plus every resolved override."""
        out: dict[str | None, TargetLimits] = {None: self.limits_for(None)}
        for key, override in self.overrides.values.items():
            out[key] = self._merged(override)
        return out

    def limits_for(self, value: object | None) -> TargetLimits:
        """Limits for a constraint unit whose ``overrides.field`` value is ``value``.

        A unit with no override entry falls back to the top-level target with a
        logged warning (spec Section 8). Pass ``None`` for the top-level limits.
        """
        if value is not None:
            override = self.overrides.values.get(str(value))
            if override is not None:
                return self._merged(override)
            logger.warning(
                "No target override for %s=%r; using the top-level target",
                self.overrides.field,
                value,
            )
        return TargetLimits(**self.model_dump(include=set(TargetLimits.model_fields)))


# --------------------------------------------------------------------------
# empty_blocks
# --------------------------------------------------------------------------


class EmptyBlocksConfig(_Model):
    mode: Literal["merge", "keep", "exclude"] = "merge"
    below: PositiveFloat = 0.5
    floor_mos: PositiveFloat = 1
    isolated: Literal["keep", "exclude"] = "exclude"


# --------------------------------------------------------------------------
# boundaries
# --------------------------------------------------------------------------


class BoundaryClass(_Model):
    strength: NonNegativeInt
    barrier: bool = False


DEFAULT_CLASSES: dict[str, dict[str, Any]] = {
    "river": {"strength": 10, "barrier": True},
    "railway": {"strength": 9, "barrier": False},
    "major_road": {"strength": 8, "barrier": True},
    "canal": {"strength": 7, "barrier": False},
    "secondary": {"strength": 6, "barrier": False},
    "minor_road": {"strength": 4, "barrier": False},
    "stream": {"strength": 3, "barrier": False},
    "track": {"strength": 2, "barrier": False},
    "path": {"strength": 1, "barrier": False},
    "artificial": {"strength": 0, "barrier": False},
}


class BoundariesConfig(_Model):
    snap_tolerance_m: NonNegativeFloat = 2
    min_dangle_m: NonNegativeFloat = 25
    min_block_area_m2: NonNegativeFloat = 500
    min_shared_border_m: NonNegativeFloat = 10
    block_feature_min_class: str = "minor_road"
    classes: dict[str, BoundaryClass] = Field(
        default_factory=lambda: {k: BoundaryClass(**v) for k, v in DEFAULT_CLASSES.items()}
    )
    osm_tag_map: Literal["default"] | Path = "default"

    @field_validator("classes", mode="before")
    @classmethod
    def _merge_with_defaults(cls, v: Any) -> Any:
        # Users change one class at a time (e.g. `canal: {barrier: true}`, spec
        # Section 8), so user entries are merged field by field over the
        # defaults rather than replacing the whole table. New class names must
        # give a strength. Merging also guarantees `artificial` exists, which
        # the fallback splitter needs for its borders.
        if not isinstance(v, dict):
            return v
        merged: dict[str, Any] = {k: dict(d) for k, d in DEFAULT_CLASSES.items()}
        for name, entry in v.items():
            if isinstance(entry, BoundaryClass):
                entry = entry.model_dump()
            if isinstance(entry, dict):
                merged[name] = {**merged.get(name, {}), **entry}
            else:
                merged[name] = entry  # let pydantic report the type error
        return merged

    @model_validator(mode="after")
    def _class_rules(self) -> Self:
        if self.block_feature_min_class not in self.classes:
            raise ValueError(
                f"boundaries.block_feature_min_class {self.block_feature_min_class!r} "
                f"is not one of the configured classes: {sorted(self.classes)}"
            )
        # Barriers must always be block borders; otherwise a barrier could run
        # through the middle of a block and the no-straddling invariant could
        # not be checked at block level.
        floor = self.classes[self.block_feature_min_class].strength
        weak = [n for n, c in self.classes.items() if c.barrier and c.strength < floor]
        if weak:
            raise ValueError(
                f"barrier classes {sorted(weak)} are weaker than block_feature_min_class "
                f"{self.block_feature_min_class!r} (strength {floor}); barriers must "
                "be at or above it so they always form block borders"
            )
        return self

    @property
    def max_strength(self) -> int:
        """Largest strength in the config, s_max in spec Section 5.5."""
        return max(c.strength for c in self.classes.values())


# --------------------------------------------------------------------------
# occupancy
# --------------------------------------------------------------------------

FilterName = Literal["confidence", "area", "known_sites", "raster", "keep_all"]
DEFAULT_FILTERS: tuple[FilterName, ...] = ("confidence", "area", "known_sites")


class HouseholdsPerBuildingConfig(_Model):
    model: Literal["population_raster", "area_bins", "constant"] = "population_raster"
    settlement_types: Literal["density"] | Path | None = None
    area_bins_m2: list[NonNegativeFloat] = Field(default_factory=lambda: [12.0, 40.0, 100.0, 250.0])
    per_bin: list[NonNegativeFloat] = Field(default_factory=lambda: [0.25, 0.75, 1.0, 2.0])
    rho: PositiveFloat = 1.5
    low_factor: PositiveFloat = 0.8
    high_factor: PositiveFloat = 1.25

    @model_validator(mode="after")
    def _bins_match(self) -> Self:
        if len(self.area_bins_m2) != len(self.per_bin):
            raise ValueError(
                f"area_bins_m2 ({len(self.area_bins_m2)} edges) and per_bin "
                f"({len(self.per_bin)} values) must have the same length"
            )
        return self


class OccupancyConfig(_Model):
    source: Literal["estimate", "column"] = "estimate"
    column: str | None = None
    column_units: Literal["households", "people"] = "households"
    column_missing: Literal["error", "zero"] = "error"
    persons_per_household: PositiveFloat | dict[str, PositiveFloat] | None = None
    count_unit: Literal["building", "compound"] = "building"
    compound_distance_m: NonNegativeFloat = 5
    filters: list[FilterName] = Field(default_factory=lambda: list(DEFAULT_FILTERS))
    min_confidence: float = Field(default=0.70, ge=0, le=1)
    min_building_area_m2: NonNegativeFloat = 12
    max_residential_area_m2: PositiveFloat | None = None
    households_per_building: HouseholdsPerBuildingConfig = Field(
        default_factory=HouseholdsPerBuildingConfig
    )

    @model_validator(mode="after")
    def _occupancy_rules(self) -> Self:
        if self.source == "column":
            if self.column is None:
                raise ValueError("occupancy.column is required when occupancy.source is 'column'")
            # Compounds are built inside natseg.occupancy, which does not run
            # in column mode (spec Section 6.1).
            if self.count_unit == "compound":
                raise ValueError(
                    "occupancy.count_unit 'compound' cannot be combined with "
                    "occupancy.source 'column'"
                )
            if "filters" in self.model_fields_set and self.filters:
                logger.warning(
                    "occupancy.filters %s are ignored because occupancy.source is 'column'",
                    self.filters,
                )
        if self.column_units == "people" and self.source == "column":
            # Settlement types come from natseg.occupancy, which does not run
            # here, so a per-type mapping cannot be applied.
            if self.persons_per_household is None:
                raise ValueError(
                    "occupancy.persons_per_household is required when column_units is 'people'"
                )
            if isinstance(self.persons_per_household, dict):
                raise ValueError(
                    "occupancy.persons_per_household must be a single number when "
                    "column_units is 'people'"
                )
        return self


# --------------------------------------------------------------------------
# partition, outputs
# --------------------------------------------------------------------------


class PartitionConfig(_Model):
    # Only the greedy partitioner exists in v1; metis and recom are added to
    # this Literal when they are implemented.
    method: Literal["greedy"] = "greedy"
    split_method: Literal["bisection"] = "bisection"


class OutputsConfig(_Model):
    write_buildings_layer: bool = False


# --------------------------------------------------------------------------
# top level
# --------------------------------------------------------------------------


class NatsegConfig(_Model):
    run: RunConfig
    inputs: InputsConfig
    target: TargetConfig = Field(default_factory=TargetConfig)
    empty_blocks: EmptyBlocksConfig = Field(default_factory=EmptyBlocksConfig)
    boundaries: BoundariesConfig = Field(default_factory=BoundariesConfig)
    occupancy: OccupancyConfig = Field(default_factory=OccupancyConfig)
    partition: PartitionConfig = Field(default_factory=PartitionConfig)
    outputs: OutputsConfig = Field(default_factory=OutputsConfig)

    @model_validator(mode="after")
    def _cross_section_rules(self) -> Self:
        # Empty blocks must be smaller than any acceptable PSU, in every unit.
        for key, limits in self.target.all_limits().items():
            if self.empty_blocks.below >= limits.min:
                where = "target.min" if key is None else f"target.overrides.values[{key!r}].min"
                raise ValueError(
                    f"empty_blocks.below ({self.empty_blocks.below}) must be less than "
                    f"{where} ({limits.min})"
                )

        # persons_per_household converts the raster's people into households;
        # it has no default because it must come from a survey or census.
        occ = self.occupancy
        if (
            occ.source == "estimate"
            and occ.households_per_building.model == "population_raster"
            and self.target.measure == "households"
            and occ.persons_per_household is None
        ):
            raise ValueError(
                "occupancy.persons_per_household is required for the population_raster "
                "model when target.measure is 'households'; take it from a recent DHS, "
                "NFHS, or census for the study area"
            )
        return self

    def local_input_paths(self) -> dict[str, Path]:
        """Every local file the config points at, keyed by its config location."""
        candidates: dict[str, Path | None] = {
            "inputs.study_area": self.inputs.study_area,
            "inputs.constraint_units": self.inputs.constraint_units,
            "inputs.buildings.path": self.inputs.buildings.path,
            "inputs.features.path": self.inputs.features.path,
            "inputs.known_sites": self.inputs.known_sites,
            "inputs.population_raster": self.inputs.population_raster,
            "inputs.residential_raster": self.inputs.residential_raster,
            "inputs.calibration": self.inputs.calibration,
        }
        st = self.occupancy.households_per_building.settlement_types
        if isinstance(st, Path):
            candidates["occupancy.households_per_building.settlement_types"] = st
        if isinstance(self.boundaries.osm_tag_map, Path):
            candidates["boundaries.osm_tag_map"] = self.boundaries.osm_tag_map
        return {k: v for k, v in candidates.items() if v is not None}


class ConfigError(Exception):
    """Raised when a config file cannot be read or parsed as a YAML mapping."""


def load_config(path: str | Path) -> NatsegConfig:
    """Read and validate a natseg YAML config.

    Relative paths inside the config are kept as written and resolved against
    the working directory when used (see docs/decisions.md).

    Raises:
        ConfigError: the file is missing, not valid YAML, or not a mapping.
        pydantic.ValidationError: the YAML does not satisfy the config schema.
    """
    path = Path(path)
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError as e:
        raise ConfigError(f"config file not found: {path}") from e
    try:
        data = yaml.safe_load(text)
    except yaml.YAMLError as e:
        raise ConfigError(f"{path} is not valid YAML: {e}") from e
    if not isinstance(data, dict):
        raise ConfigError(f"{path} must contain a YAML mapping at the top level")
    return NatsegConfig.model_validate(data)
