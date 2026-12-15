"""Building occupancy estimation (spec Section 6).

This subpackage must import nothing from the rest of natseg, so it can later
become a separate package. tests/test_occupancy.py enforces this.

The public entry point is :func:`estimate_occupancy`, which adds
``p_residential`` (probability a building is a home) and ``hh_per_building``
(expected households if it is) to a buildings layer. Filters and models
follow the :class:`ResidentialFilter` and :class:`HouseholdsPerBuildingModel`
protocols, so users can plug in their own.
"""

from natseg.occupancy.common import OccupancyInputError, representative_points
from natseg.occupancy.compounds import cluster_compounds
from natseg.occupancy.estimate import estimate_occupancy
from natseg.occupancy.filters import (
    AreaFilter,
    ConfidenceFilter,
    KeepAllFilter,
    KnownSitesFilter,
    RasterFilter,
    ResidentialFilter,
)
from natseg.occupancy.per_building import (
    AreaBinHouseholds,
    ConstantHouseholds,
    HouseholdsPerBuildingModel,
    PopulationRasterHouseholds,
    PopulationReport,
    density_settlement_types,
    layer_settlement_types,
)

__all__ = [
    "AreaBinHouseholds",
    "AreaFilter",
    "ConfidenceFilter",
    "ConstantHouseholds",
    "HouseholdsPerBuildingModel",
    "KeepAllFilter",
    "KnownSitesFilter",
    "OccupancyInputError",
    "PopulationRasterHouseholds",
    "PopulationReport",
    "RasterFilter",
    "ResidentialFilter",
    "cluster_compounds",
    "density_settlement_types",
    "estimate_occupancy",
    "layer_settlement_types",
    "representative_points",
]
