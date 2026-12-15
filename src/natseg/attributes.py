"""Stage 6, PSU attributes and the run summary (spec 5.7).

``add_flags`` (M4) adds the two flags splitting produces; ``describe_psus``
(M5) builds the full attribute table that goes to the ``psus`` layer and
``psu_attributes.csv``; ``run_summary`` writes the text of
``run_summary.md``. Pure functions, no file access.
"""

from __future__ import annotations

import json
import math
from importlib.metadata import version
from typing import TYPE_CHECKING, Literal

import geopandas as gpd
import numpy as np
import numpy.typing as npt
import pandas as pd

from natseg import io
from natseg.attach import contributions
from natseg.merge import unit_limits
from natseg.split import ARTIFICIAL

if TYPE_CHECKING:
    from natseg.config import NatsegConfig
    from natseg.pipeline import OccupancySummary

FLAG_COLUMNS = ["flag_artificial", "flag_large_structures"]

# Spec 5.7's table order; the psus layer adds geometry last, the CSV does not.
PSU_ATTRIBUTE_COLUMNS = [
    "psu_id",
    "constraint_unit_id",
    "size_est",
    "hh_est",
    "hh_est_low",
    "hh_est_high",
    "mos",
    "n_buildings",
    "n_buildings_filtered",
    "n_blocks",
    "area_km2",
    "perim_natural_share",
    "perim_by_class",
    "polsby_popper",
    "flag_artificial",
    "flag_multipart",
    "flag_size",
    "flag_large_structures",
    "flag_institution",
    "flag_sensitive",
]
# perim_by_class key for unit-edge segments that lie on no feature (M1-15).
NO_FEATURE = "none"

SIZE_FLAGS = ("ok", "undersize", "oversize", "undersize_isolated", "empty")
FAILING_FLAGS = ("undersize", "oversize", "undersize_isolated")


def _psu_of(blocks: gpd.GeoDataFrame) -> pd.Series:
    """block_id -> psu_id (string, NA for excluded blocks), indexed by block_id."""
    return pd.Series(
        blocks["psu_id"].astype("string").to_numpy(),
        index=blocks["block_id"].astype("int64").to_numpy(),
    )


def _perimeter_rows(
    blocks: gpd.GeoDataFrame, borders: gpd.GeoDataFrame
) -> tuple[npt.NDArray[np.bool_], pd.Series]:
    """Which border rows lie on a PSU's perimeter, and the PSU each belongs to.

    A row is on the perimeter when its own block is in a PSU and the other
    side is another PSU, excluded land, or nothing (the unit's outer edge).
    Rows between two blocks of the same PSU are internal. Internal segments
    are recorded from both sides, so each perimeter segment is counted once,
    from its own PSU's side.
    """
    psu_of = _psu_of(blocks)
    own = borders["block_id"].astype("int64").map(psu_of).astype("string")
    other = borders["neighbor_id"].map(psu_of).astype("string")
    # True | NA is True, so a row facing no PSU counts.
    mask = (own.notna() & (other.isna() | (own != other))).fillna(False).to_numpy(dtype=bool)
    return mask, own


def add_flags(
    psus: gpd.GeoDataFrame,
    blocks: gpd.GeoDataFrame,
    borders: gpd.GeoDataFrame,
    buildings: gpd.GeoDataFrame,
    measure: Literal["households", "buildings"],
) -> gpd.GeoDataFrame:
    """The PSU table with flag_artificial and flag_large_structures inserted before geometry.

    ``psus`` and ``blocks`` (with ``psu_id``) come from ``merge.merge_blocks``,
    ``borders`` are the border records after splitting, and ``buildings``
    carry the ``block_id`` they were assigned after splitting.

    ``flag_artificial`` ("any artificial border", spec 5.7): the PSU's
    perimeter includes an ``artificial`` border row, that is one whose other
    side is another PSU or no PSU (excluded land). An artificial border
    between two pieces that ended up in the same PSU is not a border field
    teams need to find, so it does not count.

    ``flag_large_structures`` (spec 5.7): the largest single building's
    contribution is at least half of the PSU's ``size_est``, and
    ``size_est > 0``. The piece bisection leaves oversize around one
    building (spec 5.4) gets it this way, as that building alone is above
    ``split_above``.
    """
    on_perimeter, own = _perimeter_rows(blocks, borders)
    artificial = (borders["boundary_class"] == ARTIFICIAL).fillna(False).to_numpy(dtype=bool)
    with_artificial = set(own[on_perimeter & artificial])

    psu_of = _psu_of(blocks)
    c = pd.Series(contributions(buildings, measure), index=buildings.index)
    psu_of_building = buildings["block_id"].map(psu_of)
    largest = c.groupby(psu_of_building.to_numpy(dtype=object, na_value=None)).max()
    size = psus["size_est"].to_numpy(dtype=np.float64)
    big = psus["psu_id"].map(largest).fillna(0.0).to_numpy(dtype=np.float64)

    out = psus.copy()
    geom = out.geometry.name
    out["flag_artificial"] = out["psu_id"].isin(with_artificial).to_numpy()
    out["flag_large_structures"] = (size > 0) & (big >= 0.5 * size)
    columns = [col for col in out.columns if col not in (geom, *FLAG_COLUMNS)]
    return gpd.GeoDataFrame(out[[*columns, *FLAG_COLUMNS, geom]], geometry=geom, crs=psus.crs)


def perimeters(blocks: gpd.GeoDataFrame, borders: gpd.GeoDataFrame) -> pd.DataFrame:
    """``perim_by_class`` and ``perim_natural_share`` per PSU, indexed by psu_id.

    Lengths come from the border records, which cover every block's outline
    (spec 5.2), so they describe the same outline as ``polsby_popper``.
    ``perim_by_class`` is JSON with keys sorted and metres rounded to 0.01;
    the share uses the unrounded lengths. Natural means on a feature that is
    not artificial: a unit edge on no feature (``"none"``) is not natural.
    """
    mask, own = _perimeter_rows(blocks, borders)
    rows = pd.DataFrame(
        {
            "psu_id": own[mask].to_numpy(dtype=object),
            "cls": borders["boundary_class"][mask].astype(object).fillna(NO_FEATURE).to_numpy(),
            "length": borders["length_m"][mask].to_numpy(dtype=np.float64),
        }
    )
    if rows.empty:
        return pd.DataFrame(
            {"perim_by_class": pd.Series(dtype=object), "perim_natural_share": []},
            index=pd.Index([], name="psu_id"),
        )
    by_class = rows.groupby(["psu_id", "cls"], sort=True)["length"].sum()
    natural = ~rows["cls"].isin([ARTIFICIAL, NO_FEATURE])
    total = rows.groupby("psu_id")["length"].sum()
    nat = rows.loc[natural].groupby("psu_id")["length"].sum().reindex(total.index, fill_value=0.0)
    share = (nat / total).where(total > 0)
    as_json = {
        str(pid): json.dumps({str(k): round(float(v), 2) for k, v in g.droplevel(0).items()})
        for pid, g in by_class.groupby(level=0)
    }
    return pd.DataFrame(
        {
            "perim_by_class": pd.Series(as_json, dtype=object),
            "perim_natural_share": share,
        }
    ).rename_axis("psu_id")


def _flag_institution(
    psus: gpd.GeoDataFrame, known_sites: gpd.GeoDataFrame | None
) -> npt.NDArray[np.bool_]:
    """True for PSUs whose geometry intersects any known site (spec 5.7)."""
    hit = np.zeros(len(psus), dtype=bool)
    if known_sites is None or known_sites.empty or psus.empty:
        return hit
    # sindex.query returns [input index, tree index] pairs; the tree is psus.
    pairs = psus.sindex.query(known_sites.geometry, predicate="intersects")
    hit[pairs[1]] = True
    return hit


def describe_psus(
    psus: gpd.GeoDataFrame,
    blocks: gpd.GeoDataFrame,
    borders: gpd.GeoDataFrame,
    buildings: gpd.GeoDataFrame,
    units: gpd.GeoDataFrame,
    known_sites: gpd.GeoDataFrame | None,
    cfg: NatsegConfig,
) -> gpd.GeoDataFrame:
    """Stage 6 (spec 5.7): the full PSU attribute table, PSU_ATTRIBUTE_COLUMNS + geometry.

    ``psus`` has ``merge.PSU_COLUMNS``; ``blocks`` are the merged blocks
    (``block_id``, ``psu_id``); ``borders`` the post-split border records;
    ``buildings`` carry their assigned ``block_id`` and occupancy columns;
    ``known_sites`` is in the working CRS or None. Row order is unchanged.
    """
    measure = cfg.target.measure
    out = add_flags(psus, blocks, borders, buildings, measure)
    geom = out.geometry.name
    n = len(out)
    size = out["size_est"].to_numpy(dtype=np.float64)

    # hh_est is H_k when the size measure is households (spec 6.2), also for
    # keep-mode empty PSUs (mos is raised to floor_mos, the estimate is not).
    # Bounds scale the central estimate: H_k is linear in households per
    # building, so this equals scaling every y_i (spec 6.5, decision M5-3).
    hpb = cfg.occupancy.households_per_building
    hh = size.copy() if measure == "households" else np.full(n, np.nan)
    low = hpb.low_factor * hh
    high = hpb.high_factor * hh
    out["hh_est"] = hh
    out["hh_est_low"] = low
    out["hh_est_high"] = high

    psu_of = _psu_of(blocks)
    psu_of_building = buildings["block_id"].map(psu_of)
    pid = out["psu_id"]
    counts = psu_of_building.groupby(psu_of_building, dropna=True).size()
    filtered = (
        buildings["p_residential"].astype("float64").groupby(psu_of_building, dropna=True).sum()
    )
    out["n_buildings"] = pid.map(counts).fillna(0).to_numpy(dtype=np.int64)
    out["n_buildings_filtered"] = pid.map(filtered).fillna(0.0).to_numpy(dtype=np.float64)
    n_blocks = blocks.groupby(blocks["psu_id"].astype("string"), dropna=True).size()
    out["n_blocks"] = pid.map(n_blocks).fillna(0).to_numpy(dtype=np.int64)

    area = out.geometry.area.to_numpy(dtype=np.float64)
    length = out.geometry.length.to_numpy(dtype=np.float64)
    out["area_km2"] = area / 1e6
    perim = perimeters(blocks, borders)
    out["perim_natural_share"] = pid.map(perim["perim_natural_share"]).to_numpy(dtype=np.float64)
    out["perim_by_class"] = pid.map(perim["perim_by_class"]).fillna("{}").astype(str)
    with np.errstate(divide="ignore", invalid="ignore"):
        out["polsby_popper"] = np.where(length > 0, 4 * math.pi * area / length**2, np.nan)

    out["flag_institution"] = _flag_institution(out, known_sites)

    if measure == "households":
        limits = unit_limits(units, cfg.target)
        unit = out["constraint_unit_id"].astype(str)
        mn = unit.map({u: lim.min for u, lim in limits.items()}).to_numpy(dtype=np.float64)
        mx = unit.map({u: lim.max for u, lim in limits.items()}).to_numpy(dtype=np.float64)
        # Same comparisons as flag_size; `!=` so the result does not depend
        # on low_factor <= high_factor.
        sensitive = ((low < mn) != (high < mn)) | ((low > mx) != (high > mx))
        out["flag_sensitive"] = pd.array(sensitive, dtype="boolean")
    else:
        out["flag_sensitive"] = pd.array([pd.NA] * n, dtype="boolean")

    return gpd.GeoDataFrame(out[[*PSU_ATTRIBUTE_COLUMNS, geom]], geometry=geom, crs=psus.crs)


# --------------------------------------------------------------------------
# run summary
# --------------------------------------------------------------------------


def config_values_note(cfg: NatsegConfig) -> str | None:
    """The note spec 6.5 and 8 ask for when household estimates rest on config values.

    None when no household estimate is made (``measure: buildings``) or when
    households come straight from a column.
    """
    occ = cfg.occupancy
    if cfg.target.measure == "buildings":
        return None
    if occ.source == "column":
        if occ.column_units != "people":
            return None
        keys = ["occupancy.persons_per_household"]
    else:
        hpb = "occupancy.households_per_building"
        keys = {
            "population_raster": ["occupancy.persons_per_household"],
            "area_bins": [f"{hpb}.area_bins_m2", f"{hpb}.per_bin"],
            "constant": [f"{hpb}.rho"],
        }[occ.households_per_building.model]
    return (
        f"Note: household estimates rest on config values ({', '.join(keys)}). "
        "Defaults are placeholders: set them from local information (e.g. a recent "
        "DHS, NFHS, or census) and treat the estimates as rough."
    )


def _num(x: float | None, decimals: int = 2) -> str:
    """A number with fixed decimals, or ``-`` when it cannot be computed."""
    if x is None or not math.isfinite(x):
        return "-"
    return f"{x:.{decimals}f}"


def _share(k: int, n: int) -> str:
    return "-" if n == 0 else f"{k / n:.1%}"


def _psu_section(psus: gpd.GeoDataFrame, n_units: int) -> list[str]:
    size = psus["size_est"].to_numpy(dtype=np.float64)
    n = len(size)
    mean = float(size.mean()) if n else None
    # ddof=1 matches Stata `summarize` and R `sd()` on the CSV.
    sd = float(size.std(ddof=1)) if n > 1 else None
    cv = sd / mean if sd is not None and mean else None
    probs = [0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0]
    qs: list[float | None] = (
        [float(q) for q in np.quantile(size, probs, method="linear")] if n else [None] * 7
    )
    labels = ["min", "10%", "25%", "median", "75%", "90%", "max"]
    flags = psus["flag_size"].value_counts()
    failing = int(psus["flag_size"].isin(FAILING_FLAGS).sum())
    artificial = int(psus["flag_artificial"].sum())
    return [
        "## PSUs",
        "",
        f"- PSUs: {n} in {n_units} constraint units",
        f"- size_est: mean {_num(mean)}, SD {_num(sd)}, CV {_num(cv)}",
        "- size_est quantiles: "
        + ", ".join(f"{lab} {_num(q)}" for lab, q in zip(labels, qs, strict=True)),
        "- Size flags: " + ", ".join(f"{f} {int(flags.get(f, 0))}" for f in SIZE_FLAGS),
        "- Failing size limits (undersize, oversize, undersize_isolated): "
        f"{failing} of {n} ({_share(failing, n)})",
        f"- With artificial borders: {artificial} of {n} ({_share(artificial, n)})",
        "",
    ]


def _excluded_section(
    units: gpd.GeoDataFrame,
    blocks: gpd.GeoDataFrame,
    buildings: gpd.GeoDataFrame,
    excluded: gpd.GeoDataFrame,
) -> list[str]:
    exc_unit = excluded["constraint_unit_id"].astype(str)
    areas = pd.Series(excluded.geometry.area.to_numpy(dtype=np.float64) / 1e6, index=exc_unit)
    # Buildings whose block is excluded, by the block's unit.
    excluded_blocks = blocks.loc[blocks["excluded_id"].notna().to_numpy()]
    unit_of_block = pd.Series(
        excluded_blocks["constraint_unit_id"].astype(str).to_numpy(),
        index=excluded_blocks["block_id"].astype("int64").to_numpy(),
    )
    b_unit = buildings["block_id"].map(unit_of_block)
    inside = b_unit.notna().to_numpy()
    b_count = b_unit[inside].value_counts()
    b_filtered = buildings["p_residential"][inside].astype("float64").groupby(b_unit[inside]).sum()

    lines = [
        "## Excluded areas",
        "",
        "Empty land left out of the frame (spec 5.6). Households there have no chance of "
        "selection.",
        "",
        "| Constraint unit | Excluded areas | Area (km²) | Buildings | Buildings after filters |",
        "|---|---|---|---|---|",
    ]
    n_areas = exc_unit.value_counts()
    area_by_unit = areas.groupby(level=0).sum()
    # One row per unit with excluded land, in unit order (first-row order).
    for uid in dict.fromkeys(units["constraint_unit_id"].astype(str)):
        if uid not in n_areas.index:
            continue
        lines.append(
            f"| {uid} | {int(n_areas[uid])} | {float(area_by_unit[uid]):.4f} "
            f"| {int(b_count.get(uid, 0))} | {float(b_filtered.get(uid, 0.0)):.2f} |"
        )
    lines.append(
        f"| Total | {len(excluded)} | {float(areas.sum()):.4f} | {int(inside.sum())} "
        f"| {float(b_filtered.sum()):.2f} |"
    )
    lines.append("")
    return lines


def _buildings_section(cfg: NatsegConfig, occupancy: OccupancySummary) -> list[str]:
    s = occupancy
    lines = [
        "## Buildings and population",
        "",
        f"- Buildings: {s.n_buildings_loaded} loaded, {s.n_dropped_in_water} dropped inside "
        f"water polygons, {s.n_outside_study_area} outside the study area, "
        f"{s.n_buildings} kept",
    ]
    if s.population_total is not None:
        lines.append(
            f"- Population raster: {s.population_total:,.0f} people in cells touching the "
            f"study area; {s.population_unallocated_share or 0.0:.1%} unallocated (cells with "
            f"no residential building); {s.zero_population_share or 0.0:.1%} of buildings in "
            f"zero-population cells; {s.n_population_nodata} buildings in nodata cells"
        )
    if s.n_residential_nodata is not None:
        lines.append(
            f"- Residential raster: {s.n_residential_nodata} buildings in nodata cells "
            "(residential probability left unchanged)"
        )
    if cfg.occupancy.source == "column":
        lines.append(
            f"- Occupancy column '{cfg.occupancy.column}': {s.n_column_missing} buildings had "
            "no value and were counted as 0"
        )
    lines.append("")
    return lines


def run_summary(
    cfg: NatsegConfig,
    units: gpd.GeoDataFrame,
    psus: gpd.GeoDataFrame,
    blocks: gpd.GeoDataFrame,
    buildings: gpd.GeoDataFrame,
    excluded: gpd.GeoDataFrame,
    occupancy: OccupancySummary,
) -> str:
    """The text of run_summary.md (Markdown), ending with a newline.

    No timestamps or absolute paths, so two runs on the same inputs give the
    same bytes (timestamps live in the manifest).
    """
    n_units = int(units["constraint_unit_id"].nunique())
    lines = [
        f"# natseg run summary: {cfg.run.name}",
        "",
        f"natseg {version('natseg')}; size measure: {cfg.target.measure}; seed {cfg.run.seed}.",
        "",
        *_psu_section(psus, n_units),
    ]
    if len(excluded):
        lines += _excluded_section(units, blocks, buildings, excluded)
    lines += _buildings_section(cfg, occupancy)

    notes = []
    note = config_values_note(cfg)
    if note is not None:
        notes.append(note)
    odbl = [
        io.SOURCE_NAMES.get(str(d["source"]), str(d["source"]))
        for d in io.data_sources(cfg).values()
        if d["license"] == "ODbL"
    ]
    if odbl:
        notes.append(
            f"Outputs include data derived from {' and '.join(odbl)}, licensed under the ODbL. "
            "Share-alike terms may apply to published derived databases."
        )
    if notes:
        lines += ["## Notes", "", *(f"- {x}" for x in notes), ""]
    return "\n".join(lines).rstrip("\n") + "\n"
