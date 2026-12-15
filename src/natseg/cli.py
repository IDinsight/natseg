"""Command-line interface (spec Section 9).

`validate`, `blocks`, `occupancy`, and `run` work (`run` up to PSUs, M3).
`calibrate` and `fetch` check the config and then report which milestone
will implement them.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Annotated

import typer
from pydantic import ValidationError

from natseg import __version__
from natseg.config import ConfigError, NatsegConfig, load_config
from natseg.io import OUTPUT_GPKG, InputError, write_layers
from natseg.occupancy import OccupancyInputError
from natseg.pipeline import run as run_pipeline  # the command itself is named `run`
from natseg.pipeline import run_blocks, run_occupancy

logger = logging.getLogger("natseg")

app = typer.Typer(
    name="natseg",
    help="Natural-boundary segmentation for survey sampling frames.",
    no_args_is_help=True,
    add_completion=False,
)

ConfigArg = Annotated[
    Path,
    typer.Argument(help="Path to the natseg YAML config.", show_default=False),
]


def _version_callback(value: bool) -> None:
    if value:
        typer.echo(f"natseg {__version__}")
        raise typer.Exit()


@app.callback()
def _main(
    verbose: Annotated[bool, typer.Option("--verbose", "-v", help="Show debug messages.")] = False,
    quiet: Annotated[
        bool, typer.Option("--quiet", "-q", help="Show warnings and errors only.")
    ] = False,
    version: Annotated[
        bool,
        typer.Option(
            "--version", callback=_version_callback, is_eager=True, help="Show the version."
        ),
    ] = False,
) -> None:
    if verbose and quiet:
        raise typer.BadParameter("--verbose and --quiet cannot be used together")
    level = logging.DEBUG if verbose else logging.WARNING if quiet else logging.INFO
    # force=True so repeated invocations in one process (tests) pick up the
    # new level instead of keeping the first call's handler.
    logging.basicConfig(level=level, format="%(levelname)s: %(message)s", force=True)


def _load(path: Path) -> NatsegConfig:
    """Load a config, turning load errors into a readable message and exit code 1."""
    try:
        return load_config(path)
    except ConfigError as e:
        typer.echo(f"Error: {e}", err=True)
    except ValidationError as e:
        typer.echo(f"Error: {path} is not a valid natseg config:", err=True)
        for err in e.errors():
            loc = ".".join(str(p) for p in err["loc"]) or "(top level)"
            typer.echo(f"  {loc}: {err['msg']}", err=True)
    raise typer.Exit(code=1)


def _not_implemented(command: str, milestone: str) -> None:
    typer.echo(f"`natseg {command}` is not implemented yet (planned for {milestone}).", err=True)
    raise typer.Exit(code=1)


@app.command()
def validate(config: ConfigArg) -> None:
    """Check the config and that its local input files exist, without running."""
    cfg = _load(config)
    missing = {k: p for k, p in cfg.local_input_paths().items() if not p.exists()}
    if missing:
        typer.echo("Config is valid, but these input files were not found:", err=True)
        for key, p in missing.items():
            typer.echo(f"  {key}: {p}", err=True)
        raise typer.Exit(code=1)
    typer.echo(f"{config}: config and inputs OK.")


@app.command()
def run(config: ConfigArg) -> None:
    """Run the full pipeline."""
    cfg = _load(config)
    try:
        result = run_pipeline(cfg)
    except (InputError, OccupancyInputError) as e:
        typer.echo(f"Error: {e}", err=True)
        raise typer.Exit(code=1) from e
    path = result.write()
    psus = result.psus
    n_units = result.units["constraint_unit_id"].nunique()
    typer.echo(f"Wrote {len(psus)} PSUs in {n_units} constraint units to {path}")
    counts = psus["flag_size"].value_counts()
    flags = ", ".join(
        f"{f} {int(counts.get(f, 0))}" for f in ("ok", "oversize", "undersize_isolated", "empty")
    )
    typer.echo(f"PSU size flags: {flags}")
    if len(result.excluded):
        typer.echo(f"Excluded {len(result.excluded)} empty areas (layer `excluded`).")
    note = _config_values_note(cfg)
    if note is not None:
        typer.echo(note)


@app.command()
def blocks(config: ConfigArg) -> None:
    """Stop after building atomic blocks, for inspection in QGIS."""
    cfg = _load(config)
    try:
        result = run_blocks(cfg)
    except InputError as e:
        typer.echo(f"Error: {e}", err=True)
        raise typer.Exit(code=1) from e
    # The boundaries layer shows every classified line used, including the
    # classes held back for splitting, clipped back to the study area (the
    # prepared lines extend past it by the clip buffer).
    boundaries = result.features.lines.clip(result.study_area.union_all())
    path = cfg.run.output_dir / OUTPUT_GPKG
    write_layers(path, {"blocks": result.blocks.blocks, "boundaries": boundaries})
    n_units = result.units["constraint_unit_id"].nunique()
    typer.echo(f"Wrote {len(result.blocks.blocks)} blocks in {n_units} constraint units to {path}")


def _config_values_note(cfg: NatsegConfig) -> str | None:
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


@app.command()
def occupancy(config: ConfigArg) -> None:
    """Run only the occupancy module and write buildings with occupancy columns."""
    cfg = _load(config)
    try:
        result = run_occupancy(cfg)
    except (InputError, OccupancyInputError) as e:
        typer.echo(f"Error: {e}", err=True)
        raise typer.Exit(code=1) from e
    path = cfg.run.output_dir / OUTPUT_GPKG
    write_layers(path, {"buildings": result.buildings})
    s = result.summary
    typer.echo(f"Wrote {s.n_buildings} buildings to {path}")
    typer.echo(
        f"Dropped {s.n_dropped_in_water} buildings inside water polygons and "
        f"{s.n_outside_study_area} outside the study area."
    )
    if s.population_total is not None:
        typer.echo(
            f"Population: {s.population_total:,.0f} in cells touching the study area; "
            f"{s.population_unallocated_share:.1%} unallocated; "
            f"{s.zero_population_share:.1%} of buildings in zero-population cells; "
            f"{s.n_population_nodata} in nodata cells."
        )
    if s.n_column_missing:
        typer.echo(
            f"{s.n_column_missing} buildings had no value in {cfg.occupancy.column!r} "
            "and were counted as 0."
        )
    if s.n_residential_nodata:
        typer.echo(
            f"{s.n_residential_nodata} buildings fell in nodata cells of the residential "
            "raster and kept their residential probability."
        )
    note = _config_values_note(cfg)
    if note is not None:
        typer.echo(note)


@app.command()
def calibrate(config: ConfigArg) -> None:
    """Fit households-per-building values from area-level listing counts."""
    _load(config)
    _not_implemented("calibrate", "a later milestone")


@app.command()
def fetch(config: ConfigArg) -> None:
    """Download and cache configured data sources."""
    _load(config)
    _not_implemented("fetch", "the data adapters, before the M6 pilots")


def main() -> None:
    """Console-script entry point."""
    app()
