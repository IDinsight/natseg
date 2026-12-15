"""natseg.occupancy must stay self-contained (spec Section 6.1).

It imports nothing from the rest of natseg, so it can later become a separate
package without changes to the pipeline. Behavioural tests for the filters and
households-per-building models arrive with M2.
"""

from __future__ import annotations

import ast
from pathlib import Path

import natseg

OCCUPANCY_DIR = Path(natseg.__file__).parent / "occupancy"


def _natseg_imports(path: Path) -> list[str]:
    """Modules outside natseg.occupancy imported by one source file."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    bad: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            if node.level > 0:
                # Relative imports: `from . import x` stays inside the
                # subpackage; `from .. import x` (level 2+) leaves it.
                names = [] if node.level == 1 else [f"natseg.{node.module or ''}"]
            else:
                names = [node.module or ""]
        else:
            continue
        bad += [
            n
            for n in names
            if (n == "natseg" or n.startswith("natseg."))
            and not (n == "natseg.occupancy" or n.startswith("natseg.occupancy."))
        ]
    return bad


def test_occupancy_imports_nothing_else_from_natseg() -> None:
    files = sorted(OCCUPANCY_DIR.rglob("*.py"))
    assert files, "natseg.occupancy has no source files"
    offenders = {str(f.relative_to(OCCUPANCY_DIR)): _natseg_imports(f) for f in files}
    assert {k: v for k, v in offenders.items() if v} == {}


def test_import_checker_catches_violations(tmp_path: Path) -> None:
    # Guard against the checker silently passing everything.
    f = tmp_path / "x.py"
    f.write_text(
        "import natseg.config\n"
        "from natseg import graph\n"
        "from .. import blocks\n"
        "from . import filters\n"
        "from natseg.occupancy import estimate\n",
        encoding="utf-8",
    )
    assert _natseg_imports(f) == ["natseg.config", "natseg", "natseg."]
