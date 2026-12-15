@~/.claude/python.md

# natseg: working notes for Claude Code

- The spec is [docs/spec.md](docs/spec.md). Section 13 has the rules for working in this repo;
  Section 12 has the milestone order. Stop for review after each milestone.
- Plans go in `plans/`, one file per milestone or non-trivial change.
- Design decisions the spec does not cover go in [docs/decisions.md](docs/decisions.md).
- Comment *why*, not just what. Mark assumptions with `# ASSUMPTION:`.
- `natseg.occupancy` imports nothing from the rest of natseg (enforced by
  `tests/test_occupancy.py`).
- Test fixtures are synthetic and generated in code. Never commit real survey data,
  listing data, input rasters/footprints, or credentials; `/data/` and `/outputs/`
  are git-ignored for that reason.

## Checks

```
uv run ruff check --fix . && uv run ruff format .
uv run mypy
uv run pytest --cov
```
