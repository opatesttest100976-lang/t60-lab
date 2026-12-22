# t60-lab — Agent Guide

<!-- HB_MANAGED_START -->
Thin project config governed by `harness-builder`.

## Stack & Verification
- **Stack:** `python`
- **Test:** `uv run pytest -q`
- **Lint:** `uv run ruff check .`

## On-Demand Reference
- `.agents/PROJECT_STRUCTURE.md` — architecture map
- `.agents/DEPENDENCIES.md` — dependency policy
- `.agents/RULES.md` — rules index
- `.agents/GETTING_STARTED.md` — quickstart
- `docs/README.md` — designs, plans, ADRs

## Working Rules
- Tier 1 (`<= 100` LOC direct), Tier 2 (`100-400` LOC brief design), Tier 3 (`> 400` LOC full design).
- Keep commits atomic (`<= 400` lines) with paired tests.
<!-- HB_MANAGED_END -->
