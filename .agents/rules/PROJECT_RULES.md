---
trigger: always_on
---
# t60-lab Project Rules

- Primary stack: `python`.
- Required verification: `uv run pytest -q` and `uv run ruff check .`.
- Do not delete or bypass `AGENTS.md`, `.agents/harness.json`, or this file.
- Keep commits atomic (`<= 400` lines) with paired tests for production code edits.
