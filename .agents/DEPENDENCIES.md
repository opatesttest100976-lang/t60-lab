# t60-lab — Dependency Policy

On-demand dependency reference.

- **Detected Runtime:** `duckdb`, `httpx`, `matplotlib`, `polars`
- **Detected Dev:** `harness-builder`, `pytest`, `ruff`

## Policy
- **Encouraged:** Standard library and audited project dependencies.
- **Discouraged:** Heavy frameworks where stdlib suffices.
- **Banned:** Unmaintained or unsafe runtime dependencies.
