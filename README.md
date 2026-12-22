# t60-lab

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/opatesttest100976-lang/t60-lab/blob/main/notebooks/phase0_kill_test.ipynb)

Cross-platform quantitative research lab for European soccer odds devigging, point-in-time `Club Elo` modeling, and `T-60m` closing-line validation (`https://github.com/opatesttest100976-lang/t60-lab`).

> **Scope & Safety Boundary:** Research, probability calibration, historical backtesting, and future paper-trading simulation **only**. This repository contains zero live real-money execution code, zero sportsbook automation, and zero betting advice.

---

## Quick Start: One-Click Google Colab (Move #1)

Click the **Open in Colab** badge above to run [`notebooks/phase0_kill_test.ipynb`](notebooks/phase0_kill_test.ipynb) immediately.

- **Zero-`ModuleNotFoundError` bootstrap:** Cell 1 installs `polars`, `duckdb`, `httpx`, and `matplotlib` in Colab and falls back to inline standalone copies of `t60_lab.{quant,datasets,kill_test}` when `src/t60_lab` is not present (works even if uploaded standalone or before pushing to GitHub).
- **Google Drive Sync (optional):** Set `USE_GOOGLE_DRIVE = True` in Cell 1 to persist Parquet artifacts to `/content/drive/MyDrive/t60-lab/data`, syncing automatically with **Google Drive for Desktop** on your Windows PC.
- **Cohort:** 5 seasons (`2122`–`2526`) × 10 European leagues — **Top 5** (`E0`, `SP1`, `D1`, `I1`, `F1`) vs. **Secondary 5** (`E1`, `D2`, `N1`, `B1`, `P1`).

---

## Architecture Roadmap

1. **Move #1 — Phase 0 Historical Kill-Test (Current):**
   - Free, keyless ingestion from `Football-Data.co.uk` (50 CSVs) and `Club Elo` (`api.clubelo.com`).
   - Pure-stdlib devigging (`Multiplicative`, `Power`, exact cancellation-safe `Shin 1992/1993`, worst-case consensus `min(p_power, p_shin)`).
   - DuckDB point-in-time interval joins (`match_date BETWEEN elo_from AND elo_to`, deterministic `ORDER BY elo_from ASC` tie-break) via a zero-`pyarrow` Parquet bridge compatible with DuckDB 1.x/2.x and Polars 1.x/2.x.
   - Go/No-Go gates: ≥ 99.5% entity-resolution match rate, zero look-ahead violations, `H2.2a` movement-vs-vig league ranking, `H2.1a` longshot distortion audit, naive favorite kill-test, and multi-class Log-Loss / Brier benchmark.
2. **Move #2 — Desktop Windows `T-60m` Parquet Snapshot Recorder (Next):**
   - Scheduled local capture of pre-match odds and lineup snapshots at kickoff minus 24h / minus 60m / close on the top-ranked leagues from Move #1, stored in partitioned Parquet archives (with optional Google Drive folder sync).
3. **Move #3 — Decoupled Client-Server API (Post-Validation Only):**
   - Two-service FastAPI architecture: Service A (bi-temporal feature/odds store enforcing `available_from_utc <= as_of_utc`) and Service B (devigging, Baker-McHale fractional Kelly, correlation caps, and immutable SQLite/Postgres paper-trade ledger).

---

## Repository Layout

```text
t60-lab/
├── src/t60_lab/
│   ├── __init__.py          # Package exports (__version__ = "0.1.0")
│   ├── quant.py             # Overround, Multiplicative/Power/Shin devigging, CLV, Kelly, Elo 1X2
│   ├── datasets.py          # Football-Data.co.uk + Club Elo loaders, entity map, PIT DuckDB join
│   └── kill_test.py         # Vig, movement, phantom longshot, favorite kill-test & ranking tables
├── notebooks/
│   └── phase0_kill_test.ipynb
├── tests/
│   ├── test_phase0_quant.py
│   └── test_notebook_integrity.py
├── docs/                    # harness-builder docs (designs, plans, ADRs)
├── .agents/                 # harness-builder config & rules
├── AGENTS.md
└── pyproject.toml
```

---

## Local Setup — Desktop Windows (PowerShell)

Requires Python `>=3.12` and [`uv`](https://docs.astral.sh/uv/getting-started/installation/).

```powershell
# 1. Install uv (if not already installed)
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"

# 2. Clone repository and enter workspace
git clone https://github.com/opatesttest100976-lang/t60-lab.git
cd t60-lab

# 3. Create .venv and install pinned dependencies
uv sync --locked

# 4. Run tests, lint, and harness-builder checks
uv run pytest -v
uv run ruff check .
uv run hb check .
```

### Windows Sleep & Task Scheduler Notes (Move #2 `T-60m` Recorder)

When running the future Move #2 snapshot recorder locally on Windows:
- **Prevent missed matchday polls due to sleep:** In *Settings → System → Power & battery*, set *Sleep* to **Never** while plugged in (or run `powercfg /change standby-timeout-ac 0` in an elevated PowerShell).
- **Use Windows Task Scheduler** instead of a fragile background terminal:
  - Enable **Wake the computer to run this task** (*Conditions* tab) and **Run task as soon as possible after a scheduled start is missed** (*Settings* tab).
  - Point the action to your repo's `.venv\Scripts\python.exe` with `Start in` set to your `t60-lab` folder so relative `Path("data")` paths resolve predictably.
- **Google Drive for Desktop:** If syncing Colab Parquet artifacts, point `DATA_DIR` to your mirrored Drive path (e.g., `G:\My Drive\t60-lab\data`).

---

## Verification & Harness Commands

All platform-independent commands (macOS / Linux / Windows PowerShell):

```bash
uv run pytest -q          # Run unit & notebook-integrity tests
uv run ruff check .       # Lint (E, F, I, UP, B; line-length 100, py312)
uv run hb check .         # Validate harness-builder token budgets & rules
uv run hb doctor .        # Diagnostics across harness configuration
uv run hb visualize .     # Inspect harness health summary
```

See [`EXPLORATION_REPORT.md`](EXPLORATION_REPORT.md) for the full pre-build quantitative research report and [`AGENTS.md`](AGENTS.md) for repository working rules.
