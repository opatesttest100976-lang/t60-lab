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

### Move #2 Quickstart — Modular Recorder & A/B Shadow Lab

Copy `.env.example` to `.env` (never commit real API keys!) and point `T60_DATA_DIR` to your local folder or mirrored Google Drive path (e.g., `G:\My Drive\t60-lab\data`).

```bash
# 1. Zero-key offline dry run (records Bronze .jsonl.gz + Silver Parquet + PollManifest)
uv run python -m t60_lab.cli record --mode mock --data-dir data

# 2. Replay canonical Silver snapshots across A/B variants (Record-Once, Replay-Many)
uv run python -m t60_lab.cli ab-test --config config/experiments/move2_default.toml \
  --silver-dir data/silver --use-mock-outcomes

# 3. Inspect manifests, Bronze/Silver inventory, and cached quota
uv run python -m t60_lab.cli status --data-dir data

# 4. Live bootstrap (<10 OddsPapi credits: account, bookmakers, tournaments, markets)
uv run python -m t60_lab.cli probe --data-dir data
```

Components are swappable via string keys in `src/t60_lab/registry.py` (`mock`, `oddspapi_historical`, `oddspapi_live`; `null`, `mock_lineup`, `api_football`; `pinnacle_shin_worst_case`, `pinnacle_shin`, `pinnacle_power`, `pinnacle_multiplicative`; `b1a_fav_price_shop`, `b1b_mid_price_shop`, `b1c_ah_price_shop`, `b1d_ou25_price_shop`, `e5_hybrid_price_shop`). See [`docs/designs/0001-move2-modular-recorder-ab-lab.md`](docs/designs/0001-move2-modular-recorder-ab-lab.md).

### Windows Sleep & Task Scheduler Notes (Move #2 Recorder)

- **Prevent missed matchday polls due to sleep:** Run `powercfg /change standby-timeout-ac 0` in an elevated PowerShell (or set *Sleep* to **Never** on AC power).
- **Preview & register Task Scheduler safely:**
  ```powershell
  .\scripts\windows\register_tasks.ps1 -Mode hybrid -DataDir "G:\My Drive\t60-lab\data" -ShowPowerTip -WhatIf
  ```
- **Manual run helper:** `.\scripts\windows\run_recorder.ps1 -Mode mock -DataDir "G:\My Drive\t60-lab\data"`.
- **Google Drive for Desktop:** Silver Parquet and JSON manifests write via same-directory temp files + `os.replace`, preventing Drive from syncing half-written artifacts.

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
