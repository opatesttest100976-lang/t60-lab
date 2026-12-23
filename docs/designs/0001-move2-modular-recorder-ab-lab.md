# Move #2: Modular Snapshot Recorder & A/B Shadow Lab

- **Status:** Accepted
- **Tier:** Full (`> 400` LOC)
- **Date:** 2026-12-22
- **Safety Boundary:** Research, snapshot recording, probability/EV modeling, A/B shadow testing, and immutable paper-trading ledger **only**. Zero live real-money execution or sportsbook wagering automation.

## Context & Goals

Path A (`Strategy Lab v2`) validated cross-book price shopping on 17,805 real `Football-Data.co.uk` matches (`B1a` `< 2.00` favorites `+5.54%` ROI / `+2.46%` CLV, `B1c` AH `+3.78%` ROI, `B1d` O/U 2.5 `+4.64%` ROI) with a `max_odds <= 1.25 * pin_odds` palpable-error guard. The priority 7 leagues for Move #2 are `F1, SP1, D1, I1, P1, N1, B1`.

Move #2 must run reliably on Desktop Windows (Google Drive for Desktop sync at `G:\My Drive\t60-lab\data` + Windows Task Scheduler) and stay compatible with Google Colab, using only existing runtime dependencies (`duckdb`, `httpx`, `matplotlib`, `polars`, plus Python 3.12 stdlib).

**Goals:**
1. Swap odds providers, lineup providers, probability models, and strategies via string-keyed registries and declarative TOML/JSON manifests ("Record-Once, Replay-Many").
2. Fit a `$0/mo` hybrid `OddsPapi` v4 budget inside `250 req/mo`: `7 req/mo` fixture discovery (`tournamentId=X` removes the date cap) + `0`-quota settled `historical-odds` across all 7 leagues + optional 1-league live probe (`~96 req/mo`) = `~103 req/mo`.
3. Prevent look-ahead bias, white-label clone inflation, suspended-market leaks, and palpable-error typos before recording any shadow order.
4. Guarantee crash- and Google-Drive-sync-safe atomic writes for Parquet, JSON manifests, and compressed Bronze payloads.

**Non-Goals:** Live sportsbook wagering, bet placement, bankroll transfers, heavy dependencies (`pyarrow`, `pydantic`, `fastapi`), or editing Move #1 modules (`quant.py`, `datasets.py`, `kill_test.py`, `models.py`, `strategies.py`) or `EXPLORATION_REPORT.md`.

## Architecture & Interfaces

Five `@runtime_checkable` `typing.Protocol` interfaces live in `src/t60_lab/contracts.py`, paired with frozen `slots=True` dataclasses (`QuotaStatus`, `FixtureRecord`, `OddsTickRecord`, `LineupSnapshotRecord`, `BookmakerMeta`, `EntityMatch`, `ShadowOrderRecord`, `StrategyDiagnostics`):

- `OddsProvider`: `slug`, `fetch_fixtures(...)`, `fetch_odds(...)`, `check_quota(...)`.
- `LineupProvider`: `slug`, `fetch_lineup(...)`, `check_quota(...)`.
- `EntityResolver`: `resolve_team(...) -> EntityMatch`.
- `ProbabilityModel`: `slug`, `fair_probs(odds_seq) -> list[float]`.
- `StrategyPolicy`: `strategy_id`, `evaluate(...) -> tuple[list[ShadowOrderRecord], StrategyDiagnostics]`.

`src/t60_lab/registry.py` exposes `PROVIDER_REGISTRY`, `LINEUP_REGISTRY`, `MODEL_REGISTRY`, and `STRATEGY_REGISTRY` with built-in string keys:
- Providers: `mock`, `oddspapi_historical`, `oddspapi_live`.
- Lineups: `null` (`$0/mo` default), `mock_lineup`, `api_football`.
- Models: `pinnacle_shin_worst_case`, `pinnacle_shin`, `pinnacle_power`, `pinnacle_multiplicative`.
- Strategies: `b1a_fav_price_shop`, `b1b_mid_price_shop`, `b1c_ah_price_shop`, `b1d_ou25_price_shop`, `e5_hybrid_price_shop`.

**Canonical Bronze/Silver Layout & Atomic Storage (`src/t60_lab/storage.py`):**
- `bronze/{provider}/{YYYY-MM-DD}/{endpoint}.jsonl.gz` — raw UTF-8 payload archive (appended gzip members via temp-file + `os.replace`) so parser upgrades never re-burn API quota.
- `silver/{fixtures,odds_ticks,lineups}/{YYYY-MM-DD}.parquet` — written via `write_parquet_atomic` (same-directory temp file + best-effort fsync + `os.replace`) or `write_parquet_immutable` (write-once guard). Does not alter `datasets.save_parquet`.
- `manifest/{provider}_poll_manifest.json` — idempotent state keyed by `(provider, fixture_id, window_key)` with status, timestamp, and `ETag` for `304` conditional requests.
- `reference/oddspapi_{tournaments,markets,bookmakers}.json` — cached dynamic metadata (`B1` tournament ID, O/U 2.5 & AH market IDs, `cloneOf` mapping).
- `experiments/{experiment_id}_ledger.parquet` — immutable shadow ledger.

**Bi-Temporal `query_asof_odds` (DuckDB, zero `pyarrow`):**
1. Explicitly sorts ticks ascending by `created_at_utc ASC` (critical because `OddsPapi` historical ticks arrive newest-first).
2. Filters `available_from_utc <= decision_as_of_utc` (`available_from_utc = created_at_utc + feed_delay_sec`, lagging `pinnacle+30` by 30 seconds).
3. Picks the latest tick per `(fixture_id, market_key, line, outcome_key, bookmaker_slug)` **before** dropping `is_active == False`, `is_suspended == True`, or `bookmaker_is_active == False` so a later suspension cannot resurrect an older active quote.
4. When `dedupe_clones=True`, drops white-label clones (`clone_of IS NOT NULL`).

**Providers & Entity Resolution (`src/t60_lab/providers/`):**
- `OddsPapi` v4 (`https://api.oddspapi.io`, query param `apiKey` redacted from logs/errors): verified `tournamentId`s (`SP1=8, I1=23, F1=34, D1=35, N1=37, P1=238`, `B1` dynamic), core market IDs (`101`=1X2 with `101=H, 102=D, 103=A`, `104`=BTTS, `106`=O/U 0.5; O/U 2.5 & AH dynamic), `cloneOf` deduplication, conservative cooldowns (`0.5s` `/v4/odds` & `/v4/fixture`, `1.0s` `/v4/account`, `/v4/fixtures`, `/v4/odds-by-tournaments` & reference, `3.2s` `/v4/historical-odds`), `429 retryMs`, `ETag`/`304`, pre-flight `/v4/account` quota check, `exchangeMeta.{availableToBack, availableToLay}` parsing, and `0.85` `QuotaCircuitBreaker`.
- `API-Football` v3 (`https://v3.football.api-sports.io`, header `x-apisports-key`): league IDs `F1=61, D1=78, N1=88, P1=94, I1=135, SP1=140, B1=144`, `x-ratelimit-requests-{limit,remaining}` tracking, `>= 6.0s` cooldown, graceful `errors.plan` detection, and `T-55m -> T-40m -> T-25m` retry ladder.
- `HybridEntityResolver`: deterministic `externalProviders` IDs first (`betradarId`, `sofascoreId`, `flashscoreId`, `pinnacleId`, `opticoddsId`, `mollybetId`, `betgeniusId`), then `LEAGUE_COHORTS` + `TEAM_ALIAS_MAP` + `normalize_team_name()`.

**A/B Experiments (`src/t60_lab/experiments.py`):** Declarative TOML (`tomllib`) / JSON manifests specify `experiment_id` and `variants[]` (`provider`, `lineup_provider`, `strategy`, `model`, `odds_cap`, `min_edge`, `max_pin_ratio`, `dedupe_clones`, `exclude_suspended`, `kelly_fraction`, `max_nav_cap`). Each run records SHA-256 `config_hash`, `git_sha`, idempotent `ShadowOrderRecord` rows (`sha256` key), and a side-by-side scorecard (`n_bets`, `roi`, `total_units`, `mean_clv`, `max_drawdown`, `unique_books`, `clone_filtered_count`, `typo_filtered_count`).

## Alternatives Considered

- **Direct `datasets.save_parquet` overwrite:** Unsafe under Google Drive for Desktop background sync; kept untouched while adding `write_parquet_atomic`.
- **SQL-only strategy engine:** Harder to swap strategies and reuse `t60_lab.quant` devig/Kelly primitives; Python `StrategyPolicy` over DuckDB-filtered Silver snapshots stays clean and testable.
- **Single `T-60m` lineup poll:** Confirmed lineups frequently publish between `T-40m` and `T-20m`; the `T-55m -> T-40m -> T-25m` ladder improves hit rate, while `NullLineupProvider` keeps `$0/mo` operation working when the free tier blocks the active season.

## PR Sizing Matrix

| Slice | Layer | Files / Scope | Verification Command | Est. LOC |
| --- | --- | --- | --- | --- |
| 1 | Core | `contracts.py`, `registry.py` — 5 `Protocol` contracts, dataclasses, schemas, registries | `uv run pytest -q tests/test_move2_modular.py` | 280 |
| 2 | Storage | `storage.py` — Atomic Parquet/JSON, Bronze `.jsonl.gz`, manifest, quota breaker, ASOF query | `uv run pytest -q tests/test_move2_modular.py` | 340 |
| 3 | Providers | `providers/mock.py`, `null_lineup.py`, `entity_resolver.py`, `api_football.py` | `uv run pytest -q tests/test_move2_modular.py` | 320 |
| 4 | Providers | `providers/oddspapi.py` — OddsPapi v4 live & historical, cooldowns, ETag, `cloneOf` | `uv run pytest -q tests/test_move2_modular.py` | 360 |
| 5 | Engine | `experiments.py` — Models, Path A strategies, TOML/JSON runner, shadow ledger & scorecard | `uv run pytest -q tests/test_move2_modular.py` | 380 |
| 6 | CLI & Kit | `cli.py`, `config/experiments/move2_default.toml`, `.env.example`, `scripts/windows/` | `uv run pytest -q tests/test_move2_modular.py` | 320 |
| 7 | Tests | `tests/test_move2_modular.py` — Offline unit & integration tests | `uv run pytest -q` | 390 |

## Verification Plan

Offline tests in `tests/test_move2_modular.py` (using `httpx.MockTransport` and `MockOddsProvider` / `MockLineupProvider`) verify protocol conformance, string-keyed registry swapping, `cloneOf` deduplication, descending-tick ascending-sort ASOF lookup, suspended-tick masking, `feed_delay_sec=30` lag, `429 retryMs`, `85%` quota circuit breaker, `ETag` `304`, `API-Football` `errors.plan` fallback, `externalProviders` resolution, atomic Parquet write/read, Bronze `.jsonl.gz` round-trip, `1.25x` typo guard, idempotent A/B shadow ledger, and CLI end-to-end (`record --mode mock`, `ab-test`, `status`). Required checks: `uv run --no-sync pytest -q`, `uv run --no-sync ruff check .`, and `uv run --no-sync hb check .`.

## Risks, Security & Rollback

- **Newest-first historical ticks causing look-ahead:** Normalized ascending on ingestion and sorted ascending inside `query_asof_odds`.
- **Palpable-error typos (e.g. `22.0` vs `1.75`):** Guarded by `max_odds <= max_pin_ratio * pin_odds` (`1.25` default) and counted in `typo_filtered_count`.
- **White-label clone inflation:** Filtered via `cloneOf is None` and counted in `clone_filtered_count`.
- **Secret leakage:** `apiKey` query parameters and `x-apisports-key` headers are redacted from logs/exceptions; `.env.example` contains placeholders only.
- **Rate-limit / quota exhaustion:** Conservative cooldowns, `429 retryMs`, `ETag` `304`, and `0.85` circuit breaker.
- **Safety & Rollback:** Strictly research/paper-trading only; all Move #2 code lives in new additive modules, so reverting removes zero Move #1 functionality.

## Acceptance Rubric

1. `hb design-lint --tier full` passes on this document.
2. All 5 `Protocol` interfaces and 4 registries work purely via string config names.
3. Offline tests cover every safeguard (`cloneOf`, descending-tick sort, suspended masking, `feed_delay_sec=30`, `429 retryMs`, `85%` circuit breaker, `ETag` `304`, `errors.plan`, `externalProviders`, `1.25x` typo guard, idempotent shadow ledger, atomic writes).
4. CLI `record --mode mock`, `ab-test`, and `status` succeed end-to-end without API keys.
5. `pytest -q`, `ruff check .`, and `hb check .` all pass; `EXPLORATION_REPORT.md` remains `88077` bytes and protected harness files remain unchanged.
