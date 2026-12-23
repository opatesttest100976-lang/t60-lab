"""Swappable protocol contracts, canonical records, and Parquet schemas for Move #2.

Strict safety boundary: research, snapshot recording, probability/EV modeling,
A/B shadow testing, and immutable paper-trading ledger ONLY. Zero live real-money
execution or sportsbook wagering automation.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

import polars as pl

PRIORITY_LEAGUES: tuple[str, ...] = ("F1", "SP1", "D1", "I1", "P1", "N1", "B1")


@dataclass(frozen=True, slots=True)
class QuotaStatus:
    """Normalized provider rate-limit / quota snapshot."""

    provider_slug: str
    limit: int | None
    used: int | None
    remaining: int | None
    period: str = "monthly"
    is_active: bool = True
    raw_meta: dict[str, Any] = field(default_factory=dict)

    @property
    def used_pct(self) -> float | None:
        if self.limit is None or self.limit <= 0 or self.used is None:
            return None
        return self.used / self.limit


@dataclass(frozen=True, slots=True)
class BookmakerMeta:
    """Bookmaker catalog entry supporting white-label cloneOf deduplication."""

    slug: str
    name: str
    live_odds: bool = False
    clone_of: str | None = None
    is_active: bool = True


@dataclass(frozen=True, slots=True)
class FixtureRecord:
    """Canonical fixture metadata record with external provider IDs."""

    fixture_id: str
    provider_slug: str
    league_code: str
    kickoff_utc: str
    home_team: str
    away_team: str
    status_id: int | None = None
    tournament_id: int | None = None
    season: str | None = None
    external_providers: dict[str, str] = field(default_factory=dict)
    ingested_at_utc: str = ""


@dataclass(frozen=True, slots=True)
class OddsTickRecord:
    """Canonical bi-temporal odds tick across sportsbooks and exchanges."""

    provider_slug: str
    fixture_id: str
    league_code: str
    market_id: str
    market_key: str
    line: float | None
    outcome_key: str
    bookmaker_slug: str
    bookmaker_name: str
    clone_of: str | None
    bookmaker_is_active: bool
    decimal_odds: float
    created_at_utc: str
    available_from_utc: str
    bookmaker_changed_at_utc: str | None
    is_active: bool
    is_suspended: bool
    feed_delay_sec: int = 0
    available_to_back: float | None = None
    available_to_lay: float | None = None
    stake_back: float | None = None
    stake_lay: float | None = None
    source_endpoint: str = ""
    ingested_at_utc: str = ""


@dataclass(frozen=True, slots=True)
class LineupSnapshotRecord:
    """Canonical pre-match lineup snapshot record."""

    provider_slug: str
    fixture_id: str
    external_fixture_id: str | None
    league_code: str
    window_key: str
    confirmed: bool
    home_xi: tuple[str, ...] = ()
    away_xi: tuple[str, ...] = ()
    home_formation: str | None = None
    away_formation: str | None = None
    fetched_at_utc: str = ""
    available_from_utc: str = ""
    raw_status: str = "ok"


@dataclass(frozen=True, slots=True)
class EntityMatch:
    """Result of resolving an external team/entity name to canonical identity."""

    source_name: str
    canonical_name: str | None
    match_method: str
    confidence: float
    matched: bool
    external_id_used: str | None = None


@dataclass(frozen=True, slots=True)
class ShadowOrderRecord:
    """Immutable shadow/paper-trading order record (zero live execution)."""

    idempotency_key: str
    experiment_id: str
    variant_id: str
    provider_slug: str
    strategy_id: str
    config_hash: str
    git_sha: str
    fixture_id: str
    league_code: str
    market_key: str
    line: float | None
    outcome_key: str
    bookmaker_slug: str
    odds_taken: float
    fair_prob: float
    edge: float
    pin_odds: float | None
    pin_ratio: float | None
    stake_units: float
    decision_as_of_utc: str
    bookmaker_clone_of: str | None = None
    feed_delay_sec: int = 0
    status: str = "SHADOW_PAPER"
    settled_profit: float | None = None
    clv: float | None = None


@dataclass(frozen=True, slots=True)
class StrategyDiagnostics:
    """Counters emitted by a StrategyPolicy evaluation pass."""

    clone_filtered_count: int = 0
    typo_filtered_count: int = 0
    suspended_filtered_count: int = 0
    considered_groups: int = 0


@runtime_checkable
class OddsProvider(Protocol):
    """Contract for swappable odds data providers (mock, OddsPapi, etc.)."""

    slug: str

    def fetch_fixtures(
        self,
        leagues: Sequence[str] = PRIORITY_LEAGUES,
        **kwargs: Any,
    ) -> list[FixtureRecord]: ...

    def fetch_odds(
        self,
        fixture_id: str,
        bookmakers: Sequence[str] | None = None,
        **kwargs: Any,
    ) -> list[OddsTickRecord]: ...

    def check_quota(self) -> QuotaStatus: ...


@runtime_checkable
class LineupProvider(Protocol):
    """Contract for swappable pre-match lineup providers."""

    slug: str

    def fetch_lineup(
        self,
        fixture_id: str,
        *,
        external_fixture_id: str | None = None,
        league_code: str = "",
        window_key: str = "T-40m",
        **kwargs: Any,
    ) -> LineupSnapshotRecord | None: ...

    def check_quota(self) -> QuotaStatus: ...


@runtime_checkable
class EntityResolver(Protocol):
    """Contract for mapping external team names/IDs to canonical identifiers."""

    def resolve_team(
        self,
        name: str,
        *,
        league_code: str = "",
        external_providers: dict[str, str] | None = None,
    ) -> EntityMatch: ...


@runtime_checkable
class ProbabilityModel(Protocol):
    """Contract for devigging or predictive probability models."""

    slug: str

    def fair_probs(self, odds: Sequence[float]) -> list[float]: ...


@runtime_checkable
class StrategyPolicy(Protocol):
    """Contract for swappable shadow/paper-trading strategies."""

    strategy_id: str

    def evaluate(
        self,
        asof_df: pl.DataFrame,
        model: ProbabilityModel,
        *,
        experiment_id: str,
        variant_id: str,
        provider_slug: str,
        config_hash: str,
        git_sha: str,
        decision_as_of_utc: str,
        sharp_book_slug: str = "pinnacle+30",
        odds_cap: float | None = None,
        min_edge: float = 0.0,
        max_pin_ratio: float = 1.25,
        kelly_fraction: float = 0.20,
        max_nav_cap: float = 0.02,
    ) -> tuple[list[ShadowOrderRecord], StrategyDiagnostics]: ...


FIXTURES_SCHEMA: dict[str, pl.DataType] = {
    "fixture_id": pl.Utf8,
    "provider_slug": pl.Utf8,
    "league_code": pl.Utf8,
    "kickoff_utc": pl.Utf8,
    "home_team": pl.Utf8,
    "away_team": pl.Utf8,
    "status_id": pl.Int64,
    "tournament_id": pl.Int64,
    "season": pl.Utf8,
    "external_providers_json": pl.Utf8,
    "ingested_at_utc": pl.Utf8,
}

ODDS_TICKS_SCHEMA: dict[str, pl.DataType] = {
    "provider_slug": pl.Utf8,
    "fixture_id": pl.Utf8,
    "league_code": pl.Utf8,
    "market_id": pl.Utf8,
    "market_key": pl.Utf8,
    "line": pl.Float64,
    "outcome_key": pl.Utf8,
    "bookmaker_slug": pl.Utf8,
    "bookmaker_name": pl.Utf8,
    "clone_of": pl.Utf8,
    "bookmaker_is_active": pl.Boolean,
    "decimal_odds": pl.Float64,
    "created_at_utc": pl.Utf8,
    "available_from_utc": pl.Utf8,
    "bookmaker_changed_at_utc": pl.Utf8,
    "is_active": pl.Boolean,
    "is_suspended": pl.Boolean,
    "feed_delay_sec": pl.Int64,
    "available_to_back": pl.Float64,
    "available_to_lay": pl.Float64,
    "stake_back": pl.Float64,
    "stake_lay": pl.Float64,
    "source_endpoint": pl.Utf8,
    "ingested_at_utc": pl.Utf8,
}

LINEUPS_SCHEMA: dict[str, pl.DataType] = {
    "provider_slug": pl.Utf8,
    "fixture_id": pl.Utf8,
    "external_fixture_id": pl.Utf8,
    "league_code": pl.Utf8,
    "window_key": pl.Utf8,
    "confirmed": pl.Boolean,
    "home_xi_json": pl.Utf8,
    "away_xi_json": pl.Utf8,
    "home_formation": pl.Utf8,
    "away_formation": pl.Utf8,
    "fetched_at_utc": pl.Utf8,
    "available_from_utc": pl.Utf8,
    "raw_status": pl.Utf8,
}

SHADOW_LEDGER_SCHEMA: dict[str, pl.DataType] = {
    "idempotency_key": pl.Utf8,
    "experiment_id": pl.Utf8,
    "variant_id": pl.Utf8,
    "provider_slug": pl.Utf8,
    "strategy_id": pl.Utf8,
    "config_hash": pl.Utf8,
    "git_sha": pl.Utf8,
    "fixture_id": pl.Utf8,
    "league_code": pl.Utf8,
    "market_key": pl.Utf8,
    "line": pl.Float64,
    "outcome_key": pl.Utf8,
    "bookmaker_slug": pl.Utf8,
    "odds_taken": pl.Float64,
    "fair_prob": pl.Float64,
    "edge": pl.Float64,
    "pin_odds": pl.Float64,
    "pin_ratio": pl.Float64,
    "stake_units": pl.Float64,
    "decision_as_of_utc": pl.Utf8,
    "bookmaker_clone_of": pl.Utf8,
    "feed_delay_sec": pl.Int64,
    "status": pl.Utf8,
    "settled_profit": pl.Float64,
    "clv": pl.Float64,
}
