"""Swappable Move #2 odds, lineup, and entity-resolution providers."""

from __future__ import annotations

from t60_lab.providers.api_football import (
    API_FOOTBALL_LEAGUE_IDS,
    LINEUP_RETRY_LADDER_MIN,
    ApiFootballLineupProvider,
    PlanRestrictionError,
    recommended_lineup_window,
)
from t60_lab.providers.entity_resolver import HybridEntityResolver
from t60_lab.providers.mock import MockLineupProvider, MockOddsProvider
from t60_lab.providers.null_lineup import NullLineupProvider
from t60_lab.providers.oddspapi import (
    DEFAULT_BOOKMAKER_SLUGS,
    ENDPOINT_COOLDOWNS_SEC,
    VERIFIED_TOURNAMENT_IDS,
    OddsPapiHistoricalProvider,
    OddsPapiLiveProvider,
    bookmaker_feed_delay_sec,
    chunk_bookmakers,
    filter_non_clone_bookmakers,
    parse_oddspapi_account,
    parse_oddspapi_bookmakers,
    parse_oddspapi_historical_odds,
    redact_api_key,
)


def register_builtin_providers() -> None:
    """Register all built-in odds & lineup providers in the global registries."""
    from t60_lab.registry import LINEUP_REGISTRY, PROVIDER_REGISTRY

    PROVIDER_REGISTRY.register("mock", MockOddsProvider, override=True)
    PROVIDER_REGISTRY.register("oddspapi_historical", OddsPapiHistoricalProvider, override=True)
    PROVIDER_REGISTRY.register("oddspapi_live", OddsPapiLiveProvider, override=True)

    LINEUP_REGISTRY.register("null", NullLineupProvider, override=True)
    LINEUP_REGISTRY.register("mock_lineup", MockLineupProvider, override=True)
    LINEUP_REGISTRY.register("api_football", ApiFootballLineupProvider, override=True)


__all__ = [
    "API_FOOTBALL_LEAGUE_IDS",
    "DEFAULT_BOOKMAKER_SLUGS",
    "ENDPOINT_COOLDOWNS_SEC",
    "LINEUP_RETRY_LADDER_MIN",
    "VERIFIED_TOURNAMENT_IDS",
    "ApiFootballLineupProvider",
    "HybridEntityResolver",
    "MockLineupProvider",
    "MockOddsProvider",
    "NullLineupProvider",
    "OddsPapiHistoricalProvider",
    "OddsPapiLiveProvider",
    "PlanRestrictionError",
    "bookmaker_feed_delay_sec",
    "chunk_bookmakers",
    "filter_non_clone_bookmakers",
    "parse_oddspapi_account",
    "parse_oddspapi_bookmakers",
    "parse_oddspapi_historical_odds",
    "recommended_lineup_window",
    "redact_api_key",
    "register_builtin_providers",
]
