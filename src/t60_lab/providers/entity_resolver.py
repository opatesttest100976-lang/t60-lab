"""Hybrid deterministic entity resolver: externalProviders IDs -> aliases -> normalized."""

from __future__ import annotations

from collections.abc import Mapping

from t60_lab.contracts import EntityMatch
from t60_lab.datasets import LEAGUE_COHORTS, TEAM_ALIAS_MAP, normalize_team_name

EXTERNAL_ID_PRIORITY: tuple[str, ...] = (
    "betradarId",
    "sofascoreId",
    "flashscoreId",
    "pinnacleId",
    "opticoddsId",
    "mollybetId",
    "betgeniusId",
)


class HybridEntityResolver:
    """Resolve external fixtures/teams using provider IDs first, then repo alias tables."""

    def __init__(
        self,
        *,
        canonical_teams_by_country: Mapping[str, set[str]] | None = None,
        external_id_map: Mapping[str, Mapping[str, str]] | None = None,
        alias_overrides: Mapping[str, str] | None = None,
    ) -> None:
        self._aliases: dict[str, str] = {**TEAM_ALIAS_MAP, **(alias_overrides or {})}
        self._external_id_map: dict[str, dict[str, str]] = {
            k: dict(v) for k, v in (external_id_map or {}).items()
        }
        self._exact_by_country: dict[str, set[str]] = {}
        self._norm_by_country: dict[str, dict[str, str]] = {}
        self._all_exact: set[str] = set()
        self._all_norm: dict[str, str] = {}

        for country, names in (canonical_teams_by_country or {}).items():
            c_key = country.upper()
            exact_set = self._exact_by_country.setdefault(c_key, set())
            norm_map = self._norm_by_country.setdefault(c_key, {})
            for name in names:
                exact_set.add(name)
                self._all_exact.add(name)
                norm = normalize_team_name(name)
                norm_map.setdefault(norm, name)
                self._all_norm.setdefault(norm, name)

    def resolve_team(
        self,
        name: str,
        *,
        league_code: str = "",
        external_providers: dict[str, str] | None = None,
    ) -> EntityMatch:
        # 1. Deterministic externalProviders ID resolution
        if external_providers:
            for id_key in EXTERNAL_ID_PRIORITY:
                raw_val = external_providers.get(id_key)
                if raw_val is None:
                    continue
                val_str = str(raw_val).strip()
                if not val_str:
                    continue
                bucket = self._external_id_map.get(id_key, {})
                if val_str in bucket:
                    return EntityMatch(
                        source_name=name,
                        canonical_name=bucket[val_str],
                        match_method=f"external_id:{id_key}",
                        confidence=1.0,
                        matched=True,
                        external_id_used=f"{id_key}={val_str}",
                    )

        spec = LEAGUE_COHORTS.get(league_code) if league_code else None
        country = spec.country.upper() if spec else ""
        exact_pool = self._exact_by_country.get(country, self._all_exact)
        norm_pool = self._norm_by_country.get(country, self._all_norm)

        cleaned = name.strip()
        if not cleaned:
            return EntityMatch(
                source_name=name,
                canonical_name=None,
                match_method="unmatched",
                confidence=0.0,
                matched=False,
            )

        # 2. Exact match within league country
        if cleaned in exact_pool:
            return EntityMatch(
                source_name=name,
                canonical_name=cleaned,
                match_method="exact",
                confidence=1.0,
                matched=True,
            )

        # 3. Canonical TEAM_ALIAS_MAP lookup
        aliased = self._aliases.get(cleaned)
        if aliased is not None:
            if not exact_pool or aliased in exact_pool:
                return EntityMatch(
                    source_name=name,
                    canonical_name=aliased,
                    match_method="alias",
                    confidence=0.95,
                    matched=True,
                )
            norm_aliased = normalize_team_name(aliased)
            if norm_aliased in norm_pool:
                return EntityMatch(
                    source_name=name,
                    canonical_name=norm_pool[norm_aliased],
                    match_method="alias",
                    confidence=0.95,
                    matched=True,
                )

        # 4. Normalized fallback (accent/punctuation stripped)
        norm_name = normalize_team_name(cleaned)
        if norm_name in norm_pool:
            return EntityMatch(
                source_name=name,
                canonical_name=norm_pool[norm_name],
                match_method="normalized",
                confidence=0.90,
                matched=True,
            )

        # Also check normalized keys of TEAM_ALIAS_MAP
        for alias_src, alias_target in self._aliases.items():
            if normalize_team_name(alias_src) == norm_name:
                if not exact_pool or alias_target in exact_pool:
                    return EntityMatch(
                        source_name=name,
                        canonical_name=alias_target,
                        match_method="alias_normalized",
                        confidence=0.92,
                        matched=True,
                    )

        return EntityMatch(
            source_name=name,
            canonical_name=None,
            match_method="unmatched",
            confidence=0.0,
            matched=False,
        )
