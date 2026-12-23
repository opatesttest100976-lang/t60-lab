"""API-Football v3 lineup provider with rate-limit tracking and plan-block fallback."""

from __future__ import annotations

import os
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx

from t60_lab.contracts import LineupSnapshotRecord, QuotaStatus
from t60_lab.storage import (
    PollManifest,
    QuotaCircuitBreaker,
    archive_bronze_payload,
    format_utc_iso,
    utc_now,
)

API_FOOTBALL_BASE_URL = "https://v3.football.api-sports.io"
API_FOOTBALL_LEAGUE_IDS: dict[str, int] = {
    "F1": 61,
    "D1": 78,
    "N1": 88,
    "P1": 94,
    "I1": 135,
    "SP1": 140,
    "B1": 144,
}
LINEUP_RETRY_LADDER_MIN: tuple[int, ...] = (55, 40, 25)
DEFAULT_API_FOOTBALL_COOLDOWN_SEC = 6.1  # <= 10 req/min free tier


def recommended_lineup_window(minutes_to_kickoff: float) -> str | None:
    """Return the active retry-ladder window key (``T-55m -> T-40m -> T-25m``)."""
    if minutes_to_kickoff > 60:
        return None
    if minutes_to_kickoff >= 47.5:
        return "T-55m"
    if minutes_to_kickoff >= 32.5:
        return "T-40m"
    if minutes_to_kickoff >= 5.0:
        return "T-25m"
    return None


class PlanRestrictionError(RuntimeError):
    """Raised when API-Football returns errors.plan (e.g. free tier blocks active season)."""


class ApiFootballLineupProvider:
    """API-Football v3 lineup adapter honoring x-apisports-key and free-tier constraints."""

    slug: str = "api_football"

    def __init__(
        self,
        api_key: str | None = None,
        *,
        base_url: str = API_FOOTBALL_BASE_URL,
        client: httpx.Client | None = None,
        data_dir: Path | None = None,
        quota_stop_pct: float = 0.85,
        cooldown_sec: float = DEFAULT_API_FOOTBALL_COOLDOWN_SEC,
        sleep_fn: Callable[[float], None] = time.sleep,
        clock_fn: Callable[[], float] = time.monotonic,
        timeout: float = 20.0,
        raise_on_plan_error: bool = False,
    ) -> None:
        self._api_key = (api_key or os.environ.get("API_FOOTBALL_KEY", "")).strip()
        self.base_url = base_url.rstrip("/")
        self._client = client
        self.data_dir = Path(data_dir) if data_dir is not None else None
        self.breaker = QuotaCircuitBreaker(stop_pct=quota_stop_pct)
        self.cooldown_sec = float(cooldown_sec)
        self._sleep = sleep_fn
        self._clock = clock_fn
        self._timeout = timeout
        self._raise_on_plan_error = raise_on_plan_error
        self._last_request_ts: float | None = None
        self._last_quota = QuotaStatus(
            provider_slug=self.slug,
            limit=100,
            used=None,
            remaining=None,
            period="daily",
            is_active=bool(self._api_key),
        )
        self.last_plan_error: str | None = None
        self.manifest = (
            PollManifest.for_provider(self.data_dir, self.slug)
            if self.data_dir is not None
            else None
        )

    def _wait_cooldown(self) -> None:
        now = self._clock()
        if self._last_request_ts is not None:
            elapsed = now - self._last_request_ts
            if elapsed < self.cooldown_sec:
                self._sleep(self.cooldown_sec - elapsed)
        self._last_request_ts = self._clock()

    def _update_quota_headers(self, headers: httpx.Headers) -> None:
        limit_raw = headers.get("x-ratelimit-requests-limit")
        rem_raw = headers.get("x-ratelimit-requests-remaining")
        limit = int(limit_raw) if limit_raw and limit_raw.isdigit() else self._last_quota.limit
        remaining = int(rem_raw) if rem_raw and rem_raw.isdigit() else self._last_quota.remaining
        used = (limit - remaining) if (limit is not None and remaining is not None) else None
        self._last_quota = QuotaStatus(
            provider_slug=self.slug,
            limit=limit,
            used=used,
            remaining=remaining,
            period="daily",
            is_active=True,
        )

    @staticmethod
    def _extract_plan_error(payload: Any) -> str | None:
        if not isinstance(payload, dict):
            return None
        errors = payload.get("errors")
        if isinstance(errors, dict) and errors.get("plan"):
            return str(errors["plan"])
        if isinstance(errors, list):
            for item in errors:
                if isinstance(item, dict) and item.get("plan"):
                    return str(item["plan"])
        return None

    def _get(self, path: str, params: dict[str, Any]) -> dict[str, Any]:
        if not self._api_key:
            raise RuntimeError("API_FOOTBALL_KEY is not configured")
        if self._last_quota.remaining is not None:
            self.breaker.check(self._last_quota, cost=1)
        self._wait_cooldown()
        url = f"{self.base_url}{path}"
        headers = {"x-apisports-key": self._api_key}
        if self._client is not None:
            resp = self._client.get(url, params=params, headers=headers, timeout=self._timeout)
        else:
            with httpx.Client(timeout=self._timeout) as temp_client:
                resp = temp_client.get(url, params=params, headers=headers)
        self._update_quota_headers(resp.headers)
        resp.raise_for_status()
        payload = resp.json()
        if self.data_dir is not None:
            archive_bronze_payload(
                self.data_dir,
                self.slug,
                path.lstrip("/").replace("/", "_"),
                payload,
                metadata={"params": params},
            )
        plan_err = self._extract_plan_error(payload)
        if plan_err:
            self.last_plan_error = plan_err
            raise PlanRestrictionError(plan_err)
        return payload if isinstance(payload, dict) else {}

    def fetch_fixtures_by_date(
        self,
        date_iso: str,
        *,
        league_code: str | None = None,
    ) -> list[dict[str, Any]]:
        """Query ``GET /fixtures?date=YYYY-MM-DD`` (optionally scoped to league)."""
        params: dict[str, Any] = {"date": date_iso}
        if league_code and league_code in API_FOOTBALL_LEAGUE_IDS:
            params["league"] = API_FOOTBALL_LEAGUE_IDS[league_code]
        try:
            payload = self._get("/fixtures", params)
        except PlanRestrictionError:
            if self._raise_on_plan_error:
                raise
            return []
        resp_items = payload.get("response", [])
        return resp_items if isinstance(resp_items, list) else []

    def fetch_lineup(
        self,
        fixture_id: str,
        *,
        external_fixture_id: str | None = None,
        league_code: str = "",
        window_key: str = "T-40m",
        **kwargs: Any,
    ) -> LineupSnapshotRecord | None:
        """Query ``GET /fixtures/lineups?fixture={id}`` with graceful plan-block handling."""
        target_id = str(external_fixture_id or fixture_id)
        if not self._api_key:
            return None
        try:
            payload = self._get("/fixtures/lineups", {"fixture": target_id})
        except PlanRestrictionError as exc:
            if self.manifest is not None:
                self.manifest.record(
                    self.slug,
                    fixture_id,
                    window_key,
                    "plan_restricted",
                    note=str(exc),
                )
            if self._raise_on_plan_error:
                raise
            return None

        items = payload.get("response", [])
        fetched_iso = format_utc_iso(utc_now())
        if not isinstance(items, list) or len(items) < 2:
            if self.manifest is not None:
                self.manifest.record(
                    self.slug,
                    fixture_id,
                    window_key,
                    "pending",
                    note="lineups_not_published",
                )
            return LineupSnapshotRecord(
                provider_slug=self.slug,
                fixture_id=fixture_id,
                external_fixture_id=target_id,
                league_code=league_code,
                window_key=window_key,
                confirmed=False,
                fetched_at_utc=fetched_iso,
                available_from_utc=fetched_iso,
                raw_status="not_published",
            )

        def _extract_team(team_block: dict[str, Any]) -> tuple[tuple[str, ...], str | None]:
            formation = team_block.get("formation")
            xi_names: list[str] = []
            for entry in team_block.get("startXI", []) or []:
                player = entry.get("player", {}) if isinstance(entry, dict) else {}
                p_name = player.get("name")
                if p_name:
                    xi_names.append(str(p_name))
            return tuple(xi_names), (str(formation) if formation else None)

        home_xi, home_fmt = _extract_team(items[0])
        away_xi, away_fmt = _extract_team(items[1])
        confirmed = len(home_xi) == 11 and len(away_xi) == 11
        if self.manifest is not None:
            self.manifest.record(
                self.slug,
                fixture_id,
                window_key,
                "done" if confirmed else "partial",
            )
        return LineupSnapshotRecord(
            provider_slug=self.slug,
            fixture_id=fixture_id,
            external_fixture_id=target_id,
            league_code=league_code,
            window_key=window_key,
            confirmed=confirmed,
            home_xi=home_xi,
            away_xi=away_xi,
            home_formation=home_fmt,
            away_formation=away_fmt,
            fetched_at_utc=fetched_iso,
            available_from_utc=fetched_iso,
            raw_status="confirmed" if confirmed else "partial",
        )

    def check_quota(self) -> QuotaStatus:
        return self._last_quota
