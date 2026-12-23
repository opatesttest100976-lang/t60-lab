"""OddsPapi REST API v4 live & historical providers (free-tier safe).

Verified contract notes:
- Base URL: https://api.oddspapi.io, auth query param ``apiKey=...`` (redacted in logs/errors)
- ``GET /v4/account`` and ``GET /v4/historical-odds`` (statusId=2 settled) are 0 quota
- Conservative cooldowns: 0.5s (/v4/odds, /v4/fixture), 1.0s (/v4/account, /v4/fixtures,
  /v4/odds-by-tournaments, reference endpoints), 3.2s (/v4/historical-odds; 304 still waits)
- Honors HTTP 429 ``retryMs`` and ``If-None-Match`` / ``ETag`` conditional requests
- ``GET /v4/tournaments?sportId=10`` resolves unconfirmed ``B1`` dynamically and caches JSON
- ``GET /v4/markets?sportId=10`` resolves O/U 2.5 and Asian Handicap market IDs dynamically
- ``GET /v4/bookmakers`` tracks ``cloneOf`` so white-label clones never inflate diversity
- ``GET /v4/historical-odds`` ticks in ``players["0"]`` arrive NEWEST-FIRST and MUST be
  sorted ascending by ``createdAt``; ``bookmakerChangedAt`` is nullable
- ``pinnacle+30`` carries ``feed_delay_sec=30``; ``betfair-ex`` parses ``exchangeMeta``
"""

from __future__ import annotations

import logging
import math
import os
import re
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import httpx

from t60_lab.contracts import (
    PRIORITY_LEAGUES,
    BookmakerMeta,
    FixtureRecord,
    OddsTickRecord,
    QuotaStatus,
)
from t60_lab.storage import (
    PollManifest,
    QuotaCircuitBreaker,
    QuotaExceededError,
    add_seconds_utc_iso,
    archive_bronze_payload,
    format_utc_iso,
    normalize_and_sort_ticks,
    read_json,
    utc_now,
    write_json_atomic,
)

logger = logging.getLogger(__name__)

ODDSPAPI_BASE_URL = "https://api.oddspapi.io"
SPORT_ID_SOCCER = 10

# Verified tournament IDs (B1 intentionally omitted -> resolved dynamically & cached).
VERIFIED_TOURNAMENT_IDS: dict[str, int] = {
    "SP1": 8,
    "I1": 23,
    "F1": 34,
    "D1": 35,
    "N1": 37,
    "P1": 238,
}

# Known core market IDs on sportId=10.
CORE_MARKET_IDS: dict[str, str] = {
    "101": "1x2",
    "104": "btts",
    "106": "ou_0.5",
}
OUTCOME_1X2_MAP: dict[str, str] = {"101": "H", "102": "D", "103": "A"}
DEFAULT_BOOKMAKER_SLUGS: tuple[str, ...] = (
    "pinnacle+30",
    "betfair-ex",
    "bet365",
    "1xbet",
    "unibet",
    "bwin",
    "williamhill",
    "betway",
)
EXTERNAL_PROVIDER_KEYS: tuple[str, ...] = (
    "betradarId",
    "sofascoreId",
    "flashscoreId",
    "pinnacleId",
    "opticoddsId",
    "mollybetId",
    "betgeniusId",
)

ENDPOINT_COOLDOWNS_SEC: dict[str, float] = {
    "/v4/odds": 0.5,
    "/v4/fixture": 0.5,
    "/v4/account": 1.0,
    "/v4/fixtures": 1.0,
    "/v4/odds-by-tournaments": 1.0,
    "/v4/tournaments": 1.0,
    "/v4/markets": 1.0,
    "/v4/bookmakers": 1.0,
    "/v4/historical-odds": 3.2,
}


def redact_api_key(text: str) -> str:
    """Redact ``apiKey=...`` query values from error/log messages."""
    return re.sub(r"(apiKey=)[^&\s]+", r"\1REDACTED", text, flags=re.IGNORECASE)


def bookmaker_feed_delay_sec(slug: str) -> int:
    """Infer known feed delay in seconds from OddsPapi bookmaker slug."""
    s = slug.strip().lower()
    if s == "pinnacle+30":
        return 30
    match = re.search(r"\+(\d+)$", s)
    if match:
        return int(match.group(1))
    return 0


def chunk_bookmakers(slugs: Sequence[str], batch_size: int = 3) -> list[list[str]]:
    """Split bookmaker slugs into OddsPapi historical-odds CSV batches (max 3)."""
    if batch_size < 1 or batch_size > 3:
        raise ValueError(f"OddsPapi historical-odds supports 1..3 bookmakers, got {batch_size}")
    cleaned = [s.strip() for s in slugs if s and s.strip()]
    return [cleaned[i : i + batch_size] for i in range(0, len(cleaned), batch_size)]


def filter_non_clone_bookmakers(
    slugs: Sequence[str],
    catalog: dict[str, BookmakerMeta],
) -> list[str]:
    """Drop slugs whose ``clone_of`` is non-null so clones never waste batches."""
    kept: list[str] = []
    seen: set[str] = set()
    for slug in slugs:
        key = slug.strip()
        if not key or key in seen:
            continue
        meta = catalog.get(key)
        if meta is not None and meta.clone_of is not None and meta.clone_of.strip():
            continue
        kept.append(key)
        seen.add(key)
    return kept


def _first_not_none(mapping: dict[str, Any], *keys: str) -> Any:
    for key in keys:
        if key in mapping and mapping[key] is not None:
            return mapping[key]
    return None


def _extract_exchange_meta(
    tick: dict[str, Any],
) -> tuple[float | None, float | None, float | None, float | None]:
    meta = tick.get("exchangeMeta")
    if not isinstance(meta, dict):
        return None, None, None, None

    def _top_price_stake(side: Any) -> tuple[float | None, float | None]:
        if isinstance(side, list) and side:
            top = side[0]
            if isinstance(top, dict):
                p = _first_not_none(top, "price", "odds")
                s = _first_not_none(top, "size", "stake", "amount")
                return (
                    float(p) if p is not None else None,
                    float(s) if s is not None else None,
                )
        elif isinstance(side, dict):
            p = _first_not_none(side, "price", "odds")
            s = _first_not_none(side, "size", "stake", "amount")
            return (
                float(p) if p is not None else None,
                float(s) if s is not None else None,
            )
        elif isinstance(side, (int, float)):
            return float(side), None
        return None, None

    back_p, back_s = _top_price_stake(meta.get("availableToBack"))
    lay_p, lay_s = _top_price_stake(meta.get("availableToLay"))
    return back_p, lay_p, back_s, lay_s


def _extract_numeric_line(text: str) -> float | None:
    match = re.search(r"([+-]?\d+(?:\.\d+)?)", text)
    if not match:
        return None
    try:
        return float(match.group(1))
    except ValueError:
        return None


def _parse_market_meta(
    market_id: str,
    market_catalog: dict[str, dict[str, Any]] | None,
) -> tuple[str, float | None]:
    if market_id in CORE_MARKET_IDS:
        key = CORE_MARKET_IDS[market_id]
        line = 0.5 if key == "ou_0.5" else None
        return key, line
    if market_catalog and market_id in market_catalog:
        info = market_catalog[market_id]
        name = str(info.get("marketName") or info.get("name") or "").lower()
        handicap = info.get("handicap")
        line_val: float | None = None
        if handicap is not None:
            try:
                line_val = float(handicap)
            except (TypeError, ValueError):
                line_val = None
        if "asian" in name and "handicap" in name:
            return "ah", line_val if line_val is not None else _extract_numeric_line(name)
        if "over/under" in name or "totals" in name or "total goals" in name:
            eff_line = line_val if line_val is not None else _extract_numeric_line(name)
            if eff_line is not None:
                return f"ou_{eff_line:g}", eff_line
        if "2.5" in name:
            return "ou_2.5", 2.5
        if "both teams" in name or "btts" in name:
            return "btts", None
        if "1x2" in name or "full time result" in name or "match winner" in name:
            return "1x2", None
        return f"market_{market_id}", line_val
    return f"market_{market_id}", None


def _normalize_outcome_key(market_key: str, outcome_id: str, outcome_label: str = "") -> str:
    if market_key == "1x2" and outcome_id in OUTCOME_1X2_MAP:
        return OUTCOME_1X2_MAP[outcome_id]
    lbl = outcome_label.strip().lower()
    if market_key == "1x2":
        if lbl in {"1", "home"}:
            return "H"
        if lbl in {"x", "draw"}:
            return "D"
        if lbl in {"2", "away"}:
            return "A"
    if market_key.startswith("ou_"):
        if "over" in lbl:
            return "O"
        if "under" in lbl:
            return "U"
    if market_key == "btts":
        if lbl in {"yes", "y"}:
            return "Y"
        if lbl in {"no", "n"}:
            return "N"
    if market_key == "ah":
        if lbl in {"1", "home"} or lbl.startswith(("home ", "1 ", "1(")):
            return "H"
        if lbl in {"2", "away"} or lbl.startswith(("away ", "2 ", "2(")):
            return "A"
    return outcome_id


def parse_oddspapi_account(payload: dict[str, Any], provider_slug: str = "oddspapi") -> QuotaStatus:
    """Parse ``GET /v4/account`` payload into ``QuotaStatus``."""
    subs = payload.get("subscriptions") or []
    selected: dict[str, Any] | None = None
    for sub in subs:
        if not isinstance(sub, dict):
            continue
        sport_ids = sub.get("sport_ids") or []
        if sub.get("is_active", True) and (not sport_ids or SPORT_ID_SOCCER in sport_ids):
            selected = sub
            break
    if selected is None and subs and isinstance(subs[0], dict):
        selected = subs[0]

    if selected is None:
        return QuotaStatus(
            provider_slug=provider_slug,
            limit=0,
            used=0,
            remaining=0,
            period="monthly",
            is_active=False,
            raw_meta={"raw": payload},
        )
    limit = int(selected.get("request_limit", 0) or 0)
    used = int(selected.get("request_count", 0) or 0)
    remaining = limit - used
    return QuotaStatus(
        provider_slug=provider_slug,
        limit=limit,
        used=used,
        remaining=remaining,
        period="monthly",
        is_active=bool(selected.get("is_active", True)),
        raw_meta={
            "bookmakers": selected.get("bookmakers"),
            "sport_ids": selected.get("sport_ids"),
            "websocket_access": selected.get("websocket_access"),
        },
    )


def parse_oddspapi_bookmakers(payload: Any) -> dict[str, BookmakerMeta]:
    """Parse ``GET /v4/bookmakers`` list into slug -> ``BookmakerMeta`` dict."""
    items = payload.get("bookmakers", payload) if isinstance(payload, dict) else payload
    catalog: dict[str, BookmakerMeta] = {}
    if not isinstance(items, list):
        return catalog
    for item in items:
        if not isinstance(item, dict):
            continue
        slug = str(item.get("slug") or "").strip()
        if not slug:
            continue
        clone_raw = item.get("cloneOf")
        clone_str = str(clone_raw).strip() if clone_raw is not None else ""
        clone_of = clone_str or None
        catalog[slug] = BookmakerMeta(
            slug=slug,
            name=str(item.get("bookmakerName") or slug),
            live_odds=bool(item.get("liveOdds", False)),
            clone_of=clone_of,
            is_active=bool(item.get("isActive", True)),
        )
    return catalog


def parse_oddspapi_fixtures(
    payload: Any,
    *,
    league_code: str,
    tournament_id: int | None,
    provider_slug: str,
) -> list[FixtureRecord]:
    items = payload.get("fixtures", payload) if isinstance(payload, dict) else payload
    if not isinstance(items, list):
        return []
    now_iso = format_utc_iso(utc_now())
    fixtures: list[FixtureRecord] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        fid = str(item.get("fixtureId") or item.get("id") or "").strip()
        if not fid:
            continue
        ko = str(item.get("startTime") or item.get("kickoffUtc") or "")
        home = str(item.get("participant1Name") or item.get("homeTeam") or "")
        away = str(item.get("participant2Name") or item.get("awayTeam") or "")
        ext_raw = item.get("externalProviders") or {}
        ext_clean: dict[str, str] = {}
        if isinstance(ext_raw, dict):
            for k in EXTERNAL_PROVIDER_KEYS:
                if ext_raw.get(k) is not None:
                    ext_clean[k] = str(ext_raw[k])
            for k, v in ext_raw.items():
                if k not in ext_clean and v is not None:
                    ext_clean[str(k)] = str(v)
        fixtures.append(
            FixtureRecord(
                fixture_id=fid,
                provider_slug=provider_slug,
                league_code=league_code,
                kickoff_utc=ko or now_iso,
                home_team=home,
                away_team=away,
                status_id=int(item["statusId"]) if item.get("statusId") is not None else None,
                tournament_id=tournament_id,
                season=str(item.get("seasonId") or item.get("season") or "") or None,
                external_providers=ext_clean,
                ingested_at_utc=now_iso,
            )
        )
    return fixtures


def parse_oddspapi_historical_odds(
    payload: dict[str, Any],
    *,
    fixture_id: str,
    league_code: str,
    provider_slug: str,
    bookmaker_catalog: dict[str, BookmakerMeta] | None = None,
    market_catalog: dict[str, dict[str, Any]] | None = None,
    source_endpoint: str = "/v4/historical-odds",
) -> list[OddsTickRecord]:
    """Normalize OddsPapi ``GET /v4/historical-odds`` payload into ascending-sorted ticks."""
    now_iso = format_utc_iso(utc_now())
    catalog = bookmaker_catalog or {}
    book_odds = payload.get("bookmakerOdds")
    if not isinstance(book_odds, dict):
        return []

    ticks: list[OddsTickRecord] = []
    for book_slug, book_blob in book_odds.items():
        if not isinstance(book_blob, dict):
            continue
        meta = catalog.get(book_slug)
        book_name = meta.name if meta is not None else book_slug
        clone_of = meta.clone_of if meta is not None else None
        book_active = bool(book_blob.get("bookmakerIsActive", meta.is_active if meta else True))
        delay_sec = bookmaker_feed_delay_sec(book_slug)
        markets = book_blob.get("markets") or {}
        if not isinstance(markets, dict):
            continue

        for market_id, market_blob in markets.items():
            if not isinstance(market_blob, dict):
                continue
            m_key, m_line = _parse_market_meta(str(market_id), market_catalog)
            outcomes = market_blob.get("outcomes") or {}
            if not isinstance(outcomes, dict):
                continue

            for outcome_id, outcome_blob in outcomes.items():
                if not isinstance(outcome_blob, dict):
                    continue
                out_label = str(outcome_blob.get("outcomeName") or "")
                out_key = _normalize_outcome_key(m_key, str(outcome_id), out_label)
                players = outcome_blob.get("players")
                raw_entries = players.get("0") if isinstance(players, dict) else None
                if isinstance(raw_entries, dict):
                    entries_list = [raw_entries]
                elif isinstance(raw_entries, list):
                    entries_list = [e for e in raw_entries if isinstance(e, dict)]
                elif outcome_blob.get("price") is not None and outcome_blob.get("createdAt"):
                    # Support flatter live /v4/odds outcome shapes without players["0"] nesting.
                    entries_list = [outcome_blob]
                else:
                    continue

                for entry in entries_list:
                    price = entry.get("price")
                    created_at = entry.get("createdAt")
                    if price is None or not created_at:
                        continue
                    try:
                        decimal_odds = float(price)
                    except (TypeError, ValueError):
                        continue
                    if not math.isfinite(decimal_odds) or decimal_odds <= 1.0:
                        continue
                    created_iso = format_utc_iso(str(created_at))
                    avail_iso = add_seconds_utc_iso(created_iso, delay_sec)
                    changed_raw = entry.get("bookmakerChangedAt")
                    changed_iso = format_utc_iso(str(changed_raw)) if changed_raw else None
                    is_active = bool(entry.get("active", True))
                    is_suspended = bool(entry.get("suspended", not is_active))
                    back_p, lay_p, back_s, lay_s = _extract_exchange_meta(entry)
                    ticks.append(
                        OddsTickRecord(
                            provider_slug=provider_slug,
                            fixture_id=fixture_id,
                            league_code=league_code,
                            market_id=str(market_id),
                            market_key=m_key,
                            line=m_line,
                            outcome_key=out_key,
                            bookmaker_slug=book_slug,
                            bookmaker_name=book_name,
                            clone_of=clone_of,
                            bookmaker_is_active=book_active,
                            decimal_odds=decimal_odds,
                            created_at_utc=created_iso,
                            available_from_utc=avail_iso,
                            bookmaker_changed_at_utc=changed_iso,
                            is_active=is_active,
                            is_suspended=is_suspended,
                            feed_delay_sec=delay_sec,
                            available_to_back=back_p,
                            available_to_lay=lay_p,
                            stake_back=back_s,
                            stake_lay=lay_s,
                            source_endpoint=source_endpoint,
                            ingested_at_utc=now_iso,
                        )
                    )
    # CRITICAL: API returns newest-first -> sort explicitly ascending before returning!
    return normalize_and_sort_ticks(ticks)


class _OddsPapiSession:
    """Shared rate-limited, ETag-aware, circuit-breaker-protected OddsPapi v4 client."""

    def __init__(
        self,
        api_key: str | None = None,
        *,
        base_url: str = ODDSPAPI_BASE_URL,
        client: httpx.Client | None = None,
        data_dir: Path | None = None,
        quota_stop_pct: float = 0.85,
        sleep_fn: Callable[[float], None] = time.sleep,
        clock_fn: Callable[[], float] = time.monotonic,
        timeout: float = 25.0,
        max_retries_429: int = 2,
    ) -> None:
        self._api_key = (api_key or os.environ.get("ODDSPAPI_API_KEY", "")).strip()
        self.base_url = base_url.rstrip("/")
        self._client = client
        self.data_dir = Path(data_dir) if data_dir is not None else None
        self.breaker = QuotaCircuitBreaker(stop_pct=quota_stop_pct)
        self._sleep = sleep_fn
        self._clock = clock_fn
        self._timeout = timeout
        self._max_retries_429 = max_retries_429
        self._last_call_by_endpoint: dict[str, float] = {}
        self.manifest = (
            PollManifest.for_provider(self.data_dir, "oddspapi")
            if self.data_dir is not None
            else None
        )
        self._bookmakers_cache: dict[str, BookmakerMeta] | None = None
        self._tournaments_cache: list[dict[str, Any]] | None = None
        self._markets_cache: dict[str, dict[str, Any]] | None = None

    def _ref_path(self, name: str) -> Path | None:
        if self.data_dir is None:
            return None
        return self.data_dir / "reference" / f"oddspapi_{name}.json"

    def _wait_endpoint_cooldown(self, endpoint: str) -> None:
        cooldown = ENDPOINT_COOLDOWNS_SEC.get(endpoint, 1.0)
        now = self._clock()
        last = self._last_call_by_endpoint.get(endpoint)
        if last is not None:
            elapsed = now - last
            if elapsed < cooldown:
                self._sleep(cooldown - elapsed)
        self._last_call_by_endpoint[endpoint] = self._clock()

    def request_json(
        self,
        endpoint: str,
        params: dict[str, Any] | None = None,
        *,
        etag: str | None = None,
        zero_quota: bool = False,
        archive_name: str | None = None,
    ) -> tuple[Any | None, int, str | None]:
        """Perform a rate-limited OddsPapi v4 GET request.

        Returns ``(payload_or_none_on_304, http_status, response_etag)``.
        """
        if not self._api_key:
            raise RuntimeError("ODDSPAPI_API_KEY is not configured")

        if not zero_quota and endpoint != "/v4/account":
            quota = self.check_quota()
            self.breaker.check(quota, cost=1)

        query = dict(params or {})
        query["apiKey"] = self._api_key
        headers: dict[str, str] = {}
        if etag:
            headers["If-None-Match"] = etag
        url = f"{self.base_url}{endpoint}"

        for attempt in range(self._max_retries_429 + 1):
            self._wait_endpoint_cooldown(endpoint)
            try:
                if self._client is not None:
                    resp = self._client.get(
                        url, params=query, headers=headers, timeout=self._timeout
                    )
                else:
                    with httpx.Client(timeout=self._timeout) as temp_client:
                        resp = temp_client.get(url, params=query, headers=headers)
            except httpx.HTTPError as exc:
                raise RuntimeError(redact_api_key(str(exc))) from None

            resp_etag = resp.headers.get("etag") or resp.headers.get("ETag")
            if resp.status_code == 304:
                return None, 304, resp_etag or etag

            if resp.status_code == 429:
                body: dict[str, Any] = {}
                try:
                    raw_body = resp.json()
                    if isinstance(raw_body, dict):
                        body = raw_body
                except ValueError:
                    body = {}
                err_code = str(body.get("code") or body.get("error") or "")
                if "REQUEST_LIMIT_EXCEEDED" in err_code.upper():
                    raise QuotaExceededError(redact_api_key(f"OddsPapi 429 {err_code}"))
                retry_ms = body.get("retryMs")
                if retry_ms is not None and attempt < self._max_retries_429:
                    try:
                        wait_sec = max(float(retry_ms) / 1000.0, 0.1)
                    except (TypeError, ValueError):
                        wait_sec = None
                    if wait_sec is not None:
                        self._sleep(wait_sec)
                        continue
                retry_after = resp.headers.get("retry-after")
                if retry_after and attempt < self._max_retries_429:
                    try:
                        self._sleep(max(float(retry_after), 0.1))
                        continue
                    except ValueError:
                        pass
                raise QuotaExceededError(redact_api_key(f"OddsPapi 429 rate limited on {endpoint}"))

            if resp.status_code >= 400:
                msg = redact_api_key(f"OddsPapi HTTP {resp.status_code} on {endpoint}")
                raise RuntimeError(msg)

            payload = resp.json()
            if self.data_dir is not None:
                safe_params = {k: v for k, v in query.items() if k != "apiKey"}
                archive_bronze_payload(
                    self.data_dir,
                    "oddspapi",
                    archive_name or endpoint.lstrip("/").replace("/", "_"),
                    payload,
                    metadata={"params": safe_params, "http_status": resp.status_code},
                )
            return payload, resp.status_code, resp_etag

        raise QuotaExceededError(f"OddsPapi retries exhausted on {endpoint}")

    def check_quota(self, provider_slug: str = "oddspapi") -> QuotaStatus:
        payload, _, _ = self.request_json("/v4/account", zero_quota=True)
        status = parse_oddspapi_account(
            payload if isinstance(payload, dict) else {},
            provider_slug=provider_slug,
        )
        if self.data_dir is not None:
            write_json_atomic(
                {
                    "provider_slug": status.provider_slug,
                    "limit": status.limit,
                    "used": status.used,
                    "remaining": status.remaining,
                    "is_active": status.is_active,
                    "checked_at_utc": format_utc_iso(utc_now()),
                    "raw_meta": status.raw_meta,
                },
                self.data_dir / "reference" / "oddspapi_account.json",
            )
        return status

    def load_bookmakers(self, *, refresh: bool = False) -> dict[str, BookmakerMeta]:
        if self._bookmakers_cache is not None and not refresh:
            return self._bookmakers_cache
        ref = self._ref_path("bookmakers")
        if ref is not None and ref.exists() and not refresh:
            self._bookmakers_cache = parse_oddspapi_bookmakers(read_json(ref))
            return self._bookmakers_cache
        payload, _, _ = self.request_json("/v4/bookmakers")
        if ref is not None and payload is not None:
            write_json_atomic(payload, ref)
        self._bookmakers_cache = parse_oddspapi_bookmakers(payload)
        return self._bookmakers_cache

    def load_tournaments(self, *, refresh: bool = False) -> list[dict[str, Any]]:
        if self._tournaments_cache is not None and not refresh:
            return self._tournaments_cache
        ref = self._ref_path("tournaments")
        if ref is not None and ref.exists() and not refresh:
            raw = read_json(ref)
            items = raw.get("tournaments", raw) if isinstance(raw, dict) else raw
            self._tournaments_cache = items if isinstance(items, list) else []
            return self._tournaments_cache
        payload, _, _ = self.request_json("/v4/tournaments", {"sportId": SPORT_ID_SOCCER})
        if ref is not None and payload is not None:
            write_json_atomic(payload, ref)
        items = payload.get("tournaments", payload) if isinstance(payload, dict) else payload
        self._tournaments_cache = items if isinstance(items, list) else []
        return self._tournaments_cache

    def resolve_tournament_id(self, league_code: str, *, refresh: bool = False) -> int | None:
        if league_code in VERIFIED_TOURNAMENT_IDS and not refresh:
            return VERIFIED_TOURNAMENT_IDS[league_code]
        tournaments = self.load_tournaments(refresh=refresh)
        search_terms = {
            "B1": ("jupiler pro league", "pro league", "first division a"),
            "SP1": ("laliga", "la liga"),
            "I1": ("serie a",),
            "F1": ("ligue 1",),
            "D1": ("bundesliga",),
            "N1": ("eredivisie",),
            "P1": ("primeira liga", "liga portugal"),
        }.get(league_code, (league_code.lower(),))
        excluded_tokens = (
            "challenger",
            "women",
            "frauen",
            "feminin",
            "youth",
            "reserve",
            "u19",
            "u21",
            "u23",
            "2. ",
            "division b",
        )
        exact_match: int | None = None
        substring_match: int | None = None
        for item in tournaments:
            if not isinstance(item, dict):
                continue
            name = str(item.get("tournamentName") or item.get("name") or "").strip().lower()
            category = str(item.get("categoryName") or item.get("country") or "").strip().lower()
            if any(tok in name for tok in excluded_tokens):
                continue
            if league_code == "B1" and "belgium" not in category and "belgian" not in name:
                continue
            tid = item.get("tournamentId") or item.get("id")
            if tid is None:
                continue
            if name in search_terms:
                exact_match = int(tid)
                break
            if substring_match is None and any(term in name for term in search_terms):
                substring_match = int(tid)
        if exact_match is not None:
            return exact_match
        if substring_match is not None:
            return substring_match
        return VERIFIED_TOURNAMENT_IDS.get(league_code)

    def load_markets(self, *, refresh: bool = False) -> dict[str, dict[str, Any]]:
        if self._markets_cache is not None and not refresh:
            return self._markets_cache
        ref = self._ref_path("markets")
        raw: Any
        if ref is not None and ref.exists() and not refresh:
            raw = read_json(ref)
        else:
            raw, _, _ = self.request_json("/v4/markets", {"sportId": SPORT_ID_SOCCER})
            if ref is not None and raw is not None:
                write_json_atomic(raw, ref)
        items = raw.get("markets", raw) if isinstance(raw, dict) else raw
        parsed: dict[str, dict[str, Any]] = {}
        if isinstance(items, list):
            for item in items:
                if isinstance(item, dict) and item.get("marketId") is not None:
                    parsed[str(item["marketId"])] = item
        self._markets_cache = parsed
        return parsed


class OddsPapiHistoricalProvider:
    """Zero-quota settled historical odds provider for OddsPapi v4."""

    slug: str = "oddspapi_historical"

    def __init__(
        self,
        api_key: str | None = None,
        *,
        session: _OddsPapiSession | None = None,
        client: httpx.Client | None = None,
        data_dir: Path | None = None,
        quota_stop_pct: float = 0.85,
        sleep_fn: Callable[[float], None] = time.sleep,
        clock_fn: Callable[[], float] = time.monotonic,
        dedupe_clones: bool = True,
    ) -> None:
        self.session = session or _OddsPapiSession(
            api_key=api_key,
            client=client,
            data_dir=data_dir,
            quota_stop_pct=quota_stop_pct,
            sleep_fn=sleep_fn,
            clock_fn=clock_fn,
        )
        self.dedupe_clones = dedupe_clones

    def fetch_fixtures(
        self,
        leagues: Sequence[str] = PRIORITY_LEAGUES,
        *,
        status_id: int | None = 2,
        **kwargs: Any,
    ) -> list[FixtureRecord]:
        fixtures: list[FixtureRecord] = []
        for lg in leagues:
            tid = self.session.resolve_tournament_id(lg)
            if tid is None:
                logger.warning("Could not resolve OddsPapi tournamentId for %s", lg)
                continue
            params: dict[str, Any] = {"tournamentId": tid}
            if status_id is not None:
                params["statusId"] = status_id
            payload, _, _ = self.session.request_json("/v4/fixtures", params)
            fixtures.extend(
                parse_oddspapi_fixtures(
                    payload,
                    league_code=lg,
                    tournament_id=tid,
                    provider_slug=self.slug,
                )
            )
        return fixtures

    def fetch_odds(
        self,
        fixture_id: str,
        bookmakers: Sequence[str] | None = None,
        *,
        league_code: str = "",
        window_key: str = "settled",
        **kwargs: Any,
    ) -> list[OddsTickRecord]:
        catalog = self.session.load_bookmakers()
        markets = self.session.load_markets()
        selected_books = list(bookmakers or DEFAULT_BOOKMAKER_SLUGS)
        if self.dedupe_clones:
            selected_books = filter_non_clone_bookmakers(selected_books, catalog)

        all_ticks: list[OddsTickRecord] = []
        for idx, batch in enumerate(chunk_bookmakers(selected_books, batch_size=3)):
            batch_key = f"{window_key}_b{idx}"
            etag = (
                self.session.manifest.get_etag("oddspapi", fixture_id, batch_key)
                if self.session.manifest is not None
                else None
            )
            payload, http_status, resp_etag = self.session.request_json(
                "/v4/historical-odds",
                {"fixtureId": fixture_id, "bookmakers": ",".join(batch)},
                etag=etag,
                zero_quota=True,
                archive_name="v4_historical_odds",
            )
            if self.session.manifest is not None:
                self.session.manifest.record(
                    "oddspapi",
                    fixture_id,
                    batch_key,
                    "not_modified" if http_status == 304 else "settled",
                    etag=resp_etag,
                    http_status=http_status,
                )
            if http_status == 304 or not isinstance(payload, dict):
                continue
            all_ticks.extend(
                parse_oddspapi_historical_odds(
                    payload,
                    fixture_id=fixture_id,
                    league_code=league_code,
                    provider_slug=self.slug,
                    bookmaker_catalog=catalog,
                    market_catalog=markets,
                )
            )
        return normalize_and_sort_ticks(all_ticks)

    def check_quota(self) -> QuotaStatus:
        return self.session.check_quota(provider_slug=self.slug)


class OddsPapiLiveProvider:
    """Quota-bearing live OddsPapi v4 provider (for 1-league live parity probes)."""

    slug: str = "oddspapi_live"

    def __init__(
        self,
        api_key: str | None = None,
        *,
        session: _OddsPapiSession | None = None,
        client: httpx.Client | None = None,
        data_dir: Path | None = None,
        quota_stop_pct: float = 0.85,
        sleep_fn: Callable[[float], None] = time.sleep,
        clock_fn: Callable[[], float] = time.monotonic,
        dedupe_clones: bool = True,
    ) -> None:
        self.session = session or _OddsPapiSession(
            api_key=api_key,
            client=client,
            data_dir=data_dir,
            quota_stop_pct=quota_stop_pct,
            sleep_fn=sleep_fn,
            clock_fn=clock_fn,
        )
        self.dedupe_clones = dedupe_clones

    def fetch_fixtures(
        self,
        leagues: Sequence[str] = PRIORITY_LEAGUES,
        **kwargs: Any,
    ) -> list[FixtureRecord]:
        fixtures: list[FixtureRecord] = []
        for lg in leagues:
            tid = self.session.resolve_tournament_id(lg)
            if tid is None:
                continue
            payload, _, _ = self.session.request_json("/v4/fixtures", {"tournamentId": tid})
            fixtures.extend(
                parse_oddspapi_fixtures(
                    payload,
                    league_code=lg,
                    tournament_id=tid,
                    provider_slug=self.slug,
                )
            )
        return fixtures

    def fetch_odds(
        self,
        fixture_id: str,
        bookmakers: Sequence[str] | None = None,
        *,
        league_code: str = "",
        **kwargs: Any,
    ) -> list[OddsTickRecord]:
        catalog = self.session.load_bookmakers()
        markets = self.session.load_markets()
        selected = list(bookmakers or DEFAULT_BOOKMAKER_SLUGS)
        if self.dedupe_clones:
            selected = filter_non_clone_bookmakers(selected, catalog)
        params: dict[str, Any] = {"fixtureId": fixture_id}
        if selected:
            params["bookmakers"] = ",".join(selected)
        payload, _, _ = self.session.request_json("/v4/odds", params, archive_name="v4_odds")
        if not isinstance(payload, dict):
            return []
        return parse_oddspapi_historical_odds(
            payload,
            fixture_id=fixture_id,
            league_code=league_code,
            provider_slug=self.slug,
            bookmaker_catalog=catalog,
            market_catalog=markets,
            source_endpoint="/v4/odds",
        )

    def check_quota(self) -> QuotaStatus:
        return self.session.check_quota(provider_slug=self.slug)
