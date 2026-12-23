"""Deterministic mock odds & lineup providers for offline CI and dry-run testing.

Intentionally emits:
- ``pinnacle+30`` with ``feed_delay_sec=30`` (tests delayed sharp availability lag)
- ``betfair-ex`` with ``available_to_back`` / ``available_to_lay`` exchange metadata
- ``22bet`` with ``clone_of="1xbet"`` (tests white-label cloneOf deduplication)
- A palpable typo quote (``22.0`` on a ~1.75 favorite, tests ``1.25x`` guard)
- A later suspended quote (tests suspended-market masking without resurrecting old quotes)
- A future post-``T-60m`` quote (tests zero look-ahead filtering)
- Historical ticks emitted NEWEST-FIRST (descending ``created_at_utc``) to prove sorting
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from t60_lab.contracts import (
    PRIORITY_LEAGUES,
    FixtureRecord,
    LineupSnapshotRecord,
    OddsTickRecord,
    QuotaStatus,
)
from t60_lab.storage import add_seconds_utc_iso

MOCK_DEFAULT_DECISION_UTC = "2026-10-18T14:00:00.000000Z"
MOCK_KICKOFF_UTC = "2026-10-18T15:00:00.000000Z"


class MockOddsProvider:
    """Deterministic multi-book, multi-league mock odds provider."""

    slug: str = "mock"

    def __init__(self, *, quota_used: int = 10, quota_limit: int = 250) -> None:
        self._quota_used = quota_used
        self._quota_limit = quota_limit

    def fetch_fixtures(
        self,
        leagues: Sequence[str] = PRIORITY_LEAGUES,
        **kwargs: Any,
    ) -> list[FixtureRecord]:
        catalog: list[tuple[str, str, str, str, str, int, dict[str, str]]] = [
            (
                "mock_sp1_001",
                "SP1",
                "2026-10-18T15:00:00Z",
                "Real Madrid",
                "Sevilla",
                8,
                {"betradarId": "500101", "sofascoreId": "900101", "pinnacleId": "1101"},
            ),
            (
                "mock_f1_001",
                "F1",
                "2026-10-18T15:00:00Z",
                "Paris SG",
                "Lyon",
                34,
                {"betradarId": "500102", "sofascoreId": "900102", "pinnacleId": "1102"},
            ),
            (
                "mock_b1_001",
                "B1",
                "2026-10-18T15:00:00Z",
                "Club Brugge",
                "Anderlecht",
                999,
                {"betradarId": "500103", "sofascoreId": "900103", "pinnacleId": "1103"},
            ),
            (
                "mock_d1_001",
                "D1",
                "2026-10-18T15:00:00Z",
                "Bayern Munich",
                "Stuttgart",
                35,
                {"betradarId": "500104", "sofascoreId": "900104", "pinnacleId": "1104"},
            ),
            (
                "mock_i1_001",
                "I1",
                "2026-10-18T15:00:00Z",
                "Inter",
                "Roma",
                23,
                {"betradarId": "500105", "sofascoreId": "900105", "pinnacleId": "1105"},
            ),
            (
                "mock_n1_001",
                "N1",
                "2026-10-18T15:00:00Z",
                "Ajax",
                "PSV Eindhoven",
                37,
                {"betradarId": "500106", "sofascoreId": "900106", "pinnacleId": "1106"},
            ),
            (
                "mock_p1_001",
                "P1",
                "2026-10-18T15:00:00Z",
                "Benfica",
                "Sp Lisbon",
                238,
                {"betradarId": "500107", "sofascoreId": "900107", "pinnacleId": "1107"},
            ),
        ]
        wanted = set(leagues)
        return [
            FixtureRecord(
                fixture_id=fid,
                provider_slug=self.slug,
                league_code=lg,
                kickoff_utc=ko,
                home_team=home,
                away_team=away,
                status_id=2,
                tournament_id=tid,
                season="2026",
                external_providers=ext,
                ingested_at_utc="2026-10-18T12:00:00Z",
            )
            for fid, lg, ko, home, away, tid, ext in catalog
            if lg in wanted
        ]

    def _mk_tick(
        self,
        *,
        fixture_id: str,
        league_code: str,
        market_id: str,
        market_key: str,
        line: float | None,
        outcome_key: str,
        book_slug: str,
        book_name: str,
        clone_of: str | None,
        odds: float,
        created_at: str,
        is_active: bool = True,
        is_suspended: bool = False,
        feed_delay_sec: int = 0,
        back: float | None = None,
        lay: float | None = None,
        stake_back: float | None = None,
        stake_lay: float | None = None,
    ) -> OddsTickRecord:
        return OddsTickRecord(
            provider_slug=self.slug,
            fixture_id=fixture_id,
            league_code=league_code,
            market_id=market_id,
            market_key=market_key,
            line=line,
            outcome_key=outcome_key,
            bookmaker_slug=book_slug,
            bookmaker_name=book_name,
            clone_of=clone_of,
            bookmaker_is_active=True,
            decimal_odds=odds,
            created_at_utc=created_at,
            available_from_utc=add_seconds_utc_iso(created_at, feed_delay_sec),
            bookmaker_changed_at_utc=None,
            is_active=is_active,
            is_suspended=is_suspended,
            feed_delay_sec=feed_delay_sec,
            available_to_back=back,
            available_to_lay=lay,
            stake_back=stake_back,
            stake_lay=stake_lay,
            source_endpoint="/mock/historical-odds",
            ingested_at_utc="2026-10-18T14:05:00Z",
        )

    def fetch_odds(
        self,
        fixture_id: str,
        bookmakers: Sequence[str] | None = None,
        **kwargs: Any,
    ) -> list[OddsTickRecord]:
        league_map = {
            "mock_sp1_001": "SP1",
            "mock_f1_001": "F1",
            "mock_b1_001": "B1",
            "mock_d1_001": "D1",
            "mock_i1_001": "I1",
            "mock_n1_001": "N1",
            "mock_p1_001": "P1",
        }
        league = league_map.get(fixture_id, "SP1")
        t_early = "2026-10-18T13:15:00Z"
        t_mid = "2026-10-18T13:45:00Z"
        t_pin_lag = "2026-10-18T13:59:45Z"  # +30s -> 14:00:15Z (AFTER T-60m cutoff!)
        t_future = "2026-10-18T14:30:00Z"  # AFTER T-60m cutoff!

        ticks: list[OddsTickRecord] = []

        # Sharp reference: pinnacle+30 (feed_delay_sec=30)
        for out_k, o_mid, o_late in (
            ("H", 1.78, 1.55),
            ("D", 3.85, 4.10),
            ("A", 4.60, 5.20),
        ):
            ticks.append(
                self._mk_tick(
                    fixture_id=fixture_id,
                    league_code=league,
                    market_id="101",
                    market_key="1x2",
                    line=None,
                    outcome_key=out_k,
                    book_slug="pinnacle+30",
                    book_name="Pinnacle (30s delayed)",
                    clone_of=None,
                    odds=o_mid,
                    created_at=t_mid,
                    feed_delay_sec=30,
                )
            )
            # Delayed sharp tick created BEFORE 14:00:00Z, but available AFTER 14:00:00Z!
            ticks.append(
                self._mk_tick(
                    fixture_id=fixture_id,
                    league_code=league,
                    market_id="101",
                    market_key="1x2",
                    line=None,
                    outcome_key=out_k,
                    book_slug="pinnacle+30",
                    book_name="Pinnacle (30s delayed)",
                    clone_of=None,
                    odds=o_late,
                    created_at=t_pin_lag,
                    feed_delay_sec=30,
                )
            )

        # Exchange book with back/lay depth
        for out_k, o_back, o_lay in (
            ("H", 1.88, 1.90),
            ("D", 3.90, 3.95),
            ("A", 4.65, 4.80),
        ):
            ticks.append(
                self._mk_tick(
                    fixture_id=fixture_id,
                    league_code=league,
                    market_id="101",
                    market_key="1x2",
                    line=None,
                    outcome_key=out_k,
                    book_slug="betfair-ex",
                    book_name="Betfair Exchange",
                    clone_of=None,
                    odds=o_back,
                    created_at=t_mid,
                    back=o_back,
                    lay=o_lay,
                    stake_back=450.0,
                    stake_lay=320.0,
                )
            )

        # Standard independent soft books (bet365 slightly better than pinnacle+30 on H)
        ticks.append(
            self._mk_tick(
                fixture_id=fixture_id,
                league_code=league,
                market_id="101",
                market_key="1x2",
                line=None,
                outcome_key="H",
                book_slug="bet365",
                book_name="Bet365",
                clone_of=None,
                odds=1.92,
                created_at=t_mid,
            )
        )
        ticks.append(
            self._mk_tick(
                fixture_id=fixture_id,
                league_code=league,
                market_id="101",
                market_key="1x2",
                line=None,
                outcome_key="H",
                book_slug="1xbet",
                book_name="1xBet",
                clone_of=None,
                odds=1.84,
                created_at=t_mid,
            )
        )
        # White-label clone of 1xbet (must be dropped when dedupe_clones=True!)
        ticks.append(
            self._mk_tick(
                fixture_id=fixture_id,
                league_code=league,
                market_id="101",
                market_key="1x2",
                line=None,
                outcome_key="H",
                book_slug="22bet",
                book_name="22Bet",
                clone_of="1xbet",
                odds=1.95,
                created_at=t_mid,
            )
        )

        # Palpable error typo on unibet (22.0 vs pinnacle 1.78 -> ratio 12.36x > 1.25x!)
        ticks.append(
            self._mk_tick(
                fixture_id=fixture_id,
                league_code=league,
                market_id="101",
                market_key="1x2",
                line=None,
                outcome_key="H",
                book_slug="unibet",
                book_name="Unibet",
                clone_of=None,
                odds=22.0,
                created_at=t_mid,
            )
        )

        # Suspended market test on bwin: active at t_early, suspended at t_mid!
        ticks.append(
            self._mk_tick(
                fixture_id=fixture_id,
                league_code=league,
                market_id="101",
                market_key="1x2",
                line=None,
                outcome_key="H",
                book_slug="bwin",
                book_name="Bwin",
                clone_of=None,
                odds=2.05,
                created_at=t_early,
                is_active=True,
                is_suspended=False,
            )
        )
        ticks.append(
            self._mk_tick(
                fixture_id=fixture_id,
                league_code=league,
                market_id="101",
                market_key="1x2",
                line=None,
                outcome_key="H",
                book_slug="bwin",
                book_name="Bwin",
                clone_of=None,
                odds=2.05,
                created_at=t_mid,
                is_active=False,
                is_suspended=True,
            )
        )

        # Future post-cutoff tick (must never leak into T-60m decision)
        ticks.append(
            self._mk_tick(
                fixture_id=fixture_id,
                league_code=league,
                market_id="101",
                market_key="1x2",
                line=None,
                outcome_key="H",
                book_slug="bet365",
                book_name="Bet365",
                clone_of=None,
                odds=2.15,
                created_at=t_future,
            )
        )

        # O/U 2.5 market for B1d strategy coverage
        for out_k, pin_o, b365_o in (("O", 1.92, 2.02), ("U", 1.94, 1.90)):
            ticks.append(
                self._mk_tick(
                    fixture_id=fixture_id,
                    league_code=league,
                    market_id="108",
                    market_key="ou_2.5",
                    line=2.5,
                    outcome_key=out_k,
                    book_slug="pinnacle+30",
                    book_name="Pinnacle (30s delayed)",
                    clone_of=None,
                    odds=pin_o,
                    created_at=t_mid,
                    feed_delay_sec=30,
                )
            )
            ticks.append(
                self._mk_tick(
                    fixture_id=fixture_id,
                    league_code=league,
                    market_id="108",
                    market_key="ou_2.5",
                    line=2.5,
                    outcome_key=out_k,
                    book_slug="bet365",
                    book_name="Bet365",
                    clone_of=None,
                    odds=b365_o,
                    created_at=t_mid,
                )
            )

        # Asian Handicap -0.5 for B1c strategy coverage
        for out_k, pin_o, b365_o in (("H", 1.85, 1.96), ("A", 2.02, 1.95)):
            ticks.append(
                self._mk_tick(
                    fixture_id=fixture_id,
                    league_code=league,
                    market_id="201",
                    market_key="ah",
                    line=-0.5,
                    outcome_key=out_k,
                    book_slug="pinnacle+30",
                    book_name="Pinnacle (30s delayed)",
                    clone_of=None,
                    odds=pin_o,
                    created_at=t_mid,
                    feed_delay_sec=30,
                )
            )
            ticks.append(
                self._mk_tick(
                    fixture_id=fixture_id,
                    league_code=league,
                    market_id="201",
                    market_key="ah",
                    line=-0.5,
                    outcome_key=out_k,
                    book_slug="bet365",
                    book_name="Bet365",
                    clone_of=None,
                    odds=b365_o,
                    created_at=t_mid,
                )
            )

        if bookmakers is not None:
            allowed = set(bookmakers)
            ticks = [t for t in ticks if t.bookmaker_slug in allowed]

        # Deliberately return DESCENDING by created_at_utc (mimics OddsPapi historical order)
        return sorted(ticks, key=lambda t: t.created_at_utc, reverse=True)

    def check_quota(self) -> QuotaStatus:
        return QuotaStatus(
            provider_slug=self.slug,
            limit=self._quota_limit,
            used=self._quota_used,
            remaining=self._quota_limit - self._quota_used,
            period="monthly",
            is_active=True,
            raw_meta={"mode": "mock"},
        )

    @staticmethod
    def mock_outcomes() -> dict[str, dict[str, Any]]:
        """Deterministic final scores for offline A/B settlement smoke tests."""
        return {
            "mock_sp1_001": {"fthg": 2, "ftag": 0, "ftr": "H"},
            "mock_f1_001": {"fthg": 3, "ftag": 1, "ftr": "H"},
            "mock_b1_001": {"fthg": 1, "ftag": 1, "ftr": "D"},
            "mock_d1_001": {"fthg": 4, "ftag": 1, "ftr": "H"},
            "mock_i1_001": {"fthg": 1, "ftag": 0, "ftr": "H"},
            "mock_n1_001": {"fthg": 2, "ftag": 2, "ftr": "D"},
            "mock_p1_001": {"fthg": 2, "ftag": 1, "ftr": "H"},
        }


class MockLineupProvider:
    """Deterministic confirmed lineup mock provider."""

    slug: str = "mock_lineup"

    def fetch_lineup(
        self,
        fixture_id: str,
        *,
        external_fixture_id: str | None = None,
        league_code: str = "",
        window_key: str = "T-40m",
        **kwargs: Any,
    ) -> LineupSnapshotRecord | None:
        return LineupSnapshotRecord(
            provider_slug=self.slug,
            fixture_id=fixture_id,
            external_fixture_id=external_fixture_id or fixture_id,
            league_code=league_code,
            window_key=window_key,
            confirmed=True,
            home_xi=tuple(f"Home_{i}" for i in range(1, 12)),
            away_xi=tuple(f"Away_{i}" for i in range(1, 12)),
            home_formation="4-3-3",
            away_formation="4-2-3-1",
            fetched_at_utc="2026-10-18T14:20:00Z",
            available_from_utc="2026-10-18T14:20:00Z",
            raw_status="mock_confirmed",
        )

    def check_quota(self) -> QuotaStatus:
        return QuotaStatus(
            provider_slug=self.slug,
            limit=100,
            used=1,
            remaining=99,
            period="daily",
            is_active=True,
            raw_meta={"mode": "mock"},
        )
