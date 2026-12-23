"""Comprehensive offline tests for Move #2 modular recorder & A/B shadow lab."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import httpx
import polars as pl
import pytest

from t60_lab.cli import main as cli_main
from t60_lab.contracts import (
    EntityResolver,
    LineupProvider,
    OddsProvider,
    OddsTickRecord,
    ProbabilityModel,
    QuotaStatus,
    StrategyPolicy,
)
from t60_lab.experiments import (
    ExperimentConfig,
    VariantConfig,
    load_experiment_config,
    run_ab_experiment,
)
from t60_lab.providers import (
    API_FOOTBALL_LEAGUE_IDS,
    ApiFootballLineupProvider,
    HybridEntityResolver,
    MockOddsProvider,
    OddsPapiHistoricalProvider,
    OddsPapiLiveProvider,
    PlanRestrictionError,
    bookmaker_feed_delay_sec,
    chunk_bookmakers,
    filter_non_clone_bookmakers,
    parse_oddspapi_account,
    parse_oddspapi_bookmakers,
    parse_oddspapi_historical_odds,
    recommended_lineup_window,
    redact_api_key,
)
from t60_lab.providers.mock import MOCK_DEFAULT_DECISION_UTC
from t60_lab.providers.oddspapi import _OddsPapiSession
from t60_lab.registry import (
    LINEUP_REGISTRY,
    MODEL_REGISTRY,
    PROVIDER_REGISTRY,
    STRATEGY_REGISTRY,
    ComponentRegistry,
    ensure_builtins_registered,
)
from t60_lab.storage import (
    PollManifest,
    QuotaCircuitBreaker,
    QuotaExceededError,
    archive_bronze_payload,
    query_asof_odds,
    read_bronze_payloads,
    write_json_atomic,
    write_parquet_atomic,
    write_parquet_immutable,
    write_silver_odds_ticks,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_protocols_and_registry_swapping() -> None:
    ensure_builtins_registered()

    # Built-in string-keyed lookup
    mock_odds = PROVIDER_REGISTRY.get("mock")
    mock_lu = LINEUP_REGISTRY.get("mock_lineup")
    null_lu = LINEUP_REGISTRY.get("null")
    api_lu = LINEUP_REGISTRY.get("api_football")
    model = MODEL_REGISTRY.get("pinnacle_shin_worst_case")
    strat = STRATEGY_REGISTRY.get("b1a_fav_price_shop")
    resolver = HybridEntityResolver()

    assert isinstance(mock_odds, OddsProvider)
    assert isinstance(mock_lu, LineupProvider)
    assert isinstance(null_lu, LineupProvider)
    assert isinstance(api_lu, LineupProvider)
    assert isinstance(model, ProbabilityModel)
    assert isinstance(strat, StrategyPolicy)
    assert isinstance(resolver, EntityResolver)

    assert null_lu.fetch_lineup("f1") is None
    assert null_lu.check_quota().period == "unlimited"

    assert {
        "b1a_fav_price_shop",
        "b1b_mid_price_shop",
        "b1c_ah_price_shop",
        "b1d_ou25_price_shop",
        "e5_hybrid_price_shop",
    } <= set(STRATEGY_REGISTRY.names())

    # Custom component registration + duplicate/unknown guards
    reg: ComponentRegistry[Any] = ComponentRegistry("test_kind")
    reg.register("alpha", lambda x=1: {"x": x})
    assert reg.has("alpha")
    assert reg.get("alpha", x=42) == {"x": 42}
    with pytest.raises(ValueError, match="already registered"):
        reg.register("alpha", lambda: {})
    with pytest.raises(KeyError, match="Unknown test_kind"):
        reg.get("missing")


def test_atomic_parquet_immutable_json_and_bronze_roundtrip(tmp_path: Path) -> None:
    df = pl.DataFrame({"a": [1, 2], "b": ["x", "y"]})
    pq_path = tmp_path / "sub" / "sample.parquet"
    write_parquet_atomic(df, pq_path)
    assert pl.read_parquet(pq_path).equals(df)

    # Atomic overwrite succeeds without leaving .tmp files
    df2 = pl.DataFrame({"a": [3], "b": ["z"]})
    write_parquet_atomic(df2, pq_path)
    assert pl.read_parquet(pq_path).equals(df2)
    assert not list(pq_path.parent.glob("*.tmp"))

    # Immutable write-once guard
    imm_path = tmp_path / "sub" / "once.parquet"
    write_parquet_immutable(df, imm_path)
    with pytest.raises(FileExistsError):
        write_parquet_immutable(df2, imm_path)
    write_parquet_immutable(df2, imm_path, skip_existing=True)
    assert pl.read_parquet(imm_path).equals(df)

    # Atomic JSON strict allow_nan=False
    j_path = tmp_path / "meta.json"
    write_json_atomic({"ok": True, "n": 3}, j_path)
    assert json.loads(j_path.read_text(encoding="utf-8")) == {"n": 3, "ok": True}
    with pytest.raises(ValueError):
        write_json_atomic({"bad": float("nan")}, j_path)

    # Multi-member Bronze .jsonl.gz round-trip (UTF-8 non-ASCII preserved)
    p1 = archive_bronze_payload(
        tmp_path, "oddspapi", "v4/historical-odds", {"team": "Atlético"}, date_str="2026-10-18"
    )
    p2 = archive_bronze_payload(
        tmp_path, "oddspapi", "v4/historical-odds", {"team": "Köln"}, date_str="2026-10-18"
    )
    assert p1 == p2
    rows = read_bronze_payloads(p1)
    assert len(rows) == 2
    assert rows[0]["payload"]["team"] == "Atlético"
    assert rows[1]["payload"]["team"] == "Köln"


def test_asof_query_descending_sort_delay_suspension_and_clones(tmp_path: Path) -> None:
    silver_dir = tmp_path / "silver"
    provider = MockOddsProvider()
    ticks = provider.fetch_odds("mock_sp1_001")

    # Confirm MockOddsProvider deliberately returns descending created_at_utc
    assert ticks[0].created_at_utc > ticks[-1].created_at_utc

    write_silver_odds_ticks(silver_dir, ticks, partition_date="2026-10-18")

    # Also test fractional-second monotonicity & inactive bookmaker filtering
    extra_ticks = [
        OddsTickRecord(
            provider_slug="mock",
            fixture_id="mock_sp1_001",
            league_code="SP1",
            market_id="101",
            market_key="1x2",
            line=None,
            outcome_key="H",
            bookmaker_slug="frac_book",
            bookmaker_name="FracBook",
            clone_of=None,
            bookmaker_is_active=True,
            decimal_odds=1.81,
            created_at_utc="2026-10-18T13:50:00Z",
            available_from_utc="2026-10-18T13:50:00Z",
            bookmaker_changed_at_utc=None,
            is_active=True,
            is_suspended=False,
        ),
        OddsTickRecord(
            provider_slug="mock",
            fixture_id="mock_sp1_001",
            league_code="SP1",
            market_id="101",
            market_key="1x2",
            line=None,
            outcome_key="H",
            bookmaker_slug="frac_book",
            bookmaker_name="FracBook",
            clone_of=None,
            bookmaker_is_active=True,
            decimal_odds=1.89,
            created_at_utc="2026-10-18T13:50:00.500Z",
            available_from_utc="2026-10-18T13:50:00.500Z",
            bookmaker_changed_at_utc=None,
            is_active=True,
            is_suspended=False,
        ),
        OddsTickRecord(
            provider_slug="mock",
            fixture_id="mock_sp1_001",
            league_code="SP1",
            market_id="101",
            market_key="1x2",
            line=None,
            outcome_key="H",
            bookmaker_slug="dead_book",
            bookmaker_name="DeadBook",
            clone_of=None,
            bookmaker_is_active=False,
            decimal_odds=2.10,
            created_at_utc="2026-10-18T13:45:00Z",
            available_from_utc="2026-10-18T13:45:00Z",
            bookmaker_changed_at_utc=None,
            is_active=True,
            is_suspended=False,
        ),
    ]
    write_silver_odds_ticks(silver_dir, extra_ticks, partition_date="2026-10-19")

    deduped = query_asof_odds(
        silver_dir,
        MOCK_DEFAULT_DECISION_UTC,
        dedupe_clones=True,
        exclude_suspended=True,
    )
    h_rows = {
        r["bookmaker_slug"]: r
        for r in deduped.filter(
            (pl.col("market_key") == "1x2") & (pl.col("outcome_key") == "H")
        ).to_dicts()
    }

    # Future post-cutoff bet365 (2.15) must NOT leak -> must stay 1.92
    assert h_rows["bet365"]["decimal_odds"] == pytest.approx(1.92)
    # pinnacle+30 tick created at 13:59:45Z + 30s = 14:00:15Z -> AFTER cutoff -> stays 1.78!
    assert h_rows["pinnacle+30"]["decimal_odds"] == pytest.approx(1.78)
    assert h_rows["pinnacle+30"]["feed_delay_sec"] == 30
    # Suspended bwin at 13:45 must NOT resurrect 13:15 active tick
    assert "bwin" not in h_rows
    # Inactive bookmaker excluded
    assert "dead_book" not in h_rows
    # White-label clone 22bet dropped when dedupe_clones=True
    assert "22bet" not in h_rows
    # Exchange back/lay metadata preserved
    assert h_rows["betfair-ex"]["available_to_back"] == pytest.approx(1.88)
    assert h_rows["betfair-ex"]["available_to_lay"] == pytest.approx(1.90)
    # Fractional-second timestamp picks 13:50:00.500Z (1.89) over 13:50:00Z (1.81)
    assert h_rows["frac_book"]["decimal_odds"] == pytest.approx(1.89)

    with_clones = query_asof_odds(
        silver_dir,
        MOCK_DEFAULT_DECISION_UTC,
        dedupe_clones=False,
        exclude_suspended=True,
    )
    assert "22bet" in set(with_clones["bookmaker_slug"].to_list())


def test_oddspapi_parsers_clones_delay_exchange_and_ascending_sort() -> None:
    account = parse_oddspapi_account(
        {
            "subscriptions": [
                {
                    "request_limit": 250,
                    "request_count": 12,
                    "bookmakers": 5,
                    "sport_ids": [10],
                    "websocket_access": False,
                    "is_active": True,
                }
            ]
        }
    )
    assert account.limit == 250
    assert account.used == 12
    assert account.remaining == 238

    catalog = parse_oddspapi_bookmakers(
        [
            {"bookmakerName": "1xBet", "slug": "1xbet", "liveOdds": True, "cloneOf": None},
            {"bookmakerName": "22Bet", "slug": "22bet", "liveOdds": True, "cloneOf": "1xbet"},
            {
                "bookmakerName": "Pinnacle +30s",
                "slug": "pinnacle+30",
                "liveOdds": False,
                "cloneOf": None,
            },
            {
                "bookmakerName": "Betfair Exchange",
                "slug": "betfair-ex",
                "liveOdds": True,
                "cloneOf": None,
            },
        ]
    )
    filtered = filter_non_clone_bookmakers(
        ["pinnacle+30", "1xbet", "22bet", "betfair-ex"], catalog
    )
    assert filtered == ["pinnacle+30", "1xbet", "betfair-ex"]
    assert chunk_bookmakers(filtered, batch_size=3) == [
        ["pinnacle+30", "1xbet", "betfair-ex"]
    ]
    assert bookmaker_feed_delay_sec("pinnacle+30") == 30
    assert bookmaker_feed_delay_sec("bet365") == 0

    # Historical odds payload with NEWEST-FIRST ticks & absent bookmakerChangedAt
    raw_hist = {
        "bookmakerOdds": {
            "pinnacle+30": {
                "bookmakerIsActive": True,
                "markets": {
                    "101": {
                        "outcomes": {
                            "101": {
                                "players": {
                                    "0": [
                                        {
                                            "price": 1.75,
                                            "createdAt": "2026-04-01T12:10:00Z",
                                            "active": True,
                                        },
                                        {
                                            "price": 1.82,
                                            "createdAt": "2026-04-01T12:00:00Z",
                                            "active": True,
                                        },
                                    ]
                                }
                            }
                        }
                    }
                },
            },
            "betfair-ex": {
                "bookmakerIsActive": True,
                "markets": {
                    "108": {
                        "outcomes": {
                            "over": {
                                "outcomeName": "Over 2.5",
                                "players": {
                                    "0": [
                                        {
                                            "price": 1.96,
                                            "createdAt": "2026-04-01T12:05:00Z",
                                            "exchangeMeta": {
                                                "availableToBack": [{"price": 1.96, "size": 520}],
                                                "availableToLay": [{"price": 1.99, "size": 410}],
                                            },
                                        }
                                    ]
                                },
                            }
                        }
                    }
                },
            },
        }
    }
    market_catalog = {
        "108": {"marketId": 108, "marketName": "Over/Under 2.5", "handicap": 2.5}
    }
    ticks = parse_oddspapi_historical_odds(
        raw_hist,
        fixture_id="fx_1",
        league_code="SP1",
        provider_slug="oddspapi_historical",
        bookmaker_catalog=catalog,
        market_catalog=market_catalog,
    )
    pin_ticks = [t for t in ticks if t.bookmaker_slug == "pinnacle+30"]
    assert [t.decimal_odds for t in pin_ticks] == [1.82, 1.75]  # ascending by createdAt!
    assert pin_ticks[0].feed_delay_sec == 30
    assert pin_ticks[0].available_from_utc == "2026-04-01T12:00:30.000000Z"
    assert pin_ticks[0].bookmaker_changed_at_utc is None

    bf = next(t for t in ticks if t.bookmaker_slug == "betfair-ex")
    assert bf.market_key == "ou_2.5"
    assert bf.line == pytest.approx(2.5)
    assert bf.outcome_key == "O"
    assert bf.available_to_back == pytest.approx(1.96)
    assert bf.available_to_lay == pytest.approx(1.99)
    assert bf.stake_back == pytest.approx(520.0)


def test_oddspapi_429_etag_304_cooldown_dynamic_b1_and_quota_breaker(tmp_path: Path) -> None:
    sleeps: list[float] = []
    now = [100.0]

    def fake_clock() -> float:
        return now[0]

    def fake_sleep(sec: float) -> None:
        sleeps.append(sec)
        now[0] += sec

    state = {
        "hist_calls": 0,
        "hist_bookmakers_params": [],
        "live_429_done": False,
        "used": 10,
        "limit": 250,
    }

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/v4/account":
            return httpx.Response(
                200,
                json={
                    "subscriptions": [
                        {
                            "request_limit": state["limit"],
                            "request_count": state["used"],
                            "sport_ids": [10],
                            "is_active": True,
                        }
                    ]
                },
            )
        if path == "/v4/bookmakers":
            return httpx.Response(
                200,
                json=[
                    {"bookmakerName": "Pinnacle", "slug": "pinnacle+30", "cloneOf": None},
                    {"bookmakerName": "1xBet", "slug": "1xbet", "cloneOf": None},
                    {"bookmakerName": "22Bet", "slug": "22bet", "cloneOf": "1xbet"},
                ],
            )
        if path == "/v4/tournaments":
            return httpx.Response(
                200,
                json={
                    "tournaments": [
                        {
                            "tournamentId": 4242,
                            "tournamentName": "Pro League",
                            "categoryName": "Belgium",
                        }
                    ]
                },
            )
        if path == "/v4/markets":
            return httpx.Response(
                200,
                json=[{"marketId": 101, "marketName": "1X2"}],
            )
        if path == "/v4/historical-odds":
            state["hist_calls"] += 1
            state["hist_bookmakers_params"].append(request.url.params.get("bookmakers"))
            if request.headers.get("if-none-match") == '"etag-abc"':
                return httpx.Response(304, headers={"ETag": '"etag-abc"'})
            return httpx.Response(
                200,
                headers={"ETag": '"etag-abc"'},
                json={
                    "bookmakerOdds": {
                        "pinnacle+30": {
                            "markets": {
                                "101": {
                                    "outcomes": {
                                        "101": {
                                            "players": {
                                                "0": [
                                                    {
                                                        "price": 1.80,
                                                        "createdAt": "2026-04-01T10:00:00Z",
                                                    }
                                                ]
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                },
            )
        if path == "/v4/fixtures":
            return httpx.Response(
                200,
                json=[
                    {
                        "fixtureId": "op_b1_1",
                        "startTime": "2026-04-02T18:00:00Z",
                        "participant1Name": "Club Brugge",
                        "participant2Name": "Genk",
                        "externalProviders": {
                            "betradarId": 777111,
                            "sofascoreId": 888222,
                            "pinnacleId": 999333,
                        },
                    }
                ],
            )
        if path == "/v4/odds":
            if not state["live_429_done"]:
                state["live_429_done"] = True
                return httpx.Response(429, json={"retryMs": 1500})
            return httpx.Response(200, json={"bookmakerOdds": {}})
        return httpx.Response(404)

    transport = httpx.MockTransport(handler)
    client = httpx.Client(transport=transport)
    session = _OddsPapiSession(
        api_key="SECRET_KEY_123",
        client=client,
        data_dir=tmp_path,
        quota_stop_pct=0.85,
        sleep_fn=fake_sleep,
        clock_fn=fake_clock,
    )
    hist = OddsPapiHistoricalProvider(session=session)
    live = OddsPapiLiveProvider(session=session)

    # Dynamic B1 resolution + caching
    fixtures = hist.fetch_fixtures(leagues=["B1"])
    assert len(fixtures) == 1
    assert fixtures[0].tournament_id == 4242
    assert fixtures[0].external_providers["betradarId"] == "777111"
    assert (tmp_path / "reference" / "oddspapi_tournaments.json").is_file()

    # Historical odds first call (200 + ETag stored) & second call (304 + 3.2s cooldown!)
    t1 = hist.fetch_odds("op_b1_1", bookmakers=["pinnacle+30", "1xbet", "22bet"], league_code="B1")
    assert len(t1) == 1
    assert state["hist_bookmakers_params"][0] == "pinnacle+30,1xbet"  # 22bet clone stripped!
    sleeps.clear()
    t2 = hist.fetch_odds("op_b1_1", bookmakers=["pinnacle+30", "1xbet", "22bet"], league_code="B1")
    assert t2 == []
    assert any(math.isclose(s, 3.2, abs_tol=1e-6) for s in sleeps)

    # Live odds honors 429 retryMs
    sleeps.clear()
    live.fetch_odds("op_b1_1", bookmakers=["pinnacle+30"], league_code="B1")
    assert any(math.isclose(s, 1.5, abs_tol=1e-6) for s in sleeps)

    # 85% quota circuit breaker trips cleanly
    state["used"] = 212  # (212 + 1) / 250 = 0.852 >= 0.85
    with pytest.raises(QuotaExceededError):
        live.fetch_odds("op_b1_1", bookmakers=["pinnacle+30"], league_code="B1")

    # Direct breaker check
    breaker = QuotaCircuitBreaker(stop_pct=0.85)
    assert breaker.is_tripped(QuotaStatus("oddspapi", limit=250, used=212, remaining=38))
    assert not breaker.is_tripped(QuotaStatus("oddspapi", limit=250, used=100, remaining=150))

    # API key redaction
    assert "SECRET_KEY_123" not in redact_api_key("GET https://api.oddspapi.io?apiKey=SECRET_KEY_123&x=1")


def test_api_football_plan_block_and_confirmed_lineup(tmp_path: Path) -> None:
    assert API_FOOTBALL_LEAGUE_IDS == {
        "F1": 61,
        "D1": 78,
        "N1": 88,
        "P1": 94,
        "I1": 135,
        "SP1": 140,
        "B1": 144,
    }
    assert recommended_lineup_window(52) == "T-55m"
    assert recommended_lineup_window(39) == "T-40m"
    assert recommended_lineup_window(22) == "T-25m"
    assert recommended_lineup_window(75) is None

    seen_headers: list[str | None] = []

    def handler_plan_block(request: httpx.Request) -> httpx.Response:
        seen_headers.append(request.headers.get("x-apisports-key"))
        return httpx.Response(
            200,
            headers={
                "x-ratelimit-requests-limit": "100",
                "x-ratelimit-requests-remaining": "95",
            },
            json={
                "errors": {"plan": "Free plans do not have access to this season."},
                "response": [],
            },
        )

    prov_blocked = ApiFootballLineupProvider(
        api_key="AF_KEY",
        client=httpx.Client(transport=httpx.MockTransport(handler_plan_block)),
        data_dir=tmp_path / "blocked",
        sleep_fn=lambda _: None,
    )
    assert prov_blocked.fetch_lineup("fx_1", league_code="SP1") is None
    assert seen_headers == ["AF_KEY"]
    assert prov_blocked.check_quota().remaining == 95
    assert prov_blocked.last_plan_error is not None
    mf = PollManifest.for_provider(tmp_path / "blocked", "api_football")
    assert mf.get_entry("api_football", "fx_1", "T-40m").status == "plan_restricted"

    prov_raise = ApiFootballLineupProvider(
        api_key="AF_KEY",
        client=httpx.Client(transport=httpx.MockTransport(handler_plan_block)),
        sleep_fn=lambda _: None,
        raise_on_plan_error=True,
    )
    with pytest.raises(PlanRestrictionError):
        prov_raise.fetch_lineup("fx_1")

    def handler_ok(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={
                "x-ratelimit-requests-limit": "100",
                "x-ratelimit-requests-remaining": "90",
            },
            json={
                "errors": [],
                "response": [
                    {
                        "formation": "4-3-3",
                        "startXI": [{"player": {"name": f"H{i}"}} for i in range(11)],
                    },
                    {
                        "formation": "4-4-2",
                        "startXI": [{"player": {"name": f"A{i}"}} for i in range(11)],
                    },
                ],
            },
        )

    prov_ok = ApiFootballLineupProvider(
        api_key="AF_KEY",
        client=httpx.Client(transport=httpx.MockTransport(handler_ok)),
        data_dir=tmp_path / "ok",
        sleep_fn=lambda _: None,
    )
    lu = prov_ok.fetch_lineup("fx_2", league_code="F1", window_key="T-25m")
    assert lu is not None and lu.confirmed is True
    assert len(lu.home_xi) == 11
    assert lu.home_formation == "4-3-3"


def test_hybrid_entity_resolver() -> None:
    resolver = HybridEntityResolver(
        canonical_teams_by_country={
            "ESP": {"Atlético", "Real Madrid"},
            "GER": {"Bayern", "Koeln"},
            "BEL": {"Union SG", "Club Brugge"},
        },
        external_id_map={"betradarId": {"500101": "Real Madrid"}},
    )

    m_ext = resolver.resolve_team(
        "R. Madrid CF", league_code="SP1", external_providers={"betradarId": "500101"}
    )
    assert m_ext.matched and m_ext.canonical_name == "Real Madrid"
    assert m_ext.match_method == "external_id:betradarId"
    assert m_ext.confidence == 1.0

    m_alias = resolver.resolve_team("Ath Madrid", league_code="SP1")
    assert m_alias.matched and m_alias.canonical_name == "Atlético"
    assert m_alias.match_method == "alias"

    m_norm = resolver.resolve_team("Atletico", league_code="SP1")
    assert m_norm.matched and m_norm.canonical_name == "Atlético"
    assert m_norm.match_method == "normalized"

    m_miss = resolver.resolve_team("Completely Unknown FC", league_code="SP1")
    assert not m_miss.matched and m_miss.canonical_name is None


def test_ab_experiment_typo_guard_clone_dedupe_and_idempotent_ledger(tmp_path: Path) -> None:
    silver_dir = tmp_path / "silver"
    provider = MockOddsProvider()
    for fx in provider.fetch_fixtures():
        write_silver_odds_ticks(
            silver_dir, provider.fetch_odds(fx.fixture_id), partition_date="2026-10-18"
        )

    cfg = ExperimentConfig(
        experiment_id="unit_ab",
        decision_as_of_utc=MOCK_DEFAULT_DECISION_UTC,
        variants=(
            VariantConfig(variant_id="dedup_on", strategy="b1a_fav_price_shop", dedupe_clones=True),
            VariantConfig(
                variant_id="dedup_off", strategy="b1a_fav_price_shop", dedupe_clones=False
            ),
            VariantConfig(variant_id="ah_arm", strategy="b1c_ah_price_shop", dedupe_clones=True),
            VariantConfig(variant_id="ou_arm", strategy="b1d_ou25_price_shop", dedupe_clones=True),
        ),
    )
    ledger_path = tmp_path / "experiments" / "unit_ab_ledger.parquet"
    closing_probs = {
        ("mock_sp1_001", "1x2", None, "H"): 0.56,
        ("mock_f1_001", "1x2", None, "H"): 0.55,
    }
    ledger1, sc1 = run_ab_experiment(
        cfg,
        silver_dir,
        outcomes=MockOddsProvider.mock_outcomes(),
        closing_probs=closing_probs,
        ledger_path=ledger_path,
        git_sha="deadbee",
    )

    sc_map = {r["variant_id"]: r for r in sc1.to_dicts()}
    # Deduped arm filters 22bet clones (7 fixtures) and unibet 22.0 typos (7 fixtures)
    assert sc_map["dedup_on"]["clone_filtered_count"] >= 7
    assert sc_map["dedup_off"]["clone_filtered_count"] == 0
    assert sc_map["dedup_on"]["typo_filtered_count"] >= 7

    dedup_on_orders = ledger1.filter(pl.col("variant_id") == "dedup_on")
    dedup_off_orders = ledger1.filter(pl.col("variant_id") == "dedup_off")
    # Typo 22.0 NEVER taken; dedup_on picks bet365 (1.92), dedup_off picks clone 22bet (1.95)
    assert set(dedup_on_orders["bookmaker_slug"].to_list()) == {"bet365"}
    assert all(
        math.isclose(val, 1.92, abs_tol=1e-9)
        for val in dedup_on_orders["odds_taken"].to_list()
    )
    assert set(dedup_off_orders["bookmaker_slug"].to_list()) == {"22bet"}
    assert all(
        math.isclose(val, 1.95, abs_tol=1e-9)
        for val in dedup_off_orders["odds_taken"].to_list()
    )
    assert max(dedup_on_orders["odds_taken"].to_list()) < 5.0
    assert sc_map["ah_arm"]["n_bets"] >= 7
    assert sc_map["ou_arm"]["n_bets"] >= 7
    assert sc_map["dedup_on"]["mean_clv"] is not None

    # Idempotency: re-running appends ZERO duplicate ledger rows
    ledger2, _ = run_ab_experiment(
        cfg,
        silver_dir,
        outcomes=MockOddsProvider.mock_outcomes(),
        closing_probs=closing_probs,
        ledger_path=ledger_path,
        git_sha="deadbee",
    )
    assert ledger2.height == ledger1.height


def test_cli_end_to_end_mock_ab_and_status(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    data_dir = tmp_path / "data"
    rc = cli_main(["record", "--mode", "mock", "--data-dir", str(data_dir)])
    assert rc == 0
    rec_out = json.loads(capsys.readouterr().out)
    assert rec_out["fixtures_recorded"] == 7
    assert rec_out["ticks_recorded"] > 0

    cfg_path = REPO_ROOT / "config" / "experiments" / "move2_default.toml"
    cfg = load_experiment_config(cfg_path)
    assert len(cfg.variants) == 5

    out_json = tmp_path / "scorecard.json"
    rc2 = cli_main(
        [
            "ab-test",
            "--config",
            str(cfg_path),
            "--silver-dir",
            str(data_dir / "silver"),
            "--use-mock-outcomes",
            "--out",
            str(out_json),
        ]
    )
    assert rc2 == 0
    ab_out = json.loads(capsys.readouterr().out)
    assert ab_out["ledger_rows"] > 0
    assert len(ab_out["scorecard"]) == 5
    assert out_json.is_file()

    rc3 = cli_main(["status", "--data-dir", str(data_dir)])
    assert rc3 == 0
    st_out = json.loads(capsys.readouterr().out)
    assert st_out["bronze_archives"] >= 1
    assert st_out["silver_ticks_partitions"] == 1
    assert st_out["experiment_ledgers"] == 1


def test_repo_hygiene_and_boundaries() -> None:
    # Protected EXPLORATION_REPORT.md untouched
    assert (REPO_ROOT / "EXPLORATION_REPORT.md").stat().st_size == 88077
    # README stays well under harness-builder 20,480-byte limit
    assert (REPO_ROOT / "README.md").stat().st_size < 20480
    # Zero /tmp hardcoding across Move #2 source files
    for rel in (
        "src/t60_lab/contracts.py",
        "src/t60_lab/registry.py",
        "src/t60_lab/storage.py",
        "src/t60_lab/experiments.py",
        "src/t60_lab/cli.py",
        "src/t60_lab/providers/mock.py",
        "src/t60_lab/providers/null_lineup.py",
        "src/t60_lab/providers/entity_resolver.py",
        "src/t60_lab/providers/oddspapi.py",
        "src/t60_lab/providers/api_football.py",
    ):
        text = (REPO_ROOT / rel).read_text(encoding="utf-8")
        assert '"/tmp' not in text and "'/tmp" not in text, f"Found /tmp in {rel}"
        assert "pyarrow" not in text.lower() or "zero pyarrow" in text.lower()


def test_review_regressions_storage_provider_isolation_and_parsers(tmp_path: Path) -> None:
    from t60_lab.contracts import LineupSnapshotRecord
    from t60_lab.experiments import make_idempotency_key
    from t60_lab.storage import write_silver_fixtures, write_silver_lineups

    silver_dir = tmp_path / "silver"
    mp = MockOddsProvider()
    fx = mp.fetch_fixtures(["SP1"])
    mock_ticks = mp.fetch_odds("mock_sp1_001")

    # 1. Empty batches must NEVER wipe existing populated Silver partitions
    t_path = write_silver_odds_ticks(silver_dir, mock_ticks, partition_date="2026-10-18")
    before_ticks = pl.read_parquet(t_path).height
    write_silver_odds_ticks(silver_dir, [], partition_date="2026-10-18")
    assert pl.read_parquet(t_path).height == before_ticks

    f_path = write_silver_fixtures(silver_dir, fx, partition_date="2026-10-18")
    before_fx = pl.read_parquet(f_path).height
    write_silver_fixtures(silver_dir, [], partition_date="2026-10-18")
    assert pl.read_parquet(f_path).height == before_fx

    lu_path = write_silver_lineups(
        silver_dir,
        [
            LineupSnapshotRecord(
                provider_slug="mock_lineup",
                fixture_id="mock_sp1_001",
                external_fixture_id="500101",
                league_code="SP1",
                window_key="T-40m",
                confirmed=True,
                fetched_at_utc="2026-10-18T14:20:00Z",
                available_from_utc="2026-10-18T14:20:00Z",
            )
        ],
        partition_date="2026-10-18",
    )
    assert pl.read_parquet(lu_path).height == 1
    write_silver_lineups(silver_dir, [], partition_date="2026-10-18")
    assert pl.read_parquet(lu_path).height == 1

    # 2. Mixed-provider Silver isolation in query_asof_odds & run_ab_experiment
    other_tick = OddsTickRecord(
        provider_slug="oddspapi_historical",
        fixture_id="mock_sp1_001",
        league_code="SP1",
        market_id="101",
        market_key="1x2",
        line=None,
        outcome_key="H",
        bookmaker_slug="bet365",
        bookmaker_name="Bet365",
        clone_of=None,
        bookmaker_is_active=True,
        decimal_odds=1.99,
        created_at_utc="2026-10-18T13:50:00Z",
        available_from_utc="2026-10-18T13:50:00Z",
        bookmaker_changed_at_utc=None,
        is_active=True,
        is_suspended=False,
    )
    write_silver_odds_ticks(silver_dir, [other_tick], partition_date="2026-10-18")

    # Both providers' bet365 ticks survive when querying without provider filter
    both_b365 = query_asof_odds(silver_dir, MOCK_DEFAULT_DECISION_UTC).filter(
        (pl.col("bookmaker_slug") == "bet365")
        & (pl.col("market_key") == "1x2")
        & (pl.col("outcome_key") == "H")
    )
    assert set(both_b365["provider_slug"].to_list()) == {"mock", "oddspapi_historical"}

    # Variant targeting oddspapi_historical must NOT replay mock ticks
    cfg = ExperimentConfig(
        experiment_id="iso_ab",
        decision_as_of_utc=MOCK_DEFAULT_DECISION_UTC,
        variants=(
            VariantConfig(variant_id="mock_arm", provider="mock", strategy="b1a_fav_price_shop"),
            VariantConfig(
                variant_id="op_arm",
                provider="oddspapi_historical",
                strategy="b1a_fav_price_shop",
            ),
        ),
    )
    _, sc = run_ab_experiment(cfg, silver_dir)
    sc_map = {r["variant_id"]: r for r in sc.to_dicts()}
    assert sc_map["mock_arm"]["n_bets"] == 1
    assert sc_map["op_arm"]["n_bets"] == 0

    # 3. exchangeMeta size=0.0 preserved; NaN/inf rejected; AH/OU labels; flat live /v4/odds
    raw_edge = {
        "bookmakerOdds": {
            "betfair-ex": {
                "markets": {
                    "101": {
                        "outcomes": {
                            "101": {
                                "players": {
                                    "0": [
                                        {
                                            "price": 1.90,
                                            "createdAt": "2026-04-01T12:00:00Z",
                                            "exchangeMeta": {
                                                "availableToBack": [{"price": 1.90, "size": 0.0}],
                                            },
                                        },
                                        {
                                            "price": float("nan"),
                                            "createdAt": "2026-04-01T12:01:00Z",
                                        },
                                        {
                                            "price": float("inf"),
                                            "createdAt": "2026-04-01T12:02:00Z",
                                        },
                                    ]
                                }
                            }
                        }
                    }
                }
            },
            "pinnacle+30": {
                "markets": {
                    "201": {
                        "outcomes": {
                            "1": {
                                "outcomeName": "Home -0.5",
                                "players": {
                                    "0": [{"price": 1.85, "createdAt": "2026-04-01T12:00:00Z"}]
                                },
                            },
                            "2": {
                                "outcomeName": "Away +0.5",
                                "players": {
                                    "0": [{"price": 2.02, "createdAt": "2026-04-01T12:00:00Z"}]
                                },
                            },
                        }
                    },
                    "301": {
                        "outcomes": {
                            "o": {
                                "outcomeName": "Over 3.5",
                                "players": {
                                    "0": [{"price": 2.40, "createdAt": "2026-04-01T12:00:00Z"}]
                                },
                            }
                        }
                    },
                }
            },
        }
    }
    market_cat = {
        "201": {"marketId": 201, "marketName": "Asian Handicap", "handicap": -0.5},
        "301": {"marketId": 301, "marketName": "Over/Under 3.5"},
    }
    edge_ticks = parse_oddspapi_historical_odds(
        raw_edge,
        fixture_id="fx_edge",
        league_code="SP1",
        provider_slug="oddspapi_historical",
        market_catalog=market_cat,
    )
    bf_ticks = [t for t in edge_ticks if t.bookmaker_slug == "betfair-ex"]
    assert len(bf_ticks) == 1
    assert bf_ticks[0].stake_back == 0.0

    ah_keys = {t.outcome_key for t in edge_ticks if t.market_key == "ah"}
    assert ah_keys == {"H", "A"}
    ou35 = next(t for t in edge_ticks if t.market_key == "ou_3.5")
    assert ou35.line == pytest.approx(3.5)
    assert ou35.outcome_key == "O"

    raw_flat_live = {
        "bookmakerOdds": {
            "pinnacle+30": {
                "markets": {
                    "101": {
                        "outcomes": {
                            "101": {
                                "price": 1.85,
                                "createdAt": "2026-04-01T12:00:00Z",
                                "active": True,
                            }
                        }
                    }
                }
            }
        }
    }
    live_ticks = parse_oddspapi_historical_odds(
        raw_flat_live,
        fixture_id="fx_live",
        league_code="SP1",
        provider_slug="oddspapi_live",
        source_endpoint="/v4/odds",
    )
    assert len(live_ticks) == 1
    assert live_ticks[0].decimal_odds == pytest.approx(1.85)

    # 4. B1 dynamic tournament resolution skips Challenger Pro League (2nd tier) / Women / U21
    session = _OddsPapiSession(api_key="DUMMY")
    session._tournaments_cache = [
        {
            "tournamentId": 9991,
            "tournamentName": "Challenger Pro League",
            "categoryName": "Belgium",
        },
        {
            "tournamentId": 9992,
            "tournamentName": "Pro League Women",
            "categoryName": "Belgium",
        },
        {
            "tournamentId": 9993,
            "tournamentName": "Pro League U21",
            "categoryName": "Belgium",
        },
        {
            "tournamentId": 5555,
            "tournamentName": "Pro League",
            "categoryName": "Belgium",
        },
    ]
    assert session.resolve_tournament_id("B1") == 5555

    # 5. Idempotency key normalizes -0.0 and 0.0; max_pin_ratio rejects <= 0
    k_pos = make_idempotency_key(
        experiment_id="e",
        variant_id="v",
        fixture_id="f",
        market_key="ah",
        line=0.0,
        outcome_key="H",
        decision_as_of_utc=MOCK_DEFAULT_DECISION_UTC,
    )
    k_neg = make_idempotency_key(
        experiment_id="e",
        variant_id="v",
        fixture_id="f",
        market_key="ah",
        line=-0.0,
        outcome_key="H",
        decision_as_of_utc=MOCK_DEFAULT_DECISION_UTC,
    )
    assert k_pos == k_neg

    ensure_builtins_registered()
    strat = STRATEGY_REGISTRY.get("b1a_fav_price_shop")
    model = MODEL_REGISTRY.get("pinnacle_shin_worst_case")
    sample_asof = query_asof_odds(silver_dir, MOCK_DEFAULT_DECISION_UTC)
    with pytest.raises(ValueError, match="max_pin_ratio"):
        strat.evaluate(
            sample_asof,
            model,
            experiment_id="e",
            variant_id="v",
            provider_slug="mock",
            config_hash="h",
            git_sha="g",
            decision_as_of_utc=MOCK_DEFAULT_DECISION_UTC,
            max_pin_ratio=-1.0,
        )

    # 6. Malformed retryMs on 429 falls back cleanly to retry-after / QuotaExceededError
    def bad_429_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(429, json={"retryMs": "not-a-number"})

    bad_session = _OddsPapiSession(
        api_key="DUMMY",
        client=httpx.Client(transport=httpx.MockTransport(bad_429_handler)),
        sleep_fn=lambda _: None,
    )
    with pytest.raises(QuotaExceededError):
        bad_session.request_json("/v4/historical-odds", zero_quota=True)
