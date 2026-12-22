"""Unit tests for t60_lab quantitative primitives, ingestion, PIT joins, and kill-test."""

from __future__ import annotations

import datetime as dt
import math
from pathlib import Path

import polars as pl
import pytest

from t60_lab.datasets import (
    DEFAULT_SEASONS,
    LEAGUE_COHORTS,
    build_entity_resolution_map,
    decode_csv_bytes,
    entity_resolution_audit,
    join_club_elo_pit,
    normalize_team_name,
    parse_club_elo_csv,
    parse_fd_date,
    parse_football_data_csv,
    save_parquet,
    season_start_dates,
)
from t60_lab.kill_test import (
    calibration_benchmark,
    enrich_with_devigged_probs,
    league_vig_summary,
    line_movement_summary,
    naive_favorite_kill_test,
    phantom_longshot_audit,
    rank_target_leagues,
)
from t60_lab.quant import (
    closing_line_value,
    devig_consensus_worst_case,
    devig_multiplicative,
    devig_power,
    devig_shin,
    elo_1x2_probs,
    fractional_kelly_stake,
    multiclass_brier_score,
    multiclass_log_loss,
    overround,
)


def _shin_textbook_probs(odds: list[float], z: float) -> list[float]:
    implied = [1.0 / o for o in odds]
    s = sum(implied)
    return [
        (math.sqrt(z * z + 4.0 * (1.0 - z) * (q * q) / s) - z) / (2.0 * (1.0 - z))
        for q in implied
    ]


class TestQuantPrimitives:
    def test_overround_and_multiplicative(self) -> None:
        odds = [2.0, 3.5, 4.0]
        assert overround(odds) == pytest.approx(sum(1.0 / o for o in odds) - 1.0)
        probs = devig_multiplicative(odds)
        assert sum(probs) == pytest.approx(1.0, abs=1e-12)
        assert probs[0] / probs[2] == pytest.approx(odds[2] / odds[0], rel=1e-12)

    @pytest.mark.parametrize(
        "bad_odds",
        [
            [2.0],
            [1.0, 2.0],
            [0.9, 2.5],
            [float("nan"), 2.0],
            [float("inf"), 2.0],
        ],
    )
    def test_invalid_odds_raise(self, bad_odds: list[float]) -> None:
        with pytest.raises(ValueError):
            overround(bad_odds)
        with pytest.raises(ValueError):
            devig_power(bad_odds)
        with pytest.raises(ValueError):
            devig_shin(bad_odds)

    def test_power_devig_identities_and_longshot_shrinkage(self) -> None:
        odds = [1.05, 14.0, 50.0]
        probs, k = devig_power(odds)
        assert k > 1.0
        assert sum(probs) == pytest.approx(1.0, abs=1e-11)
        assert sum((1.0 / o) ** k for o in odds) == pytest.approx(1.0, abs=1e-11)

        mult = devig_multiplicative(odds)
        # Power shrinks longshots more than multiplicative devigging.
        assert probs[2] < mult[2]
        assert probs[0] > mult[0]

    def test_power_devig_fair_and_underround(self) -> None:
        fair_odds = [2.0, 2.0]
        probs, k = devig_power(fair_odds)
        assert k == pytest.approx(1.0, abs=1e-12)
        assert probs == pytest.approx([0.5, 0.5], abs=1e-12)

        arb_odds = [2.1, 2.1]
        probs_arb, k_arb = devig_power(arb_odds)
        assert k_arb < 1.0
        assert sum(probs_arb) == pytest.approx(1.0, abs=1e-11)

    def test_shin_exact_match_and_extreme_longshot(self) -> None:
        odds = [1.08, 11.0, 50.0]
        probs, z = devig_shin(odds)
        assert 0.0 < z < 1.0
        assert sum(probs) == pytest.approx(1.0, abs=1e-11)

        textbook = _shin_textbook_probs(odds, z)
        assert probs == pytest.approx(textbook, abs=1e-11)

        mult = devig_multiplicative(odds)
        assert probs[2] < mult[2]
        assert probs[0] > mult[0]

    def test_shin_fallback_when_s_le_1(self) -> None:
        for odds in ([2.0, 2.0], [2.15, 2.15]):
            probs, z = devig_shin(odds)
            assert z == 0.0
            assert probs == pytest.approx(devig_multiplicative(odds), abs=1e-12)

    def test_shin_and_power_close_on_tight_two_way(self) -> None:
        odds = [1.91, 1.95]
        p_pow, _ = devig_power(odds)
        p_shin, _ = devig_shin(odds)
        assert p_pow == pytest.approx(p_shin, abs=1e-4)

    def test_consensus_worst_case_lower_bound(self) -> None:
        odds = [1.20, 7.50, 20.0]
        p_pow, _ = devig_power(odds)
        p_shin, _ = devig_shin(odds)
        p_wc = devig_consensus_worst_case(odds)
        for wc, pp, ps in zip(p_wc, p_pow, p_shin, strict=True):
            assert wc == pytest.approx(min(pp, ps), abs=1e-15)
        assert sum(p_wc) <= 1.0 + 1e-11

    def test_clv_and_fractional_kelly(self) -> None:
        assert closing_line_value(2.20, 0.50) == pytest.approx(0.10)
        assert closing_line_value(2.00, 0.50) == pytest.approx(0.0)
        assert closing_line_value(1.90, 0.50) == pytest.approx(-0.05)

        # Negative EV -> 0 stake
        assert fractional_kelly_stake(0.45, 2.00) == 0.0
        # Full Kelly for p=0.55, o=2.0 -> 0.10; 0.20x = 0.02 (equals cap)
        assert fractional_kelly_stake(0.55, 2.00, fraction=0.20, max_nav_cap=0.05) == pytest.approx(
            0.02
        )
        # Cap enforced
        assert fractional_kelly_stake(0.75, 2.50, fraction=0.25, max_nav_cap=0.02) == pytest.approx(
            0.02
        )

    def test_brier_and_log_loss(self) -> None:
        probs = [[0.7, 0.2, 0.1], [0.1, 0.2, 0.7]]
        actuals = [0, 2]
        expected_brier = (0.3**2 + 0.2**2 + 0.1**2)
        assert multiclass_brier_score(probs, actuals) == pytest.approx(expected_brier)
        assert multiclass_log_loss(probs, actuals) == pytest.approx(-math.log(0.7))

        # Clipping handles zero probability cleanly without math domain error
        ll_zero = multiclass_log_loss([[1.0, 0.0, 0.0]], [1], eps=1e-12)
        assert math.isfinite(ll_zero) and ll_zero == pytest.approx(-math.log(1e-12))

    def test_elo_1x2_probs_properties(self) -> None:
        p_even = elo_1x2_probs(1500.0, 1500.0, home_adv=0.0, draw_scale=0.75)
        assert sum(p_even) == pytest.approx(1.0, abs=1e-12)
        assert p_even[0] == pytest.approx(p_even[2], abs=1e-12)
        assert p_even[1] == pytest.approx(0.75 / 2.75, abs=1e-12)

        p_strong = elo_1x2_probs(1800.0, 1500.0, home_adv=65.0)
        p_weak = elo_1x2_probs(1200.0, 1500.0, home_adv=65.0)
        assert p_strong[0] > p_even[0] > p_weak[0]
        assert p_strong[2] < p_even[2] < p_weak[2]
        assert p_even[1] > p_strong[1]

        # Extreme Elo gap must remain finite and normalized
        p_ext = elo_1x2_probs(10000.0, -5000.0)
        assert all(math.isfinite(x) for x in p_ext)
        assert sum(p_ext) == pytest.approx(1.0, abs=1e-12)

        p_no_draw = elo_1x2_probs(1600.0, 1500.0, home_adv=0.0, draw_scale=0.0)
        assert p_no_draw[1] == 0.0
        assert sum(p_no_draw) == pytest.approx(1.0, abs=1e-12)


class TestDatasetsAndPITJoin:
    def test_cohort_config_and_season_dates(self) -> None:
        assert len(DEFAULT_SEASONS) == 5
        assert len(LEAGUE_COHORTS) == 10
        top5 = [d for d, s in LEAGUE_COHORTS.items() if s.cohort == "top_5"]
        sec5 = [d for d, s in LEAGUE_COHORTS.items() if s.cohort == "secondary_5"]
        assert set(top5) == {"E0", "SP1", "D1", "I1", "F1"}
        assert set(sec5) == {"E1", "D2", "N1", "B1", "P1"}
        assert season_start_dates(("2122", "2526")) == ["2021-08-15", "2025-08-15"]

    def test_decode_cp1252_and_date_parsing(self) -> None:
        raw_utf8 = "Div,HomeTeam\nSP1,Atlético\n".encode("utf-8-sig")
        assert decode_csv_bytes(raw_utf8).startswith("Div,HomeTeam")

        raw_cp1252 = "Div,HomeTeam\nSP1,Atlético\n".encode("cp1252")
        assert "Atlético" in decode_csv_bytes(raw_cp1252)

        assert parse_fd_date("14/08/2023") == dt.date(2023, 8, 14)
        assert parse_fd_date("14/08/23") == dt.date(2023, 8, 14)
        assert parse_fd_date("2023-08-14") == dt.date(2023, 8, 14)
        assert parse_fd_date("  ") is None
        assert parse_fd_date("not-a-date") is None

    def test_jagged_football_data_csv_and_parquet_roundtrip(self, tmp_path: Path) -> None:
        csv_text = (
            "\ufeffDiv,Date,Time,HomeTeam,AwayTeam,FTHG,FTAG,FTR,"
            "PSH,PSD,PSA,PSCH,PSCD,PSCA,"
            "B365H,B365D,B365A,B365CH,B365CD,B365CA,"
            "AvgH,AvgD,AvgA,AvgCH,AvgCD,AvgCA,"
            "MaxH,MaxD,MaxA,MaxCH,MaxCD,MaxCA,"
            "P>2.5,P<2.5,PC>2.5,PC<2.5,"
            "AHh,PAHH,PAHA,AHCh,PCAHH,PCAHA\n"
            # Jagged extra trailing commas on row 1
            "E0,11/08/2023,20:00,Burnley,Man City,0,3,A,"
            "9.50,5.60,1.34,10.20,5.80,1.32,"
            "9.00,5.50,1.30,10.00,5.75,1.29,"
            "9.20,5.40,1.32,9.80,5.60,1.30,"
            "10.00,5.80,1.36,10.50,6.00,1.34,"
            "1.75,2.15,1.72,2.18,"
            "1.50,1.95,1.95,1.50,1.92,1.98,,,,EXTRA_TRAILING\n"
            # Blank separator row
            ",,,,,,,,\n"
            # Short row missing trailing AH fields and 2-digit year
            "E0,12/08/23,15:00,Arsenal,Nott'm Forest,2,1,H,"
            "1.22,7.10,14.50,1.20,7.50,16.00\n"
        )
        df = parse_football_data_csv(csv_text, season="2324", div="E0")
        assert df.height == 2
        assert df["match_date"].to_list() == [dt.date(2023, 8, 11), dt.date(2023, 8, 12)]
        assert df["fthg"].to_list() == [0, 2]
        assert df["psh"].to_list() == pytest.approx([9.50, 1.22])
        assert df["ahh"][0] == pytest.approx(1.50)
        assert df["ahch"][1] is None

        out = save_parquet(df, tmp_path / "data" / "matches.parquet")
        assert out.exists()
        reloaded = pl.read_parquet(out)
        assert reloaded.shape == df.shape
        assert reloaded["away_team"].to_list() == ["Man City", "Nott'm Forest"]

    def test_entity_resolution_aliases_and_audit(self) -> None:
        matches = pl.DataFrame(
            [
                {
                    "cohort": "top_5",
                    "div": "E0",
                    "country": "ENG",
                    "home_team": "Nott'm Forest",
                    "away_team": "Man City",
                },
                {
                    "cohort": "top_5",
                    "div": "SP1",
                    "country": "ESP",
                    "home_team": "Ath Madrid",
                    "away_team": "Ath Bilbao",
                },
                {
                    "cohort": "top_5",
                    "div": "D1",
                    "country": "GER",
                    "home_team": "M'gladbach",
                    "away_team": "Ein Frankfurt",
                },
                {
                    "cohort": "top_5",
                    "div": "F1",
                    "country": "FRA",
                    "home_team": "Paris SG",
                    "away_team": "St Etienne",
                },
                {
                    "cohort": "secondary_5",
                    "div": "B1",
                    "country": "BEL",
                    "home_team": "St Truiden",
                    "away_team": "Union SG",
                },
                {
                    "cohort": "secondary_5",
                    "div": "P1",
                    "country": "POR",
                    "home_team": "Sp Lisbon",
                    "away_team": "Sp Braga",
                },
            ]
        )
        universe = pl.DataFrame(
            {
                "country": [
                    "ENG", "ENG", "ESP", "ESP", "GER", "GER",
                    "FRA", "FRA", "BEL", "BEL", "POR", "POR",
                ],
                "club_elo_name": [
                    "Forest", "Man City", "Atlético", "Athletic Club", "Gladbach", "Frankfurt",
                    "Paris SG", "Saint-Etienne", "Sint-Truiden", "Union SG", "Sporting", "Braga",
                ],
            }
        )
        assert normalize_team_name("Atlético") == "atletico"
        entity_map = build_entity_resolution_map(matches, universe)
        assert entity_map.filter(~pl.col("matched")).height == 0

        resolved = dict(
            zip(
                entity_map["fd_team"].to_list(),
                entity_map["club_elo_name"].to_list(),
                strict=True,
            )
        )
        assert resolved["Nott'm Forest"] == "Forest"
        assert resolved["Ath Madrid"] == "Atlético"
        assert resolved["M'gladbach"] == "Gladbach"
        assert resolved["Sp Lisbon"] == "Sporting"
        assert resolved["St Truiden"] == "Sint-Truiden"

        audit = entity_resolution_audit(matches, entity_map)
        assert audit["match_rate_pct"].to_list() == [100.0] * audit.height

    def test_club_elo_pit_join_zero_lookahead_tiebreak(self) -> None:
        elo_csv = (
            "Rank,Club,Country,Level,Elo,From,To\n"
            "1,Forest,ENG,1,1600.0,2024-08-01,2024-08-10\n"
            # Boundary overlap on match_date=2024-08-10 -> MUST pick earlier elo_from (1600.0)
            "1,Forest,ENG,1,1650.0,2024-08-10,2024-08-20\n"
            "2,Man City,ENG,1,1950.0,2024-08-01,2024-08-10\n"
            # Post-match update starting D+1 -> MUST NOT leak into 2024-08-10
            "2,Man City,ENG,1,1920.0,2024-08-11,2024-08-20\n"
        )
        elo_df = parse_club_elo_csv(elo_csv)
        matches = pl.DataFrame(
            {
                "cohort": ["top_5"],
                "div": ["E0"],
                "country": ["ENG"],
                "match_date": [dt.date(2024, 8, 10)],
                "home_team": ["Nott'm Forest"],
                "away_team": ["Man City"],
            }
        )
        entity_map = build_entity_resolution_map(matches, elo_df)
        joined = join_club_elo_pit(matches, elo_df, entity_map)

        assert joined["home_elo"][0] == pytest.approx(1600.0)
        assert joined["home_elo_from"][0] == dt.date(2024, 8, 1)
        assert joined["away_elo"][0] == pytest.approx(1950.0)
        assert joined["away_elo_from"][0] == dt.date(2024, 8, 1)


class TestKillTestAnalytics:
    @pytest.fixture()
    def synthetic_enriched(self) -> pl.DataFrame:
        # 2 leagues (E0 top_5, E1 secondary_5) with clear vig, steam, longshots, and favorites.
        rows = [
            # E0 match 1: heavy home favorite wins (fav odds slightly too short vs close)
            {
                "season": "2425", "div": "E0", "cohort": "top_5", "country": "ENG",
                "league_name": "Premier League", "match_date": dt.date(2024, 9, 1),
                "home_team": "Arsenal", "away_team": "Burnley", "ftr": "H",
                "psh": 1.40, "psd": 5.20, "psa": 9.50,
                "psch": 1.42, "pscd": 5.00, "psca": 9.00,
                "b365h": 1.36, "b365d": 5.00, "b365a": 9.00,
                "b365ch": 1.38, "b365cd": 4.90, "b365ca": 8.50,
                "p_over_25": 1.85, "p_under_25": 2.05, "pc_over_25": 1.87, "pc_under_25": 2.03,
                "pahh": 1.94, "paha": 1.96, "pcahh": 1.95, "pcaha": 1.95,
                "home_elo": 1920.0, "away_elo": 1620.0,
            },
            # E0 match 2: heavy home favorite draws (kills naive fav ROI)
            {
                "season": "2425", "div": "E0", "cohort": "top_5", "country": "ENG",
                "league_name": "Premier League", "match_date": dt.date(2024, 9, 8),
                "home_team": "Man City", "away_team": "Everton", "ftr": "D",
                "psh": 1.32, "psd": 5.80, "psa": 11.00,
                "psch": 1.35, "pscd": 5.40, "psca": 10.00,
                "b365h": 1.29, "b365d": 5.50, "b365a": 10.00,
                "b365ch": 1.31, "b365cd": 5.30, "b365ca": 9.50,
                "p_over_25": 1.72, "p_under_25": 2.20, "pc_over_25": 1.74, "pc_under_25": 2.18,
                "pahh": 1.93, "paha": 1.97, "pcahh": 1.94, "pcaha": 1.96,
                "home_elo": 1980.0, "away_elo": 1680.0,
            },
            # E0 match 3: heavy home favorite wins
            {
                "season": "2425", "div": "E0", "cohort": "top_5", "country": "ENG",
                "league_name": "Premier League", "match_date": dt.date(2024, 9, 15),
                "home_team": "Liverpool", "away_team": "Wolves", "ftr": "H",
                "psh": 1.38, "psd": 5.40, "psa": 9.20,
                "psch": 1.39, "pscd": 5.30, "psca": 9.00,
                "b365h": 1.35, "b365d": 5.20, "b365a": 8.50,
                "b365ch": 1.36, "b365cd": 5.10, "b365ca": 8.40,
                "p_over_25": 1.75, "p_under_25": 2.15, "pc_over_25": 1.77, "pc_under_25": 2.13,
                "pahh": 1.95, "paha": 1.95, "pcahh": 1.96, "pcaha": 1.94,
                "home_elo": 1940.0, "away_elo": 1640.0,
            },
            # E1 match 1: big steam move (2.50 -> 2.00) with slightly higher vig
            {
                "season": "2425", "div": "E1", "cohort": "secondary_5", "country": "ENG",
                "league_name": "EFL Championship", "match_date": dt.date(2024, 9, 2),
                "home_team": "Leeds", "away_team": "Hull", "ftr": "H",
                "psh": 2.50, "psd": 3.40, "psa": 3.00,
                "psch": 2.00, "pscd": 3.55, "psca": 4.10,
                "b365h": 2.40, "b365d": 3.30, "b365a": 2.90,
                "b365ch": 1.95, "b365cd": 3.40, "b365ca": 3.80,
                "p_over_25": 1.92, "p_under_25": 1.96, "pc_over_25": 1.90, "pc_under_25": 1.98,
                "pahh": 1.93, "paha": 1.95, "pcahh": 1.94, "pcaha": 1.94,
                "home_elo": 1700.0, "away_elo": 1580.0,
            },
            # E1 match 2: away steam move + longshot
            {
                "season": "2425", "div": "E1", "cohort": "secondary_5", "country": "ENG",
                "league_name": "EFL Championship", "match_date": dt.date(2024, 9, 9),
                "home_team": "Plymouth", "away_team": "Leicester", "ftr": "A",
                "psh": 6.50, "psd": 4.60, "psa": 1.50,
                "psch": 8.00, "pscd": 5.00, "psca": 1.40,
                "b365h": 6.00, "b365d": 4.40, "b365a": 1.45,
                "b365ch": 7.50, "b365cd": 4.80, "b365ca": 1.36,
                "p_over_25": 1.80, "p_under_25": 2.06, "pc_over_25": 1.78, "pc_under_25": 2.08,
                "pahh": 1.92, "paha": 1.96, "pcahh": 1.93, "pcaha": 1.95,
                "home_elo": 1490.0, "away_elo": 1720.0,
            },
        ]
        return enrich_with_devigged_probs(pl.DataFrame(rows))

    def test_vig_and_movement_and_ranking(self, synthetic_enriched: pl.DataFrame) -> None:
        vig = league_vig_summary(synthetic_enriched)
        assert vig.height == 2
        assert "pin_ah_close_vig_mean" in vig.columns
        assert "b365_1x2_close_vig_mean" in vig.columns

        move = line_movement_summary(synthetic_enriched)
        assert move.height == 2
        e1_row = move.filter(pl.col("div") == "E1").to_dicts()[0]
        e0_row = move.filter(pl.col("div") == "E0").to_dicts()[0]
        assert e1_row["mean_abs_move"] > e0_row["mean_abs_move"]
        assert e1_row["steam_gt_5pct"] > 0.0

        ranking = rank_target_leagues(vig, move)
        assert ranking["priority_rank"].to_list() == [1, 2]
        assert ranking["div"][0] == "E1"

    def test_phantom_longshot_and_naive_favorite_kill_test(
        self, synthetic_enriched: pl.DataFrame
    ) -> None:
        longshots = phantom_longshot_audit(synthetic_enriched, min_odds=5.0)
        all_ls = longshots.filter(pl.col("cohort") == "ALL").to_dicts()[0]
        assert all_ls["n_selections"] > 0
        # Multiplicative systematically overstates longshot probability relative to Shin.
        assert all_ls["mean_p_mult"] > all_ls["mean_p_shin"]
        assert all_ls["mult_minus_shin"] > 0.0

        favs = naive_favorite_kill_test(synthetic_enriched, min_prob=0.65)
        top5_fav = favs.filter(pl.col("cohort") == "top_5").to_dicts()[0]
        assert top5_fav["n_bets"] == 3
        assert top5_fav["win_rate"] == pytest.approx(2.0 / 3.0)
        assert top5_fav["realized_roi_open"] < 0.0
        assert top5_fav["mean_clv_vs_close_shin"] < 0.0

        all_fav = favs.filter(pl.col("cohort") == "ALL").to_dicts()[0]
        assert all_fav["n_bets"] == 4
        assert all_fav["win_rate"] == pytest.approx(0.75)

    def test_calibration_benchmark(self, synthetic_enriched: pl.DataFrame) -> None:
        bench = calibration_benchmark(synthetic_enriched)
        assert bench.height == 4
        assert set(bench["model"].to_list()) == {
            "pinnacle_close_shin",
            "pinnacle_open_shin",
            "pinnacle_open_mult",
            "club_elo_1x2",
        }
        losses = bench["log_loss"].to_list()
        assert losses == sorted(losses)
