"""Unit tests for t60_lab quantitative primitives, ingestion, PIT joins, and kill-test."""

from __future__ import annotations

import datetime as dt
import math
from pathlib import Path

import httpx
import polars as pl
import pytest

from t60_lab.datasets import (
    DEFAULT_SEASONS,
    LEAGUE_COHORTS,
    build_entity_resolution_map,
    compute_pit_elo,
    decode_csv_bytes,
    entity_resolution_audit,
    join_club_elo_pit,
    load_club_elo_for_matches,
    normalize_team_name,
    parse_club_elo_csv,
    parse_fd_date,
    parse_football_data_csv,
    save_parquet,
    season_start_dates,
)
from t60_lab.kill_test import (
    REPORT_COLUMN_LABELS,
    calibration_benchmark,
    enrich_with_devigged_probs,
    format_report_table,
    league_vig_summary,
    line_movement_summary,
    naive_favorite_kill_test,
    phantom_longshot_audit,
    rank_target_leagues,
)
from t60_lab.quant import (
    baker_mchale_kelly_stake,
    closing_line_value,
    devig_consensus_worst_case,
    devig_multiplicative,
    devig_power,
    devig_shin,
    elo_1x2_probs,
    elo_expected_and_update,
    elo_mean_revert,
    ev_quarter_line,
    ev_whole_line,
    fractional_kelly_stake,
    kelly_quarter_line_exact,
    kelly_whole_line_push,
    multiclass_brier_score,
    multiclass_log_loss,
    overround,
    settle_1x2_profit,
    settle_asian_handicap_profit,
    settle_totals_profit,
)
from t60_lab.strategies import odds_band_diagnostic, run_strategy_lab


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

    def test_power_devig_extreme_and_nonconvergence_guard(self) -> None:
        probs, k = devig_power([1.0000001, 1.0000001])
        assert k > 1e6
        assert sum(probs) == pytest.approx(1.0, abs=1e-6)
        assert probs == pytest.approx([0.5, 0.5], abs=1e-6)

        with pytest.raises(ValueError, match="converge"):
            devig_power([1.0000001, 1.0000001], max_iter=1)

        with pytest.raises(ValueError, match="converge"):
            devig_shin([1.0000001, 1.0000001, 1.0000001], max_iter=1)

    @pytest.mark.parametrize(
        "bad_probs",
        [
            [[0.5, 0.6, 0.1]],  # sums to 1.2
            [[-0.1, 0.6, 0.5]],  # negative
            [[float("nan"), 0.5, 0.5]],  # NaN
            [[float("inf"), 0.0, 0.0]],  # Inf
        ],
    )
    def test_scoring_rules_validate_probability_rows(
        self, bad_probs: list[list[float]]
    ) -> None:
        with pytest.raises(ValueError):
            multiclass_brier_score(bad_probs, [0])
        with pytest.raises(ValueError):
            multiclass_log_loss(bad_probs, [0])

    def test_settle_1x2_ah_and_totals_vectors(self) -> None:
        assert settle_1x2_profit("H", "H", 2.15) == pytest.approx(1.15)
        assert settle_1x2_profit("D", "H", 3.40) == pytest.approx(-1.0)

        # Math Vettor Round 1 AH vectors at O=1.90
        ah_cases = [
            (-1.50, 2, 0, 0.90, -1.00),
            (-1.25, 1, 0, -0.50, 0.45),
            (-1.00, 1, 0, 0.00, 0.00),
            (-0.75, 1, 0, 0.45, -0.50),
            (-0.25, 1, 1, -0.50, 0.45),
            (0.25, 1, 1, 0.45, -0.50),
            (0.75, 0, 1, -0.50, 0.45),
            (1.25, 0, 1, 0.45, -0.50),
        ]
        for home_line, fthg, ftag, exp_h, exp_a in ah_cases:
            assert settle_asian_handicap_profit("H", home_line, fthg, ftag, 1.90) == pytest.approx(
                exp_h, abs=1e-12
            )
            assert settle_asian_handicap_profit("A", home_line, fthg, ftag, 1.90) == pytest.approx(
                exp_a, abs=1e-12
            )

        # Full AH zero-sum symmetry across 91 cases at fair odds O=2.0
        n_cases = 0
        for step in range(-6, 7):  # -1.50 to +1.50 in 0.25 increments (13 lines)
            line = step * 0.25
            for diff in range(-3, 4):  # 7 goal diffs -> 91 cases
                fthg, ftag = (diff, 0) if diff >= 0 else (0, -diff)
                p_h = settle_asian_handicap_profit("H", line, fthg, ftag, 2.0)
                p_a = settle_asian_handicap_profit("A", line, fthg, ftag, 2.0)
                assert p_h + p_a == pytest.approx(0.0, abs=1e-12)
                n_cases += 1
        assert n_cases == 91

        # Totals vectors at O=1.90
        assert settle_totals_profit("O", 2.25, 1, 1, 1.90) == pytest.approx(-0.50)
        assert settle_totals_profit("U", 2.25, 1, 1, 1.90) == pytest.approx(0.45)
        assert settle_totals_profit("O", 2.75, 2, 1, 1.90) == pytest.approx(0.45)
        assert settle_totals_profit("U", 2.75, 2, 1, 1.90) == pytest.approx(-0.50)
        assert settle_totals_profit("O", 2.00, 1, 1, 1.90) == pytest.approx(0.0)
        assert settle_totals_profit("U", 2.00, 1, 1, 1.90) == pytest.approx(0.0)

        with pytest.raises(ValueError, match="0.25"):
            settle_asian_handicap_profit("H", -0.30, 1, 0, 1.90)

    def test_ev_push_kelly_quarter_kelly_and_baker_mchale(self) -> None:
        assert ev_whole_line(0.42, 0.30, 1.80) == pytest.approx(0.036, abs=1e-12)
        assert ev_quarter_line(-0.02, 0.08) == pytest.approx(0.03, abs=1e-12)
        assert kelly_whole_line_push(0.42, 0.30, 1.80) == pytest.approx(0.0625, abs=1e-12)
        assert kelly_whole_line_push(0.30, 0.50, 1.80) == 0.0

        f_hl = kelly_quarter_line_exact(0.44, 0.26, 0.30, 2.10, half_kind="half_loss")
        assert f_hl == pytest.approx(0.060985, abs=1e-6)
        f_hw = kelly_quarter_line_exact(0.35, 0.28, 0.37, 1.90, half_kind="half_win")
        assert f_hw == pytest.approx(0.097929, abs=1e-6)
        assert kelly_quarter_line_exact(0.20, 0.30, 0.50, 1.90, half_kind="half_loss") == 0.0

        # Baker-McHale: p=0.55, O=2.00, sigma_p=0.05 -> f_K=0.10, c_BM=0.50, f_BM=0.05
        assert baker_mchale_kelly_stake(0.55, 2.00, 0.05, max_nav_cap=0.10) == pytest.approx(
            0.05, abs=1e-12
        )
        assert baker_mchale_kelly_stake(0.55, 2.00, 0.05, max_nav_cap=0.02) == pytest.approx(
            0.02, abs=1e-12
        )
        assert baker_mchale_kelly_stake(0.45, 2.00, 0.05) == 0.0

    def test_elo_update_vectors_and_mean_reversion(self) -> None:
        _, _, d_31_wfe = elo_expected_and_update(
            1600.0, 1500.0, 3, 1, home_adv=65.0, k_factor=20.0,
            expected_mode="standard", gd_mode="wfe",
        )
        assert d_31_wfe == pytest.approx(8.3677, abs=1e-4)

        _, _, d_31_538 = elo_expected_and_update(
            1600.0, 1500.0, 3, 1, home_adv=65.0, k_factor=20.0,
            expected_mode="standard", gd_mode="fivethirtyeight",
        )
        assert d_31_538 == pytest.approx(5.7010, abs=1e-4)

        _, _, d_11 = elo_expected_and_update(
            1600.0, 1500.0, 1, 1, home_adv=65.0, k_factor=20.0,
            expected_mode="standard", gd_mode="wfe",
        )
        assert d_11 == pytest.approx(-4.4216, abs=1e-4)

        _, _, d_02_wfe = elo_expected_and_update(
            1600.0, 1500.0, 0, 2, home_adv=65.0, k_factor=20.0,
            expected_mode="standard", gd_mode="wfe",
        )
        assert d_02_wfe == pytest.approx(-21.6323, abs=1e-4)

        _, _, d_02_538 = elo_expected_and_update(
            1600.0, 1500.0, 0, 2, home_adv=65.0, k_factor=20.0,
            expected_mode="standard", gd_mode="fivethirtyeight",
        )
        assert d_02_538 == pytest.approx(-17.1283, abs=1e-4)

        assert elo_mean_revert(1800.0, target=1500.0, rho=0.25) == pytest.approx(1725.0, abs=1e-12)

    def test_round2_guards_bool_goals_bool_class_and_elo_overflow(self) -> None:
        # Reject bool class index in scoring rules
        probs = [[0.7, 0.2, 0.1]]
        for bad_actual in (True, False, 0.5):
            with pytest.raises(ValueError, match="bool|int"):
                multiclass_brier_score(probs, [bad_actual])  # type: ignore[list-item]
            with pytest.raises(ValueError, match="bool|int"):
                multiclass_log_loss(probs, [bad_actual])  # type: ignore[list-item]

        # Reject bool and negative goals in settlement helpers
        for bad_g in (True, False, -1, 1.5):
            with pytest.raises(ValueError):
                settle_asian_handicap_profit("H", -0.5, bad_g, 0, 1.90)  # type: ignore[arg-type]
            with pytest.raises(ValueError):
                settle_asian_handicap_profit("H", -0.5, 0, bad_g, 1.90)  # type: ignore[arg-type]
            with pytest.raises(ValueError):
                settle_totals_profit("O", 2.5, bad_g, 0, 1.90)  # type: ignore[arg-type]
            with pytest.raises(ValueError):
                settle_totals_profit("O", 2.5, 0, bad_g, 1.90)  # type: ignore[arg-type]

        # Extreme negative & positive Elo diff must not raise OverflowError in standard mode
        nh, na, d_neg = elo_expected_and_update(
            0.0, 200_000.0, 1, 0, home_adv=0.0, k_factor=20.0,
            expected_mode="standard", gd_mode="none",
        )
        assert math.isfinite(nh) and math.isfinite(na)
        assert d_neg == pytest.approx(20.0, abs=1e-12)

        nh2, na2, d_pos = elo_expected_and_update(
            200_000.0, 0.0, 0, 1, home_adv=0.0, k_factor=20.0,
            expected_mode="standard", gd_mode="none",
        )
        assert math.isfinite(nh2) and math.isfinite(na2)
        assert d_pos == pytest.approx(-20.0, abs=1e-12)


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

        # Strict eh.elo_from < match_date prevents same-day-only row from leaking
        only_same_day = parse_club_elo_csv(
            "Rank,Club,Country,Level,Elo,From,To\n"
            "1,Forest,ENG,1,1700.0,2024-08-10,2024-08-20\n"
        )
        joined_strict = join_club_elo_pit(matches, only_same_day, entity_map)
        assert joined_strict["home_elo"][0] is None

        # Overlapping strictly pre-match intervals must pick the FRESHEST (DESC), not oldest stale
        overlap_pre = parse_club_elo_csv(
            "Rank,Club,Country,Level,Elo,From,To\n"
            "1,Forest,ENG,1,1600.0,2024-08-01,2024-08-10\n"
            "1,Forest,ENG,1,1625.0,2024-08-05,2024-08-10\n"
            "1,Forest,ENG,1,1690.0,2024-08-10,2024-08-20\n"
            "2,Man City,ENG,1,1950.0,2024-08-01,2024-08-10\n"
        )
        joined_fresh = join_club_elo_pit(matches, overlap_pre, entity_map)
        assert joined_fresh["home_elo"][0] == pytest.approx(1625.0)
        assert joined_fresh["home_elo_from"][0] == dt.date(2024, 8, 5)

    def test_compute_pit_elo_zero_lookahead_and_warmup(self) -> None:
        warmup = pl.DataFrame(
            {
                "season": ["2021"], "div": ["E0"], "cohort": ["top_5"], "country": ["ENG"],
                "league_name": ["Premier League"], "match_date": [dt.date(2021, 5, 1)],
                "kickoff_time": ["15:00"], "home_team": ["Alpha"], "away_team": ["Beta"],
                "fthg": [3], "ftag": [0], "ftr": ["H"],
            }
        )
        target_a = pl.DataFrame(
            {
                "season": ["2122", "2122"],
                "div": ["E0", "E0"],
                "cohort": ["top_5", "top_5"],
                "country": ["ENG", "ENG"],
                "league_name": ["Premier League", "Premier League"],
                "match_date": [dt.date(2021, 8, 15), dt.date(2021, 8, 22)],
                "kickoff_time": ["15:00", "15:00"],
                "home_team": ["Alpha", "Beta"],
                "away_team": ["Beta", "Alpha"],
                "fthg": [1, 0],
                "ftag": [1, 4],
                "ftr": ["D", "A"],
            }
        )
        # Mutate the LATER match score drastically — earlier match's pre-match Elo MUST be identical
        target_b = target_a.with_columns(
            pl.when(pl.col("match_date") == dt.date(2021, 8, 22))
            .then(pl.lit(9))
            .otherwise(pl.col("fthg"))
            .alias("fthg")
        )
        pit_a, hist_a, map_a = compute_pit_elo(target_a, warmup_matches_df=warmup)
        pit_b, _, _ = compute_pit_elo(target_b, warmup_matches_df=warmup)
        assert pit_a["elo_source"].to_list() == ["built_in_pit_elo", "built_in_pit_elo"]
        assert pit_a["home_elo"][0] == pytest.approx(pit_b["home_elo"][0], abs=1e-12)
        assert pit_a["away_elo"][0] == pytest.approx(pit_b["away_elo"][0], abs=1e-12)
        # Warmup ran + mean reversion applied -> Alpha starts 2122 above Beta
        assert pit_a["home_elo"][0] > pit_a["away_elo"][0]
        assert hist_a.height > 0
        assert map_a.filter(~pl.col("matched")).height == 0

        # Strict interval invariant: home_elo_from < match_date <= home_elo_to
        assert (pit_a["home_elo_from"] < pit_a["match_date"]).all()
        assert (pit_a["match_date"] <= pit_a["home_elo_to"]).all()

        # Overlapping warmup raises ValueError to block look-ahead
        with pytest.raises(ValueError, match="look-ahead"):
            compute_pit_elo(
                target_a,
                warmup_matches_df=warmup.with_columns(
                    pl.lit(dt.date(2021, 8, 15)).alias("match_date")
                ),
            )

    def test_compute_pit_elo_promotion_reversion_anchor_and_unplayed_last_date(self) -> None:
        # Team "Promoted" plays in E1 (base 1400) in 2324, then is promoted to E0 (base 1600)
        # in 2425. Season reversion MUST anchor to E1 (1400), NOT E0 (1600).
        matches = pl.DataFrame(
            {
                "season": ["2324", "2425", "2425"],
                "div": ["E1", "E0", "E0"],
                "cohort": ["secondary_5", "top_5", "top_5"],
                "country": ["ENG", "ENG", "ENG"],
                "league_name": ["EFL Championship", "Premier League", "Premier League"],
                "match_date": [dt.date(2024, 5, 1), dt.date(2024, 8, 10), dt.date(2024, 8, 17)],
                "kickoff_time": ["15:00", "15:00", "15:00"],
                "home_team": ["Promoted", "Promoted", "Giant"],
                "away_team": ["ChampPeer", "Giant", "Promoted"],
                "fthg": [1, None, 2],
                "ftag": [1, None, 0],
                "ftr": ["D", None, "H"],
            }
        )
        base_map = {"E0": 1600.0, "E1": 1400.0}
        pit_df, _, _ = compute_pit_elo(
            matches,
            league_base_elos=base_map,
            home_adv=0.0,
            k_factor=20.0,
            season_reversion=0.25,
        )
        # After a draw between two equal E1 teams (1400 vs 1400, hfa=0), rating stays 1400.0.
        # Anchoring reversion to prev_div (E1=1400) yields 1400.0 (NO +50 windfall to 1450.0).
        assert pit_df["home_elo"][1] == pytest.approx(1400.0, abs=1e-12)
        # Unplayed fixture on 2024-08-10 must NOT advance last_date from 2024-05-01.
        assert pit_df["away_elo_from"][2] == dt.date(2024, 5, 1)
        # Once Giant plays in E0 on 2024-08-10 (unplayed), its last_date is also NOT advanced.
        assert pit_df["home_elo_from"][2] == dt.date(2024, 8, 16)

        # Symmetric relegation case: E0 (1600) -> E1 (1400) MUST anchor to E0 (1600), no -50 drop.
        rel_matches = pl.DataFrame(
            {
                "season": ["2324", "2425"],
                "div": ["E0", "E1"],
                "cohort": ["top_5", "secondary_5"],
                "country": ["ENG", "ENG"],
                "league_name": ["Premier League", "EFL Championship"],
                "match_date": [dt.date(2024, 5, 1), dt.date(2024, 8, 10)],
                "kickoff_time": ["15:00", "15:00"],
                "home_team": ["Relegated", "ChampPeer"],
                "away_team": ["PLPeer", "Relegated"],
                "fthg": [1, 1],
                "ftag": [1, 1],
                "ftr": ["D", "D"],
            }
        )
        pit_rel, _, _ = compute_pit_elo(
            rel_matches,
            league_base_elos=base_map,
            home_adv=0.0,
            k_factor=20.0,
            season_reversion=0.25,
        )
        assert pit_rel["away_elo"][1] == pytest.approx(1600.0, abs=1e-12)

        # Multi-season double promotion (E2=1200 -> E1=1400 -> E0=1600) anchors each step to
        # the previous season's division target (with k=0 so only reversion moves the rating).
        double_promo = pl.DataFrame(
            {
                "season": ["2324", "2425", "2526"],
                "div": ["E2", "E1", "E0"],
                "cohort": ["secondary_5", "secondary_5", "top_5"],
                "country": ["ENG", "ENG", "ENG"],
                "league_name": ["League One", "EFL Championship", "Premier League"],
                "match_date": [dt.date(2024, 5, 1), dt.date(2024, 8, 10), dt.date(2025, 8, 10)],
                "kickoff_time": ["15:00", "15:00", "15:00"],
                "home_team": ["Riser", "Riser", "Riser"],
                "away_team": ["P2", "P1", "P0"],
                "fthg": [1, 1, 1],
                "ftag": [1, 1, 1],
                "ftr": ["D", "D", "D"],
            }
        )
        pit_dp, _, _ = compute_pit_elo(
            double_promo,
            league_base_elos={"E0": 1600.0, "E1": 1400.0, "E2": 1200.0},
            home_adv=0.0,
            k_factor=0.0,
            season_reversion=0.25,
        )
        # 2324: 1200; 2425: revert(1200->E2=1200)=1200; 2526: revert(1200->E1=1400)=1250
        assert pit_dp["home_elo"].to_list() == pytest.approx([1200.0, 1200.0, 1250.0], abs=1e-12)

    def test_load_club_elo_fail_fast_abort(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        calls = 0

        def _failing_get(self: httpx.Client, url: str, **kwargs: object) -> httpx.Response:
            nonlocal calls
            calls += 1
            raise httpx.ConnectTimeout("simulated timeout")

        monkeypatch.setattr(httpx.Client, "get", _failing_get)
        matches = pl.DataFrame(
            {
                "cohort": ["top_5"], "div": ["E0"], "country": ["ENG"],
                "home_team": ["Arsenal"], "away_team": ["Chelsea"],
            }
        )
        hist, emap = load_club_elo_for_matches(
            matches, cache_dir=tmp_path, seasons=("2122", "2223", "2324", "2425", "2526"),
            timeout=1.0, max_consecutive_failures=2,
        )
        assert calls == 2
        assert hist.height == 0
        assert emap.filter(pl.col("matched")).height == 0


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

    def test_nan_elo_guard_common_support_and_labels(
        self, synthetic_enriched: pl.DataFrame
    ) -> None:
        # Polars NaN in home_elo must become null elo_p_h instead of raising ValueError
        with_nan = synthetic_enriched.with_columns(
            pl.when(pl.col("home_team") == "Arsenal")
            .then(pl.lit(float("nan")))
            .otherwise(pl.col("home_elo"))
            .alias("home_elo"),
            pl.lit("built_in_pit_elo").alias("elo_source"),
        ).drop(["elo_p_h", "elo_p_d", "elo_p_a"])
        # Re-enrich from scratch on raw columns
        raw_cols = [
            c
            for c in with_nan.columns
            if not c.startswith(("pin_", "b365_open_vig", "b365_close_vig"))
        ]
        re_enriched = enrich_with_devigged_probs(with_nan.select(raw_cols))
        assert re_enriched.filter(pl.col("home_team") == "Arsenal")["elo_p_h"][0] is None

        bench = calibration_benchmark(re_enriched)
        assert "built_in_pit_elo_1x2" in bench["model"].to_list()
        # Common-support intersection: every model scored on the exact same 4 non-NaN matches
        assert bench["n_matches"].to_list() == [4, 4, 4, 4]

        # All report labels unique & format_report_table preserves input
        assert len(REPORT_COLUMN_LABELS) == len(set(REPORT_COLUMN_LABELS.values()))
        # Round 2 label unit clarity checks
        assert "Share of Matches" in REPORT_COLUMN_LABELS["match_steam_gt_3pct"]
        assert "Share of Matches" in REPORT_COLUMN_LABELS["match_steam_gt_5pct"]
        assert "Probability Move" in REPORT_COLUMN_LABELS["mean_abs_move"]
        assert "Probability Move" in REPORT_COLUMN_LABELS["max_outcome_abs_move_mean"]
        assert "Probability Move" in REPORT_COLUMN_LABELS["mean_abs_move_pct"]
        assert "(pp)" in REPORT_COLUMN_LABELS["mean_abs_move_pct"]
        assert "(pp)" not in REPORT_COLUMN_LABELS["mean_abs_move"]
        assert "Heuristic" in REPORT_COLUMN_LABELS["move_to_vig_ratio"]
        formatted = format_report_table(bench)
        assert "Probability Model" in formatted.columns
        assert "model" in bench.columns

    def test_rank_target_leagues_same_market_columns(
        self, synthetic_enriched: pl.DataFrame
    ) -> None:
        vig = league_vig_summary(synthetic_enriched)
        move = line_movement_summary(synthetic_enriched)
        ranking = rank_target_leagues(vig, move)
        assert "move_to_vig_ratio" in ranking.columns
        assert "oracle_early_clv_upper_bound" in ranking.columns
        assert "headroom_minus_vig" not in ranking.columns
        # vig_hurdle matches same-market 1X2 close margin (not AH)
        assert ranking["vig_hurdle"].to_list() == pytest.approx(
            ranking["pin_1x2_close_vig_mean"].to_list(), abs=1e-12
        )

    def test_strategy_lab_zero_lookahead_and_odds_bands(
        self, synthetic_enriched: pl.DataFrame
    ) -> None:
        full_df = synthetic_enriched.with_columns(
            pl.lit(2).alias("fthg"),
            pl.lit(1).alias("ftag"),
            pl.lit(-0.75).alias("ahh"),
            (pl.col("psh") * 1.03).alias("maxh"),
            (pl.col("psd") * 1.03).alias("maxd"),
            (pl.col("psa") * 1.03).alias("maxa"),
        )
        scorecard_a = run_strategy_lab(full_df)
        assert scorecard_a.height > 0
        expected_ids = {
            "A1_naive_favorite",
            "A2_value_favorite",
            "A3_ah_favorite",
            "A4_favorite_elo_gap",
            "B1_market_outlier_proxy",
            "B2_soft_lag_b365",
            "B4_flb_fav_lt_1_5",
            "B4_flb_longshot_ge_5_0",
            "C1_filtered_home_underdog",
            "C2_filtered_draw",
            "D1_pit_elo_value",
            "E4_hybrid_best_of_both",
            "E4_hybrid_kelly_020x",
            "B1a_outlier_fav_lt_2_0",
            "B1b_outlier_mid_lt_3_0",
            "B1c_outlier_ah_max",
            "B1d_outlier_ou25_max",
            "B2a_soft_lag_b365_lt_3_0",
            "D2_dc_shots_1x2",
            "D3_dc_shots_ah",
            "D4_dc_shots_ou25",
            "E5_hybrid_dc_price_shop",
        }
        assert set(scorecard_a["strategy_id"].to_list()) == expected_ids

        # Flip closing odds dramatically — selection count & flat ROI MUST NOT change
        flipped = full_df.with_columns(
            (1.0 - pl.col("pin_close_shin_h")).alias("pin_close_shin_h"),
            (1.0 - pl.col("pin_close_shin_a")).alias("pin_close_shin_a"),
        )
        scorecard_b = run_strategy_lab(flipped)
        a_all = scorecard_a.filter(pl.col("split") == "ALL").sort("strategy_id")
        b_all = scorecard_b.filter(pl.col("split") == "ALL").sort("strategy_id")
        assert a_all["n_bets"].to_list() == b_all["n_bets"].to_list()
        assert a_all["total_units"].to_list() == pytest.approx(
            b_all["total_units"].to_list(), abs=1e-12
        )

        # AH favorite omits 1X2 CLV
        ah_row = a_all.filter(pl.col("strategy_id") == "A3_ah_favorite").to_dicts()[0]
        assert ah_row["n_bets"] == 5
        assert ah_row["mean_clv_vs_close_shin"] is None

        bands = odds_band_diagnostic(full_df)
        assert bands.height > 0
        assert "ALL" in bands["split"].to_list()

        # Empty DataFrame handled cleanly
        empty_sc = run_strategy_lab(full_df.head(0))
        assert empty_sc.height == 0
        assert odds_band_diagnostic(full_df.head(0)).height == 0

        # NaN, negative, and non-integer Float64 scores are safely skipped (no crash/truncation)
        bad_scores_df = full_df.head(3).with_columns(
            pl.Series("fthg", [float("nan"), 1.5, -1.0], dtype=pl.Float64),
            pl.Series("ftag", [0.0, 0.0, 0.0], dtype=pl.Float64),
        )
        bad_sc = run_strategy_lab(bad_scores_df)
        bad_ah = bad_sc.filter(
            (pl.col("strategy_id") == "A3_ah_favorite") & (pl.col("split") == "ALL")
        ).to_dicts()[0]
        assert bad_ah["n_bets"] == 0

        # Invalid kelly_bankroll_units raises ValueError
        with pytest.raises(ValueError, match="kelly_bankroll_units"):
            run_strategy_lab(full_df, kelly_bankroll_units=0.0)

        # E4_hybrid_kelly_020x caveat documents unweighted averages & independent binary Kelly
        kelly_caveat = scorecard_a.filter(
            (pl.col("strategy_id") == "E4_hybrid_kelly_020x") & (pl.col("split") == "ALL")
        )["data_caveat"][0]
        assert "unweighted" in kelly_caveat
        assert "mean_clv_vs_close_shin" in kelly_caveat
        assert "mean_odds" in kelly_caveat
        assert "independent binary Kelly" in kelly_caveat


class TestStrategyLabV2AndDixonColes:
    def test_dixon_coles_score_matrix_math_and_clamping(self) -> None:
        from t60_lab.quant import (
            dixon_coles_score_matrix,
            score_matrix_1x2_probs,
            score_matrix_ah_ev,
            score_matrix_ou_ev,
            score_matrix_ou_probs,
        )

        mat = dixon_coles_score_matrix(1.6, 1.1, rho=-0.05, max_goals=10)
        total = sum(sum(r) for r in mat)
        assert math.isclose(total, 1.0, abs_tol=1e-12)
        p1x2 = score_matrix_1x2_probs(mat)
        assert math.isclose(sum(p1x2), 1.0, abs_tol=1e-12)
        p_o, p_push, p_u = score_matrix_ou_probs(mat, line=2.5)
        assert p_push == 0.0
        assert math.isclose(p_o + p_u, 1.0, abs_tol=1e-12)

        # rho=0 matches independent Poisson exactly after truncation normalization
        mat0 = dixon_coles_score_matrix(1.5, 1.2, rho=0.0, max_goals=10)
        assert math.isclose(mat0[0][0] / mat0[0][1], 1.0 / 1.2, rel_tol=1e-12)

        # Extreme rho clamps cleanly without negative cells
        mat_ext = dixon_coles_score_matrix(2.5, 2.0, rho=-5.0, max_goals=8)
        assert all(cell > 0.0 for row in mat_ext for cell in row)
        assert math.isclose(sum(sum(r) for r in mat_ext), 1.0, abs_tol=1e-12)

        # Hand-check AH & OU EV against direct sum over score matrix
        ah_ev_h = score_matrix_ah_ev(mat, "H", -0.25, 1.95)
        ah_ev_a = score_matrix_ah_ev(mat, "A", -0.25, 1.95)
        assert math.isfinite(ah_ev_h) and math.isfinite(ah_ev_a)
        ou_ev_o = score_matrix_ou_ev(mat, "O", 2.5, 1.0 / p_o)
        assert math.isclose(ou_ev_o, 0.0, abs_tol=1e-12)

        # Reject invalid inputs
        with pytest.raises(ValueError):
            dixon_coles_score_matrix(0.0, 1.0)
        with pytest.raises(ValueError):
            dixon_coles_score_matrix(True, 1.0)  # type: ignore[arg-type]

    def test_compute_pit_dc_shots_shuffle_invariance_and_zero_lookahead(self) -> None:
        from t60_lab.models import compute_pit_dc_shots_probs

        df = pl.DataFrame(
            {
                "season": ["2425"] * 6,
                "div": ["E0"] * 6,
                "match_date": [
                    dt.date(2024, 8, 17),
                    dt.date(2024, 8, 24),
                    dt.date(2024, 8, 31),
                    dt.date(2024, 9, 7),
                    dt.date(2024, 9, 14),
                    dt.date(2024, 9, 21),
                ],
                "kickoff_time": ["15:00"] * 6,
                "home_team": ["A", "B", "A", "B", "A", "B"],
                "away_team": ["B", "A", "B", "A", "B", "A"],
                "fthg": [2, 0, 3, 1, 2, 1],
                "ftag": [0, 2, 1, 2, 0, 2],
                "home_shots": [18, 6, 20, 9, 15, 8],
                "away_shots": [5, 17, 6, 15, 4, 16],
                "home_sot": [8, 2, 9, 3, 7, 3],
                "away_sot": [1, 7, 2, 6, 1, 7],
            }
        )
        out_a = compute_pit_dc_shots_probs(df, min_team_matches=3)
        shuffled = df.sample(fraction=1.0, shuffle=True, seed=42)
        out_b = compute_pit_dc_shots_probs(shuffled, min_team_matches=3).sort("match_date")
        assert out_a["dc_shots_p_h"].to_list() == pytest.approx(
            out_b["dc_shots_p_h"].to_list(), abs=1e-12
        )
        assert out_a["dc_shots_ready"].to_list() == [False, False, False, True, True, True]

        # Mutating match 5 & 6 results/shots MUST NOT alter predictions for matches 1..4
        mutated = df.with_columns(
            pl.when(pl.col("match_date") >= dt.date(2024, 9, 14))
            .then(pl.lit(9))
            .otherwise(pl.col("fthg"))
            .alias("fthg"),
            pl.when(pl.col("match_date") >= dt.date(2024, 9, 14))
            .then(pl.lit(40))
            .otherwise(pl.col("home_shots"))
            .alias("home_shots"),
        )
        out_mut = compute_pit_dc_shots_probs(mutated, min_team_matches=3)
        assert out_a["dc_shots_p_h"].to_list()[:4] == pytest.approx(
            out_mut["dc_shots_p_h"].to_list()[:4], abs=1e-12
        )

    def test_c2_draw_diagnostic_and_shot_coverage_audit(self) -> None:
        from t60_lab.datasets import parse_football_data_csv
        from t60_lab.strategies import c2_draw_league_diagnostic, shot_stats_coverage_audit

        csv_text = (
            "Date,Time,HomeTeam,AwayTeam,FTHG,FTAG,FTR,HTHG,HTAG,HS,AS,HST,AST,HC,AC,HR,AR,"
            "PSH,PSD,PSA,PSCH,PSCD,PSCA,B365H,B365D,B365A,MaxH,MaxD,MaxA,"
            "P>2.5,P<2.5,Max>2.5,Max<2.5,B365>2.5,B365<2.5,"
            "AHh,PAHH,PAHA,MaxAHH,MaxAHA,B365AHH,B365AHA\n"
            "17/08/2024,15:00,Arsenal,Chelsea,1,1,D,0,0,12,11,5,4,6,5,0,0,"
            "2.60,3.20,2.90,2.55,3.25,2.95,2.50,3.15,2.85,2.70,3.30,3.00,"
            "1.90,1.98,1.96,2.04,1.88,1.92,-0.25,1.92,1.98,1.97,2.03,1.90,1.94\n"
            "24/08/2024,15:00,Chelsea,Arsenal,2,1,H,1,0,14,9,6,3,7,4,0,0,"
            "2.50,3.30,2.95,2.45,3.35,3.00,2.40,3.25,2.90,2.60,3.40,3.05,"
            "1.85,2.02,1.91,2.08,1.83,1.96,0.00,1.90,1.98,1.95,2.04,1.88,1.92\n"
        )
        parsed = parse_football_data_csv(csv_text, season="2425", div="E0")
        cov = shot_stats_coverage_audit(parsed)
        assert cov["shots_pct"][0] == pytest.approx(100.0)
        assert cov["sot_pct"][0] == pytest.approx(100.0)
        assert cov["max_ah_pct"][0] == pytest.approx(100.0)
        assert cov["max_ou25_pct"][0] == pytest.approx(100.0)

        enriched = enrich_with_devigged_probs(
            parsed.with_columns(
                pl.lit(1500.0).alias("home_elo"),
                pl.lit(1565.0).alias("away_elo"),
            )
        )
        c2_df = c2_draw_league_diagnostic(enriched)
        all_row = c2_df.filter(pl.col("split") == "ALL").to_dicts()[0]
        assert all_row["n_bets"] == 2
        assert math.isclose(all_row["win_rate"], 0.5, abs_tol=1e-12)
        assert math.isclose(all_row["total_units"], 1.20, abs_tol=1e-12)  # (3.20-1) + (-1)
        assert math.isclose(all_row["flat_roi"], 0.60, abs_tol=1e-12)
        assert all_row["roi_se"] == pytest.approx(1.60, abs=1e-12)
        assert all_row["z_score_vs_zero"] == pytest.approx(0.60 / 1.60, abs=1e-12)
        assert all_row["z_score_vs_clv"] is not None

    def test_palpable_error_max_odds_guard_rejects_22_typo(self) -> None:
        df = pl.DataFrame(
            {
                "season": ["2526"],
                "div": ["E0"],
                "cohort": ["top_5"],
                "country": ["ENG"],
                "league_name": ["Premier League"],
                "match_date": [dt.date(2025, 11, 29)],
                "home_team": ["Brentford"],
                "away_team": ["Burnley"],
                "fthg": [1],
                "ftag": [2],
                "ftr": ["A"],
                "psh": [1.85],
                "psd": [3.50],
                "psa": [4.50],
                "psch": [1.85],
                "pscd": [3.50],
                "psca": [4.50],
                "ahh": [-0.5],
                "pahh": [2.03],
                "paha": [1.85],
                "max_ahh": [2.05],
                "max_aha": [22.0],  # real Nov 2025 Football-Data.co.uk typo!
                "p_over_25": [1.85],
                "p_under_25": [1.95],
                "max_over_25": [1.90],
                "max_under_25": [3.00],  # >1.25x typo
            }
        )
        enr = enrich_with_devigged_probs(df)
        sc = run_strategy_lab(enr)
        b1c = sc.filter(
            (pl.col("strategy_id") == "B1c_outlier_ah_max") & (pl.col("split") == "ALL")
        ).to_dicts()[0]
        b1d = sc.filter(
            (pl.col("strategy_id") == "B1d_outlier_ou25_max") & (pl.col("split") == "ALL")
        ).to_dicts()[0]
        assert b1c["n_bets"] == 0
        assert b1d["n_bets"] == 0


