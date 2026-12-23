"""Zero-look-ahead Walk-Forward Strategy Lab for Phase 0 comparative backtesting.

All entry decisions strictly use opening odds (``PSH/D/A``, ``B365H/D/A``, ``MaxH/D/A``,
opening ``AHh/PAHH/PAHA``) and pre-match point-in-time Elo probabilities. Closing Pinnacle
lines (``PSCH/CD/CA``) are used exclusively for post-hoc Closing Line Value (CLV) evaluation.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import polars as pl

from t60_lab.quant import (
    closing_line_value,
    devig_consensus_worst_case,
    dixon_coles_score_matrix,
    fractional_kelly_stake,
    score_matrix_ah_ev,
    settle_1x2_profit,
    settle_asian_handicap_profit,
    settle_totals_profit,
)

DEFAULT_TRAIN_SEASONS: tuple[str, ...] = ("2122", "2223", "2324")
DEFAULT_OOS_SEASONS: tuple[str, ...] = ("2425", "2526")

SCORECARD_SCHEMA: dict[str, pl.DataType] = {
    "strategy_id": pl.Utf8,
    "strategy_name": pl.Utf8,
    "split": pl.Utf8,
    "n_bets": pl.Int64,
    "win_rate": pl.Float64,
    "mean_odds": pl.Float64,
    "flat_roi": pl.Float64,
    "total_units": pl.Float64,
    "mean_clv_vs_close_shin": pl.Float64,
    "max_drawdown_units": pl.Float64,
    "data_caveat": pl.Utf8,
}

ODDS_BAND_SCHEMA: dict[str, pl.DataType] = {
    "odds_band": pl.Utf8,
    "split": pl.Utf8,
    "n_selections": pl.Int64,
    "hit_rate": pl.Float64,
    "mean_odds": pl.Float64,
    "mean_p_mult": pl.Float64,
    "mean_p_pow": pl.Float64,
    "mean_p_shin": pl.Float64,
    "shin_bias": pl.Float64,
    "flat_roi": pl.Float64,
    "mean_clv_vs_close_shin": pl.Float64,
}

C2_DIAGNOSTIC_SCHEMA: dict[str, pl.DataType] = {
    "cohort": pl.Utf8,
    "div": pl.Utf8,
    "league_name": pl.Utf8,
    "split": pl.Utf8,
    "n_bets": pl.Int64,
    "win_rate": pl.Float64,
    "mean_odds": pl.Float64,
    "flat_roi": pl.Float64,
    "total_units": pl.Float64,
    "mean_clv_vs_close_shin": pl.Float64,
    "roi_se": pl.Float64,
    "z_score_vs_zero": pl.Float64,
    "z_score_vs_clv": pl.Float64,
}

SHOT_COVERAGE_SCHEMA: dict[str, pl.DataType] = {
    "cohort": pl.Utf8,
    "div": pl.Utf8,
    "league_name": pl.Utf8,
    "n_matches": pl.Int64,
    "shots_pct": pl.Float64,
    "sot_pct": pl.Float64,
    "max_ah_pct": pl.Float64,
    "max_ou25_pct": pl.Float64,
    "b365_ah_pct": pl.Float64,
    "b365_ou25_pct": pl.Float64,
}


def _finite_odds(val: object) -> float | None:
    if val is None:
        return None
    f = float(val)
    return f if math.isfinite(f) and f > 1.0 else None


def _finite_prob(val: object) -> float | None:
    if val is None:
        return None
    f = float(val)
    return f if math.isfinite(f) and 0.0 <= f <= 1.0 else None


def _finite_float(val: object) -> float | None:
    if val is None:
        return None
    f = float(val)
    return f if math.isfinite(f) else None


def _nonneg_int(val: object) -> int | None:
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, int):
        return val if val >= 0 else None
    f = float(val)
    if not math.isfinite(f) or f < 0.0 or not f.is_integer():
        return None
    return int(f)


def _max_drawdown(profits: Sequence[float]) -> float:
    equity = 0.0
    peak = 0.0
    max_dd = 0.0
    for p in profits:
        equity += p
        if equity > peak:
            peak = equity
        dd = peak - equity
        if dd > max_dd:
            max_dd = dd
    return max_dd


def _summarize_bets(
    bets: list[dict[str, object]],
    strategy_id: str,
    strategy_name: str,
    split_name: str,
    data_caveat: str,
) -> dict[str, object]:
    if not bets:
        return {
            "strategy_id": strategy_id,
            "strategy_name": strategy_name,
            "split": split_name,
            "n_bets": 0,
            "win_rate": None,
            "mean_odds": None,
            "flat_roi": None,
            "total_units": 0.0,
            "mean_clv_vs_close_shin": None,
            "max_drawdown_units": 0.0,
            "data_caveat": data_caveat,
        }

    n = len(bets)
    profits = [float(b["profit"]) for b in bets]
    odds_list = [float(b["odds"]) for b in bets]
    clv_list = [float(b["clv"]) for b in bets if b["clv"] is not None]
    wins = sum(1 for p in profits if p > 0.0)
    total_units = sum(profits)
    return {
        "strategy_id": strategy_id,
        "strategy_name": strategy_name,
        "split": split_name,
        "n_bets": n,
        "win_rate": wins / n,
        "mean_odds": sum(odds_list) / n,
        "flat_roi": total_units / n,
        "total_units": total_units,
        "mean_clv_vs_close_shin": (sum(clv_list) / len(clv_list)) if clv_list else None,
        "max_drawdown_units": _max_drawdown(profits),
        "data_caveat": data_caveat,
    }


def _split_label(
    season: str,
    train_set: set[str],
    oos_set: set[str],
) -> str:
    if season in train_set:
        return "2122_2324_ref"
    if season in oos_set:
        return "2425_2526_oos"
    return "other"


def _odds_band(odds: float) -> str:
    if odds < 1.50:
        return "1_<1.50"
    if odds < 2.00:
        return "2_1.50-1.99"
    if odds < 3.00:
        return "3_2.00-2.99"
    if odds < 5.00:
        return "4_3.00-4.99"
    return "5_>=5.00"


def _extract_sorted_rows(enriched_df: pl.DataFrame) -> list[dict[str, object]]:
    if enriched_df.height == 0:
        return []
    cols = set(enriched_df.columns)
    sort_cols = ["match_date"]
    working = enriched_df
    if "kickoff_time" in cols:
        working = working.with_columns(pl.col("kickoff_time").fill_null("").alias("_ko_sort"))
        sort_cols.append("_ko_sort")
    for name in ("div", "home_team", "away_team"):
        if name in cols:
            sort_cols.append(name)
    working = working.sort(sort_cols)
    return working.to_dicts()


def odds_band_diagnostic(
    enriched_df: pl.DataFrame,
    train_seasons: Sequence[str] = DEFAULT_TRAIN_SEASONS,
    oos_seasons: Sequence[str] = DEFAULT_OOS_SEASONS,
) -> pl.DataFrame:
    """Evaluate Favorite-Longshot Bias and devig skew across opening Pinnacle odds bands."""
    rows = _extract_sorted_rows(enriched_df)
    if not rows:
        return pl.DataFrame(schema=ODDS_BAND_SCHEMA)

    train_set = set(train_seasons)
    oos_set = set(oos_seasons)
    buckets: dict[tuple[str, str], list[dict[str, float | None]]] = {}

    outcome_specs = (
        (
            "H", "psh", "pin_open_mult_h", "pin_open_pow_h",
            "pin_open_shin_h", "pin_close_shin_h",
        ),
        (
            "D", "psd", "pin_open_mult_d", "pin_open_pow_d",
            "pin_open_shin_d", "pin_close_shin_d",
        ),
        (
            "A", "psa", "pin_open_mult_a", "pin_open_pow_a",
            "pin_open_shin_a", "pin_close_shin_a",
        ),
    )

    for row in rows:
        ftr = row.get("ftr")
        if ftr not in ("H", "D", "A"):
            continue
        season = str(row.get("season") or "")
        split_name = _split_label(season, train_set, oos_set)
        for out_code, o_col, mult_col, pow_col, shin_col, close_col in outcome_specs:
            odds = _finite_odds(row.get(o_col))
            p_shin = _finite_prob(row.get(shin_col))
            if odds is None or p_shin is None:
                continue
            p_mult = _finite_prob(row.get(mult_col))
            p_pow = _finite_prob(row.get(pow_col))
            p_close = _finite_prob(row.get(close_col))
            won = 1.0 if ftr == out_code else 0.0
            profit = settle_1x2_profit(out_code, str(ftr), odds)
            clv = closing_line_value(odds, p_close) if p_close is not None else None
            band = _odds_band(odds)
            rec = {
                "won": won,
                "odds": odds,
                "p_mult": p_mult,
                "p_pow": p_pow,
                "p_shin": p_shin,
                "profit": profit,
                "clv": clv,
            }
            buckets.setdefault((band, "ALL"), []).append(rec)
            if split_name in ("2122_2324_ref", "2425_2526_oos"):
                buckets.setdefault((band, split_name), []).append(rec)

    out_rows: list[dict[str, object]] = []
    for (band, split_name), items in sorted(buckets.items()):
        n = len(items)
        hit_rate = sum(float(x["won"]) for x in items) / n
        mean_odds = sum(float(x["odds"]) for x in items) / n
        mult_vals = [float(x["p_mult"]) for x in items if x["p_mult"] is not None]
        pow_vals = [float(x["p_pow"]) for x in items if x["p_pow"] is not None]
        shin_vals = [float(x["p_shin"]) for x in items if x["p_shin"] is not None]
        clv_vals = [float(x["clv"]) for x in items if x["clv"] is not None]
        mean_p_shin = (sum(shin_vals) / len(shin_vals)) if shin_vals else None
        out_rows.append(
            {
                "odds_band": band,
                "split": split_name,
                "n_selections": n,
                "hit_rate": hit_rate,
                "mean_odds": mean_odds,
                "mean_p_mult": (sum(mult_vals) / len(mult_vals)) if mult_vals else None,
                "mean_p_pow": (sum(pow_vals) / len(pow_vals)) if pow_vals else None,
                "mean_p_shin": mean_p_shin,
                "shin_bias": (mean_p_shin - hit_rate) if mean_p_shin is not None else None,
                "flat_roi": sum(float(x["profit"]) for x in items) / n,
                "mean_clv_vs_close_shin": (sum(clv_vals) / len(clv_vals)) if clv_vals else None,
            }
        )

    if not out_rows:
        return pl.DataFrame(schema=ODDS_BAND_SCHEMA)
    return pl.DataFrame(out_rows, schema=ODDS_BAND_SCHEMA)


def shot_stats_coverage_audit(matches_df: pl.DataFrame) -> pl.DataFrame:
    """Audit percentage coverage of shots, SOT, Max/Bet365 AH, and O/U 2.5 per league."""
    if matches_df.height == 0:
        return pl.DataFrame(schema=SHOT_COVERAGE_SCHEMA)
    cols = set(matches_df.columns)

    def _pair_pct(c1: str, c2: str) -> pl.Expr:
        if c1 not in cols or c2 not in cols:
            return pl.lit(0.0)
        return (pl.col(c1).is_not_null() & pl.col(c2).is_not_null()).mean() * 100.0

    return (
        matches_df.group_by(["cohort", "div", "league_name"])
        .agg(
            pl.len().cast(pl.Int64).alias("n_matches"),
            _pair_pct("home_shots", "away_shots").round(2).alias("shots_pct"),
            _pair_pct("home_sot", "away_sot").round(2).alias("sot_pct"),
            _pair_pct("max_ahh", "max_aha").round(2).alias("max_ah_pct"),
            _pair_pct("max_over_25", "max_under_25").round(2).alias("max_ou25_pct"),
            _pair_pct("b365_ahh", "b365_aha").round(2).alias("b365_ah_pct"),
            _pair_pct("b365_over_25", "b365_under_25").round(2).alias("b365_ou25_pct"),
        )
        .sort(["cohort", "div"])
    )


def _sample_se(values: Sequence[float]) -> float | None:
    n = len(values)
    if n < 2:
        return None
    mean_v = sum(values) / n
    var = sum((v - mean_v) ** 2 for v in values) / (n - 1)
    return math.sqrt(var / n)


def c2_draw_league_diagnostic(
    enriched_df: pl.DataFrame,
    *,
    train_seasons: Sequence[str] = DEFAULT_TRAIN_SEASONS,
    oos_seasons: Sequence[str] = DEFAULT_OOS_SEASONS,
    home_adv: float = 65.0,
) -> pl.DataFrame:
    """Break down C2_filtered_draw by league and split with ROI standard errors & z-scores."""
    rows = _extract_sorted_rows(enriched_df)
    if not rows:
        return pl.DataFrame(schema=C2_DIAGNOSTIC_SCHEMA)

    train_set = set(train_seasons)
    oos_set = set(oos_seasons)
    buckets: dict[tuple[str, str, str, str], list[dict[str, float | None]]] = {}

    for row in rows:
        ftr = row.get("ftr")
        if ftr not in ("H", "D", "A"):
            continue
        ps_d = _finite_odds(row.get("psd"))
        p_close_d = _finite_prob(row.get("pin_close_shin_d"))
        home_elo = _finite_float(row.get("home_elo"))
        away_elo = _finite_float(row.get("away_elo"))
        if ps_d is None or home_elo is None or away_elo is None:
            continue
        if not (3.00 <= ps_d <= 4.00 and abs((home_elo + home_adv) - away_elo) <= 60.0):
            continue

        cohort = str(row.get("cohort") or "unknown")
        div = str(row.get("div") or "UNK")
        league_name = str(row.get("league_name") or div)
        season = str(row.get("season") or "")
        split_name = _split_label(season, train_set, oos_set)
        profit = settle_1x2_profit("D", str(ftr), ps_d)
        clv = closing_line_value(ps_d, p_close_d) if p_close_d is not None else None
        rec: dict[str, float | None] = {
            "won": 1.0 if ftr == "D" else 0.0,
            "odds": ps_d,
            "profit": profit,
            "clv": clv,
        }
        buckets.setdefault((cohort, div, league_name, "ALL"), []).append(rec)
        if split_name in ("2122_2324_ref", "2425_2526_oos"):
            buckets.setdefault((cohort, div, league_name, split_name), []).append(rec)

    out_rows: list[dict[str, object]] = []
    for (cohort, div, league_name, split_name), items in sorted(buckets.items()):
        n = len(items)
        profits = [float(x["profit"]) for x in items]
        clv_vals = [float(x["clv"]) for x in items if x["clv"] is not None]
        total_units = sum(profits)
        flat_roi = total_units / n
        mean_clv = (sum(clv_vals) / len(clv_vals)) if clv_vals else None
        se = _sample_se(profits)
        z_zero = (flat_roi / se) if (se is not None and se > 0.0) else None
        z_clv = (
            ((flat_roi - mean_clv) / se)
            if (se is not None and se > 0.0 and mean_clv is not None)
            else None
        )
        out_rows.append(
            {
                "cohort": cohort,
                "div": div,
                "league_name": league_name,
                "split": split_name,
                "n_bets": n,
                "win_rate": sum(float(x["won"]) for x in items) / n,
                "mean_odds": sum(float(x["odds"]) for x in items) / n,
                "flat_roi": flat_roi,
                "total_units": total_units,
                "mean_clv_vs_close_shin": mean_clv,
                "roi_se": se,
                "z_score_vs_zero": z_zero,
                "z_score_vs_clv": z_clv,
            }
        )

    if not out_rows:
        return pl.DataFrame(schema=C2_DIAGNOSTIC_SCHEMA)
    return pl.DataFrame(out_rows, schema=C2_DIAGNOSTIC_SCHEMA)


def _valid_pair_odds(o1: object, o2: object) -> tuple[float, float] | None:
    a = _finite_odds(o1)
    b = _finite_odds(o2)
    if a is None or b is None:
        return None
    return a, b


def run_strategy_lab(
    enriched_df: pl.DataFrame,
    *,
    train_seasons: Sequence[str] = DEFAULT_TRAIN_SEASONS,
    oos_seasons: Sequence[str] = DEFAULT_OOS_SEASONS,
    home_adv: float = 65.0,
    kelly_fraction: float = 0.20,
    kelly_max_cap: float = 0.02,
    kelly_bankroll_units: float = 100.0,
) -> pl.DataFrame:
    """Run zero-look-ahead walk-forward backtests across 11 forum/research strategies.

    Splits seasons into reference (default ``2122``–``2324``), out-of-sample
    (default ``2425``–``2526``), and ``ALL``. All entries use opening odds only.
    """
    if not math.isfinite(kelly_bankroll_units) or kelly_bankroll_units <= 0.0:
        raise ValueError(
            f"kelly_bankroll_units must be finite and > 0, got {kelly_bankroll_units!r}"
        )
    rows = _extract_sorted_rows(enriched_df)
    if not rows:
        return pl.DataFrame(schema=SCORECARD_SCHEMA)

    train_set = set(train_seasons)
    oos_set = set(oos_seasons)

    strategy_meta: list[tuple[str, str, str]] = [
        (
            "A1_naive_favorite",
            "Blind Pinnacle favorite (p_open_shin >= 0.65)",
            "Baseline control: high win rate does not equal +EV.",
        ),
        (
            "A2_value_favorite",
            "Strong team (p >= 0.55) with PIT Elo edge >= 3%",
            "Requires built-in PIT Elo probability to clear opening vig.",
        ),
        (
            "A3_ah_favorite",
            "Asian Handicap favorite (|AHh| >= 0.5, exact split-stake)",
            "Exact AH quarter-line settlement; win_rate counts profit>0 incl. pushes in "
            "denom; CLV vs 1X2 close omitted (different market).",
        ),
        (
            "A4_favorite_elo_gap",
            "Strong team (p >= 0.55) where PIT Elo - p_shin >= 4pp",
            "Tests pure rating disagreement on short-priced teams.",
        ),
        (
            "B1_market_outlier_proxy",
            "Max opening odds vs Pinnacle open Shin (edge >= 2%)",
            "paper_proxy_only — MaxH hides bookmaker identity, limits, and stale-line access.",
        ),
        (
            "B2_soft_lag_b365",
            "Bet365 opening odds vs Pinnacle open Shin (edge >= 3%)",
            "soft_book_gubbing_risk — Bet365 limits winners; open snapshot timing unverified.",
        ),
        (
            "B4_flb_fav_lt_1_5",
            "FLB endpoint: Opening Pinnacle favorites (odds < 1.50)",
            "Odds-band diagnostic; see odds_band_diagnostic table for all 5 bands.",
        ),
        (
            "B4_flb_longshot_ge_5_0",
            "FLB endpoint: Opening Pinnacle longshots (odds >= 5.00)",
            "Odds-band diagnostic showing Favorite-Longshot Bias drag.",
        ),
        (
            "C1_filtered_home_underdog",
            "Home underdog (odds >= 2.50) with PIT Elo edge >= 4%",
            "Selective contrarian home dogs backed by pre-match rating.",
        ),
        (
            "C2_filtered_draw",
            "Tight PIT Elo gap (<= 60) draw at odds 3.00–4.00",
            "Targets balanced fixtures where draws are commonly compressed.",
        ),
        (
            "D1_pit_elo_value",
            "All 1X2 PIT Davidson-Elo value bets (edge >= 5%)",
            "Standalone rating model baseline vs sharp Pinnacle opening line.",
        ),
        (
            "E4_hybrid_best_of_both",
            "Sharp prior + PIT Elo blend, low-vig, worst-case floor",
            "Blends 75% min(pow,shin) + 25% Elo; vig <= 3.5%, odds < 5.0, edge >= 1%.",
        ),
        (
            "E4_hybrid_kelly_020x",
            "E4 Hybrid sized with 0.20x fractional Kelly (cap 2%)",
            "Fixed 100u bankroll (non-compounding); flat_roi is ROI per unit staked; "
            "mean_clv_vs_close_shin and mean_odds are unweighted bet averages; "
            "independent binary Kelly on rare simultaneous H+A fires.",
        ),
        (
            "B1a_outlier_fav_lt_2_0",
            "Max open odds < 2.00 vs Pinnacle open Shin (edge >= 1.5%)",
            "paper_proxy_only — MaxH/D/A hides bookmaker identity, limits, and stale access.",
        ),
        (
            "B1b_outlier_mid_lt_3_0",
            "Max open odds < 3.00 vs Pinnacle open Shin (edge >= 1.5%)",
            "paper_proxy_only — tests price shopping without >=3.00 longshot drag.",
        ),
        (
            "B1c_outlier_ah_max",
            "Max open AH vs Pinnacle open AH worst-case devig (edge >= 1.5%)",
            "paper_proxy_only — exact quarter-line AH settlement; CLV omitted (diff book).",
        ),
        (
            "B1d_outlier_ou25_max",
            "Max open O/U 2.5 vs Pinnacle open O/U 2.5 devig (edge >= 1.5%)",
            "paper_proxy_only — exact totals settlement; CLV omitted (diff book).",
        ),
        (
            "B2a_soft_lag_b365_lt_3_0",
            "Bet365 open odds < 3.00 vs Pinnacle open Shin (edge >= 1.5%)",
            "soft_book_gubbing_risk — Bet365 limits winners; intraday lag needs Move #2.",
        ),
        (
            "D2_dc_shots_1x2",
            "Rolling Shots Dixon-Coles 1X2 value (edge >= 3%, odds < 3.50)",
            "Strictly PIT shots/SOT xG proxy; requires dc_shots_ready (min_team_matches).",
        ),
        (
            "D3_dc_shots_ah",
            "Rolling Shots Dixon-Coles AH value (EV >= 2.5%, exact split-stake)",
            "Exact score-matrix AH EV at opening PAHH/PAHA; CLV vs 1X2 close omitted.",
        ),
        (
            "D4_dc_shots_ou25",
            "Rolling Shots Dixon-Coles O/U 2.5 value (edge >= 2.5%)",
            "Exact totals settlement at opening P>2.5/P<2.5; CLV vs close omitted.",
        ),
        (
            "E5_hybrid_dc_price_shop",
            "Max open < 3.00: Pin wc edge >= 1.5% AND 75/25 DC blend >= 1.5%",
            "paper_proxy_only — combines sharp price shopping with PIT Shots Dixon-Coles.",
        ),
    ]

    bets_by_strat: dict[str, list[dict[str, object]]] = {sid: [] for sid, _, _ in strategy_meta}

    outcome_specs = (
        (
            "H", "psh", "maxh", "b365h",
            "pin_open_pow_h", "pin_open_shin_h", "pin_close_shin_h", "elo_p_h", "dc_shots_p_h",
        ),
        (
            "D", "psd", "maxd", "b365d",
            "pin_open_pow_d", "pin_open_shin_d", "pin_close_shin_d", "elo_p_d", "dc_shots_p_d",
        ),
        (
            "A", "psa", "maxa", "b365a",
            "pin_open_pow_a", "pin_open_shin_a", "pin_close_shin_a", "elo_p_a", "dc_shots_p_a",
        ),
    )

    for row in rows:
        ftr = row.get("ftr")
        if ftr not in ("H", "D", "A"):
            continue
        ftr_str = str(ftr)
        season = str(row.get("season") or "")
        split_name = _split_label(season, train_set, oos_set)
        pin_open_vig = _finite_float(row.get("pin_open_vig"))
        home_elo = _finite_float(row.get("home_elo"))
        away_elo = _finite_float(row.get("away_elo"))
        raw_dc_ready = row.get("dc_shots_ready")
        dc_ready = bool(raw_dc_ready) if raw_dc_ready is not None else False
        dc_lam_h = _finite_float(row.get("dc_shots_lam_h"))
        dc_lam_a = _finite_float(row.get("dc_shots_lam_a"))
        fthg_i = _nonneg_int(row.get("fthg"))
        ftag_i = _nonneg_int(row.get("ftag"))

        def _add_bet(
            strat_id: str,
            s_name: str,
            odds: float,
            profit: float,
            clv: float | None,
            *,
            stake: float = 1.0,
        ) -> None:
            bets_by_strat[strat_id].append(
                {
                    "split": s_name,
                    "odds": odds,
                    "profit": profit,
                    "clv": clv,
                    "stake": stake,
                }
            )

        # 1X2 strategies
        for (
            out_code,
            ps_col,
            max_col,
            b365_col,
            pow_col,
            shin_col,
            close_col,
            elo_col,
            dc_col,
        ) in outcome_specs:
            ps_o = _finite_odds(row.get(ps_col))
            p_shin = _finite_prob(row.get(shin_col))
            p_pow = _finite_prob(row.get(pow_col))
            p_close = _finite_prob(row.get(close_col))
            p_elo = _finite_prob(row.get(elo_col))
            p_dc = _finite_prob(row.get(dc_col))
            max_o = _finite_odds(row.get(max_col))
            b365_o = _finite_odds(row.get(b365_col))

            if ps_o is not None and p_shin is not None:
                ps_profit = settle_1x2_profit(out_code, ftr_str, ps_o)
                ps_clv = closing_line_value(ps_o, p_close) if p_close is not None else None

                # A1: Blind favorite
                if p_shin >= 0.65:
                    _add_bet("A1_naive_favorite", split_name, ps_o, ps_profit, ps_clv)

                # B4 endpoints
                if ps_o < 1.50:
                    _add_bet("B4_flb_fav_lt_1_5", split_name, ps_o, ps_profit, ps_clv)
                elif ps_o >= 5.00:
                    _add_bet("B4_flb_longshot_ge_5_0", split_name, ps_o, ps_profit, ps_clv)

                # D2: Rolling Shots Dixon-Coles 1X2 value
                if (
                    dc_ready
                    and p_dc is not None
                    and ps_o < 3.50
                    and (p_dc * ps_o - 1.0) >= 0.03
                ):
                    _add_bet("D2_dc_shots_1x2", split_name, ps_o, ps_profit, ps_clv)

                if p_elo is not None:
                    elo_ev = p_elo * ps_o - 1.0
                    # A2: Value favorite
                    if p_shin >= 0.55 and elo_ev >= 0.03:
                        _add_bet("A2_value_favorite", split_name, ps_o, ps_profit, ps_clv)
                    # A4: Favorite Elo gap
                    if p_shin >= 0.55 and (p_elo - p_shin) >= 0.04:
                        _add_bet("A4_favorite_elo_gap", split_name, ps_o, ps_profit, ps_clv)
                    # C1: Filtered home underdog
                    if out_code == "H" and ps_o >= 2.50 and elo_ev >= 0.04:
                        _add_bet(
                            "C1_filtered_home_underdog", split_name, ps_o, ps_profit, ps_clv
                        )
                    # D1: Standalone PIT Elo value
                    if elo_ev >= 0.05:
                        _add_bet("D1_pit_elo_value", split_name, ps_o, ps_profit, ps_clv)
                    # E4: Hybrid (sharp prior + Elo residual + low vig + worst-case floor)
                    if (
                        p_pow is not None
                        and pin_open_vig is not None
                        and pin_open_vig <= 0.035
                        and ps_o < 5.00
                    ):
                        p_wc = min(p_pow, p_shin)
                        p_blend = 0.75 * p_wc + 0.25 * p_elo
                        if (p_blend * ps_o - 1.0) >= 0.01:
                            _add_bet(
                                "E4_hybrid_best_of_both", split_name, ps_o, ps_profit, ps_clv
                            )
                            f_stake = fractional_kelly_stake(
                                p_blend,
                                ps_o,
                                fraction=kelly_fraction,
                                max_nav_cap=kelly_max_cap,
                            )
                            if f_stake > 0.0:
                                units_staked = kelly_bankroll_units * f_stake
                                _add_bet(
                                    "E4_hybrid_kelly_020x",
                                    split_name,
                                    ps_o,
                                    ps_profit * units_staked,
                                    ps_clv,
                                    stake=units_staked,
                                )

                # C2: Filtered draw
                if (
                    out_code == "D"
                    and home_elo is not None
                    and away_elo is not None
                    and 3.00 <= ps_o <= 4.00
                    and abs((home_elo + home_adv) - away_elo) <= 60.0
                ):
                    _add_bet("C2_filtered_draw", split_name, ps_o, ps_profit, ps_clv)

            # B1: Market outlier proxy (Max opening odds vs Pinnacle open Shin)
            if max_o is not None and p_shin is not None:
                max_edge = max_o * p_shin - 1.0
                max_profit = settle_1x2_profit(out_code, ftr_str, max_o)
                max_clv = closing_line_value(max_o, p_close) if p_close is not None else None
                if max_edge >= 0.02:
                    _add_bet("B1_market_outlier_proxy", split_name, max_o, max_profit, max_clv)
                if ps_o is not None and max_o <= 1.25 * ps_o:
                    if max_o < 2.00 and max_edge >= 0.015:
                        _add_bet(
                            "B1a_outlier_fav_lt_2_0", split_name, max_o, max_profit, max_clv
                        )
                    if max_o < 3.00 and max_edge >= 0.015:
                        _add_bet(
                            "B1b_outlier_mid_lt_3_0", split_name, max_o, max_profit, max_clv
                        )
                    # E5: Hybrid DC shots + Max price shopping (< 3.00)
                    if dc_ready and p_pow is not None and p_dc is not None and max_o < 3.00:
                        p_wc = min(p_pow, p_shin)
                        p_blend_dc = 0.75 * p_wc + 0.25 * p_dc
                        if (
                            (max_o * p_wc - 1.0) >= 0.015
                            and (max_o * p_blend_dc - 1.0) >= 0.015
                        ):
                            _add_bet(
                                "E5_hybrid_dc_price_shop",
                                split_name,
                                max_o,
                                max_profit,
                                max_clv,
                            )

            # B2: Soft book lag (Bet365 opening odds vs Pinnacle open Shin)
            if b365_o is not None and p_shin is not None:
                b365_edge = b365_o * p_shin - 1.0
                b365_profit = settle_1x2_profit(out_code, ftr_str, b365_o)
                b365_clv = closing_line_value(b365_o, p_close) if p_close is not None else None
                if b365_edge >= 0.03:
                    _add_bet("B2_soft_lag_b365", split_name, b365_o, b365_profit, b365_clv)
                if b365_o < 3.00 and b365_edge >= 0.015:
                    _add_bet(
                        "B2a_soft_lag_b365_lt_3_0", split_name, b365_o, b365_profit, b365_clv
                    )

        # Asian Handicap strategies (A3, B1c, D3)
        ahh = _finite_float(row.get("ahh"))
        if (
            ahh is not None
            and fthg_i is not None
            and ftag_i is not None
            and abs(ahh * 4.0 - round(ahh * 4.0)) <= 1e-9
        ):
            pahh = _finite_odds(row.get("pahh"))
            paha = _finite_odds(row.get("paha"))
            max_ahh = _finite_odds(row.get("max_ahh"))
            max_aha = _finite_odds(row.get("max_aha"))

            # A3: AH favorite
            if ahh <= -0.5 and pahh is not None:
                ah_profit = settle_asian_handicap_profit("H", ahh, fthg_i, ftag_i, pahh)
                _add_bet("A3_ah_favorite", split_name, pahh, ah_profit, None)
            elif ahh >= 0.5 and paha is not None:
                ah_profit = settle_asian_handicap_profit("A", ahh, fthg_i, ftag_i, paha)
                _add_bet("A3_ah_favorite", split_name, paha, ah_profit, None)

            # B1c: Max open AH vs Pinnacle open AH worst-case devig (guards >1.25x typos)
            pin_ah_pair = _valid_pair_odds(pahh, paha)
            if pin_ah_pair is not None:
                ah_wc = devig_consensus_worst_case(pin_ah_pair)
                if (
                    max_ahh is not None
                    and max_ahh <= 1.25 * pin_ah_pair[0]
                    and (max_ahh * ah_wc[0] - 1.0) >= 0.015
                ):
                    prof = settle_asian_handicap_profit("H", ahh, fthg_i, ftag_i, max_ahh)
                    _add_bet("B1c_outlier_ah_max", split_name, max_ahh, prof, None)
                if (
                    max_aha is not None
                    and max_aha <= 1.25 * pin_ah_pair[1]
                    and (max_aha * ah_wc[1] - 1.0) >= 0.015
                ):
                    prof = settle_asian_handicap_profit("A", ahh, fthg_i, ftag_i, max_aha)
                    _add_bet("B1c_outlier_ah_max", split_name, max_aha, prof, None)

            # D3: Rolling Shots Dixon-Coles AH value
            if dc_ready and dc_lam_h is not None and dc_lam_a is not None and (
                dc_lam_h > 0.0 and dc_lam_a > 0.0
            ):
                dc_mat = dixon_coles_score_matrix(dc_lam_h, dc_lam_a)
                if pahh is not None and score_matrix_ah_ev(dc_mat, "H", ahh, pahh) >= 0.025:
                    prof = settle_asian_handicap_profit("H", ahh, fthg_i, ftag_i, pahh)
                    _add_bet("D3_dc_shots_ah", split_name, pahh, prof, None)
                if paha is not None and score_matrix_ah_ev(dc_mat, "A", ahh, paha) >= 0.025:
                    prof = settle_asian_handicap_profit("A", ahh, fthg_i, ftag_i, paha)
                    _add_bet("D3_dc_shots_ah", split_name, paha, prof, None)

        # Over/Under 2.5 strategies (B1d, D4)
        if fthg_i is not None and ftag_i is not None:
            p_o25 = _finite_odds(row.get("p_over_25"))
            p_u25 = _finite_odds(row.get("p_under_25"))
            max_o25 = _finite_odds(row.get("max_over_25"))
            max_u25 = _finite_odds(row.get("max_under_25"))
            dc_p_o25 = _finite_prob(row.get("dc_shots_p_over25"))
            dc_p_u25 = _finite_prob(row.get("dc_shots_p_under25"))

            # B1d: Max open O/U 2.5 vs Pinnacle open O/U 2.5 devig (guards >1.25x typos)
            pin_ou_pair = _valid_pair_odds(p_o25, p_u25)
            if pin_ou_pair is not None:
                ou_wc = devig_consensus_worst_case(pin_ou_pair)
                if (
                    max_o25 is not None
                    and max_o25 <= 1.25 * pin_ou_pair[0]
                    and (max_o25 * ou_wc[0] - 1.0) >= 0.015
                ):
                    prof = settle_totals_profit("O", 2.5, fthg_i, ftag_i, max_o25)
                    _add_bet("B1d_outlier_ou25_max", split_name, max_o25, prof, None)
                if (
                    max_u25 is not None
                    and max_u25 <= 1.25 * pin_ou_pair[1]
                    and (max_u25 * ou_wc[1] - 1.0) >= 0.015
                ):
                    prof = settle_totals_profit("U", 2.5, fthg_i, ftag_i, max_u25)
                    _add_bet("B1d_outlier_ou25_max", split_name, max_u25, prof, None)

            # D4: Rolling Shots Dixon-Coles O/U 2.5 value
            if dc_ready:
                if (
                    p_o25 is not None
                    and dc_p_o25 is not None
                    and (dc_p_o25 * p_o25 - 1.0) >= 0.025
                ):
                    prof = settle_totals_profit("O", 2.5, fthg_i, ftag_i, p_o25)
                    _add_bet("D4_dc_shots_ou25", split_name, p_o25, prof, None)
                if (
                    p_u25 is not None
                    and dc_p_u25 is not None
                    and (dc_p_u25 * p_u25 - 1.0) >= 0.025
                ):
                    prof = settle_totals_profit("U", 2.5, fthg_i, ftag_i, p_u25)
                    _add_bet("D4_dc_shots_ou25", split_name, p_u25, prof, None)

    scorecard_rows: list[dict[str, object]] = []
    for strat_id, strat_name, caveat in strategy_meta:
        all_bets = bets_by_strat[strat_id]
        for split_name in ("2122_2324_ref", "2425_2526_oos", "ALL"):
            subset = (
                all_bets
                if split_name == "ALL"
                else [b for b in all_bets if b["split"] == split_name]
            )
            if strat_id == "E4_hybrid_kelly_020x" and subset:
                summary = _summarize_bets(subset, strat_id, strat_name, split_name, caveat)
                total_staked = sum(float(b["stake"]) for b in subset)
                summary["flat_roi"] = (
                    float(summary["total_units"]) / total_staked if total_staked > 0.0 else None
                )
                scorecard_rows.append(summary)
            else:
                scorecard_rows.append(
                    _summarize_bets(subset, strat_id, strat_name, split_name, caveat)
                )

    return pl.DataFrame(scorecard_rows, schema=SCORECARD_SCHEMA)
