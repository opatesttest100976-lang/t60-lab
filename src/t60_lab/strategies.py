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
    fractional_kelly_stake,
    settle_1x2_profit,
    settle_asian_handicap_profit,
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
    ]

    bets_by_strat: dict[str, list[dict[str, object]]] = {sid: [] for sid, _, _ in strategy_meta}

    outcome_specs = (
        (
            "H", "psh", "maxh", "b365h",
            "pin_open_pow_h", "pin_open_shin_h", "pin_close_shin_h", "elo_p_h",
        ),
        (
            "D", "psd", "maxd", "b365d",
            "pin_open_pow_d", "pin_open_shin_d", "pin_close_shin_d", "elo_p_d",
        ),
        (
            "A", "psa", "maxa", "b365a",
            "pin_open_pow_a", "pin_open_shin_a", "pin_close_shin_a", "elo_p_a",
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
            out_code, ps_col, max_col, b365_col, pow_col, shin_col, close_col, elo_col
        ) in outcome_specs:
            ps_o = _finite_odds(row.get(ps_col))
            p_shin = _finite_prob(row.get(shin_col))
            p_pow = _finite_prob(row.get(pow_col))
            p_close = _finite_prob(row.get(close_col))
            p_elo = _finite_prob(row.get(elo_col))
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
            if max_o is not None and p_shin is not None and (max_o * p_shin - 1.0) >= 0.02:
                max_profit = settle_1x2_profit(out_code, ftr_str, max_o)
                max_clv = closing_line_value(max_o, p_close) if p_close is not None else None
                _add_bet("B1_market_outlier_proxy", split_name, max_o, max_profit, max_clv)

            # B2: Soft book lag (Bet365 opening odds vs Pinnacle open Shin)
            if b365_o is not None and p_shin is not None and (b365_o * p_shin - 1.0) >= 0.03:
                b365_profit = settle_1x2_profit(out_code, ftr_str, b365_o)
                b365_clv = closing_line_value(b365_o, p_close) if p_close is not None else None
                _add_bet("B2_soft_lag_b365", split_name, b365_o, b365_profit, b365_clv)

        # A3: Asian Handicap favorite (exact split-stake quarter-line settlement)
        ahh = _finite_float(row.get("ahh"))
        fthg_i = _nonneg_int(row.get("fthg"))
        ftag_i = _nonneg_int(row.get("ftag"))
        if ahh is not None and fthg_i is not None and ftag_i is not None:
            # Guard quarter-line validity before settling
            if abs(ahh * 4.0 - round(ahh * 4.0)) <= 1e-9:
                if ahh <= -0.5:
                    pahh = _finite_odds(row.get("pahh"))
                    if pahh is not None:
                        ah_profit = settle_asian_handicap_profit("H", ahh, fthg_i, ftag_i, pahh)
                        _add_bet("A3_ah_favorite", split_name, pahh, ah_profit, None)
                elif ahh >= 0.5:
                    paha = _finite_odds(row.get("paha"))
                    if paha is not None:
                        ah_profit = settle_asian_handicap_profit("A", ahh, fthg_i, ftag_i, paha)
                        _add_bet("A3_ah_favorite", split_name, paha, ah_profit, None)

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
