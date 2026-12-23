"""DuckDB + Polars analytical summaries for Move #1 (Phase 0 Historical Kill-Test)."""

from __future__ import annotations

import math
from collections.abc import Sequence

import polars as pl

from t60_lab.datasets import query_duckdb_polars
from t60_lab.quant import (
    devig_consensus_worst_case,
    devig_multiplicative,
    devig_power,
    devig_shin,
    elo_1x2_probs,
    multiclass_brier_score,
    multiclass_log_loss,
    overround,
)

_FTR_TO_INDEX: dict[str, int] = {"H": 0, "D": 1, "A": 2}

# Descriptive plain-English column names for human-readable report tables.
# Canonical snake_case names stay intact in DataFrames, Parquet files, and tests.
REPORT_COLUMN_LABELS: dict[str, str] = {
    # Shared identifiers
    "cohort": "League Group",
    "div": "League Code",
    "country": "Country",
    "league_name": "League Name",
    "season": "Season",
    "n_matches": "Matches",
    "n_outcomes": "3-Way Outcomes",
    "n_bets": "Bets Placed",
    "n_selections": "Selections",
    # Completeness & entity resolution tables
    "ftr_pct": "Has Match Result (%)",
    "pin_open_pct": "Has Pinnacle Open 1X2 (%)",
    "pin_close_pct": "Has Pinnacle Close 1X2 (%)",
    "b365_close_pct": "Has Bet365 Close 1X2 (%)",
    "pin_ou_close_pct": "Has Pinnacle Close O/U 2.5 (%)",
    "pin_ah_close_pct": "Has Pinnacle Close AH (%)",
    "home_matched": "Home Team Rated",
    "away_matched": "Away Team Rated",
    "both_matched": "Both Teams Rated",
    "match_rate_pct": "Rating Coverage (%)",
    # Vig hurdle tables
    "pin_1x2_open_vig_mean": "Pinnacle 1X2 Open Margin",
    "pin_1x2_close_vig_mean": "Pinnacle 1X2 Close Margin",
    "pin_ah_open_vig_mean": "Pinnacle AH Open Margin",
    "pin_ah_close_vig_mean": "Pinnacle AH Close Margin",
    "pin_ou_open_vig_mean": "Pinnacle O/U 2.5 Open Margin",
    "pin_ou_close_vig_mean": "Pinnacle O/U 2.5 Close Margin",
    "b365_1x2_open_vig_mean": "Bet365 1X2 Open Margin",
    "b365_1x2_close_vig_mean": "Bet365 1X2 Close Margin",
    # Cohort comparison table
    "pin_1x2_vig_pct": "Pinnacle 1X2 Close Margin (%)",
    "pin_ah_vig_pct": "Pinnacle AH Close Margin (%)",
    "pin_ou_vig_pct": "Pinnacle O/U 2.5 Close Margin (%)",
    "b365_1x2_vig_pct": "Bet365 1X2 Close Margin (%)",
    "mean_abs_move_pct": "Avg Probability Move Open->Close (pp)",
    "steam_gt_3pct_rate": "Big Move >3pp Rate (%)",
    "pos_clv_rate_pct": "Beat Closing Price Rate (%)",
    # Line movement & ranking tables
    "mean_abs_move": "Avg Probability Move (|Close - Open|)",
    "max_outcome_abs_move_mean": "Avg Largest Probability Move per Match",
    "steam_gt_3pct": "Share of Moves > 3pp",
    "steam_gt_5pct": "Share of Moves > 5pp",
    "match_steam_gt_3pct": "Share of Matches with Move > 3pp",
    "match_steam_gt_5pct": "Share of Matches with Move > 5pp",
    "pos_clv_rate": "Share Beating Close Price",
    "pos_clv_mean": "Avg Gain When Beating Close",
    "mean_early_clv": "Avg Early-vs-Close Value",
    "priority_rank": "Move #2 Priority Rank",
    "vig_hurdle": "Same-Market 1X2 Close Margin",
    "move_to_vig_ratio": "Move-to-Margin Ratio (Relative Heuristic)",
    "oracle_early_clv_upper_bound": "Oracle Early CLV Upper Bound (Hindsight)",
    # Phantom longshot & naive favorite tables
    "mean_odds_open": "Avg Opening Decimal Odds",
    "realized_hit_rate": "Actual Win Rate",
    "mean_p_mult": "Fair Prob (Multiplicative)",
    "mean_p_pow": "Fair Prob (Power)",
    "mean_p_shin": "Fair Prob (Shin)",
    "mean_p_wc": "Fair Prob (Worst-Case)",
    "mean_p_close_shin": "Closing Fair Prob (Shin)",
    "bias_mult": "Overestimate Bias (Mult)",
    "bias_pow": "Overestimate Bias (Power)",
    "bias_shin": "Overestimate Bias (Shin)",
    "mult_minus_shin": "Phantom Edge (Mult - Shin)",
    "pow_minus_shin": "Diff (Power - Shin)",
    "realized_roi_open": "Flat-Stake Profit/Bet (ROI)",
    "win_rate": "Win Rate",
    "mean_p_open_shin": "Opening Fair Prob (Shin)",
    "mean_clv_vs_close_shin": "Avg CLV vs Close (Shin)",
    "total_profit_units": "Total Profit (1u Flat)",
    # Calibration benchmark
    "model": "Probability Model",
    "brier_score": "Brier Score (Lower Better)",
    "log_loss": "Log-Loss (Lower Better)",
    # Strategy lab & odds bands
    "strategy_id": "Strategy ID",
    "strategy_name": "Strategy Description",
    "split": "Time Split",
    "mean_odds": "Avg Taken Odds",
    "flat_roi": "ROI (per Unit Staked)",
    "total_units": "Net Profit (Units)",
    "max_drawdown_units": "Max Drawdown (Units)",
    "data_caveat": "Caveat / Realism Note",
    "odds_band": "Opening Odds Band",
    "hit_rate": "Actual Hit Rate",
    "shin_bias": "Shin Bias (Prob - Actual)",
    # Strategy Lab v2 diagnostics
    "shots_pct": "Has Shots (HS/AS) (%)",
    "sot_pct": "Has Shots on Target (HST/AST) (%)",
    "max_ah_pct": "Has Max Open AH (%)",
    "max_ou25_pct": "Has Max Open O/U 2.5 (%)",
    "b365_ah_pct": "Has Bet365 Open AH (%)",
    "b365_ou25_pct": "Has Bet365 Open O/U 2.5 (%)",
    "roi_se": "ROI Standard Error",
    "z_score_vs_zero": "Z-Score vs 0% ROI",
    "z_score_vs_clv": "Z-Score vs CLV",
}


def format_report_table(
    df: pl.DataFrame,
    labels: dict[str, str] | None = None,
) -> pl.DataFrame:
    """Return a copy of ``df`` with human-readable column names for display/export.

    Canonical snake_case names are preserved in the input DataFrame and Parquet files.
    """
    mapping = labels if labels is not None else REPORT_COLUMN_LABELS
    used: set[str] = set(df.columns)
    rename_map: dict[str, str] = {}
    for col in df.columns:
        label = mapping.get(col)
        if label and label != col and label not in used:
            rename_map[col] = label
            used.discard(col)
            used.add(label)
    return df.rename(rename_map) if rename_map else df


def _valid_odds_tuple(values: Sequence[object]) -> list[float] | None:
    odds: list[float] = []
    for raw in values:
        if raw is None:
            return None
        val = float(raw)
        if not math.isfinite(val) or val <= 1.0:
            return None
        odds.append(val)
    return odds


def _devig_1x2_row(odds: list[float] | None) -> dict[str, float | None]:
    if odds is None:
        return {
            "vig": None,
            "mult_h": None,
            "mult_d": None,
            "mult_a": None,
            "pow_h": None,
            "pow_d": None,
            "pow_a": None,
            "pow_k": None,
            "shin_h": None,
            "shin_d": None,
            "shin_a": None,
            "shin_z": None,
            "wc_h": None,
            "wc_d": None,
            "wc_a": None,
        }
    vig = overround(odds)
    p_mult = devig_multiplicative(odds)
    p_pow, k = devig_power(odds)
    p_shin, z = devig_shin(odds)
    p_wc = devig_consensus_worst_case(odds)
    return {
        "vig": vig,
        "mult_h": p_mult[0],
        "mult_d": p_mult[1],
        "mult_a": p_mult[2],
        "pow_h": p_pow[0],
        "pow_d": p_pow[1],
        "pow_a": p_pow[2],
        "pow_k": k,
        "shin_h": p_shin[0],
        "shin_d": p_shin[1],
        "shin_a": p_shin[2],
        "shin_z": z,
        "wc_h": p_wc[0],
        "wc_d": p_wc[1],
        "wc_a": p_wc[2],
    }


def _safe_overround(values: Sequence[object]) -> float | None:
    odds = _valid_odds_tuple(values)
    return overround(odds) if odds is not None else None


def enrich_with_devigged_probs(
    matches_df: pl.DataFrame,
    home_adv: float = 65.0,
    draw_scale: float = 0.75,
) -> pl.DataFrame:
    """Attach overround, Multiplicative/Power/Shin/worst-case devigged probs, and Elo 1X2."""
    n = matches_df.height
    if n == 0:
        return matches_df

    cols = set(matches_df.columns)
    has_elo = "home_elo" in cols and "away_elo" in cols

    def _col(name: str) -> list[object]:
        return matches_df[name].to_list() if name in cols else [None] * n

    psh, psd, psa = _col("psh"), _col("psd"), _col("psa")
    psch, pscd, psca = _col("psch"), _col("pscd"), _col("psca")
    b365h, b365d, b365a = _col("b365h"), _col("b365d"), _col("b365a")
    b365ch, b365cd, b365ca = _col("b365ch"), _col("b365cd"), _col("b365ca")
    p_o25, p_u25 = _col("p_over_25"), _col("p_under_25")
    pc_o25, pc_u25 = _col("pc_over_25"), _col("pc_under_25")
    pahh, paha = _col("pahh"), _col("paha")
    pcahh, pcaha = _col("pcahh"), _col("pcaha")
    home_elos = _col("home_elo")
    away_elos = _col("away_elo")

    derived: dict[str, list[float | None]] = {
        "pin_open_vig": [],
        "pin_open_mult_h": [],
        "pin_open_mult_d": [],
        "pin_open_mult_a": [],
        "pin_open_pow_h": [],
        "pin_open_pow_d": [],
        "pin_open_pow_a": [],
        "pin_open_pow_k": [],
        "pin_open_shin_h": [],
        "pin_open_shin_d": [],
        "pin_open_shin_a": [],
        "pin_open_shin_z": [],
        "pin_open_wc_h": [],
        "pin_open_wc_d": [],
        "pin_open_wc_a": [],
        "pin_close_vig": [],
        "pin_close_mult_h": [],
        "pin_close_mult_d": [],
        "pin_close_mult_a": [],
        "pin_close_pow_h": [],
        "pin_close_pow_d": [],
        "pin_close_pow_a": [],
        "pin_close_pow_k": [],
        "pin_close_shin_h": [],
        "pin_close_shin_d": [],
        "pin_close_shin_a": [],
        "pin_close_shin_z": [],
        "pin_close_wc_h": [],
        "pin_close_wc_d": [],
        "pin_close_wc_a": [],
        "b365_open_vig": [],
        "b365_close_vig": [],
        "pin_ou_open_vig": [],
        "pin_ou_close_vig": [],
        "pin_ah_open_vig": [],
        "pin_ah_close_vig": [],
    }
    if has_elo:
        derived["elo_p_h"] = []
        derived["elo_p_d"] = []
        derived["elo_p_a"] = []

    for i in range(n):
        po = _devig_1x2_row(_valid_odds_tuple((psh[i], psd[i], psa[i])))
        pc = _devig_1x2_row(_valid_odds_tuple((psch[i], pscd[i], psca[i])))
        for key, val in po.items():
            derived[f"pin_open_{key}"].append(val)
        for key, val in pc.items():
            derived[f"pin_close_{key}"].append(val)

        derived["b365_open_vig"].append(_safe_overround((b365h[i], b365d[i], b365a[i])))
        derived["b365_close_vig"].append(_safe_overround((b365ch[i], b365cd[i], b365ca[i])))
        derived["pin_ou_open_vig"].append(_safe_overround((p_o25[i], p_u25[i])))
        derived["pin_ou_close_vig"].append(_safe_overround((pc_o25[i], pc_u25[i])))
        derived["pin_ah_open_vig"].append(_safe_overround((pahh[i], paha[i])))
        derived["pin_ah_close_vig"].append(_safe_overround((pcahh[i], pcaha[i])))

        if has_elo:
            he, ae = home_elos[i], away_elos[i]
            if he is not None and ae is not None:
                he_f, ae_f = float(he), float(ae)
                if math.isfinite(he_f) and math.isfinite(ae_f):
                    pe = elo_1x2_probs(he_f, ae_f, home_adv=home_adv, draw_scale=draw_scale)
                    derived["elo_p_h"].append(pe[0])
                    derived["elo_p_d"].append(pe[1])
                    derived["elo_p_a"].append(pe[2])
                else:
                    derived["elo_p_h"].append(None)
                    derived["elo_p_d"].append(None)
                    derived["elo_p_a"].append(None)
            else:
                derived["elo_p_h"].append(None)
                derived["elo_p_d"].append(None)
                derived["elo_p_a"].append(None)

    new_cols = [pl.Series(name, values, dtype=pl.Float64) for name, values in derived.items()]
    return matches_df.with_columns(new_cols)


def league_vig_summary(enriched_df: pl.DataFrame) -> pl.DataFrame:
    """Summarize average bookmaker overround across markets by cohort and league."""
    query = """
        SELECT
            cohort,
            div,
            league_name,
            COUNT(*) AS n_matches,
            AVG(pin_open_vig) AS pin_1x2_open_vig_mean,
            AVG(pin_close_vig) AS pin_1x2_close_vig_mean,
            AVG(pin_ah_open_vig) AS pin_ah_open_vig_mean,
            AVG(pin_ah_close_vig) AS pin_ah_close_vig_mean,
            AVG(pin_ou_open_vig) AS pin_ou_open_vig_mean,
            AVG(pin_ou_close_vig) AS pin_ou_close_vig_mean,
            AVG(b365_open_vig) AS b365_1x2_open_vig_mean,
            AVG(b365_close_vig) AS b365_1x2_close_vig_mean
        FROM enriched
        GROUP BY cohort, div, league_name
        ORDER BY cohort, div
    """
    return query_duckdb_polars({"enriched": enriched_df}, query)


def line_movement_summary(enriched_df: pl.DataFrame) -> pl.DataFrame:
    """Summarize opening-to-closing probability movement, steam rates, and early CLV."""
    query = """
        WITH valid AS (
            SELECT *
            FROM enriched
            WHERE pin_open_shin_h IS NOT NULL
              AND pin_close_shin_h IS NOT NULL
              AND psh > 1.0 AND psd > 1.0 AND psa > 1.0
        ),
        long_outcomes AS (
            SELECT cohort, div, league_name,
                   ABS(pin_close_shin_h - pin_open_shin_h) AS abs_move,
                   (psh * pin_close_shin_h - 1.0) AS early_clv
            FROM valid
            UNION ALL
            SELECT cohort, div, league_name,
                   ABS(pin_close_shin_d - pin_open_shin_d) AS abs_move,
                   (psd * pin_close_shin_d - 1.0) AS early_clv
            FROM valid
            UNION ALL
            SELECT cohort, div, league_name,
                   ABS(pin_close_shin_a - pin_open_shin_a) AS abs_move,
                   (psa * pin_close_shin_a - 1.0) AS early_clv
            FROM valid
        ),
        match_max AS (
            SELECT
                cohort,
                div,
                league_name,
                COUNT(*) AS n_matches,
                AVG(GREATEST(
                    ABS(pin_close_shin_h - pin_open_shin_h),
                    ABS(pin_close_shin_d - pin_open_shin_d),
                    ABS(pin_close_shin_a - pin_open_shin_a)
                )) AS max_outcome_abs_move_mean,
                AVG(CASE WHEN GREATEST(
                    ABS(pin_close_shin_h - pin_open_shin_h),
                    ABS(pin_close_shin_d - pin_open_shin_d),
                    ABS(pin_close_shin_a - pin_open_shin_a)
                ) > 0.03 THEN 1.0 ELSE 0.0 END) AS match_steam_gt_3pct,
                AVG(CASE WHEN GREATEST(
                    ABS(pin_close_shin_h - pin_open_shin_h),
                    ABS(pin_close_shin_d - pin_open_shin_d),
                    ABS(pin_close_shin_a - pin_open_shin_a)
                ) > 0.05 THEN 1.0 ELSE 0.0 END) AS match_steam_gt_5pct
            FROM valid
            GROUP BY cohort, div, league_name
        ),
        outcome_stats AS (
            SELECT
                cohort,
                div,
                league_name,
                COUNT(*) AS n_outcomes,
                AVG(abs_move) AS mean_abs_move,
                AVG(CASE WHEN abs_move > 0.03 THEN 1.0 ELSE 0.0 END) AS steam_gt_3pct,
                AVG(CASE WHEN abs_move > 0.05 THEN 1.0 ELSE 0.0 END) AS steam_gt_5pct,
                AVG(CASE WHEN early_clv > 0.0 THEN 1.0 ELSE 0.0 END) AS pos_clv_rate,
                AVG(CASE WHEN early_clv > 0.0 THEN early_clv END) AS pos_clv_mean,
                AVG(early_clv) AS mean_early_clv
            FROM long_outcomes
            GROUP BY cohort, div, league_name
        )
        SELECT
            m.cohort,
            m.div,
            m.league_name,
            m.n_matches,
            o.n_outcomes,
            o.mean_abs_move,
            m.max_outcome_abs_move_mean,
            o.steam_gt_3pct,
            o.steam_gt_5pct,
            m.match_steam_gt_3pct,
            m.match_steam_gt_5pct,
            o.pos_clv_rate,
            o.pos_clv_mean,
            o.mean_early_clv
        FROM match_max m
        JOIN outcome_stats o
          ON m.cohort = o.cohort AND m.div = o.div AND m.league_name = o.league_name
        ORDER BY m.cohort, m.div
    """
    return query_duckdb_polars({"enriched": enriched_df}, query)


def phantom_longshot_audit(
    enriched_df: pl.DataFrame,
    min_odds: float = 5.0,
) -> pl.DataFrame:
    """Audit Multiplicative vs Power vs Shin devigging distortion on O >= min_odds."""
    threshold = float(min_odds)
    query = f"""
        WITH long_rows AS (
            SELECT cohort, 'H' AS outcome, psh AS odds_open,
                   pin_open_mult_h AS p_mult, pin_open_pow_h AS p_pow,
                   pin_open_shin_h AS p_shin, pin_open_wc_h AS p_wc,
                   pin_close_shin_h AS p_close_shin,
                   CASE WHEN ftr = 'H' THEN 1.0 ELSE 0.0 END AS won
            FROM enriched
            WHERE ftr IN ('H', 'D', 'A') AND psh >= {threshold}
              AND pin_open_shin_h IS NOT NULL AND pin_close_shin_h IS NOT NULL
            UNION ALL
            SELECT cohort, 'D' AS outcome, psd AS odds_open,
                   pin_open_mult_d AS p_mult, pin_open_pow_d AS p_pow,
                   pin_open_shin_d AS p_shin, pin_open_wc_d AS p_wc,
                   pin_close_shin_d AS p_close_shin,
                   CASE WHEN ftr = 'D' THEN 1.0 ELSE 0.0 END AS won
            FROM enriched
            WHERE ftr IN ('H', 'D', 'A') AND psd >= {threshold}
              AND pin_open_shin_d IS NOT NULL AND pin_close_shin_d IS NOT NULL
            UNION ALL
            SELECT cohort, 'A' AS outcome, psa AS odds_open,
                   pin_open_mult_a AS p_mult, pin_open_pow_a AS p_pow,
                   pin_open_shin_a AS p_shin, pin_open_wc_a AS p_wc,
                   pin_close_shin_a AS p_close_shin,
                   CASE WHEN ftr = 'A' THEN 1.0 ELSE 0.0 END AS won
            FROM enriched
            WHERE ftr IN ('H', 'D', 'A') AND psa >= {threshold}
              AND pin_open_shin_a IS NOT NULL AND pin_close_shin_a IS NOT NULL
        ),
        grouped AS (
            SELECT
                cohort,
                COUNT(*) AS n_selections,
                AVG(odds_open) AS mean_odds_open,
                AVG(won) AS realized_hit_rate,
                AVG(p_mult) AS mean_p_mult,
                AVG(p_pow) AS mean_p_pow,
                AVG(p_shin) AS mean_p_shin,
                AVG(p_wc) AS mean_p_wc,
                AVG(p_close_shin) AS mean_p_close_shin,
                AVG(p_mult - won) AS bias_mult,
                AVG(p_pow - won) AS bias_pow,
                AVG(p_shin - won) AS bias_shin,
                AVG(p_mult - p_shin) AS mult_minus_shin,
                AVG(p_pow - p_shin) AS pow_minus_shin,
                AVG(won * odds_open - 1.0) AS realized_roi_open
            FROM long_rows
            GROUP BY cohort
            UNION ALL
            SELECT
                'ALL' AS cohort,
                COUNT(*) AS n_selections,
                AVG(odds_open) AS mean_odds_open,
                AVG(won) AS realized_hit_rate,
                AVG(p_mult) AS mean_p_mult,
                AVG(p_pow) AS mean_p_pow,
                AVG(p_shin) AS mean_p_shin,
                AVG(p_wc) AS mean_p_wc,
                AVG(p_close_shin) AS mean_p_close_shin,
                AVG(p_mult - won) AS bias_mult,
                AVG(p_pow - won) AS bias_pow,
                AVG(p_shin - won) AS bias_shin,
                AVG(p_mult - p_shin) AS mult_minus_shin,
                AVG(p_pow - p_shin) AS pow_minus_shin,
                AVG(won * odds_open - 1.0) AS realized_roi_open
            FROM long_rows
        )
        SELECT * FROM grouped
        ORDER BY CASE WHEN cohort = 'ALL' THEN 1 ELSE 0 END, cohort
    """
    return query_duckdb_polars({"enriched": enriched_df}, query)


def naive_favorite_kill_test(
    enriched_df: pl.DataFrame,
    min_prob: float = 0.65,
) -> pl.DataFrame:
    """Kill-test showing high win rate on favorites (p_open_shin >= min_prob) != +EV."""
    threshold = float(min_prob)
    query = f"""
        WITH fav_rows AS (
            SELECT cohort, psh AS odds_open,
                   pin_open_shin_h AS p_open_shin,
                   pin_close_shin_h AS p_close_shin,
                   CASE WHEN ftr = 'H' THEN 1.0 ELSE 0.0 END AS won
            FROM enriched
            WHERE ftr IN ('H', 'D', 'A') AND psh > 1.0
              AND pin_open_shin_h >= {threshold} AND pin_close_shin_h IS NOT NULL
            UNION ALL
            SELECT cohort, psd AS odds_open,
                   pin_open_shin_d AS p_open_shin,
                   pin_close_shin_d AS p_close_shin,
                   CASE WHEN ftr = 'D' THEN 1.0 ELSE 0.0 END AS won
            FROM enriched
            WHERE ftr IN ('H', 'D', 'A') AND psd > 1.0
              AND pin_open_shin_d >= {threshold} AND pin_close_shin_d IS NOT NULL
            UNION ALL
            SELECT cohort, psa AS odds_open,
                   pin_open_shin_a AS p_open_shin,
                   pin_close_shin_a AS p_close_shin,
                   CASE WHEN ftr = 'A' THEN 1.0 ELSE 0.0 END AS won
            FROM enriched
            WHERE ftr IN ('H', 'D', 'A') AND psa > 1.0
              AND pin_open_shin_a >= {threshold} AND pin_close_shin_a IS NOT NULL
        ),
        grouped AS (
            SELECT
                cohort,
                COUNT(*) AS n_bets,
                AVG(won) AS win_rate,
                AVG(odds_open) AS mean_odds_open,
                AVG(p_open_shin) AS mean_p_open_shin,
                AVG(p_close_shin) AS mean_p_close_shin,
                AVG(odds_open * p_close_shin - 1.0) AS mean_clv_vs_close_shin,
                AVG(won * odds_open - 1.0) AS realized_roi_open,
                SUM(won * odds_open - 1.0) AS total_profit_units
            FROM fav_rows
            GROUP BY cohort
            UNION ALL
            SELECT
                'ALL' AS cohort,
                COUNT(*) AS n_bets,
                AVG(won) AS win_rate,
                AVG(odds_open) AS mean_odds_open,
                AVG(p_open_shin) AS mean_p_open_shin,
                AVG(p_close_shin) AS mean_p_close_shin,
                AVG(odds_open * p_close_shin - 1.0) AS mean_clv_vs_close_shin,
                AVG(won * odds_open - 1.0) AS realized_roi_open,
                SUM(won * odds_open - 1.0) AS total_profit_units
            FROM fav_rows
        )
        SELECT * FROM grouped
        ORDER BY CASE WHEN cohort = 'ALL' THEN 1 ELSE 0 END, cohort
    """
    return query_duckdb_polars({"enriched": enriched_df}, query)


def _resolve_elo_model_label(enriched_df: pl.DataFrame) -> str:
    if "elo_source" not in enriched_df.columns:
        return "club_elo_1x2"
    sources = [
        str(val)
        for val in enriched_df["elo_source"].drop_nulls().unique().to_list()
        if str(val).strip()
    ]
    if len(sources) == 1:
        src = sources[0]
        return src if src.endswith("_1x2") else f"{src}_1x2"
    if len(sources) > 1:
        return "mixed_elo_1x2"
    return "club_elo_1x2"


def calibration_benchmark(enriched_df: pl.DataFrame) -> pl.DataFrame:
    """Compare multi-class Brier score and log-loss on a common-support match intersection."""
    cols = set(enriched_df.columns)
    elo_label = _resolve_elo_model_label(enriched_df)
    candidates: list[tuple[str, str, str, str]] = [
        ("pinnacle_close_shin", "pin_close_shin_h", "pin_close_shin_d", "pin_close_shin_a"),
        ("pinnacle_open_shin", "pin_open_shin_h", "pin_open_shin_d", "pin_open_shin_a"),
        ("pinnacle_open_mult", "pin_open_mult_h", "pin_open_mult_d", "pin_open_mult_a"),
        (elo_label, "elo_p_h", "elo_p_d", "elo_p_a"),
        ("dc_shots_1x2", "dc_shots_p_h", "dc_shots_p_d", "dc_shots_p_a"),
    ]

    active_candidates: list[tuple[str, str, str, str]] = []
    for model_name, col_h, col_d, col_a in candidates:
        if not ({col_h, col_d, col_a, "ftr"} <= cols):
            continue
        has_any = enriched_df.filter(
            pl.col("ftr").is_in(["H", "D", "A"])
            & pl.col(col_h).is_not_null()
            & pl.col(col_d).is_not_null()
            & pl.col(col_a).is_not_null()
            & pl.col(col_h).is_finite()
            & pl.col(col_d).is_finite()
            & pl.col(col_a).is_finite()
        ).height > 0
        if has_any:
            active_candidates.append((model_name, col_h, col_d, col_a))

    if not active_candidates:
        return pl.DataFrame(
            schema={
                "model": pl.Utf8,
                "n_matches": pl.Int64,
                "brier_score": pl.Float64,
                "log_loss": pl.Float64,
            }
        )

    # Common-support intersection: every model is evaluated on the exact same matches.
    support_expr = pl.col("ftr").is_in(["H", "D", "A"])
    if any(name == "dc_shots_1x2" for name, _, _, _ in active_candidates) and (
        "dc_shots_ready" in cols
    ):
        support_expr = support_expr & pl.col("dc_shots_ready").fill_null(False)
    for _, col_h, col_d, col_a in active_candidates:
        support_expr = (
            support_expr
            & pl.col(col_h).is_not_null()
            & pl.col(col_d).is_not_null()
            & pl.col(col_a).is_not_null()
            & pl.col(col_h).is_finite()
            & pl.col(col_d).is_finite()
            & pl.col(col_a).is_finite()
        )
    common_df = enriched_df.filter(support_expr)
    if common_df.height == 0:
        return pl.DataFrame(
            schema={
                "model": pl.Utf8,
                "n_matches": pl.Int64,
                "brier_score": pl.Float64,
                "log_loss": pl.Float64,
            }
        )

    actuals = [_FTR_TO_INDEX[str(res)] for res in common_df["ftr"].to_list()]
    rows: list[dict[str, object]] = []
    for model_name, col_h, col_d, col_a in active_candidates:
        probs_matrix = [
            [float(h), float(d), float(a)]
            for h, d, a in zip(
                common_df[col_h].to_list(),
                common_df[col_d].to_list(),
                common_df[col_a].to_list(),
                strict=True,
            )
        ]
        rows.append(
            {
                "model": model_name,
                "n_matches": common_df.height,
                "brier_score": multiclass_brier_score(probs_matrix, actuals),
                "log_loss": multiclass_log_loss(probs_matrix, actuals),
            }
        )

    return pl.DataFrame(rows).sort("log_loss")


def rank_target_leagues(vig_df: pl.DataFrame, movement_df: pl.DataFrame) -> pl.DataFrame:
    """Rank leagues by same-market 1X2 movement-to-vig ratio for Move #2 (T-60m recorder).

    Avoids double-counting vig or mixing 2-way AH vig with 3-way 1X2 opening-vs-closing
    CLV. ``move_to_vig_ratio`` is a relative ranking heuristic, not an exact single-outcome
    break-even threshold. ``oracle_early_clv_upper_bound`` is reported strictly as a
    hindsight diagnostic.
    """
    query = """
        WITH joined AS (
            SELECT
                v.cohort,
                v.div,
                v.league_name,
                m.n_matches,
                v.pin_1x2_close_vig_mean,
                v.pin_ah_close_vig_mean,
                v.pin_1x2_close_vig_mean AS vig_hurdle,
                m.mean_abs_move,
                m.steam_gt_3pct,
                m.steam_gt_5pct,
                m.pos_clv_rate,
                COALESCE(m.pos_clv_mean, 0.0) AS pos_clv_mean,
                (m.pos_clv_rate * COALESCE(m.pos_clv_mean, 0.0)) AS oracle_early_clv_upper_bound
            FROM vig v
            JOIN move m
              ON v.cohort = m.cohort AND v.div = m.div AND v.league_name = m.league_name
        ),
        scored AS (
            SELECT
                *,
                mean_abs_move / NULLIF(pin_1x2_close_vig_mean, 0.0) AS move_to_vig_ratio
            FROM joined
        )
        SELECT
            ROW_NUMBER() OVER (
                ORDER BY move_to_vig_ratio DESC NULLS LAST,
                         steam_gt_3pct DESC NULLS LAST,
                         pos_clv_rate DESC NULLS LAST,
                         div ASC
            ) AS priority_rank,
            cohort,
            div,
            league_name,
            n_matches,
            pin_1x2_close_vig_mean,
            pin_ah_close_vig_mean,
            vig_hurdle,
            mean_abs_move,
            steam_gt_3pct,
            steam_gt_5pct,
            pos_clv_rate,
            pos_clv_mean,
            move_to_vig_ratio,
            oracle_early_clv_upper_bound
        FROM scored
        ORDER BY priority_rank ASC
    """
    return query_duckdb_polars({"vig": vig_df, "move": movement_df}, query)
