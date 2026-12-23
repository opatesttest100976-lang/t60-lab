"""Zero-look-ahead rolling shot/goal-expectancy Dixon-Coles baseline model."""

from __future__ import annotations

import math

import polars as pl

from t60_lab.quant import (
    dixon_coles_score_matrix,
    score_matrix_1x2_probs,
    score_matrix_ou_probs,
)


def _valid_nonneg_int(val: object) -> int | None:
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, int):
        return val if val >= 0 else None
    f = float(val)
    if not math.isfinite(f) or f < 0.0 or not f.is_integer():
        return None
    return int(f)


def compute_pit_dc_shots_probs(
    matches_df: pl.DataFrame,
    *,
    alpha: float = 0.12,
    prior_matches: float = 6.0,
    rho: float = -0.05,
    goal_weight: float = 0.35,
    sot_weight: float = 0.28,
    off_target_weight: float = 0.04,
    season_reversion: float = 0.35,
    min_team_matches: int = 5,
    max_goals: int = 10,
    init_home_avg: float = 1.45,
    init_away_avg: float = 1.15,
) -> pl.DataFrame:
    """Attach strictly point-in-time rolling Dixon-Coles probabilities using shots & goals.

    For every match (sorted chronologically by ``match_date, kickoff_time, div,
    home_team, away_team`` for row-shuffle invariance):
      1. Predict ``lam_home, lam_away`` and 1X2 / O/U 2.5 probabilities using ONLY
         prior team attack/defense EWMA factors and running league averages.
      2. Update team EWMA factors and league averages strictly AFTER recording the
         prediction (unplayed fixtures with null ``fthg``/``ftag`` do not update state).

    When ``home_shots``, ``away_shots``, ``home_sot``, and ``away_sot`` are present,
    each played match uses a shot-based xG proxy blended with actual goals:
        ``shot_xg = sot_weight * sot + off_target_weight * max(0, shots - sot)``
        ``eff = goal_weight * goals + (1 - goal_weight) * shot_xg``
    Otherwise it falls back cleanly to actual goals for that match.
    """
    if not (0.0 < alpha <= 1.0):
        raise ValueError(f"alpha must be in (0, 1], got {alpha!r}")
    if prior_matches < 0.0 or not math.isfinite(prior_matches):
        raise ValueError(f"prior_matches must be finite and >= 0, got {prior_matches!r}")
    if not (0.0 <= goal_weight <= 1.0):
        raise ValueError(f"goal_weight must be in [0, 1], got {goal_weight!r}")
    if not (0.0 <= season_reversion <= 1.0):
        raise ValueError(f"season_reversion must be in [0, 1], got {season_reversion!r}")
    if isinstance(min_team_matches, bool) or min_team_matches < 0:
        raise ValueError(f"min_team_matches must be >= 0, got {min_team_matches!r}")

    dc_schema: dict[str, pl.DataType] = {
        "dc_shots_lam_h": pl.Float64,
        "dc_shots_lam_a": pl.Float64,
        "dc_shots_p_h": pl.Float64,
        "dc_shots_p_d": pl.Float64,
        "dc_shots_p_a": pl.Float64,
        "dc_shots_p_over25": pl.Float64,
        "dc_shots_p_under25": pl.Float64,
        "dc_shots_ready": pl.Boolean,
    }
    if matches_df.height == 0:
        empty_cols = [pl.Series(name, [], dtype=dtype) for name, dtype in dc_schema.items()]
        return matches_df.with_columns(empty_cols)

    cols = set(matches_df.columns)
    working = matches_df.with_row_index("_orig_idx")
    sort_cols = ["match_date"]
    if "kickoff_time" in cols:
        working = working.with_columns(pl.col("kickoff_time").fill_null("").alias("_ko_sort"))
        sort_cols.append("_ko_sort")
    for name in ("div", "home_team", "away_team"):
        if name in cols:
            sort_cols.append(name)
    working = working.sort(sort_cols)

    # State per (div, team) and per div.
    league_home_avg: dict[str, float] = {}
    league_away_avg: dict[str, float] = {}
    league_played: dict[str, int] = {}

    team_att: dict[tuple[str, str], float] = {}
    team_def: dict[tuple[str, str], float] = {}
    team_count: dict[tuple[str, str], int] = {}
    team_last_season: dict[tuple[str, str], str] = {}

    def _prepare_team(div_code: str, team: str, season: str) -> tuple[float, float, int]:
        key = (div_code, team)
        if key not in team_att:
            team_att[key] = 1.0
            team_def[key] = 1.0
            team_count[key] = 0
            team_last_season[key] = season
        elif season and team_last_season[key] and season != team_last_season[key]:
            # Shrink extreme attack/defense ratios toward neutral 1.0 at season boundary.
            team_att[key] = (1.0 - season_reversion) * team_att[key] + season_reversion * 1.0
            team_def[key] = (1.0 - season_reversion) * team_def[key] + season_reversion * 1.0
            team_last_season[key] = season
        return team_att[key], team_def[key], team_count[key]

    out_rows: list[dict[str, object]] = []
    for row in working.to_dicts():
        orig_idx = int(row["_orig_idx"])
        div_code = str(row.get("div") or "UNK")
        season = str(row.get("season") or "")
        home_team = str(row["home_team"])
        away_team = str(row["away_team"])

        lg_h = league_home_avg.get(div_code, init_home_avg)
        lg_a = league_away_avg.get(div_code, init_away_avg)

        h_att, h_def, h_n = _prepare_team(div_code, home_team, season)
        a_att, a_def, a_n = _prepare_team(div_code, away_team, season)

        h_att_s = (h_n * h_att + prior_matches * 1.0) / (h_n + prior_matches) if (
            h_n + prior_matches
        ) > 0.0 else 1.0
        h_def_s = (h_n * h_def + prior_matches * 1.0) / (h_n + prior_matches) if (
            h_n + prior_matches
        ) > 0.0 else 1.0
        a_att_s = (a_n * a_att + prior_matches * 1.0) / (a_n + prior_matches) if (
            a_n + prior_matches
        ) > 0.0 else 1.0
        a_def_s = (a_n * a_def + prior_matches * 1.0) / (a_n + prior_matches) if (
            a_n + prior_matches
        ) > 0.0 else 1.0

        lam_h = min(max(lg_h * h_att_s * a_def_s, 0.20), 4.50)
        lam_a = min(max(lg_a * a_att_s * h_def_s, 0.20), 4.50)

        mat = dixon_coles_score_matrix(lam_h, lam_a, rho=rho, max_goals=max_goals)
        p_h, p_d, p_a = score_matrix_1x2_probs(mat)
        p_over25, _, p_under25 = score_matrix_ou_probs(mat, line=2.5)
        ready = h_n >= min_team_matches and a_n >= min_team_matches

        out_rows.append(
            {
                "_orig_idx": orig_idx,
                "dc_shots_lam_h": lam_h,
                "dc_shots_lam_a": lam_a,
                "dc_shots_p_h": p_h,
                "dc_shots_p_d": p_d,
                "dc_shots_p_a": p_a,
                "dc_shots_p_over25": p_over25,
                "dc_shots_p_under25": p_under25,
                "dc_shots_ready": ready,
            }
        )

        # Post-match update ONLY for completed matches.
        gh = _valid_nonneg_int(row.get("fthg"))
        ga = _valid_nonneg_int(row.get("ftag"))
        if gh is None or ga is None:
            continue

        hs = _valid_nonneg_int(row.get("home_shots"))
        a_s = _valid_nonneg_int(row.get("away_shots"))
        hst = _valid_nonneg_int(row.get("home_sot"))
        ast = _valid_nonneg_int(row.get("away_sot"))

        if hs is not None and a_s is not None and hst is not None and ast is not None:
            shot_xg_h = sot_weight * hst + off_target_weight * max(0, hs - hst)
            shot_xg_a = sot_weight * ast + off_target_weight * max(0, a_s - ast)
            eff_h = goal_weight * float(gh) + (1.0 - goal_weight) * shot_xg_h
            eff_a = goal_weight * float(ga) + (1.0 - goal_weight) * shot_xg_a
        else:
            eff_h = float(gh)
            eff_a = float(ga)

        # Compute relative attack/defense ratios against pre-match league baseline.
        base_h = max(lg_h, 0.40)
        base_a = max(lg_a, 0.40)
        obs_h_att = min(max(eff_h / base_h, 0.15), 4.0)
        obs_h_def = min(max(eff_a / base_a, 0.15), 4.0)
        obs_a_att = min(max(eff_a / base_a, 0.15), 4.0)
        obs_a_def = min(max(eff_h / base_h, 0.15), 4.0)

        h_key = (div_code, home_team)
        a_key = (div_code, away_team)
        team_att[h_key] = (1.0 - alpha) * team_att[h_key] + alpha * obs_h_att
        team_def[h_key] = (1.0 - alpha) * team_def[h_key] + alpha * obs_h_def
        team_count[h_key] += 1

        team_att[a_key] = (1.0 - alpha) * team_att[a_key] + alpha * obs_a_att
        team_def[a_key] = (1.0 - alpha) * team_def[a_key] + alpha * obs_a_def
        team_count[a_key] += 1

        lg_n = league_played.get(div_code, 0)
        # Running EWMA (clamped step size so early games adapt quickly, long run stabilizes).
        lg_step = max(0.01, 1.0 / (lg_n + 20.0))
        league_home_avg[div_code] = (1.0 - lg_step) * lg_h + lg_step * max(eff_h, 0.10)
        league_away_avg[div_code] = (1.0 - lg_step) * lg_a + lg_step * max(eff_a, 0.10)
        league_played[div_code] = lg_n + 1

    out_rows.sort(key=lambda r: int(r["_orig_idx"]))
    new_cols = [
        pl.Series(name, [r[name] for r in out_rows], dtype=dtype)
        for name, dtype in dc_schema.items()
    ]
    return matches_df.with_columns(new_cols)
