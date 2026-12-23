"""Pure, deterministic quantitative primitives for odds devigging and evaluation.

Zero look-ahead bias and zero third-party dependencies so these helpers can be reused
directly across local Windows runs, CI, and standalone Google Colab notebooks.
"""

from __future__ import annotations

import math
from collections.abc import Sequence


def _validate_odds(odds: Sequence[float]) -> list[float]:
    if len(odds) < 2:
        raise ValueError(f"Expected at least 2 outcomes, got {len(odds)}")
    values: list[float] = []
    for odd in odds:
        val = float(odd)
        if not math.isfinite(val) or val <= 1.0:
            raise ValueError(f"Decimal odds must be finite and > 1.0, got {odd!r}")
        values.append(val)
    return values


def _shin_probs(implied: list[float], total_implied: float, z: float) -> list[float]:
    """Evaluate Shin (1992/1993) probabilities in a cancellation-safe form.

    Algebraically identical to:
        p_i(z) = (sqrt(z^2 + 4 * (1 - z) * q_i^2 / S) - z) / (2 * (1 - z))
    Rationalizing the numerator gives:
        p_i(z) = (2 * q_i^2 / S) / (z + sqrt(z^2 + 4 * (1 - z) * q_i^2 / S))
    which avoids catastrophic cancellation as z -> 1-.
    """
    one_minus_z = 1.0 - z
    probs: list[float] = []
    for q in implied:
        q_sq_over_s = (q * q) / total_implied
        denom = z + math.sqrt(z * z + 4.0 * one_minus_z * q_sq_over_s)
        probs.append((2.0 * q_sq_over_s) / denom)
    return probs


def overround(odds: Sequence[float]) -> float:
    """Return bookmaker overround (vig): sum(1 / O_i) - 1."""
    values = _validate_odds(odds)
    return sum(1.0 / o for o in values) - 1.0


def devig_multiplicative(odds: Sequence[float]) -> list[float]:
    """Strip bookmaker margin proportionally: p_i = q_i / sum(q_j)."""
    values = _validate_odds(odds)
    implied = [1.0 / o for o in values]
    total = sum(implied)
    return [q / total for q in implied]


def devig_power(
    odds: Sequence[float],
    tol: float = 1e-12,
    max_iter: int = 80,
) -> tuple[list[float], float]:
    """Solve sum(q_i ** k) = 1 via monotone bisection, returning (probs, k)."""
    if tol <= 0.0:
        raise ValueError(f"tol must be > 0, got {tol!r}")
    if max_iter < 1:
        raise ValueError(f"max_iter must be >= 1, got {max_iter!r}")

    values = _validate_odds(odds)
    implied = [1.0 / o for o in values]
    total = sum(implied)
    if abs(total - 1.0) <= tol:
        return [q / total for q in implied], 1.0

    def residual(exponent: float) -> float:
        return sum(q**exponent for q in implied) - 1.0

    if total > 1.0:
        lo = 1.0
        hi = 2.0
        while residual(hi) > 0.0 and hi < 1e12:
            hi *= 2.0
    else:
        hi = 1.0
        lo = 0.5
        while residual(lo) < 0.0 and lo > 1e-12:
            lo *= 0.5

    k = 0.5 * (lo + hi)
    for _ in range(max_iter):
        k = 0.5 * (lo + hi)
        err = residual(k)
        if abs(err) <= tol or (hi - lo) <= tol:
            break
        if err > 0.0:
            lo = k
        else:
            hi = k

    probs = [q**k for q in implied]
    prob_sum = sum(probs)
    if not math.isfinite(prob_sum) or abs(prob_sum - 1.0) > 1e-6:
        raise ValueError(
            f"devig_power failed to converge (sum={prob_sum:.8g}, k={k:.6g}, odds={values!r})"
        )
    return probs, k


def devig_shin(
    odds: Sequence[float],
    tol: float = 1e-12,
    max_iter: int = 80,
) -> tuple[list[float], float]:
    """Exact Shin (1992/1993) insider-trading devigging solver.

    Solves sum(p_i(z)) = 1 on z in [0, 1) when S = sum(q_i) > 1.
    Note: for 2-outcome markets (n == 2, e.g. Asian Handicap or Over/Under),
    Shin probabilities are algebraically identical to additive (equal-margin) devigging.
    Falls back cleanly to multiplicative devigging with z = 0.0 when S <= 1.
    """
    if tol <= 0.0:
        raise ValueError(f"tol must be > 0, got {tol!r}")
    if max_iter < 1:
        raise ValueError(f"max_iter must be >= 1, got {max_iter!r}")

    values = _validate_odds(odds)
    implied = [1.0 / o for o in values]
    total = sum(implied)
    if total <= 1.0 or (total - 1.0) <= tol:
        return [q / total for q in implied], 0.0

    def residual(z_val: float) -> float:
        return sum(_shin_probs(implied, total, z_val)) - 1.0

    lo = 0.0
    hi = 1.0 - 1e-12
    if residual(hi) >= 0.0:
        return [q / total for q in implied], 0.0

    z = 0.0
    for _ in range(max_iter):
        z = 0.5 * (lo + hi)
        err = residual(z)
        if abs(err) <= tol or (hi - lo) <= tol:
            break
        if err > 0.0:
            lo = z
        else:
            hi = z

    probs = _shin_probs(implied, total, z)
    prob_sum = sum(probs)
    if not math.isfinite(prob_sum) or abs(prob_sum - 1.0) > 1e-6:
        raise ValueError(
            f"devig_shin failed to converge (sum={prob_sum:.8g}, z={z:.6g}, odds={values!r})"
        )
    return probs, z


def devig_consensus_worst_case(odds: Sequence[float]) -> list[float]:
    """Return conservative per-outcome min(p_power_i, p_shin_i) for H2.1a filtering."""
    p_power, _ = devig_power(odds)
    p_shin, _ = devig_shin(odds)
    return [min(pp, ps) for pp, ps in zip(p_power, p_shin, strict=True)]


def closing_line_value(odds_taken: float, prob_close_devigged: float) -> float:
    """Return Closing Line Value: O_taken * p_close_devigged - 1.0."""
    o_val = float(odds_taken)
    p_val = float(prob_close_devigged)
    if not math.isfinite(o_val) or o_val <= 1.0:
        raise ValueError(f"odds_taken must be finite and > 1.0, got {odds_taken!r}")
    if not math.isfinite(p_val) or not (0.0 <= p_val <= 1.0):
        raise ValueError(f"prob_close_devigged must be in [0, 1], got {prob_close_devigged!r}")
    return o_val * p_val - 1.0


def fractional_kelly_stake(
    prob: float,
    odds: float,
    fraction: float = 0.20,
    max_nav_cap: float = 0.02,
) -> float:
    """Compute fixed fractional Kelly stake capped by max_nav_cap.

    This applies a constant multiplier ``fraction`` to full binary Kelly without
    estimation-error variance shrinkage. For Baker-McHale (2013) adaptive shrinkage
    using ``sigma_p``, call ``baker_mchale_kelly_stake``.
    """
    p_val = float(prob)
    o_val = float(odds)
    f_val = float(fraction)
    cap_val = float(max_nav_cap)
    if not math.isfinite(p_val) or not (0.0 <= p_val <= 1.0):
        raise ValueError(f"prob must be in [0, 1], got {prob!r}")
    if not math.isfinite(o_val) or o_val <= 1.0:
        raise ValueError(f"odds must be finite and > 1.0, got {odds!r}")
    if not math.isfinite(f_val) or f_val < 0.0:
        raise ValueError(f"fraction must be finite and >= 0, got {fraction!r}")
    if not math.isfinite(cap_val) or cap_val < 0.0:
        raise ValueError(f"max_nav_cap must be finite and >= 0, got {max_nav_cap!r}")

    net_odds = o_val - 1.0
    full_kelly = (net_odds * p_val - (1.0 - p_val)) / net_odds
    if full_kelly <= 0.0:
        return 0.0
    return min(full_kelly * f_val, cap_val)


def _validate_prob_row(row: Sequence[float], sum_tol: float = 1e-6) -> list[float]:
    if len(row) < 2:
        raise ValueError(f"Each probability row must have >= 2 classes, got {len(row)}")
    vals: list[float] = []
    for p in row:
        val = float(p)
        if not math.isfinite(val) or val < 0.0:
            raise ValueError(f"Probabilities must be finite and >= 0.0, got {p!r}")
        vals.append(val)
    total = sum(vals)
    if abs(total - 1.0) > sum_tol:
        raise ValueError(
            f"Probability row must sum to 1.0 within {sum_tol:g}, got {total:.12g}"
        )
    return vals


def multiclass_brier_score(
    probs_matrix: Sequence[Sequence[float]],
    actual_indices: Sequence[int],
    sum_tol: float = 1e-6,
) -> float:
    """Mean multi-class Brier score: mean(sum_k (p_ik - y_ik)^2)."""
    if len(probs_matrix) == 0:
        raise ValueError("probs_matrix must not be empty")
    if len(probs_matrix) != len(actual_indices):
        raise ValueError("probs_matrix and actual_indices must have equal length")

    total = 0.0
    for row, actual in zip(probs_matrix, actual_indices, strict=True):
        vals = _validate_prob_row(row, sum_tol=sum_tol)
        if isinstance(actual, bool) or not isinstance(actual, int):
            raise ValueError(f"actual index must be an int (not bool), got {actual!r}")
        if not (0 <= actual < len(vals)):
            raise ValueError(f"actual index {actual} out of range for row length {len(vals)}")
        total += sum(
            (p - (1.0 if idx == actual else 0.0)) ** 2 for idx, p in enumerate(vals)
        )
    return total / len(probs_matrix)


def multiclass_log_loss(
    probs_matrix: Sequence[Sequence[float]],
    actual_indices: Sequence[int],
    eps: float = 1e-15,
    sum_tol: float = 1e-6,
) -> float:
    """Mean multi-class cross-entropy (log-loss) with probability clipping."""
    if len(probs_matrix) == 0:
        raise ValueError("probs_matrix must not be empty")
    if len(probs_matrix) != len(actual_indices):
        raise ValueError("probs_matrix and actual_indices must have equal length")
    if not (0.0 < eps < 0.5):
        raise ValueError(f"eps must be in (0, 0.5), got {eps!r}")

    total = 0.0
    for row, actual in zip(probs_matrix, actual_indices, strict=True):
        vals = _validate_prob_row(row, sum_tol=sum_tol)
        if isinstance(actual, bool) or not isinstance(actual, int):
            raise ValueError(f"actual index must be an int (not bool), got {actual!r}")
        if not (0 <= actual < len(vals)):
            raise ValueError(f"actual index {actual} out of range for row length {len(vals)}")
        p_actual = min(max(vals[actual], eps), 1.0 - eps)
        total += -math.log(p_actual)
    return total / len(probs_matrix)


def elo_1x2_probs(
    home_elo: float,
    away_elo: float,
    home_adv: float = 65.0,
    draw_scale: float = 0.75,
) -> list[float]:
    """Calibrated Davidson-Elo 1X2 baseline returning [p_home, p_draw, p_away].

    Uses the overflow-safe Davidson (1970) Bradley-Terry extension with ties:
      logits = (+d, log(draw_scale), -d),
      where d = (home_elo + home_adv - away_elo) * ln(10) / 800.
    At equal strength (diff == 0) and draw_scale == 0.75, p_draw = 0.75 / 2.75 ≈ 0.273.

    Coupling-bias note: with ``draw_scale=0.75`` and divisor ``800``, the Davidson
    expected score ``E_dav = p_home + 0.5 * p_draw`` is compressed by up to -7.45 pp
    (at ``diff ≈ +334.4``) relative to the standard logistic Elo expectation
    ``1 / (1 + 10^(-diff/400))``. For self-consistent rating updates alongside these
    probabilities, use ``elo_expected_and_update(..., expected_mode="davidson")``.
    """
    if not (
        math.isfinite(home_elo)
        and math.isfinite(away_elo)
        and math.isfinite(home_adv)
        and math.isfinite(draw_scale)
    ):
        raise ValueError("Elo inputs must be finite")
    if draw_scale < 0.0:
        raise ValueError(f"draw_scale must be >= 0, got {draw_scale!r}")

    diff = (float(home_elo) + float(home_adv)) - float(away_elo)
    d = diff * math.log(10.0) / 800.0
    if draw_scale == 0.0:
        if d >= 0.0:
            exp_neg = math.exp(-2.0 * d)
            p_home = 1.0 / (1.0 + exp_neg)
            return [p_home, 0.0, 1.0 - p_home]
        exp_pos = math.exp(2.0 * d)
        p_away = 1.0 / (1.0 + exp_pos)
        return [1.0 - p_away, 0.0, p_away]

    log_h = d
    log_d = math.log(float(draw_scale))
    log_a = -d
    shift = max(log_h, log_d, log_a)
    w_h = math.exp(log_h - shift)
    w_d = math.exp(log_d - shift)
    w_a = math.exp(log_a - shift)
    denom = w_h + w_d + w_a
    return [w_h / denom, w_d / denom, w_a / denom]


def _validate_single_odds(odds: float) -> float:
    o_val = float(odds)
    if not math.isfinite(o_val) or o_val <= 1.0:
        raise ValueError(f"Decimal odds must be finite and > 1.0, got {odds!r}")
    return o_val


def _validate_quarter_line(line: float, name: str = "line") -> float:
    val = float(line)
    if not math.isfinite(val):
        raise ValueError(f"{name} must be finite, got {line!r}")
    if abs(val * 4.0 - round(val * 4.0)) > 1e-9:
        raise ValueError(f"{name} must be a multiple of 0.25, got {line!r}")
    return val


def _settle_single_handicap_leg(diff: float, odds: float) -> float:
    if diff > 1e-12:
        return odds - 1.0
    if diff < -1e-12:
        return -1.0
    return 0.0


def _validate_goals(fthg: int, ftag: int) -> tuple[int, int]:
    for name, raw in (("fthg", fthg), ("ftag", ftag)):
        if isinstance(raw, bool) or not isinstance(raw, int):
            raise ValueError(f"{name} must be a non-negative integer, got {raw!r}")
        if raw < 0:
            raise ValueError(f"{name} must be >= 0, got {raw!r}")
    return fthg, ftag


def settle_1x2_profit(selection: str, ftr: str, odds: float) -> float:
    """Return unit-stake profit for a 1X2 bet: ``odds - 1`` on hit, ``-1`` on miss."""
    if selection not in ("H", "D", "A"):
        raise ValueError(f"selection must be one of 'H', 'D', 'A', got {selection!r}")
    if ftr not in ("H", "D", "A"):
        raise ValueError(f"ftr must be one of 'H', 'D', 'A', got {ftr!r}")
    o_val = _validate_single_odds(odds)
    return o_val - 1.0 if selection == ftr else -1.0


def settle_asian_handicap_profit(
    selection: str,
    home_line: float,
    fthg: int,
    ftag: int,
    odds: float,
) -> float:
    """Return unit-stake profit for Asian Handicap (whole, half, or quarter-line).

    Football-Data ``AHh`` is the home team's handicap; away line is ``-home_line``.
    Quarter lines split the stake 50/50 across ``line - 0.25`` and ``line + 0.25``.
    """
    if selection not in ("H", "A"):
        raise ValueError(f"selection must be 'H' or 'A', got {selection!r}")
    line_h = _validate_quarter_line(home_line, name="home_line")
    o_val = _validate_single_odds(odds)
    gh, ga = _validate_goals(fthg, ftag)
    goal_diff = gh - ga
    raw_diff = (goal_diff + line_h) if selection == "H" else (-goal_diff - line_h)
    is_quarter = round(abs(line_h) * 4.0) % 2 == 1
    if is_quarter:
        return 0.5 * _settle_single_handicap_leg(raw_diff - 0.25, o_val) + 0.5 * (
            _settle_single_handicap_leg(raw_diff + 0.25, o_val)
        )
    return _settle_single_handicap_leg(raw_diff, o_val)


def settle_totals_profit(
    selection: str,
    line: float,
    fthg: int,
    ftag: int,
    odds: float,
) -> float:
    """Return unit-stake profit for Over/Under Totals (whole, half, or quarter-line).

    Quarter lines split the stake 50/50 across ``line - 0.25`` and ``line + 0.25``.
    """
    if selection not in ("O", "U"):
        raise ValueError(f"selection must be 'O' or 'U', got {selection!r}")
    line_val = _validate_quarter_line(line, name="line")
    if line_val <= 0.0:
        raise ValueError(f"totals line must be > 0, got {line!r}")
    o_val = _validate_single_odds(odds)
    gh, ga = _validate_goals(fthg, ftag)
    total_goals = gh + ga
    raw_diff = (total_goals - line_val) if selection == "O" else (line_val - total_goals)
    is_quarter = round(abs(line_val) * 4.0) % 2 == 1
    if is_quarter:
        return 0.5 * _settle_single_handicap_leg(raw_diff - 0.25, o_val) + 0.5 * (
            _settle_single_handicap_leg(raw_diff + 0.25, o_val)
        )
    return _settle_single_handicap_leg(raw_diff, o_val)


def ev_whole_line(prob_win: float, prob_loss: float, odds: float) -> float:
    """Expected unit-stake profit on a line with push outcome: p_W * (O - 1) - p_L."""
    p_w = float(prob_win)
    p_l = float(prob_loss)
    o_val = _validate_single_odds(odds)
    if not (math.isfinite(p_w) and math.isfinite(p_l)):
        raise ValueError("Probabilities must be finite")
    if p_w < 0.0 or p_l < 0.0 or (p_w + p_l) > 1.0 + 1e-6:
        raise ValueError(
            f"Invalid win/loss probabilities: p_win={prob_win!r}, p_loss={prob_loss!r}"
        )
    return p_w * (o_val - 1.0) - p_l


def ev_quarter_line(ev_lo: float, ev_hi: float) -> float:
    """Expected unit-stake profit of a 50/50 split-stake quarter line."""
    a = float(ev_lo)
    b = float(ev_hi)
    if not (math.isfinite(a) and math.isfinite(b)):
        raise ValueError("ev_lo and ev_hi must be finite")
    return 0.5 * (a + b)


def kelly_whole_line_push(prob_win: float, prob_loss: float, odds: float) -> float:
    """Exact Kelly fraction for a whole-line market with push outcome.

    Solves max_f [p_W * ln(1 + b*f) + p_P * ln(1) + p_L * ln(1 - f)]:
      f* = (p_W * b - p_L) / (b * (p_W + p_L)), where b = odds - 1.
    """
    p_w = float(prob_win)
    p_l = float(prob_loss)
    o_val = _validate_single_odds(odds)
    if not (math.isfinite(p_w) and math.isfinite(p_l)):
        raise ValueError("Probabilities must be finite")
    if p_w < 0.0 or p_l < 0.0 or (p_w + p_l) > 1.0 + 1e-6:
        raise ValueError(
            f"Invalid win/loss probabilities: p_win={prob_win!r}, p_loss={prob_loss!r}"
        )
    b = o_val - 1.0
    num = p_w * b - p_l
    denom = b * (p_w + p_l)
    if num <= 0.0 or denom <= 0.0:
        return 0.0
    return num / denom


def kelly_quarter_line_exact(
    prob_win: float,
    prob_half: float,
    prob_loss: float,
    odds: float,
    half_kind: str,
    tol: float = 1e-12,
    max_iter: int = 100,
) -> float:
    """Exact Kelly fraction for a quarter-line split-stake bet via log-utility bisection.

    Solves dg(f)/df = 0 on (0, 1) where:
      g(f) = p_W * ln(1 + b*f) + p_H * ln(1 + r_H*f) + p_L * ln(1 - f)
    with ``r_H = -0.5`` for ``half_kind="half_loss"`` and ``r_H = 0.5 * (odds - 1)``
    for ``half_kind="half_win"``.
    Do NOT substitute ``kelly_whole_line_push`` on quarter lines (over-bets severely on -0.25).
    """
    if half_kind not in ("half_loss", "half_win"):
        raise ValueError(f"half_kind must be 'half_loss' or 'half_win', got {half_kind!r}")
    if tol <= 0.0:
        raise ValueError(f"tol must be > 0, got {tol!r}")
    if max_iter < 1:
        raise ValueError(f"max_iter must be >= 1, got {max_iter!r}")
    p_w, p_h, p_l = float(prob_win), float(prob_half), float(prob_loss)
    o_val = _validate_single_odds(odds)
    if not (math.isfinite(p_w) and math.isfinite(p_h) and math.isfinite(p_l)):
        raise ValueError("Probabilities must be finite")
    if p_w < 0.0 or p_h < 0.0 or p_l < 0.0 or abs((p_w + p_h + p_l) - 1.0) > 1e-6:
        raise ValueError(
            "Probabilities must be >= 0 and sum to 1, "
            f"got ({prob_win!r}, {prob_half!r}, {prob_loss!r})"
        )

    b = o_val - 1.0
    r_h = -0.5 if half_kind == "half_loss" else 0.5 * b

    def deriv(f: float) -> float:
        term_w = (p_w * b) / (1.0 + b * f) if p_w > 0.0 else 0.0
        term_h = (p_h * r_h) / (1.0 + r_h * f) if p_h > 0.0 else 0.0
        term_l = p_l / (1.0 - f) if p_l > 0.0 else 0.0
        return term_w + term_h - term_l

    if deriv(0.0) <= 0.0:
        return 0.0
    if p_l == 0.0 and half_kind == "half_win":
        return 1.0
    if p_l == 0.0 and deriv(1.0) >= 0.0:
        return 1.0

    lo = 0.0
    hi = 1.0 if p_l == 0.0 else 1.0 - 1e-12
    if deriv(hi) >= 0.0:
        return hi

    f_star = 0.5 * (lo + hi)
    for _ in range(max_iter):
        f_star = 0.5 * (lo + hi)
        val = deriv(f_star)
        if abs(val) <= tol or (hi - lo) <= tol:
            break
        if val > 0.0:
            lo = f_star
        else:
            hi = f_star
    return f_star


def baker_mchale_kelly_stake(
    prob_est: float,
    odds: float,
    sigma_p: float,
    max_nav_cap: float = 0.02,
) -> float:
    """Baker-McHale (2013) adaptive Kelly stake under estimation uncertainty ``sigma_p``.

    Uses the untruncated normal approximation for the probability estimate error:
      f_K = (O * p_hat - 1) / (O - 1)
      c_BM = (O * p_hat - 1)^2 / ((O * p_hat - 1)^2 + O^2 * sigma_p^2)
      stake = min(c_BM * f_K, max_nav_cap)
    Because the normal approximation is untruncated on p in [0, 1], always enforce a
    hard ``max_nav_cap``.
    """
    p_val = float(prob_est)
    o_val = _validate_single_odds(odds)
    s_val = float(sigma_p)
    cap_val = float(max_nav_cap)
    if not math.isfinite(p_val) or not (0.0 <= p_val <= 1.0):
        raise ValueError(f"prob_est must be in [0, 1], got {prob_est!r}")
    if not math.isfinite(s_val) or s_val < 0.0:
        raise ValueError(f"sigma_p must be finite and >= 0, got {sigma_p!r}")
    if not math.isfinite(cap_val) or cap_val < 0.0:
        raise ValueError(f"max_nav_cap must be finite and >= 0, got {max_nav_cap!r}")

    edge = o_val * p_val - 1.0
    if edge <= 0.0:
        return 0.0
    f_kelly = edge / (o_val - 1.0)
    edge_sq = edge * edge
    var_term = (o_val * s_val) ** 2
    c_bm = edge_sq / (edge_sq + var_term) if (edge_sq + var_term) > 0.0 else 0.0
    return min(c_bm * f_kelly, cap_val)


def elo_mean_revert(rating: float, target: float = 1500.0, rho: float = 0.25) -> float:
    """Between-season mean reversion: ``R_new = (1 - rho) * R_old + rho * target``."""
    r_val = float(rating)
    t_val = float(target)
    rho_val = float(rho)
    if not (math.isfinite(r_val) and math.isfinite(t_val) and math.isfinite(rho_val)):
        raise ValueError("Elo mean-reversion inputs must be finite")
    if not (0.0 <= rho_val <= 1.0):
        raise ValueError(f"rho must be in [0, 1], got {rho!r}")
    return (1.0 - rho_val) * r_val + rho_val * t_val


def elo_expected_and_update(
    home_elo: float,
    away_elo: float,
    fthg: int,
    ftag: int,
    home_adv: float = 65.0,
    k_factor: float = 20.0,
    draw_scale: float = 0.75,
    expected_mode: str = "davidson",
    gd_mode: str = "wfe",
) -> tuple[float, float, float]:
    """Update pre-match Elo ratings after a completed match.

    Returns ``(new_home_elo, new_away_elo, delta_home)``.
    ``expected_mode``:
      - ``"davidson"`` (default): ``p_H + 0.5 * p_D`` from ``elo_1x2_probs`` (self-consistent).
      - ``"standard"``: classic logistic ``1 / (1 + 10^(-(R_H + HFA - R_A)/400))``.
    ``gd_mode``:
      - ``"wfe"`` (default): World Football Elo goal-difference multiplier.
      - ``"fivethirtyeight"``: ``ln(gd + 1) * 2.2 / (diff_winner_minus_loser * 0.001 + 2.2)``
        (note sign flip on away wins so underdogs get a larger multiplier than favorites).
      - ``"none"``: constant multiplier ``1.0``.
    """
    r_h = float(home_elo)
    r_a = float(away_elo)
    hfa = float(home_adv)
    k_val = float(k_factor)
    if not (
        math.isfinite(r_h)
        and math.isfinite(r_a)
        and math.isfinite(hfa)
        and math.isfinite(k_val)
    ):
        raise ValueError("Elo update inputs must be finite")
    if k_val < 0.0:
        raise ValueError(f"k_factor must be >= 0, got {k_factor!r}")

    diff = (r_h + hfa) - r_a
    if expected_mode == "davidson":
        p_h, p_d, _ = elo_1x2_probs(r_h, r_a, home_adv=hfa, draw_scale=draw_scale)
        expected_home = p_h + 0.5 * p_d
    elif expected_mode == "standard":
        if diff >= 0.0:
            expected_home = 1.0 / (1.0 + 10.0 ** (-diff / 400.0))
        else:
            exp_pos = 10.0 ** (diff / 400.0)
            expected_home = exp_pos / (1.0 + exp_pos)
    else:
        raise ValueError(
            f"expected_mode must be 'davidson' or 'standard', got {expected_mode!r}"
        )

    gh, ga = int(fthg), int(ftag)
    if gh > ga:
        score_home = 1.0
    elif gh == ga:
        score_home = 0.5
    else:
        score_home = 0.0

    gd = abs(gh - ga)
    if gd_mode == "none":
        mult = 1.0
    elif gd_mode == "wfe":
        if gd <= 1:
            mult = 1.0
        elif gd == 2:
            mult = 1.5
        else:
            mult = (11.0 + gd) / 8.0
    elif gd_mode == "fivethirtyeight":
        if gd == 0:
            mult = 1.0
        else:
            diff_winner_minus_loser = diff if gh > ga else -diff
            denom = max(diff_winner_minus_loser * 0.001 + 2.2, 0.1)
            mult = math.log(gd + 1.0) * (2.2 / denom)
    else:
        raise ValueError(
            f"gd_mode must be 'wfe', 'fivethirtyeight', or 'none', got {gd_mode!r}"
        )

    delta_home = k_val * mult * (score_home - expected_home)
    return r_h + delta_home, r_a - delta_home, delta_home


def _poisson_pmfs(lam: float, max_goals: int) -> list[float]:
    pmfs: list[float] = [math.exp(-lam)]
    for k in range(1, max_goals + 1):
        pmfs.append(pmfs[-1] * lam / k)
    return pmfs


def dixon_coles_score_matrix(
    lam_home: float,
    lam_away: float,
    rho: float = -0.05,
    max_goals: int = 10,
) -> list[list[float]]:
    """Build a normalized Dixon-Coles (1997) bivariate score-probability matrix.

    Cell ``matrix[x][y]`` is ``P(home_goals = x, away_goals = y)`` for
    ``0 <= x, y <= max_goals``. Clamps ``rho`` inside the strict positivity
    interval for low-score adjustments ``tau(0,0), tau(0,1), tau(1,0), tau(1,1)``.
    """
    if isinstance(lam_home, bool) or isinstance(lam_away, bool) or isinstance(rho, bool):
        raise ValueError("Dixon-Coles parameters must be numeric, not bool")
    if isinstance(max_goals, bool) or not isinstance(max_goals, int) or max_goals < 4:
        raise ValueError(f"max_goals must be an integer >= 4, got {max_goals!r}")

    lh = float(lam_home)
    la = float(lam_away)
    rho_val = float(rho)
    if not (math.isfinite(lh) and math.isfinite(la) and math.isfinite(rho_val)):
        raise ValueError("Dixon-Coles parameters must be finite")
    if lh <= 0.0 or la <= 0.0:
        raise ValueError(f"Expected goal rates must be > 0, got ({lam_home!r}, {lam_away!r})")

    rho_lo = max(-1.0 / lh, -1.0 / la) * 0.99
    rho_hi = min(1.0 / (lh * la), 1.0) * 0.99
    rho_safe = min(max(rho_val, rho_lo), rho_hi)

    px = _poisson_pmfs(lh, max_goals)
    py = _poisson_pmfs(la, max_goals)

    matrix: list[list[float]] = []
    total = 0.0
    for x in range(max_goals + 1):
        row: list[float] = []
        for y in range(max_goals + 1):
            p = px[x] * py[y]
            if x == 0 and y == 0:
                p *= 1.0 - lh * la * rho_safe
            elif x == 0 and y == 1:
                p *= 1.0 + lh * rho_safe
            elif x == 1 and y == 0:
                p *= 1.0 + la * rho_safe
            elif x == 1 and y == 1:
                p *= 1.0 - rho_safe
            row.append(p)
            total += p
        matrix.append(row)

    if total <= 0.0 or not math.isfinite(total):
        raise ValueError("Dixon-Coles matrix normalization failed")
    return [[p / total for p in row] for row in matrix]


def score_matrix_1x2_probs(matrix: Sequence[Sequence[float]]) -> list[float]:
    """Collapse a score-probability matrix into ``[p_home, p_draw, p_away]``."""
    p_h = 0.0
    p_d = 0.0
    p_a = 0.0
    for x, row in enumerate(matrix):
        for y, p in enumerate(row):
            if x > y:
                p_h += float(p)
            elif x == y:
                p_d += float(p)
            else:
                p_a += float(p)
    return [p_h, p_d, p_a]


def score_matrix_ou_probs(
    matrix: Sequence[Sequence[float]],
    line: float = 2.5,
) -> tuple[float, float, float]:
    """Collapse a score matrix into ``(p_over, p_push, p_under)`` for a whole/half line."""
    line_val = float(line)
    if not math.isfinite(line_val):
        raise ValueError(f"line must be finite, got {line!r}")
    p_over = 0.0
    p_push = 0.0
    p_under = 0.0
    for x, row in enumerate(matrix):
        for y, p in enumerate(row):
            tot = x + y
            if tot > line_val:
                p_over += float(p)
            elif tot == line_val:
                p_push += float(p)
            else:
                p_under += float(p)
    return p_over, p_push, p_under


def score_matrix_ah_ev(
    matrix: Sequence[Sequence[float]],
    selection: str,
    home_line: float,
    odds: float,
) -> float:
    """Compute exact expected value of an Asian Handicap selection from a score matrix."""
    ev = 0.0
    for x, row in enumerate(matrix):
        for y, p in enumerate(row):
            prob = float(p)
            if prob > 0.0:
                ev += prob * settle_asian_handicap_profit(selection, home_line, x, y, odds)
    return ev


def score_matrix_ou_ev(
    matrix: Sequence[Sequence[float]],
    selection: str,
    line: float,
    odds: float,
) -> float:
    """Compute exact expected value of an Over/Under selection from a score matrix."""
    ev = 0.0
    for x, row in enumerate(matrix):
        for y, p in enumerate(row):
            prob = float(p)
            if prob > 0.0:
                ev += prob * settle_totals_profit(selection, line, x, y, odds)
    return ev

