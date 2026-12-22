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
        while residual(hi) > 0.0 and hi < 1e6:
            hi *= 2.0
    else:
        hi = 1.0
        lo = 0.5
        while residual(lo) < 0.0 and lo > 1e-6:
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

    return [q**k for q in implied], k


def devig_shin(
    odds: Sequence[float],
    tol: float = 1e-12,
    max_iter: int = 80,
) -> tuple[list[float], float]:
    """Exact Shin (1992/1993) insider-trading devigging solver.

    Solves sum(p_i(z)) = 1 on z in [0, 1) when S = sum(q_i) > 1.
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

    return _shin_probs(implied, total, z), z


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
    """Compute Baker-McHale style fractional Kelly stake capped by max_nav_cap."""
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


def multiclass_brier_score(
    probs_matrix: Sequence[Sequence[float]],
    actual_indices: Sequence[int],
) -> float:
    """Mean multi-class Brier score: mean(sum_k (p_ik - y_ik)^2)."""
    if len(probs_matrix) == 0:
        raise ValueError("probs_matrix must not be empty")
    if len(probs_matrix) != len(actual_indices):
        raise ValueError("probs_matrix and actual_indices must have equal length")

    total = 0.0
    for row, actual in zip(probs_matrix, actual_indices, strict=True):
        if len(row) < 2:
            raise ValueError(f"Each probability row must have >= 2 classes, got {len(row)}")
        if not (0 <= actual < len(row)):
            raise ValueError(f"actual index {actual} out of range for row length {len(row)}")
        total += sum(
            (float(p) - (1.0 if idx == actual else 0.0)) ** 2 for idx, p in enumerate(row)
        )
    return total / len(probs_matrix)


def multiclass_log_loss(
    probs_matrix: Sequence[Sequence[float]],
    actual_indices: Sequence[int],
    eps: float = 1e-15,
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
        if len(row) < 2:
            raise ValueError(f"Each probability row must have >= 2 classes, got {len(row)}")
        if not (0 <= actual < len(row)):
            raise ValueError(f"actual index {actual} out of range for row length {len(row)}")
        p_actual = min(max(float(row[actual]), eps), 1.0 - eps)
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
      logits = (+d, log(draw_scale), -d), where d = (home_elo + home_adv - away_elo) * ln(10) / 800.
    At equal strength (diff == 0) and draw_scale == 0.75, p_draw = 0.75 / 2.75 ≈ 0.273.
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
