"""Declarative A/B shadow testing engine and immutable paper-trading ledger.

Record-Once, Replay-Many: compares providers, lineup flags, probability models,
cloneOf deduplication, suspended-market filtering, and strategy policies directly
against canonical Silver Parquet snapshots with zero extra API calls.

Strict safety boundary: SHADOW/PAPER LEDGER ONLY — zero live execution.
"""

from __future__ import annotations

import hashlib
import json
import math
import subprocess
import tomllib
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import polars as pl

from t60_lab.contracts import (
    SHADOW_LEDGER_SCHEMA,
    ProbabilityModel,
    ShadowOrderRecord,
    StrategyDiagnostics,
)
from t60_lab.quant import (
    closing_line_value,
    devig_consensus_worst_case,
    devig_multiplicative,
    devig_power,
    devig_shin,
    fractional_kelly_stake,
    settle_1x2_profit,
    settle_asian_handicap_profit,
    settle_totals_profit,
)
from t60_lab.storage import (
    format_utc_iso,
    query_asof_odds,
    shadow_orders_to_df,
    write_parquet_atomic,
)

AB_SCORECARD_SCHEMA: dict[str, pl.DataType] = {
    "experiment_id": pl.Utf8,
    "variant_id": pl.Utf8,
    "provider_slug": pl.Utf8,
    "lineup_provider": pl.Utf8,
    "strategy_id": pl.Utf8,
    "model_slug": pl.Utf8,
    "dedupe_clones": pl.Boolean,
    "exclude_suspended": pl.Boolean,
    "n_bets": pl.Int64,
    "roi": pl.Float64,
    "total_units": pl.Float64,
    "mean_clv": pl.Float64,
    "max_drawdown": pl.Float64,
    "unique_books": pl.Int64,
    "clone_filtered_count": pl.Int64,
    "typo_filtered_count": pl.Int64,
    "config_hash": pl.Utf8,
    "git_sha": pl.Utf8,
}


def get_git_sha() -> str:
    """Return current short git HEAD SHA, falling back to ``'unknown'`` safely."""
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=3,
        ).strip()
        return out or "unknown"
    except Exception:
        return "unknown"


def make_idempotency_key(
    *,
    experiment_id: str,
    variant_id: str,
    fixture_id: str,
    market_key: str,
    line: float | None,
    outcome_key: str,
    decision_as_of_utc: str,
) -> str:
    line_norm = None if line is None else (0.0 if float(line) == 0.0 else float(line))
    line_str = "none" if line_norm is None else f"{line_norm:g}"
    raw = "|".join(
        (
            experiment_id,
            variant_id,
            fixture_id,
            market_key,
            line_str,
            outcome_key,
            format_utc_iso(decision_as_of_utc),
        )
    )
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]


def _max_drawdown(profits: Sequence[float]) -> float:
    equity = 0.0
    peak = 0.0
    worst = 0.0
    for prof in profits:
        equity += prof
        if equity > peak:
            peak = equity
        dd = peak - equity
        if dd > worst:
            worst = dd
    return worst


class ConsensusWorstCaseModel:
    """Path A conservative devig: per-outcome min(p_power, p_shin)."""

    slug: str = "pinnacle_shin_worst_case"

    def fair_probs(self, odds: Sequence[float]) -> list[float]:
        return devig_consensus_worst_case(odds)


class ShinModel:
    """Exact Shin (1992/1993) devigging model."""

    slug: str = "pinnacle_shin"

    def fair_probs(self, odds: Sequence[float]) -> list[float]:
        probs, _ = devig_shin(odds)
        return probs


class PowerModel:
    """Power-method devigging model."""

    slug: str = "pinnacle_power"

    def fair_probs(self, odds: Sequence[float]) -> list[float]:
        probs, _ = devig_power(odds)
        return probs


class MultiplicativeModel:
    """Proportional-margin devigging model."""

    slug: str = "pinnacle_multiplicative"

    def fair_probs(self, odds: Sequence[float]) -> list[float]:
        return devig_multiplicative(odds)


_EXPECTED_OUTCOMES: dict[str, tuple[str, ...]] = {
    "1x2": ("H", "D", "A"),
    "ah": ("H", "A"),
    "btts": ("Y", "N"),
}


def _expected_outcomes_for_market(market_key: str) -> tuple[str, ...] | None:
    if market_key in _EXPECTED_OUTCOMES:
        return _EXPECTED_OUTCOMES[market_key]
    if market_key.startswith("ou_"):
        return ("O", "U")
    return None


class PriceShopStrategy:
    """Configurable cross-book price-shopping policy matching Path A winners."""

    def __init__(
        self,
        *,
        strategy_id: str,
        allowed_markets: tuple[str, ...] | None = None,
        market_prefix: str | None = None,
        default_odds_cap: float | None = None,
        default_min_edge: float = 0.0,
        default_max_pin_ratio: float = 1.25,
    ) -> None:
        self.strategy_id = strategy_id
        self.allowed_markets = allowed_markets
        self.market_prefix = market_prefix
        self.default_odds_cap = default_odds_cap
        self.default_min_edge = default_min_edge
        self.default_max_pin_ratio = default_max_pin_ratio

    def _matches_market(self, market_key: str) -> bool:
        if self.allowed_markets is not None:
            return market_key in self.allowed_markets
        if self.market_prefix is not None:
            return market_key.startswith(self.market_prefix)
        return True

    def evaluate(
        self,
        asof_df: pl.DataFrame,
        model: ProbabilityModel,
        *,
        experiment_id: str,
        variant_id: str,
        provider_slug: str,
        config_hash: str,
        git_sha: str,
        decision_as_of_utc: str,
        sharp_book_slug: str = "pinnacle+30",
        odds_cap: float | None = None,
        min_edge: float = 0.0,
        max_pin_ratio: float = 1.25,
        kelly_fraction: float = 0.20,
        max_nav_cap: float = 0.02,
    ) -> tuple[list[ShadowOrderRecord], StrategyDiagnostics]:
        if asof_df.height == 0:
            return [], StrategyDiagnostics()

        eff_cap = odds_cap if odds_cap is not None else self.default_odds_cap
        eff_min_edge = max(float(min_edge), float(self.default_min_edge))
        if not math.isfinite(max_pin_ratio) or max_pin_ratio <= 0.0:
            raise ValueError(f"max_pin_ratio must be finite and > 0, got {max_pin_ratio!r}")
        eff_pin_ratio = float(max_pin_ratio)

        # Group rows by (fixture_id, market_key, line)
        groups: dict[tuple[str, str, float | None], list[dict[str, Any]]] = {}
        for row in asof_df.iter_rows(named=True):
            m_key = str(row["market_key"])
            if not self._matches_market(m_key):
                continue
            line_raw = row["line"]
            line_val = float(line_raw) if line_raw is not None else None
            g_key = (str(row["fixture_id"]), m_key, line_val)
            groups.setdefault(g_key, []).append(row)

        orders: list[ShadowOrderRecord] = []
        typo_count = 0
        suspended_count = 0
        clone_count = 0
        considered = 0

        for (fixture_id, market_key, line_val), rows in sorted(groups.items()):
            expected = _expected_outcomes_for_market(market_key)
            if expected is None:
                continue
            considered += 1

            # Build sharp reference vector (prefer sharp_book_slug, fallback to "pinnacle")
            sharp_rows: dict[str, dict[str, Any]] = {}
            for ref_slug in (sharp_book_slug, "pinnacle+30", "pinnacle"):
                candidate = {
                    str(r["outcome_key"]): r
                    for r in rows
                    if str(r["bookmaker_slug"]) == ref_slug
                    and r["decimal_odds"] is not None
                    and float(r["decimal_odds"]) > 1.0
                }
                if all(k in candidate for k in expected):
                    sharp_rows = candidate
                    break
            if not sharp_rows:
                continue

            sharp_odds = [float(sharp_rows[k]["decimal_odds"]) for k in expected]
            if not all(math.isfinite(o) and o > 1.0 for o in sharp_odds):
                continue
            fair_vec = model.fair_probs(sharp_odds)
            fair_map = dict(zip(expected, fair_vec, strict=True))
            pin_map = dict(zip(expected, sharp_odds, strict=True))
            league_code = str(rows[0]["league_code"])

            for outcome_key in expected:
                pin_o = pin_map[outcome_key]
                fair_p = fair_map[outcome_key]
                if eff_cap is not None and pin_o >= eff_cap:
                    continue

                # Gather valid non-typo quotes for this outcome
                best_row: dict[str, Any] | None = None
                best_odds = -1.0
                for r in rows:
                    if str(r["outcome_key"]) != outcome_key:
                        continue
                    if not r.get("is_active", True) or r.get("is_suspended", False):
                        suspended_count += 1
                    o_val = r.get("decimal_odds")
                    if o_val is None or not math.isfinite(float(o_val)) or float(o_val) <= 1.0:
                        continue
                    o_float = float(o_val)
                    ratio = o_float / pin_o
                    if ratio > eff_pin_ratio:
                        typo_count += 1
                        continue
                    if o_float > best_odds:
                        best_odds = o_float
                        best_row = r

                if best_row is None or best_odds <= 1.0:
                    continue
                if eff_cap is not None and best_odds >= eff_cap:
                    continue

                edge = best_odds * fair_p - 1.0
                if edge <= eff_min_edge:
                    continue

                stake = fractional_kelly_stake(
                    prob=fair_p,
                    odds=best_odds,
                    fraction=kelly_fraction,
                    max_nav_cap=max_nav_cap,
                )
                if stake <= 0.0:
                    continue

                idem_key = make_idempotency_key(
                    experiment_id=experiment_id,
                    variant_id=variant_id,
                    fixture_id=fixture_id,
                    market_key=market_key,
                    line=line_val,
                    outcome_key=outcome_key,
                    decision_as_of_utc=decision_as_of_utc,
                )
                orders.append(
                    ShadowOrderRecord(
                        idempotency_key=idem_key,
                        experiment_id=experiment_id,
                        variant_id=variant_id,
                        provider_slug=provider_slug,
                        strategy_id=self.strategy_id,
                        config_hash=config_hash,
                        git_sha=git_sha,
                        fixture_id=fixture_id,
                        league_code=league_code,
                        market_key=market_key,
                        line=line_val,
                        outcome_key=outcome_key,
                        bookmaker_slug=str(best_row["bookmaker_slug"]),
                        odds_taken=best_odds,
                        fair_prob=fair_p,
                        edge=edge,
                        pin_odds=pin_o,
                        pin_ratio=best_odds / pin_o,
                        stake_units=stake,
                        decision_as_of_utc=format_utc_iso(decision_as_of_utc),
                        bookmaker_clone_of=best_row.get("clone_of"),
                        feed_delay_sec=int(best_row.get("feed_delay_sec") or 0),
                        status="SHADOW_PAPER",
                    )
                )

        return orders, StrategyDiagnostics(
            clone_filtered_count=clone_count,
            typo_filtered_count=typo_count,
            suspended_filtered_count=suspended_count,
            considered_groups=considered,
        )


def register_builtin_models_and_strategies() -> None:
    """Register all built-in probability models and Path A price-shopping strategies."""
    from t60_lab.registry import MODEL_REGISTRY, STRATEGY_REGISTRY

    MODEL_REGISTRY.register("pinnacle_shin_worst_case", ConsensusWorstCaseModel, override=True)
    MODEL_REGISTRY.register("pinnacle_shin", ShinModel, override=True)
    MODEL_REGISTRY.register("pinnacle_power", PowerModel, override=True)
    MODEL_REGISTRY.register("pinnacle_multiplicative", MultiplicativeModel, override=True)

    STRATEGY_REGISTRY.register(
        "b1a_fav_price_shop",
        lambda: PriceShopStrategy(
            strategy_id="b1a_fav_price_shop",
            allowed_markets=("1x2",),
            default_odds_cap=2.00,
            default_min_edge=0.0,
        ),
        override=True,
    )
    STRATEGY_REGISTRY.register(
        "b1b_mid_price_shop",
        lambda: PriceShopStrategy(
            strategy_id="b1b_mid_price_shop",
            allowed_markets=("1x2",),
            default_odds_cap=3.00,
            default_min_edge=0.0,
        ),
        override=True,
    )
    STRATEGY_REGISTRY.register(
        "b1c_ah_price_shop",
        lambda: PriceShopStrategy(
            strategy_id="b1c_ah_price_shop",
            allowed_markets=("ah",),
            default_odds_cap=None,
            default_min_edge=0.0,
        ),
        override=True,
    )
    STRATEGY_REGISTRY.register(
        "b1d_ou25_price_shop",
        lambda: PriceShopStrategy(
            strategy_id="b1d_ou25_price_shop",
            allowed_markets=("ou_2.5",),
            default_odds_cap=None,
            default_min_edge=0.0,
        ),
        override=True,
    )
    STRATEGY_REGISTRY.register(
        "e5_hybrid_price_shop",
        lambda: PriceShopStrategy(
            strategy_id="e5_hybrid_price_shop",
            allowed_markets=("1x2",),
            default_odds_cap=3.00,
            default_min_edge=0.01,
        ),
        override=True,
    )


@dataclass(frozen=True, slots=True)
class VariantConfig:
    """Declarative configuration for one A/B experiment arm."""

    variant_id: str
    provider: str = "mock"
    lineup_provider: str = "null"
    strategy: str = "b1a_fav_price_shop"
    model: str = "pinnacle_shin_worst_case"
    sharp_book_slug: str = "pinnacle+30"
    odds_cap: float | None = None
    min_edge: float = 0.0
    max_pin_ratio: float = 1.25
    dedupe_clones: bool = True
    exclude_suspended: bool = True
    kelly_fraction: float = 0.20
    max_nav_cap: float = 0.02
    market_keys: tuple[str, ...] | None = None
    league_codes: tuple[str, ...] | None = None


@dataclass(frozen=True, slots=True)
class ExperimentConfig:
    """Declarative TOML/JSON A/B experiment manifest."""

    experiment_id: str
    description: str = ""
    decision_as_of_utc: str | None = None
    variants: tuple[VariantConfig, ...] = field(default_factory=tuple)

    @property
    def config_hash(self) -> str:
        canonical = json.dumps(
            {
                "experiment_id": self.experiment_id,
                "description": self.description,
                "decision_as_of_utc": self.decision_as_of_utc,
                "variants": [asdict(v) for v in self.variants],
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


def load_experiment_config(path: Path) -> ExperimentConfig:
    """Load an ``ExperimentConfig`` from a ``.toml`` or ``.json`` manifest."""
    target = Path(path)
    if target.suffix.lower() == ".toml":
        with target.open("rb") as fh:
            raw = tomllib.load(fh)
    elif target.suffix.lower() == ".json":
        raw = json.loads(target.read_text(encoding="utf-8"))
    else:
        raise ValueError(f"Unsupported experiment config extension: {target.suffix!r}")

    exp_id = str(raw.get("experiment_id") or "").strip()
    if not exp_id:
        raise ValueError("Experiment manifest requires non-empty 'experiment_id'")
    raw_variants = raw.get("variants") or []
    if not isinstance(raw_variants, list) or not raw_variants:
        raise ValueError("Experiment manifest requires at least one variant in 'variants'")

    variants: list[VariantConfig] = []
    for item in raw_variants:
        if not isinstance(item, dict) or not item.get("variant_id"):
            raise ValueError(f"Invalid variant entry: {item!r}")
        m_keys = item.get("market_keys")
        l_codes = item.get("league_codes")
        variants.append(
            VariantConfig(
                variant_id=str(item["variant_id"]),
                provider=str(item.get("provider", "mock")),
                lineup_provider=str(item.get("lineup_provider", "null")),
                strategy=str(item.get("strategy", "b1a_fav_price_shop")),
                model=str(item.get("model", "pinnacle_shin_worst_case")),
                sharp_book_slug=str(item.get("sharp_book_slug", "pinnacle+30")),
                odds_cap=float(item["odds_cap"]) if item.get("odds_cap") is not None else None,
                min_edge=float(item.get("min_edge", 0.0)),
                max_pin_ratio=float(item.get("max_pin_ratio", 1.25)),
                dedupe_clones=bool(item.get("dedupe_clones", True)),
                exclude_suspended=bool(item.get("exclude_suspended", True)),
                kelly_fraction=float(item.get("kelly_fraction", 0.20)),
                max_nav_cap=float(item.get("max_nav_cap", 0.02)),
                market_keys=tuple(str(x) for x in m_keys) if m_keys else None,
                league_codes=tuple(str(x) for x in l_codes) if l_codes else None,
            )
        )
    return ExperimentConfig(
        experiment_id=exp_id,
        description=str(raw.get("description", "")),
        decision_as_of_utc=(
            str(raw["decision_as_of_utc"]) if raw.get("decision_as_of_utc") else None
        ),
        variants=tuple(variants),
    )


def _settle_order_profit(
    order: ShadowOrderRecord,
    outcome: Mapping[str, Any] | None,
) -> float | None:
    if outcome is None:
        return None
    fthg = outcome.get("fthg")
    ftag = outcome.get("ftag")
    ftr = outcome.get("ftr")
    if order.market_key == "1x2" and ftr in ("H", "D", "A"):
        return settle_1x2_profit(order.outcome_key, str(ftr), order.odds_taken)
    if (
        order.market_key == "ah"
        and order.line is not None
        and isinstance(fthg, int)
        and isinstance(ftag, int)
    ):
        return settle_asian_handicap_profit(
            order.outcome_key, float(order.line), fthg, ftag, order.odds_taken
        )
    if (
        order.market_key.startswith("ou_")
        and order.line is not None
        and isinstance(fthg, int)
        and isinstance(ftag, int)
    ):
        return settle_totals_profit(
            order.outcome_key, float(order.line), fthg, ftag, order.odds_taken
        )
    return None


def _compute_order_clv(
    order: ShadowOrderRecord,
    closing_odds: Mapping[tuple[str, str, float | None, str], float] | None,
) -> float | None:
    if not closing_odds:
        return None
    key = (order.fixture_id, order.market_key, order.line, order.outcome_key)
    p_close = closing_odds.get(key)
    if p_close is None or not (0.0 <= p_close <= 1.0):
        return None
    return closing_line_value(order.odds_taken, p_close)


def run_ab_experiment(
    config: ExperimentConfig,
    silver_dir: Path,
    *,
    decision_as_of_utc: str | None = None,
    outcomes: Mapping[str, Mapping[str, Any]] | None = None,
    closing_probs: Mapping[tuple[str, str, float | None, str], float] | None = None,
    ledger_path: Path | None = None,
    git_sha: str | None = None,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Run all variants in ``config`` over canonical Silver snapshots.

    Returns ``(ledger_df, scorecard_df)``. Re-running with the same inputs is
    idempotent thanks to ``idempotency_key`` deduplication.
    """
    from t60_lab.registry import MODEL_REGISTRY, STRATEGY_REGISTRY, ensure_builtins_registered

    ensure_builtins_registered()
    cutoff = decision_as_of_utc or config.decision_as_of_utc
    if not cutoff:
        raise ValueError("decision_as_of_utc must be provided either via argument or config")
    cutoff_iso = format_utc_iso(cutoff)
    cfg_hash = config.config_hash
    sha = git_sha or get_git_sha()

    all_orders: list[ShadowOrderRecord] = []
    scorecard_rows: list[dict[str, Any]] = []

    for variant in config.variants:
        model = MODEL_REGISTRY.get(variant.model)
        strategy = STRATEGY_REGISTRY.get(variant.strategy)

        # Query non-deduped frame when dedupe_clones=True so we count exact clones dropped.
        provider_filter = (
            [variant.provider]
            if variant.provider and variant.provider not in ("*", "all")
            else None
        )
        raw_asof_df = query_asof_odds(
            silver_dir,
            cutoff_iso,
            dedupe_clones=False,
            exclude_suspended=variant.exclude_suspended,
            league_codes=variant.league_codes,
            market_keys=variant.market_keys,
            provider_slugs=provider_filter,
        )
        if variant.dedupe_clones and raw_asof_df.height > 0:
            asof_df = raw_asof_df.filter(
                pl.col("clone_of").is_null() | (pl.col("clone_of").str.strip_chars() == "")
            )
            clones_filtered = raw_asof_df.height - asof_df.height
        else:
            asof_df = raw_asof_df
            clones_filtered = 0

        raw_orders, diag = strategy.evaluate(
            asof_df,
            model,
            experiment_id=config.experiment_id,
            variant_id=variant.variant_id,
            provider_slug=variant.provider,
            config_hash=cfg_hash,
            git_sha=sha,
            decision_as_of_utc=cutoff_iso,
            sharp_book_slug=variant.sharp_book_slug,
            odds_cap=variant.odds_cap,
            min_edge=variant.min_edge,
            max_pin_ratio=variant.max_pin_ratio,
            kelly_fraction=variant.kelly_fraction,
            max_nav_cap=variant.max_nav_cap,
        )

        enriched_orders: list[ShadowOrderRecord] = []
        profits: list[float] = []
        clvs: list[float] = []
        for order in raw_orders:
            fx_outcome = outcomes.get(order.fixture_id) if outcomes else None
            settled = _settle_order_profit(order, fx_outcome)
            clv_val = _compute_order_clv(order, closing_probs)
            enriched = ShadowOrderRecord(
                idempotency_key=order.idempotency_key,
                experiment_id=order.experiment_id,
                variant_id=order.variant_id,
                provider_slug=order.provider_slug,
                strategy_id=order.strategy_id,
                config_hash=order.config_hash,
                git_sha=order.git_sha,
                fixture_id=order.fixture_id,
                league_code=order.league_code,
                market_key=order.market_key,
                line=order.line,
                outcome_key=order.outcome_key,
                bookmaker_slug=order.bookmaker_slug,
                odds_taken=order.odds_taken,
                fair_prob=order.fair_prob,
                edge=order.edge,
                pin_odds=order.pin_odds,
                pin_ratio=order.pin_ratio,
                stake_units=order.stake_units,
                decision_as_of_utc=order.decision_as_of_utc,
                bookmaker_clone_of=order.bookmaker_clone_of,
                feed_delay_sec=order.feed_delay_sec,
                status="SETTLED" if settled is not None else order.status,
                settled_profit=settled,
                clv=clv_val,
            )
            enriched_orders.append(enriched)
            if settled is not None:
                profits.append(settled)
            if clv_val is not None:
                clvs.append(clv_val)

        all_orders.extend(enriched_orders)
        n_bets = len(enriched_orders)
        total_units = sum(profits) if profits else 0.0
        roi = (total_units / len(profits)) if profits else None
        mean_clv = (sum(clvs) / len(clvs)) if clvs else None
        max_dd = _max_drawdown(profits) if profits else 0.0
        unique_books = len({o.bookmaker_slug for o in enriched_orders})

        scorecard_rows.append(
            {
                "experiment_id": config.experiment_id,
                "variant_id": variant.variant_id,
                "provider_slug": variant.provider,
                "lineup_provider": variant.lineup_provider,
                "strategy_id": variant.strategy,
                "model_slug": variant.model,
                "dedupe_clones": variant.dedupe_clones,
                "exclude_suspended": variant.exclude_suspended,
                "n_bets": n_bets,
                "roi": roi,
                "total_units": total_units if profits else None,
                "mean_clv": mean_clv,
                "max_drawdown": max_dd if profits else None,
                "unique_books": unique_books,
                "clone_filtered_count": clones_filtered + diag.clone_filtered_count,
                "typo_filtered_count": diag.typo_filtered_count,
                "config_hash": cfg_hash,
                "git_sha": sha,
            }
        )

    new_ledger_df = shadow_orders_to_df(all_orders)
    if ledger_path is not None:
        target = Path(ledger_path)
        if target.exists():
            existing = pl.read_parquet(target).cast(SHADOW_LEDGER_SCHEMA)
            if new_ledger_df.height > 0:
                combined = pl.concat([existing, new_ledger_df], how="vertical").unique(
                    subset=["idempotency_key"], keep="first"
                )
            else:
                combined = existing
        else:
            combined = new_ledger_df.unique(subset=["idempotency_key"], keep="first")
        write_parquet_atomic(combined, target)
        ledger_df = combined
    else:
        ledger_df = new_ledger_df

    scorecard_df = (
        pl.DataFrame(scorecard_rows, schema=AB_SCORECARD_SCHEMA)
        if scorecard_rows
        else pl.DataFrame(schema=AB_SCORECARD_SCHEMA)
    )
    return ledger_df, scorecard_df
