"""String-keyed component registries for config-driven swapping and A/B testing."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from t60_lab.contracts import LineupProvider, OddsProvider, ProbabilityModel, StrategyPolicy


class ComponentRegistry[T]:
    """Minimal string-keyed factory registry (stdlib-only)."""

    def __init__(self, kind: str) -> None:
        self._kind = kind
        self._factories: dict[str, Callable[..., T]] = {}

    def register(
        self,
        name: str,
        factory: Callable[..., T],
        *,
        override: bool = False,
    ) -> Callable[..., T]:
        key = name.strip()
        if not key:
            raise ValueError(f"{self._kind} registry key must be non-empty")
        if key in self._factories and not override:
            raise ValueError(f"{self._kind} {key!r} is already registered")
        self._factories[key] = factory
        return factory

    def get(self, name: str, **kwargs: Any) -> T:
        key = name.strip()
        if key not in self._factories:
            available = ", ".join(sorted(self._factories)) or "(none)"
            raise KeyError(f"Unknown {self._kind} {key!r}. Available: {available}")
        return self._factories[key](**kwargs)

    def has(self, name: str) -> bool:
        return name.strip() in self._factories

    def names(self) -> tuple[str, ...]:
        return tuple(sorted(self._factories))


PROVIDER_REGISTRY: ComponentRegistry[OddsProvider] = ComponentRegistry("odds_provider")
LINEUP_REGISTRY: ComponentRegistry[LineupProvider] = ComponentRegistry("lineup_provider")
MODEL_REGISTRY: ComponentRegistry[ProbabilityModel] = ComponentRegistry("probability_model")
STRATEGY_REGISTRY: ComponentRegistry[StrategyPolicy] = ComponentRegistry("strategy_policy")


_BUILTINS_LOADED = False


def ensure_builtins_registered() -> None:
    """Lazily register all built-in Move #2 providers, lineups, models, and strategies."""
    global _BUILTINS_LOADED
    if _BUILTINS_LOADED:
        return
    # Set flag first to avoid re-entrant registration loops during imports.
    _BUILTINS_LOADED = True

    from t60_lab.experiments import register_builtin_models_and_strategies
    from t60_lab.providers import register_builtin_providers

    register_builtin_providers()
    register_builtin_models_and_strategies()
