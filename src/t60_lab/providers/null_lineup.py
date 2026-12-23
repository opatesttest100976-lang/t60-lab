"""Graceful $0/mo NullLineupProvider default when lineup APIs are disabled or restricted."""

from __future__ import annotations

from typing import Any

from t60_lab.contracts import LineupSnapshotRecord, QuotaStatus


class NullLineupProvider:
    """No-op lineup provider returning ``None`` for zero-cost operation."""

    slug: str = "null"

    def fetch_lineup(
        self,
        fixture_id: str,
        *,
        external_fixture_id: str | None = None,
        league_code: str = "",
        window_key: str = "T-40m",
        **kwargs: Any,
    ) -> LineupSnapshotRecord | None:
        return None

    def check_quota(self) -> QuotaStatus:
        return QuotaStatus(
            provider_slug=self.slug,
            limit=None,
            used=0,
            remaining=None,
            period="unlimited",
            is_active=True,
            raw_meta={"note": "NullLineupProvider performs no network calls"},
        )
