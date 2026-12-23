"""Atomic Google-Drive-safe Bronze/Silver storage, manifests, and bi-temporal queries.

Cross-platform Desktop Windows + macOS + Google Colab compatibility:
- Uses pathlib.Path, explicit encoding="utf-8", os.replace in same directory
- Zero /tmp hardcoding, zero pyarrow dependency
- Does NOT modify existing t60_lab.datasets.save_parquet signature
"""

from __future__ import annotations

import datetime as dt
import gzip
import json
import os
import re
import tempfile
import uuid
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import duckdb
import polars as pl

from t60_lab.contracts import (
    FIXTURES_SCHEMA,
    LINEUPS_SCHEMA,
    ODDS_TICKS_SCHEMA,
    SHADOW_LEDGER_SCHEMA,
    FixtureRecord,
    LineupSnapshotRecord,
    OddsTickRecord,
    QuotaStatus,
    ShadowOrderRecord,
)


class QuotaExceededError(RuntimeError):
    """Raised when a provider quota circuit breaker trips or API returns limit exceeded."""


def utc_now() -> dt.datetime:
    """Return current timezone-aware UTC datetime."""
    return dt.datetime.now(dt.UTC)


def parse_utc_iso(value: str | dt.datetime) -> dt.datetime:
    """Parse an ISO-8601 timestamp into a timezone-aware UTC datetime."""
    if isinstance(value, dt.datetime):
        parsed = value
    else:
        text = str(value).strip()
        if not text:
            raise ValueError("Empty UTC timestamp string")
        if text.endswith("Z"):
            text = text[:-1] + "+00:00"
        parsed = dt.datetime.fromisoformat(text)
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=dt.UTC)
    return parsed.astimezone(dt.UTC)


def format_utc_iso(value: str | dt.datetime) -> str:
    """Format a UTC timestamp with fixed microsecond width for monotonic sorting."""
    ts = parse_utc_iso(value)
    return ts.strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def add_seconds_utc_iso(value: str | dt.datetime, seconds: int | float) -> str:
    """Add ``seconds`` to a UTC timestamp and return canonical microsecond ISO-8601 UTC."""
    ts = parse_utc_iso(value) + dt.timedelta(seconds=float(seconds))
    return ts.strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def safe_segment(raw: str) -> str:
    """Sanitize a path segment for cross-platform Windows/POSIX filenames."""
    return re.sub(r"[^A-Za-z0-9._-]+", "_", raw).strip("._-") or "item"


def _tmp_sibling_path(target: Path) -> Path:
    token = uuid.uuid4().hex[:10]
    return target.parent / f".{target.name}.{os.getpid()}.{token}.tmp"


def _atomic_write_bytes(target: Path, data: bytes) -> Path:
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = _tmp_sibling_path(target)
    try:
        with tmp_path.open("wb") as fh:
            fh.write(data)
            fh.flush()
            try:
                os.fsync(fh.fileno())
            except OSError:
                # Some synced filesystems (e.g., virtual Drive mounts) reject fsync.
                pass
        os.replace(tmp_path, target)
    except Exception:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise
    return target


def write_parquet_atomic(df: pl.DataFrame, path: Path) -> Path:
    """Atomically persist a Polars DataFrame as Parquet via same-dir temp + os.replace.

    Safe for Windows Google Drive for Desktop sync because Drive never sees a partially
    written Parquet file.
    """
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = _tmp_sibling_path(target)
    try:
        df.write_parquet(tmp_path)
        with tmp_path.open("rb+") as fh:
            try:
                os.fsync(fh.fileno())
            except OSError:
                pass
        os.replace(tmp_path, target)
    except Exception:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise
    return target


def write_parquet_immutable(
    df: pl.DataFrame,
    path: Path,
    *,
    skip_existing: bool = False,
) -> Path:
    """Write-once atomic Parquet writer for immutable snapshot partitions."""
    target = Path(path)
    if target.exists():
        if skip_existing:
            return target
        raise FileExistsError(f"Immutable Parquet partition already exists: {target}")
    return write_parquet_atomic(df, target)


def write_json_atomic(payload: Any, path: Path, *, indent: int = 2) -> Path:
    """Atomically write strict UTF-8 JSON (allow_nan=False) via same-dir temp + os.replace."""
    text = json.dumps(payload, indent=indent, sort_keys=True, allow_nan=False, ensure_ascii=False)
    return _atomic_write_bytes(Path(path), (text + "\n").encode("utf-8"))


def read_json(path: Path) -> Any:
    """Read UTF-8 JSON from disk."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def archive_bronze_payload(
    data_dir: Path,
    provider: str,
    endpoint: str,
    payload: Any,
    *,
    date_str: str | None = None,
    metadata: dict[str, Any] | None = None,
    captured_at_utc: str | None = None,
) -> Path:
    """Append one raw UTF-8 JSON line into bronze/{provider}/{YYYY-MM-DD}/{endpoint}.jsonl.gz.

    Writes by concatenating a new gzip member onto existing bytes in a sibling temp file
    and replacing atomically with ``os.replace``. Python's ``gzip.open`` reads concatenated
    gzip members seamlessly while keeping Google Drive sync safe.
    """
    day = date_str or utc_now().strftime("%Y-%m-%d")
    target = (
        Path(data_dir)
        / "bronze"
        / safe_segment(provider)
        / safe_segment(day)
        / f"{safe_segment(endpoint)}.jsonl.gz"
    )
    envelope: dict[str, Any] = {
        "captured_at_utc": format_utc_iso(captured_at_utc or utc_now()),
        "provider": provider,
        "endpoint": endpoint,
        "metadata": metadata or {},
        "payload": payload,
    }
    line_bytes = (
        json.dumps(envelope, separators=(",", ":"), ensure_ascii=False) + "\n"
    ).encode("utf-8")
    new_member = gzip.compress(line_bytes, compresslevel=6)
    existing = target.read_bytes() if target.exists() else b""
    return _atomic_write_bytes(target, existing + new_member)


def read_bronze_payloads(path: Path) -> list[dict[str, Any]]:
    """Read all archived raw JSON envelopes from a Bronze ``.jsonl.gz`` file."""
    target = Path(path)
    if not target.exists():
        return []
    records: list[dict[str, Any]] = []
    with gzip.open(target, mode="rt", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if stripped:
                records.append(json.loads(stripped))
    return records


@dataclass(slots=True)
class PollManifestEntry:
    """Single idempotent poll state entry."""

    provider: str
    fixture_id: str
    window_key: str
    status: str
    updated_at_utc: str
    etag: str | None = None
    http_status: int | None = None
    note: str | None = None


class PollManifest:
    """Atomic JSON manifest keyed by ``(provider, fixture_id, window_key)``."""

    def __init__(self, path: Path, provider: str) -> None:
        self.path = Path(path)
        self.provider = provider
        self._entries: dict[str, PollManifestEntry] = {}
        if self.path.exists():
            self.load()

    @classmethod
    def for_provider(cls, data_dir: Path, provider: str) -> PollManifest:
        path = Path(data_dir) / "manifest" / f"{safe_segment(provider)}_poll_manifest.json"
        return cls(path=path, provider=provider)

    @staticmethod
    def _key(provider: str, fixture_id: str, window_key: str) -> str:
        return f"{provider}|{fixture_id}|{window_key}"

    def load(self) -> None:
        if not self.path.exists():
            self._entries = {}
            return
        raw = read_json(self.path)
        entries_raw = raw.get("entries", {}) if isinstance(raw, dict) else {}
        loaded: dict[str, PollManifestEntry] = {}
        for key, item in entries_raw.items():
            if not isinstance(item, dict):
                continue
            loaded[str(key)] = PollManifestEntry(
                provider=str(item.get("provider", self.provider)),
                fixture_id=str(item.get("fixture_id", "")),
                window_key=str(item.get("window_key", "")),
                status=str(item.get("status", "unknown")),
                updated_at_utc=str(item.get("updated_at_utc", "")),
                etag=item.get("etag"),
                http_status=item.get("http_status"),
                note=item.get("note"),
            )
        self._entries = loaded

    def save(self) -> Path:
        payload = {
            "provider": self.provider,
            "updated_at_utc": format_utc_iso(utc_now()),
            "entry_count": len(self._entries),
            "entries": {key: asdict(entry) for key, entry in sorted(self._entries.items())},
        }
        return write_json_atomic(payload, self.path)

    def get_entry(
        self,
        provider: str,
        fixture_id: str,
        window_key: str,
    ) -> PollManifestEntry | None:
        return self._entries.get(self._key(provider, fixture_id, window_key))

    def get_etag(self, provider: str, fixture_id: str, window_key: str) -> str | None:
        entry = self.get_entry(provider, fixture_id, window_key)
        return entry.etag if entry is not None else None

    def should_skip(
        self,
        provider: str,
        fixture_id: str,
        window_key: str,
        *,
        skip_statuses: Sequence[str] = ("done", "settled"),
    ) -> bool:
        entry = self.get_entry(provider, fixture_id, window_key)
        return entry is not None and entry.status in skip_statuses

    def record(
        self,
        provider: str,
        fixture_id: str,
        window_key: str,
        status: str,
        *,
        etag: str | None = None,
        http_status: int | None = None,
        note: str | None = None,
        persist: bool = True,
    ) -> PollManifestEntry:
        key = self._key(provider, fixture_id, window_key)
        prev = self._entries.get(key)
        resolved_etag = etag if etag is not None else (prev.etag if prev is not None else None)
        entry = PollManifestEntry(
            provider=provider,
            fixture_id=fixture_id,
            window_key=window_key,
            status=status,
            updated_at_utc=format_utc_iso(utc_now()),
            etag=resolved_etag,
            http_status=http_status,
            note=note,
        )
        self._entries[key] = entry
        if persist:
            self.save()
        return entry

    def summary(self) -> dict[str, Any]:
        counts: dict[str, int] = {}
        for entry in self._entries.values():
            counts[entry.status] = counts.get(entry.status, 0) + 1
        return {
            "provider": self.provider,
            "path": str(self.path),
            "total_entries": len(self._entries),
            "status_counts": dict(sorted(counts.items())),
        }


class QuotaCircuitBreaker:
    """Hard-stop circuit breaker preventing runaway API quota consumption."""

    def __init__(self, stop_pct: float = 0.85) -> None:
        if not (0.0 < stop_pct <= 1.0):
            raise ValueError(f"quota_stop_pct must be in (0, 1], got {stop_pct!r}")
        self.stop_pct = float(stop_pct)

    def is_tripped(self, status: QuotaStatus, *, cost: int = 1) -> bool:
        if not status.is_active:
            return True
        if status.remaining is not None and status.remaining < cost:
            return True
        if status.limit is not None and status.limit > 0 and status.used is not None:
            projected_pct = (status.used + cost) / status.limit
            if projected_pct >= self.stop_pct:
                return True
        return False

    def check(self, status: QuotaStatus, *, cost: int = 1) -> None:
        if self.is_tripped(status, cost=cost):
            raise QuotaExceededError(
                f"Quota circuit breaker tripped for {status.provider_slug}: "
                f"used={status.used}, limit={status.limit}, remaining={status.remaining}, "
                f"cost={cost}, stop_pct={self.stop_pct:.2%}"
            )


def normalize_and_sort_ticks(ticks: Sequence[OddsTickRecord]) -> list[OddsTickRecord]:
    """Return ticks sorted strictly ascending by (created_at_utc, ingested_at_utc, key)."""
    return sorted(
        ticks,
        key=lambda t: (
            parse_utc_iso(t.created_at_utc),
            parse_utc_iso(t.ingested_at_utc) if t.ingested_at_utc else dt.datetime.min.replace(
                tzinfo=dt.UTC
            ),
            t.fixture_id,
            t.market_key,
            -9999.0 if t.line is None else float(t.line),
            t.outcome_key,
            t.bookmaker_slug,
        ),
    )


def fixtures_to_df(fixtures: Sequence[FixtureRecord]) -> pl.DataFrame:
    if not fixtures:
        return pl.DataFrame(schema=FIXTURES_SCHEMA)
    rows = [
        {
            "fixture_id": f.fixture_id,
            "provider_slug": f.provider_slug,
            "league_code": f.league_code,
            "kickoff_utc": format_utc_iso(f.kickoff_utc),
            "home_team": f.home_team,
            "away_team": f.away_team,
            "status_id": f.status_id,
            "tournament_id": f.tournament_id,
            "season": f.season,
            "external_providers_json": json.dumps(
                f.external_providers, sort_keys=True, ensure_ascii=False
            ),
            "ingested_at_utc": format_utc_iso(f.ingested_at_utc or utc_now()),
        }
        for f in fixtures
    ]
    return pl.DataFrame(rows, schema=FIXTURES_SCHEMA)


def ticks_to_df(ticks: Sequence[OddsTickRecord]) -> pl.DataFrame:
    if not ticks:
        return pl.DataFrame(schema=ODDS_TICKS_SCHEMA)
    ordered = normalize_and_sort_ticks(ticks)
    rows = [
        {
            "provider_slug": t.provider_slug,
            "fixture_id": t.fixture_id,
            "league_code": t.league_code,
            "market_id": t.market_id,
            "market_key": t.market_key,
            "line": float(t.line) if t.line is not None else None,
            "outcome_key": t.outcome_key,
            "bookmaker_slug": t.bookmaker_slug,
            "bookmaker_name": t.bookmaker_name,
            "clone_of": t.clone_of,
            "bookmaker_is_active": bool(t.bookmaker_is_active),
            "decimal_odds": float(t.decimal_odds),
            "created_at_utc": format_utc_iso(t.created_at_utc),
            "available_from_utc": format_utc_iso(t.available_from_utc),
            "bookmaker_changed_at_utc": (
                format_utc_iso(t.bookmaker_changed_at_utc)
                if t.bookmaker_changed_at_utc
                else None
            ),
            "is_active": bool(t.is_active),
            "is_suspended": bool(t.is_suspended),
            "feed_delay_sec": int(t.feed_delay_sec),
            "available_to_back": float(t.available_to_back)
            if t.available_to_back is not None
            else None,
            "available_to_lay": float(t.available_to_lay)
            if t.available_to_lay is not None
            else None,
            "stake_back": float(t.stake_back) if t.stake_back is not None else None,
            "stake_lay": float(t.stake_lay) if t.stake_lay is not None else None,
            "source_endpoint": t.source_endpoint,
            "ingested_at_utc": format_utc_iso(t.ingested_at_utc or utc_now()),
        }
        for t in ordered
    ]
    return pl.DataFrame(rows, schema=ODDS_TICKS_SCHEMA)


def lineups_to_df(lineups: Sequence[LineupSnapshotRecord]) -> pl.DataFrame:
    if not lineups:
        return pl.DataFrame(schema=LINEUPS_SCHEMA)
    rows = [
        {
            "provider_slug": li.provider_slug,
            "fixture_id": li.fixture_id,
            "external_fixture_id": li.external_fixture_id,
            "league_code": li.league_code,
            "window_key": li.window_key,
            "confirmed": bool(li.confirmed),
            "home_xi_json": json.dumps(list(li.home_xi), ensure_ascii=False),
            "away_xi_json": json.dumps(list(li.away_xi), ensure_ascii=False),
            "home_formation": li.home_formation,
            "away_formation": li.away_formation,
            "fetched_at_utc": format_utc_iso(li.fetched_at_utc or utc_now()),
            "available_from_utc": format_utc_iso(
                li.available_from_utc or li.fetched_at_utc or utc_now()
            ),
            "raw_status": li.raw_status,
        }
        for li in lineups
    ]
    return pl.DataFrame(rows, schema=LINEUPS_SCHEMA)


def shadow_orders_to_df(orders: Sequence[ShadowOrderRecord]) -> pl.DataFrame:
    if not orders:
        return pl.DataFrame(schema=SHADOW_LEDGER_SCHEMA)
    rows = [
        {
            "idempotency_key": o.idempotency_key,
            "experiment_id": o.experiment_id,
            "variant_id": o.variant_id,
            "provider_slug": o.provider_slug,
            "strategy_id": o.strategy_id,
            "config_hash": o.config_hash,
            "git_sha": o.git_sha,
            "fixture_id": o.fixture_id,
            "league_code": o.league_code,
            "market_key": o.market_key,
            "line": float(o.line) if o.line is not None else None,
            "outcome_key": o.outcome_key,
            "bookmaker_slug": o.bookmaker_slug,
            "odds_taken": float(o.odds_taken),
            "fair_prob": float(o.fair_prob),
            "edge": float(o.edge),
            "pin_odds": float(o.pin_odds) if o.pin_odds is not None else None,
            "pin_ratio": float(o.pin_ratio) if o.pin_ratio is not None else None,
            "stake_units": float(o.stake_units),
            "decision_as_of_utc": format_utc_iso(o.decision_as_of_utc),
            "bookmaker_clone_of": o.bookmaker_clone_of,
            "feed_delay_sec": int(o.feed_delay_sec),
            "status": o.status,
            "settled_profit": float(o.settled_profit) if o.settled_profit is not None else None,
            "clv": float(o.clv) if o.clv is not None else None,
        }
        for o in orders
    ]
    return pl.DataFrame(rows, schema=SHADOW_LEDGER_SCHEMA)


def write_silver_fixtures(
    silver_dir: Path,
    fixtures: Sequence[FixtureRecord],
    *,
    partition_date: str | None = None,
) -> Path:
    day = partition_date or utc_now().strftime("%Y-%m-%d")
    target = Path(silver_dir) / "fixtures" / f"{safe_segment(day)}.parquet"
    df = fixtures_to_df(fixtures)
    if df.height == 0 and target.exists():
        return target
    if target.exists() and df.height > 0:
        existing = pl.read_parquet(target).cast(FIXTURES_SCHEMA)
        df = pl.concat([existing, df], how="vertical").unique(
            subset=["provider_slug", "fixture_id"], keep="last"
        )
    return write_parquet_atomic(df, target)


def write_silver_odds_ticks(
    silver_dir: Path,
    ticks: Sequence[OddsTickRecord],
    *,
    partition_date: str | None = None,
    immutable: bool = False,
) -> Path:
    day = partition_date or utc_now().strftime("%Y-%m-%d")
    target = Path(silver_dir) / "odds_ticks" / f"{safe_segment(day)}.parquet"
    df = ticks_to_df(ticks)
    if immutable:
        return write_parquet_immutable(df, target)
    if df.height == 0 and target.exists():
        return target
    if target.exists() and df.height > 0:
        existing = pl.read_parquet(target).cast(ODDS_TICKS_SCHEMA)
        df = (
            pl.concat([existing, df], how="vertical")
            .unique(
                subset=[
                    "provider_slug",
                    "fixture_id",
                    "market_key",
                    "line",
                    "outcome_key",
                    "bookmaker_slug",
                    "created_at_utc",
                ],
                keep="last",
            )
            .sort(
                [
                    "created_at_utc",
                    "ingested_at_utc",
                    "fixture_id",
                    "market_key",
                    "line",
                    "outcome_key",
                    "bookmaker_slug",
                ]
            )
        )
    return write_parquet_atomic(df, target)


def write_silver_lineups(
    silver_dir: Path,
    lineups: Sequence[LineupSnapshotRecord],
    *,
    partition_date: str | None = None,
) -> Path:
    day = partition_date or utc_now().strftime("%Y-%m-%d")
    target = Path(silver_dir) / "lineups" / f"{safe_segment(day)}.parquet"
    df = lineups_to_df(lineups)
    if df.height == 0 and target.exists():
        return target
    if target.exists() and df.height > 0:
        existing = pl.read_parquet(target).cast(LINEUPS_SCHEMA)
        df = pl.concat([existing, df], how="vertical").unique(
            subset=["provider_slug", "fixture_id", "window_key"], keep="last"
        )
    return write_parquet_atomic(df, target)


def _sql_quote(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def _sql_in_list(values: Sequence[str]) -> str:
    return ", ".join(_sql_quote(v) for v in values)


def query_asof_odds(
    silver_dir: Path,
    decision_as_of_utc: str | dt.datetime,
    *,
    dedupe_clones: bool = True,
    exclude_suspended: bool = True,
    include_inactive_bookmakers: bool = False,
    fixture_ids: Sequence[str] | None = None,
    league_codes: Sequence[str] | None = None,
    market_keys: Sequence[str] | None = None,
    provider_slugs: Sequence[str] | None = None,
) -> pl.DataFrame:
    """Bi-temporal ASOF odds query using DuckDB (zero pyarrow).

    Steps:
    1. Load all Silver Parquet partitions under ``silver_dir / "odds_ticks"``.
    2. Explicitly sort ascending by ``created_at_utc`` (handles newest-first raw feeds).
    3. Filter ``available_from_utc <= decision_as_of_utc`` (zero look-ahead, respects
       ``feed_delay_sec``).
    4. Select the latest tick per ``(fixture_id, market_key, line, outcome_key, bookmaker_slug)``
       *before* filtering ``is_active`` / ``is_suspended`` / ``bookmaker_is_active`` so a
       newer suspension never resurrects a stale active quote.
    5. Optionally exclude white-label clones (``clone_of IS NOT NULL``).
    """
    ticks_dir = Path(silver_dir) / "odds_ticks"
    if not ticks_dir.exists():
        return pl.DataFrame(schema=ODDS_TICKS_SCHEMA)
    parquet_files = sorted(ticks_dir.glob("*.parquet"))
    if not parquet_files:
        return pl.DataFrame(schema=ODDS_TICKS_SCHEMA)

    cutoff_iso = format_utc_iso(decision_as_of_utc)
    file_list_sql = ", ".join(_sql_quote(p.as_posix()) for p in parquet_files)

    pre_filters: list[str] = [
        f"CAST(available_from_utc AS TIMESTAMPTZ) <= CAST({_sql_quote(cutoff_iso)} AS TIMESTAMPTZ)"
    ]
    if fixture_ids:
        pre_filters.append(f"fixture_id IN ({_sql_in_list(fixture_ids)})")
    if league_codes:
        pre_filters.append(f"league_code IN ({_sql_in_list(league_codes)})")
    if market_keys:
        pre_filters.append(f"market_key IN ({_sql_in_list(market_keys)})")
    if provider_slugs:
        pre_filters.append(f"provider_slug IN ({_sql_in_list(provider_slugs)})")
    pre_where = " AND ".join(pre_filters)

    post_filters: list[str] = ["rn_desc = 1"]
    if exclude_suspended:
        post_filters.append("is_active = TRUE")
        post_filters.append("is_suspended = FALSE")
    if not include_inactive_bookmakers:
        post_filters.append("bookmaker_is_active = TRUE")
    if dedupe_clones:
        post_filters.append("(clone_of IS NULL OR TRIM(clone_of) = '')")
    post_where = " AND ".join(post_filters)

    cols = ", ".join(ODDS_TICKS_SCHEMA.keys())
    sql = f"""
        WITH ordered_ticks AS (
            SELECT
                {cols},
                CAST(created_at_utc AS TIMESTAMPTZ) AS _created_ts,
                CAST(ingested_at_utc AS TIMESTAMPTZ) AS _ingested_ts
            FROM read_parquet([{file_list_sql}], union_by_name=true)
            WHERE {pre_where}
            ORDER BY
                CAST(created_at_utc AS TIMESTAMPTZ) ASC,
                CAST(ingested_at_utc AS TIMESTAMPTZ) ASC,
                fixture_id ASC,
                market_key ASC,
                COALESCE(line, -9999.0) ASC,
                outcome_key ASC,
                bookmaker_slug ASC
        ),
        ranked AS (
            SELECT
                {cols},
                ROW_NUMBER() OVER (
                    PARTITION BY provider_slug, fixture_id, market_key,
                                 COALESCE(line, -9999.0), outcome_key, bookmaker_slug
                    ORDER BY _created_ts DESC, _ingested_ts DESC
                ) AS rn_desc
            FROM ordered_ticks
        )
        SELECT {cols}
        FROM ranked
        WHERE {post_where}
        ORDER BY
            fixture_id ASC,
            market_key ASC,
            COALESCE(line, -9999.0) ASC,
            outcome_key ASC,
            CAST(created_at_utc AS TIMESTAMPTZ) ASC,
            bookmaker_slug ASC
    """

    with tempfile.TemporaryDirectory(prefix="t60_asof_") as tmp_dir:
        out_path = Path(tmp_dir) / "_asof_query.parquet"
        con = duckdb.connect()
        try:
            out_escaped = _sql_quote(out_path.as_posix())
            con.execute(f"COPY ({sql}) TO {out_escaped} (FORMAT PARQUET)")
            return pl.read_parquet(out_path).cast(ODDS_TICKS_SCHEMA)
        finally:
            con.close()
