"""Free, keyless Phase 0 historical ingestion and bi-temporal DuckDB joins.

Sources:
- Football-Data.co.uk historical CSVs (results + Pinnacle/Bet365/Avg/Max odds)
- Club Elo CSV API (point-in-time historical ratings)

All filesystem operations use pathlib.Path and explicit UTF-8 encoding for
cross-platform compatibility across Desktop Windows, macOS, and Google Colab.
"""

from __future__ import annotations

import csv
import datetime as dt
import io
import logging
import math
import re
import tempfile
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import quote

import duckdb
import httpx
import polars as pl

from t60_lab.quant import elo_expected_and_update, elo_mean_revert

logger = logging.getLogger(__name__)

FOOTBALL_DATA_URL = "https://www.football-data.co.uk/mmz4281/{season}/{div}.csv"
CLUB_ELO_URL = "http://api.clubelo.com/{target}"
DEFAULT_SEASONS: tuple[str, ...] = ("2122", "2223", "2324", "2425", "2526")
DEFAULT_USER_AGENT = "t60-lab/0.1 (+https://github.com/opatesttest100976-lang/t60-lab)"


@dataclass(frozen=True, slots=True)
class LeagueSpec:
    """Metadata describing one Football-Data.co.uk division and Club Elo country."""

    div: str
    cohort: str
    country: str
    level: int
    name: str


LEAGUE_COHORTS: dict[str, LeagueSpec] = {
    "E0": LeagueSpec(div="E0", cohort="top_5", country="ENG", level=1, name="Premier League"),
    "SP1": LeagueSpec(div="SP1", cohort="top_5", country="ESP", level=1, name="La Liga"),
    "D1": LeagueSpec(div="D1", cohort="top_5", country="GER", level=1, name="Bundesliga"),
    "I1": LeagueSpec(div="I1", cohort="top_5", country="ITA", level=1, name="Serie A"),
    "F1": LeagueSpec(div="F1", cohort="top_5", country="FRA", level=1, name="Ligue 1"),
    "E1": LeagueSpec(
        div="E1", cohort="secondary_5", country="ENG", level=2, name="EFL Championship"
    ),
    "D2": LeagueSpec(
        div="D2", cohort="secondary_5", country="GER", level=2, name="2. Bundesliga"
    ),
    "N1": LeagueSpec(div="N1", cohort="secondary_5", country="NED", level=1, name="Eredivisie"),
    "B1": LeagueSpec(
        div="B1", cohort="secondary_5", country="BEL", level=1, name="Belgian Pro League"
    ),
    "P1": LeagueSpec(
        div="P1", cohort="secondary_5", country="POR", level=1, name="Primeira Liga"
    ),
}

FOOTBALL_DATA_SCHEMA: dict[str, pl.DataType] = {
    "season": pl.Utf8,
    "div": pl.Utf8,
    "cohort": pl.Utf8,
    "country": pl.Utf8,
    "league_name": pl.Utf8,
    "match_date": pl.Date,
    "kickoff_time": pl.Utf8,
    "home_team": pl.Utf8,
    "away_team": pl.Utf8,
    "fthg": pl.Int64,
    "ftag": pl.Int64,
    "ftr": pl.Utf8,
    "hthg": pl.Int64,
    "htag": pl.Int64,
    "home_shots": pl.Int64,
    "away_shots": pl.Int64,
    "home_sot": pl.Int64,
    "away_sot": pl.Int64,
    "home_corners": pl.Int64,
    "away_corners": pl.Int64,
    "home_red": pl.Int64,
    "away_red": pl.Int64,
    "psh": pl.Float64,
    "psd": pl.Float64,
    "psa": pl.Float64,
    "psch": pl.Float64,
    "pscd": pl.Float64,
    "psca": pl.Float64,
    "b365h": pl.Float64,
    "b365d": pl.Float64,
    "b365a": pl.Float64,
    "b365ch": pl.Float64,
    "b365cd": pl.Float64,
    "b365ca": pl.Float64,
    "avgh": pl.Float64,
    "avgd": pl.Float64,
    "avga": pl.Float64,
    "avgch": pl.Float64,
    "avgcd": pl.Float64,
    "avgca": pl.Float64,
    "maxh": pl.Float64,
    "maxd": pl.Float64,
    "maxa": pl.Float64,
    "maxch": pl.Float64,
    "maxcd": pl.Float64,
    "maxca": pl.Float64,
    "p_over_25": pl.Float64,
    "p_under_25": pl.Float64,
    "pc_over_25": pl.Float64,
    "pc_under_25": pl.Float64,
    "ahh": pl.Float64,
    "pahh": pl.Float64,
    "paha": pl.Float64,
    "ahch": pl.Float64,
    "pcahh": pl.Float64,
    "pcaha": pl.Float64,
    "b365_over_25": pl.Float64,
    "b365_under_25": pl.Float64,
    "max_over_25": pl.Float64,
    "max_under_25": pl.Float64,
    "b365_ahh": pl.Float64,
    "b365_aha": pl.Float64,
    "max_ahh": pl.Float64,
    "max_aha": pl.Float64,
    "source_url": pl.Utf8,
    "ingested_at_utc": pl.Utf8,
}

CLUB_ELO_SCHEMA: dict[str, pl.DataType] = {
    "club_elo_name": pl.Utf8,
    "country": pl.Utf8,
    "elo_level": pl.Int64,
    "elo_rank": pl.Int64,
    "elo": pl.Float64,
    "elo_from": pl.Date,
    "elo_to": pl.Date,
}

ENTITY_MAP_SCHEMA: dict[str, pl.DataType] = {
    "div": pl.Utf8,
    "country": pl.Utf8,
    "fd_team": pl.Utf8,
    "club_elo_name": pl.Utf8,
    "match_method": pl.Utf8,
    "matched": pl.Boolean,
}

_FLOAT_FIELD_MAP: tuple[tuple[str, str], ...] = (
    ("psh", "PSH"),
    ("psd", "PSD"),
    ("psa", "PSA"),
    ("psch", "PSCH"),
    ("pscd", "PSCD"),
    ("psca", "PSCA"),
    ("b365h", "B365H"),
    ("b365d", "B365D"),
    ("b365a", "B365A"),
    ("b365ch", "B365CH"),
    ("b365cd", "B365CD"),
    ("b365ca", "B365CA"),
    ("avgh", "AvgH"),
    ("avgd", "AvgD"),
    ("avga", "AvgA"),
    ("avgch", "AvgCH"),
    ("avgcd", "AvgCD"),
    ("avgca", "AvgCA"),
    ("maxh", "MaxH"),
    ("maxd", "MaxD"),
    ("maxa", "MaxA"),
    ("maxch", "MaxCH"),
    ("maxcd", "MaxCD"),
    ("maxca", "MaxCA"),
    ("p_over_25", "P>2.5"),
    ("p_under_25", "P<2.5"),
    ("pc_over_25", "PC>2.5"),
    ("pc_under_25", "PC<2.5"),
    ("ahh", "AHh"),
    ("pahh", "PAHH"),
    ("paha", "PAHA"),
    ("ahch", "AHCh"),
    ("pcahh", "PCAHH"),
    ("pcaha", "PCAHA"),
    ("b365_over_25", "B365>2.5"),
    ("b365_under_25", "B365<2.5"),
    ("max_over_25", "Max>2.5"),
    ("max_under_25", "Max<2.5"),
    ("b365_ahh", "B365AHH"),
    ("b365_aha", "B365AHA"),
    ("max_ahh", "MaxAHH"),
    ("max_aha", "MaxAHA"),
)

_INT_FIELD_MAP: tuple[tuple[str, str], ...] = (
    ("hthg", "HTHG"),
    ("htag", "HTAG"),
    ("home_shots", "HS"),
    ("away_shots", "AS"),
    ("home_sot", "HST"),
    ("away_sot", "AST"),
    ("home_corners", "HC"),
    ("away_corners", "AC"),
    ("home_red", "HR"),
    ("away_red", "AR"),
)

# Canonical Football-Data.co.uk -> Club Elo alias overrides across all 10 leagues.
TEAM_ALIAS_MAP: dict[str, str] = {
    # England (E0, E1)
    "Nott'm Forest": "Forest",
    "Sheffield Weds": "Sheffield Weds",
    "Sheffield United": "Sheffield United",
    "Peterboro": "Peterborough",
    "Oxford": "Oxford",
    "West Brom": "West Brom",
    "West Ham": "West Ham",
    "Man City": "Man City",
    "Man United": "Man United",
    "Wolves": "Wolves",
    "QPR": "QPR",
    "MK Dons": "MK Dons",
    # Spain (SP1)
    "Ath Madrid": "Atlético",
    "Ath Bilbao": "Athletic Club",
    "Sociedad": "Sociedad",
    "Espanol": "Espanyol",
    "Vallecano": "Rayo Vallecano",
    "Alaves": "Alavés",
    "Cadiz": "Cádiz",
    "Almeria": "Almería",
    "Leganes": "Leganés",
    "La Coruna": "Depor",
    # Germany (D1, D2)
    "M'gladbach": "Gladbach",
    "Ein Frankfurt": "Frankfurt",
    "Bayern Munich": "Bayern",
    "Schalke 04": "Schalke",
    "Werder Bremen": "Werder",
    "FC Koln": "Koeln",
    "Koln": "Koeln",
    "Greuther Furth": "Fuerth",
    "Fortuna Dusseldorf": "Duesseldorf",
    "Nurnberg": "Nuernberg",
    "Osnabruck": "Osnabrueck",
    "Saarbrucken": "Saarbruecken",
    "Wurzburger Kickers": "Wuerzburg",
    "Munster": "Muenster",
    "Preussen Munster": "Muenster",
    "Rostock": "Hansa Rostock",
    "St Pauli": "St Pauli",
    "Union Berlin": "Union Berlin",
    "Holstein Kiel": "Holstein Kiel",
    "RB Leipzig": "RB Leipzig",
    # Italy (I1)
    "Inter": "Inter",
    "Milan": "Milan",
    "Juventus": "Juventus",
    "Verona": "Verona",
    # France (F1)
    "Paris SG": "Paris SG",
    "St Etienne": "Saint-Etienne",
    "Le Havre": "Le Havre",
    "Paris FC": "Paris FC",
    # Netherlands (N1)
    "PSV Eindhoven": "PSV",
    "Sparta Rotterdam": "Sparta",
    "Nijmegen": "NEC",
    "Waalwijk": "RKC",
    "Almere City": "Almere",
    "AZ Alkmaar": "AZ Alkmaar",
    "Go Ahead Eagles": "Go Ahead Eagles",
    "Fortuna Sittard": "Fortuna Sittard",
    "NAC Breda": "NAC Breda",
    # Belgium (B1)
    "St Truiden": "Sint-Truiden",
    "St. Gilloise": "Union SG",
    "Union SG": "Union SG",
    "Oud-Heverlee Leuven": "Leuven",
    "Waregem": "Zulte Waregem",
    "Beerschot VA": "Beerschot",
    "RWD Molenbeek": "Molenbeek",
    "Club Brugge": "Club Brugge",
    "Cercle Brugge": "Cercle Brugge",
    "RAAL La Louviere": "La Louviere",
    # Portugal (P1)
    "Sp Lisbon": "Sporting",
    "Sp Braga": "Braga",
    "Vitoria Guimaraes": "Guimaraes",
    "Pacos Ferreira": "Pacos Ferreira",
    "Santa Clara": "Santa Clara",
    "Gil Vicente": "Gil Vicente",
    "Casa Pia": "Casa Pia",
    "Rio Ave": "Rio Ave",
}

_CLUB_STOPWORDS = frozenset(
    {
        "fc",
        "cf",
        "sc",
        "ac",
        "sv",
        "fk",
        "afc",
        "rc",
        "cd",
        "ud",
        "sd",
        "vfl",
        "vfb",
        "tsg",
        "fsv",
        "spvgg",
        "ssv",
        "bsc",
        "tsv",
        "kv",
        "rsc",
        "krc",
        "vv",
        "de",
        "la",
        "va",
        "clube",
        "club",
        "sporting",
    }
)


def _utc_now_iso() -> str:
    return dt.datetime.now(dt.UTC).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _safe_filename(raw: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", raw).strip("_") or "item"


def decode_csv_bytes(raw: bytes) -> str:
    """Decode Football-Data.co.uk or Club Elo bytes with UTF-8-sig -> cp1252 fallback."""
    try:
        return raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        return raw.decode("cp1252", errors="replace")


def parse_fd_date(raw_date: str | None) -> dt.date | None:
    """Parse Football-Data.co.uk dates supporting %d/%m/%Y, %d/%m/%y, and %Y-%m-%d."""
    if raw_date is None:
        return None
    text = raw_date.strip()
    if not text:
        return None
    for fmt in ("%d/%m/%Y", "%d/%m/%y", "%Y-%m-%d"):
        try:
            return dt.datetime.strptime(text, fmt).date()
        except ValueError:
            continue
    return None


def _parse_iso_date(raw_date: str | None) -> dt.date | None:
    if raw_date is None:
        return None
    text = raw_date.strip()
    if not text:
        return None
    try:
        return dt.date.fromisoformat(text)
    except ValueError:
        return None


def _parse_float(raw: str | None) -> float | None:
    if raw is None:
        return None
    text = raw.strip()
    if not text:
        return None
    try:
        val = float(text)
    except ValueError:
        return None
    return val if math.isfinite(val) else None


def _parse_int(raw: str | None) -> int | None:
    if raw is None:
        return None
    text = raw.strip()
    if not text:
        return None
    try:
        return int(text)
    except ValueError:
        val = _parse_float(text)
        return int(val) if val is not None and val.is_integer() else None


def parse_football_data_csv(
    text: str,
    season: str,
    div: str,
    source_url: str | None = None,
    ingested_at_utc: str | None = None,
) -> pl.DataFrame:
    """Parse one Football-Data.co.uk CSV string into a canonical Polars DataFrame.

    Uses csv.DictReader with restkey/restval so jagged trailing commas or extra/missing
    columns never raise parser errors.
    """
    spec = LEAGUE_COHORTS.get(div)
    cohort = spec.cohort if spec else "unknown"
    country = spec.country if spec else "UNK"
    league_name = spec.name if spec else div
    url = source_url or FOOTBALL_DATA_URL.format(season=season, div=div)
    ingested = ingested_at_utc or _utc_now_iso()

    cleaned_text = text.lstrip("\ufeff")
    if not cleaned_text.strip():
        return pl.DataFrame(schema=FOOTBALL_DATA_SCHEMA)

    reader = csv.DictReader(
        io.StringIO(cleaned_text, newline=""),
        restkey="_extra",
        restval="",
    )
    rows: list[dict[str, object]] = []
    for raw_row in reader:
        normalized: dict[str, str] = {}
        for key, value in raw_row.items():
            if key is None or key == "_extra":
                continue
            if isinstance(value, str):
                normalized[key.strip()] = value.strip()

        match_date = parse_fd_date(normalized.get("Date"))
        home_team = normalized.get("HomeTeam", "")
        away_team = normalized.get("AwayTeam", "")
        if match_date is None or not home_team or not away_team:
            continue

        kickoff_time = normalized.get("Time") or None
        ftr = normalized.get("FTR") or None
        record: dict[str, object] = {
            "season": season,
            "div": div,
            "cohort": cohort,
            "country": country,
            "league_name": league_name,
            "match_date": match_date,
            "kickoff_time": kickoff_time,
            "home_team": home_team,
            "away_team": away_team,
            "fthg": _parse_int(normalized.get("FTHG")),
            "ftag": _parse_int(normalized.get("FTAG")),
            "ftr": ftr,
            "source_url": url,
            "ingested_at_utc": ingested,
        }
        for target_col, src_col in _FLOAT_FIELD_MAP:
            record[target_col] = _parse_float(normalized.get(src_col))
        for target_col, src_col in _INT_FIELD_MAP:
            record[target_col] = _parse_int(normalized.get(src_col))
        rows.append(record)

    if not rows:
        return pl.DataFrame(schema=FOOTBALL_DATA_SCHEMA)
    return pl.DataFrame(rows, schema=FOOTBALL_DATA_SCHEMA)


def _fetch_cached_bytes(
    url: str,
    cache_path: Path,
    client: httpx.Client | None = None,
    refresh: bool = False,
    timeout: float = 30.0,
) -> tuple[bytes, str]:
    if cache_path.exists() and not refresh:
        return cache_path.read_bytes(), "cache"

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    headers = {"User-Agent": DEFAULT_USER_AGENT}
    if client is not None:
        resp = client.get(url, headers=headers, timeout=timeout)
    else:
        with httpx.Client(follow_redirects=True, timeout=timeout) as temp_client:
            resp = temp_client.get(url, headers=headers)
    resp.raise_for_status()
    cache_path.write_bytes(resp.content)
    return resp.content, "downloaded"


def fetch_football_data_csv(
    season: str,
    div: str,
    cache_dir: Path,
    client: httpx.Client | None = None,
    refresh: bool = False,
    timeout: float = 30.0,
) -> tuple[pl.DataFrame, str]:
    """Download (or load cached) Football-Data.co.uk CSV for one season and division."""
    url = FOOTBALL_DATA_URL.format(season=season, div=div)
    cache_path = Path(cache_dir) / "football_data" / f"{season}_{div}.csv"
    raw_bytes, status = _fetch_cached_bytes(
        url=url,
        cache_path=cache_path,
        client=client,
        refresh=refresh,
        timeout=timeout,
    )
    text = decode_csv_bytes(raw_bytes)
    df = parse_football_data_csv(text=text, season=season, div=div, source_url=url)
    return df, status


def load_football_data_cohort(
    cache_dir: Path,
    seasons: Sequence[str] = DEFAULT_SEASONS,
    divisions: Sequence[str] | None = None,
    refresh: bool = False,
    timeout: float = 30.0,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Load Football-Data.co.uk CSVs across seasons and leagues with a coverage audit."""
    target_divs = list(divisions) if divisions is not None else list(LEAGUE_COHORTS.keys())
    frames: list[pl.DataFrame] = []
    audit_rows: list[dict[str, object]] = []

    with httpx.Client(follow_redirects=True, timeout=timeout) as client:
        for season in seasons:
            for div in target_divs:
                spec = LEAGUE_COHORTS.get(div)
                cohort = spec.cohort if spec else "unknown"
                try:
                    df, status = fetch_football_data_csv(
                        season=season,
                        div=div,
                        cache_dir=Path(cache_dir),
                        client=client,
                        refresh=refresh,
                        timeout=timeout,
                    )
                except httpx.HTTPError as exc:
                    audit_rows.append(
                        {
                            "season": season,
                            "div": div,
                            "cohort": cohort,
                            "status": f"error:{type(exc).__name__}",
                            "n_rows": 0,
                            "n_ftr": 0,
                            "n_pin_open": 0,
                            "n_pin_close": 0,
                            "n_b365_open": 0,
                            "n_b365_close": 0,
                            "n_pin_ou_close": 0,
                            "n_pin_ah_close": 0,
                        }
                    )
                    continue

                if df.height > 0:
                    frames.append(df)
                audit_rows.append(
                    {
                        "season": season,
                        "div": div,
                        "cohort": cohort,
                        "status": status,
                        "n_rows": df.height,
                        "n_ftr": int(df.filter(pl.col("ftr").is_in(["H", "D", "A"])).height),
                        "n_pin_open": int(
                            df.filter(
                                pl.col("psh").is_not_null()
                                & pl.col("psd").is_not_null()
                                & pl.col("psa").is_not_null()
                            ).height
                        ),
                        "n_pin_close": int(
                            df.filter(
                                pl.col("psch").is_not_null()
                                & pl.col("pscd").is_not_null()
                                & pl.col("psca").is_not_null()
                            ).height
                        ),
                        "n_b365_open": int(
                            df.filter(
                                pl.col("b365h").is_not_null()
                                & pl.col("b365d").is_not_null()
                                & pl.col("b365a").is_not_null()
                            ).height
                        ),
                        "n_b365_close": int(
                            df.filter(
                                pl.col("b365ch").is_not_null()
                                & pl.col("b365cd").is_not_null()
                                & pl.col("b365ca").is_not_null()
                            ).height
                        ),
                        "n_pin_ou_close": int(
                            df.filter(
                                pl.col("pc_over_25").is_not_null()
                                & pl.col("pc_under_25").is_not_null()
                            ).height
                        ),
                        "n_pin_ah_close": int(
                            df.filter(
                                pl.col("pcahh").is_not_null() & pl.col("pcaha").is_not_null()
                            ).height
                        ),
                    }
                )

    matches_df = (
        pl.concat(frames, how="vertical")
        if frames
        else pl.DataFrame(schema=FOOTBALL_DATA_SCHEMA)
    )
    audit_df = pl.DataFrame(audit_rows)
    return matches_df, audit_df


def save_parquet(df: pl.DataFrame, path: Path) -> Path:
    """Persist a Polars DataFrame as Parquet, creating parent directories."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    df.write_parquet(target)
    return target


def query_duckdb_polars(tables: dict[str, pl.DataFrame], sql: str) -> pl.DataFrame:
    """Run a DuckDB SQL query over Polars DataFrames without requiring pyarrow.

    Uses a temporary directory with Parquet IPC so exact column types (Date, Float64,
    Int64, Boolean, Utf8, nulls) round-trip cleanly across DuckDB 1.x/2.x, Polars
    1.x/2.x, Desktop Windows, macOS, and Google Colab.
    """
    cleaned_sql = sql.strip().rstrip(";")
    with tempfile.TemporaryDirectory(prefix="t60_duckdb_") as tmp_dir:
        tmp_path = Path(tmp_dir)
        out_path = tmp_path / "_result.parquet"
        con = duckdb.connect()
        try:
            for name, df in tables.items():
                if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name):
                    raise ValueError(f"Invalid SQL view identifier: {name!r}")
                table_path = tmp_path / f"{name}.parquet"
                df.write_parquet(table_path)
                escaped = table_path.as_posix().replace("'", "''")
                view_sql = (
                    f'CREATE OR REPLACE TEMP VIEW "{name}" AS '
                    f"SELECT * FROM read_parquet('{escaped}')"
                )
                con.execute(view_sql)
            out_escaped = out_path.as_posix().replace("'", "''")
            con.execute(f"COPY ({cleaned_sql}) TO '{out_escaped}' (FORMAT PARQUET)")
        finally:
            con.close()
        return pl.read_parquet(out_path)


def season_start_dates(seasons: Sequence[str] = DEFAULT_SEASONS) -> list[str]:
    """Return representative ISO dates (Aug 15) for Club Elo universe discovery."""
    dates: list[str] = []
    for season in seasons:
        if len(season) != 4 or not season.isdigit():
            raise ValueError(f"Expected 4-digit season code like '2122', got {season!r}")
        start_year = 2000 + int(season[:2])
        dates.append(f"{start_year}-08-15")
    return dates


def parse_club_elo_csv(text: str) -> pl.DataFrame:
    """Parse Club Elo date-snapshot or club-history CSV text into a Polars DataFrame."""
    cleaned_text = text.lstrip("\ufeff")
    if not cleaned_text.strip():
        return pl.DataFrame(schema=CLUB_ELO_SCHEMA)

    reader = csv.DictReader(io.StringIO(cleaned_text, newline=""))
    rows: list[dict[str, object]] = []
    for raw_row in reader:
        normalized = {
            k.strip(): (v.strip() if isinstance(v, str) else "")
            for k, v in raw_row.items()
            if k is not None
        }
        club = normalized.get("Club", "")
        country = normalized.get("Country", "")
        elo = _parse_float(normalized.get("Elo"))
        elo_from = _parse_iso_date(normalized.get("From"))
        elo_to = _parse_iso_date(normalized.get("To"))
        if not club or not country or elo is None or elo_from is None or elo_to is None:
            continue
        rows.append(
            {
                "club_elo_name": club,
                "country": country,
                "elo_level": _parse_int(normalized.get("Level")),
                "elo_rank": _parse_int(normalized.get("Rank")),
                "elo": elo,
                "elo_from": elo_from,
                "elo_to": elo_to,
            }
        )

    if not rows:
        return pl.DataFrame(schema=CLUB_ELO_SCHEMA)
    return pl.DataFrame(rows, schema=CLUB_ELO_SCHEMA)


def fetch_club_elo_snapshot(
    date_iso: str,
    cache_dir: Path,
    client: httpx.Client | None = None,
    refresh: bool = False,
    timeout: float = 30.0,
) -> pl.DataFrame:
    """Fetch (or load cached) Club Elo cross-sectional snapshot for YYYY-MM-DD."""
    _ = dt.date.fromisoformat(date_iso)
    url = CLUB_ELO_URL.format(target=date_iso)
    cache_path = Path(cache_dir) / "club_elo" / "snapshots" / f"{date_iso}.csv"
    raw_bytes, _ = _fetch_cached_bytes(
        url=url,
        cache_path=cache_path,
        client=client,
        refresh=refresh,
        timeout=timeout,
    )
    return parse_club_elo_csv(decode_csv_bytes(raw_bytes))


def fetch_club_elo_history(
    club_elo_name: str,
    cache_dir: Path,
    client: httpx.Client | None = None,
    refresh: bool = False,
    timeout: float = 30.0,
) -> pl.DataFrame:
    """Fetch (or load cached) full historical rating intervals for one Club Elo club."""
    encoded = quote(club_elo_name, safe="")
    url = CLUB_ELO_URL.format(target=encoded)
    safe_name = _safe_filename(club_elo_name)
    cache_path = Path(cache_dir) / "club_elo" / "clubs" / f"{safe_name}.csv"
    raw_bytes, _ = _fetch_cached_bytes(
        url=url,
        cache_path=cache_path,
        client=client,
        refresh=refresh,
        timeout=timeout,
    )
    return parse_club_elo_csv(decode_csv_bytes(raw_bytes))


def normalize_team_name(name: str) -> str:
    """Normalize a club name by stripping accents, punctuation, and extra spaces."""
    decomposed = unicodedata.normalize("NFKD", name)
    ascii_text = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    cleaned = re.sub(r"[^a-zA-Z0-9]+", " ", ascii_text).strip().lower()
    return re.sub(r"\s+", " ", cleaned)


def _significant_tokens(name: str) -> set[str]:
    norm = normalize_team_name(name)
    tokens = {tok for tok in norm.split() if tok and tok not in _CLUB_STOPWORDS}
    return tokens or set(norm.split())


def build_entity_resolution_map(
    matches_df: pl.DataFrame,
    club_elo_universe: pl.DataFrame,
    alias_overrides: dict[str, str] | None = None,
) -> pl.DataFrame:
    """Resolve Football-Data.co.uk team names to Club Elo names within each country."""
    aliases = {**TEAM_ALIAS_MAP, **(alias_overrides or {})}

    by_country_exact: dict[str, set[str]] = {}
    by_country_norm: dict[str, dict[str, str]] = {}
    by_country_tokens: dict[str, list[tuple[str, set[str]]]] = {}

    for row in club_elo_universe.select("country", "club_elo_name").unique().iter_rows():
        country, club = str(row[0]), str(row[1])
        by_country_exact.setdefault(country, set()).add(club)
        norm = normalize_team_name(club)
        by_country_norm.setdefault(country, {}).setdefault(norm, club)
        by_country_tokens.setdefault(country, []).append((club, _significant_tokens(club)))

    home_teams = matches_df.select("div", "country", pl.col("home_team").alias("fd_team"))
    away_teams = matches_df.select("div", "country", pl.col("away_team").alias("fd_team"))
    unique_teams = pl.concat([home_teams, away_teams], how="vertical").unique().sort(
        ["div", "fd_team"]
    )

    map_rows: list[dict[str, object]] = []
    for div, country, fd_team in unique_teams.iter_rows():
        exact_set = by_country_exact.get(country, set())
        norm_map = by_country_norm.get(country, {})
        token_list = by_country_tokens.get(country, [])

        resolved: str | None = None
        method = "unmatched"

        alias_target = aliases.get(fd_team)
        if alias_target is not None:
            if alias_target in exact_set:
                resolved = alias_target
                method = "alias"
            else:
                alias_norm = normalize_team_name(alias_target)
                if alias_norm in norm_map:
                    resolved = norm_map[alias_norm]
                    method = "alias"

        if resolved is None and fd_team in exact_set:
            resolved = fd_team
            method = "exact"

        if resolved is None:
            fd_norm = normalize_team_name(fd_team)
            if fd_norm in norm_map:
                resolved = norm_map[fd_norm]
                method = "normalized"

        if resolved is None:
            fd_tokens = _significant_tokens(fd_team)
            if fd_tokens:
                matches = [
                    club
                    for club, c_tokens in token_list
                    if fd_tokens == c_tokens or (fd_tokens < c_tokens and len(fd_tokens) >= 1)
                ]
                if len(matches) == 1:
                    resolved = matches[0]
                    method = "token_subset"

        map_rows.append(
            {
                "div": str(div),
                "country": str(country),
                "fd_team": str(fd_team),
                "club_elo_name": resolved,
                "match_method": method,
                "matched": resolved is not None,
            }
        )

    if not map_rows:
        return pl.DataFrame(schema=ENTITY_MAP_SCHEMA)
    return pl.DataFrame(map_rows, schema=ENTITY_MAP_SCHEMA)


def load_club_elo_for_matches(
    matches_df: pl.DataFrame,
    cache_dir: Path,
    seasons: Sequence[str] = DEFAULT_SEASONS,
    discovery_dates: Sequence[str] | None = None,
    refresh: bool = False,
    timeout: float = 10.0,
    max_consecutive_failures: int = 2,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Discover Club Elo universe, resolve entities, and fetch per-club Elo histories.

    Uses fail-fast abort after ``max_consecutive_failures`` consecutive HTTP errors so
    an unreachable ``api.clubelo.com`` never stalls runs for minutes. Prefer
    ``compute_pit_elo`` for 100% coverage without external API dependency.
    """
    dates = (
        list(discovery_dates) if discovery_dates is not None else season_start_dates(seasons)
    )
    universe_frames: list[pl.DataFrame] = []
    consecutive_failures = 0
    aborted = False
    with httpx.Client(follow_redirects=True, timeout=timeout) as client:
        for date_iso in dates:
            try:
                snap = fetch_club_elo_snapshot(
                    date_iso=date_iso,
                    cache_dir=Path(cache_dir),
                    client=client,
                    refresh=refresh,
                    timeout=timeout,
                )
            except httpx.HTTPError as exc:
                consecutive_failures += 1
                logger.warning(
                    "Club Elo snapshot failed for %s (%s: %s) [%d/%d].",
                    date_iso,
                    type(exc).__name__,
                    exc,
                    consecutive_failures,
                    max_consecutive_failures,
                )
                if consecutive_failures >= max_consecutive_failures:
                    logger.warning(
                        "Aborting external Club Elo discovery after %d consecutive failures. "
                        "Use built-in compute_pit_elo() for reliable 100%% coverage.",
                        consecutive_failures,
                    )
                    aborted = True
                    break
                continue
            consecutive_failures = 0
            if snap.height > 0:
                universe_frames.append(snap)

        universe_df = (
            pl.concat(universe_frames, how="vertical")
            if universe_frames
            else pl.DataFrame(schema=CLUB_ELO_SCHEMA)
        )
        entity_map_df = build_entity_resolution_map(matches_df, universe_df)

        if aborted and universe_df.height == 0:
            return pl.DataFrame(schema=CLUB_ELO_SCHEMA), entity_map_df

        matched_clubs = sorted(
            {
                str(val)
                for val in entity_map_df.filter(pl.col("matched"))["club_elo_name"].to_list()
                if val is not None
            }
        )
        history_frames: list[pl.DataFrame] = []
        consecutive_failures = 0
        for club in matched_clubs:
            try:
                hist = fetch_club_elo_history(
                    club_elo_name=club,
                    cache_dir=Path(cache_dir),
                    client=client,
                    refresh=refresh,
                    timeout=timeout,
                )
            except httpx.HTTPError as exc:
                consecutive_failures += 1
                logger.warning(
                    "Club Elo history failed for %s (%s: %s) [%d/%d].",
                    club,
                    type(exc).__name__,
                    exc,
                    consecutive_failures,
                    max_consecutive_failures,
                )
                if consecutive_failures >= max_consecutive_failures:
                    logger.warning(
                        "Aborting external Club Elo history downloads after %d "
                        "consecutive failures.",
                        consecutive_failures,
                    )
                    break
                continue
            consecutive_failures = 0
            if hist.height > 0:
                history_frames.append(hist)

    history_df = (
        pl.concat(history_frames, how="vertical").unique()
        if history_frames
        else pl.DataFrame(schema=CLUB_ELO_SCHEMA)
    )
    return history_df, entity_map_df


def compute_pit_elo(
    matches_df: pl.DataFrame,
    *,
    base_elo: float = 1500.0,
    league_base_elos: dict[str, float] | None = None,
    home_adv: float = 65.0,
    k_factor: float = 20.0,
    draw_scale: float = 0.75,
    expected_mode: str = "davidson",
    gd_mode: str = "wfe",
    season_reversion: float = 0.25,
    warmup_matches_df: pl.DataFrame | None = None,
    elo_source: str = "built_in_pit_elo",
) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    """Compute leak-free internal point-in-time Elo ratings directly from match results.

    Strictly sorts matches by ``(match_date, kickoff_time, div, home_team, away_team)``
    and snapshots pre-match ``(home_elo, away_elo)`` BEFORE inspecting scores or updating
    ratings. Tracks clubs across divisions by ``(country, club_name)`` so promoted and
    relegated teams carry their earned rating into new seasons with optional mean reversion.

    Returns ``(pit_matches_df, elo_history_df, entity_map_df)`` with explicit
    ``elo_source`` provenance (default ``"built_in_pit_elo"``) and 100% coverage.
    """
    if matches_df.height == 0:
        empty_pit = matches_df.with_columns(
            pl.lit(None, dtype=pl.Utf8).alias("home_club_elo"),
            pl.lit(None, dtype=pl.Float64).alias("home_elo"),
            pl.lit(None, dtype=pl.Date).alias("home_elo_from"),
            pl.lit(None, dtype=pl.Date).alias("home_elo_to"),
            pl.lit(None, dtype=pl.Utf8).alias("away_club_elo"),
            pl.lit(None, dtype=pl.Float64).alias("away_elo"),
            pl.lit(None, dtype=pl.Date).alias("away_elo_from"),
            pl.lit(None, dtype=pl.Date).alias("away_elo_to"),
            pl.lit(elo_source, dtype=pl.Utf8).alias("elo_source"),
        )
        return (
            empty_pit,
            pl.DataFrame(schema=CLUB_ELO_SCHEMA),
            pl.DataFrame(schema=ENTITY_MAP_SCHEMA),
        )

    def _target_for_div(div_code: str) -> float:
        if league_base_elos and div_code in league_base_elos:
            return float(league_base_elos[div_code])
        return float(base_elo)

    def _sort_key_cols(df: pl.DataFrame) -> pl.DataFrame:
        ko_expr = (
            pl.col("kickoff_time").fill_null("")
            if "kickoff_time" in df.columns
            else pl.lit("")
        )
        return df.with_columns(ko_expr.alias("_ko_sort")).sort(
            ["match_date", "_ko_sort", "div", "home_team", "away_team"]
        )

    ratings: dict[tuple[str, str], float] = {}
    last_season: dict[tuple[str, str], str] = {}
    last_div: dict[tuple[str, str], str] = {}
    last_date: dict[tuple[str, str], dt.date] = {}

    def _prepare_team(key: tuple[str, str], season: str, div_code: str) -> float:
        if key not in ratings:
            target = _target_for_div(div_code)
            ratings[key] = target
            last_season[key] = season
            last_div[key] = div_code
            return target
        if last_season[key] != season:
            prev_target = _target_for_div(last_div[key])
            ratings[key] = elo_mean_revert(
                ratings[key], target=prev_target, rho=season_reversion
            )
            last_season[key] = season
        last_div[key] = div_code
        return ratings[key]

    if warmup_matches_df is not None and warmup_matches_df.height > 0:
        min_target_date = matches_df["match_date"].min()
        max_warmup_date = warmup_matches_df["match_date"].max()
        if (
            min_target_date is not None
            and max_warmup_date is not None
            and max_warmup_date >= min_target_date
        ):
            raise ValueError(
                f"warmup_matches_df max date ({max_warmup_date}) must be strictly earlier "
                f"than matches_df min date ({min_target_date}) to prevent look-ahead leakage."
            )
        wu_sorted = _sort_key_cols(warmup_matches_df)
        wu_has_goals = "fthg" in wu_sorted.columns and "ftag" in wu_sorted.columns
        for row in wu_sorted.iter_rows(named=True):
            season = str(row["season"])
            div_code = str(row["div"])
            country = str(row["country"])
            m_date = row["match_date"]
            h_key = (country, str(row["home_team"]))
            a_key = (country, str(row["away_team"]))
            r_h = _prepare_team(h_key, season, div_code)
            r_a = _prepare_team(a_key, season, div_code)
            if wu_has_goals and row["fthg"] is not None and row["ftag"] is not None:
                new_h, new_a, _ = elo_expected_and_update(
                    r_h,
                    r_a,
                    int(row["fthg"]),
                    int(row["ftag"]),
                    home_adv=home_adv,
                    k_factor=k_factor,
                    draw_scale=draw_scale,
                    expected_mode=expected_mode,
                    gd_mode=gd_mode,
                )
                ratings[h_key] = new_h
                ratings[a_key] = new_a
                last_date[h_key] = m_date
                last_date[a_key] = m_date

    indexed = matches_df.with_row_index("_orig_row_id")
    sorted_df = _sort_key_cols(indexed)
    n_rows = sorted_df.height
    has_goals = "fthg" in sorted_df.columns and "ftag" in sorted_df.columns

    out_rows: list[dict[str, object]] = []
    history_rows: list[dict[str, object]] = []
    entity_keys: set[tuple[str, str, str]] = set()
    one_day = dt.timedelta(days=1)

    for row in sorted_df.iter_rows(named=True):
        season = str(row["season"])
        div_code = str(row["div"])
        country = str(row["country"])
        m_date: dt.date = row["match_date"]
        home_team = str(row["home_team"])
        away_team = str(row["away_team"])
        h_key = (country, home_team)
        a_key = (country, away_team)
        entity_keys.add((div_code, country, home_team))
        entity_keys.add((div_code, country, away_team))

        # Snapshot pre-match ratings and strictly-prior interval starts BEFORE update.
        r_h = _prepare_team(h_key, season, div_code)
        r_a = _prepare_team(a_key, season, div_code)
        prev_h = last_date.get(h_key)
        prev_a = last_date.get(a_key)
        h_from = prev_h if (prev_h is not None and prev_h < m_date) else (m_date - one_day)
        a_from = prev_a if (prev_a is not None and prev_a < m_date) else (m_date - one_day)

        spec = LEAGUE_COHORTS.get(div_code)
        elo_level = spec.level if spec is not None else None
        out_rows.append(
            {
                "_orig_row_id": int(row["_orig_row_id"]),
                "home_club_elo": home_team,
                "home_elo": float(r_h),
                "home_elo_from": h_from,
                "home_elo_to": m_date,
                "away_club_elo": away_team,
                "away_elo": float(r_a),
                "away_elo_from": a_from,
                "away_elo_to": m_date,
                "elo_source": elo_source,
            }
        )
        history_rows.append(
            {
                "club_elo_name": home_team,
                "country": country,
                "elo_level": elo_level,
                "elo_rank": None,
                "elo": float(r_h),
                "elo_from": h_from,
                "elo_to": m_date,
            }
        )
        history_rows.append(
            {
                "club_elo_name": away_team,
                "country": country,
                "elo_level": elo_level,
                "elo_rank": None,
                "elo": float(r_a),
                "elo_from": a_from,
                "elo_to": m_date,
            }
        )

        # Post-match update ONLY after snapshotting pre-match ratings.
        if has_goals and row["fthg"] is not None and row["ftag"] is not None:
            new_h, new_a, _ = elo_expected_and_update(
                r_h,
                r_a,
                int(row["fthg"]),
                int(row["ftag"]),
                home_adv=home_adv,
                k_factor=k_factor,
                draw_scale=draw_scale,
                expected_mode=expected_mode,
                gd_mode=gd_mode,
            )
            ratings[h_key] = new_h
            ratings[a_key] = new_a
            last_date[h_key] = m_date
            last_date[a_key] = m_date

    elo_cols_df = pl.DataFrame(out_rows).sort("_orig_row_id").drop("_orig_row_id")
    assert elo_cols_df.height == n_rows
    pit_matches_df = pl.concat([matches_df, elo_cols_df], how="horizontal")

    elo_history_df = (
        pl.DataFrame(history_rows, schema=CLUB_ELO_SCHEMA)
        .unique()
        .sort(["country", "club_elo_name", "elo_from", "elo_to"])
    )
    entity_map_rows = [
        {
            "div": div_code,
            "country": country,
            "fd_team": club,
            "club_elo_name": club,
            "match_method": elo_source,
            "matched": True,
        }
        for div_code, country, club in sorted(entity_keys)
    ]
    entity_map_df = pl.DataFrame(entity_map_rows, schema=ENTITY_MAP_SCHEMA)
    return pit_matches_df, elo_history_df, entity_map_df


def entity_resolution_audit(
    matches_df: pl.DataFrame,
    entity_map_df: pl.DataFrame,
) -> pl.DataFrame:
    """Audit Football-Data.co.uk -> Club Elo match rate per league and cohort."""
    query = """
        SELECT
            m.cohort,
            m.div,
            m.country,
            COUNT(*) AS n_matches,
            SUM(CASE WHEN COALESCE(em_h.matched, FALSE) THEN 1 ELSE 0 END) AS home_matched,
            SUM(CASE WHEN COALESCE(em_a.matched, FALSE) THEN 1 ELSE 0 END) AS away_matched,
            SUM(
                CASE
                    WHEN COALESCE(em_h.matched, FALSE) AND COALESCE(em_a.matched, FALSE)
                    THEN 1 ELSE 0
                END
            ) AS both_matched,
            ROUND(
                100.0 * SUM(
                    CASE
                        WHEN COALESCE(em_h.matched, FALSE) AND COALESCE(em_a.matched, FALSE)
                        THEN 1 ELSE 0
                    END
                ) / NULLIF(COUNT(*), 0),
                2
            ) AS match_rate_pct
        FROM matches m
        LEFT JOIN entity_map em_h
          ON m.country = em_h.country AND m.div = em_h.div AND m.home_team = em_h.fd_team
        LEFT JOIN entity_map em_a
          ON m.country = em_a.country AND m.div = em_a.div AND m.away_team = em_a.fd_team
        GROUP BY m.cohort, m.div, m.country
        ORDER BY m.cohort, m.div
    """
    return query_duckdb_polars({"matches": matches_df, "entity_map": entity_map_df}, query)


def join_club_elo_pit(
    matches_df: pl.DataFrame,
    elo_history_df: pl.DataFrame,
    entity_map_df: pl.DataFrame,
) -> pl.DataFrame:
    """Point-in-time DuckDB interval join attaching pre-match Club Elo ratings.

    Enforces strict ``eh.elo_from < m.match_date AND m.match_date <= eh.elo_to``
    with deterministic ``ORDER BY elo_from DESC NULLS LAST, elo_to DESC NULLS LAST``
    tie-breaking independently for home and away teams so post-match same-day ``D``
    or ``D+1`` Elo updates never leak into match date ``D``, while overlapping strictly
    pre-match intervals resolve to the freshest rating available before kick-off.
    """
    if matches_df.height == 0:
        return matches_df.with_columns(
            pl.lit(None, dtype=pl.Utf8).alias("home_club_elo"),
            pl.lit(None, dtype=pl.Float64).alias("home_elo"),
            pl.lit(None, dtype=pl.Date).alias("home_elo_from"),
            pl.lit(None, dtype=pl.Date).alias("home_elo_to"),
            pl.lit(None, dtype=pl.Utf8).alias("away_club_elo"),
            pl.lit(None, dtype=pl.Float64).alias("away_elo"),
            pl.lit(None, dtype=pl.Date).alias("away_elo_from"),
            pl.lit(None, dtype=pl.Date).alias("away_elo_to"),
            pl.lit("club_elo_api", dtype=pl.Utf8).alias("elo_source"),
        )

    indexed = matches_df.with_row_index("_row_id")
    query = """
        WITH home_pit AS (
            SELECT
                m._row_id,
                em.club_elo_name AS home_club_elo,
                eh.elo AS home_elo,
                eh.elo_from AS home_elo_from,
                eh.elo_to AS home_elo_to
            FROM matches m
            LEFT JOIN entity_map em
              ON m.country = em.country AND m.div = em.div AND m.home_team = em.fd_team
            LEFT JOIN elo_history eh
              ON em.club_elo_name = eh.club_elo_name
             AND m.country = eh.country
             AND eh.elo_from < m.match_date
             AND m.match_date <= eh.elo_to
            QUALIFY ROW_NUMBER() OVER (
                PARTITION BY m._row_id
                ORDER BY eh.elo_from DESC NULLS LAST, eh.elo_to DESC NULLS LAST
            ) = 1
        ),
        away_pit AS (
            SELECT
                m._row_id,
                em.club_elo_name AS away_club_elo,
                ea.elo AS away_elo,
                ea.elo_from AS away_elo_from,
                ea.elo_to AS away_elo_to
            FROM matches m
            LEFT JOIN entity_map em
              ON m.country = em.country AND m.div = em.div AND m.away_team = em.fd_team
            LEFT JOIN elo_history ea
              ON em.club_elo_name = ea.club_elo_name
             AND m.country = ea.country
             AND ea.elo_from < m.match_date
             AND m.match_date <= ea.elo_to
            QUALIFY ROW_NUMBER() OVER (
                PARTITION BY m._row_id
                ORDER BY ea.elo_from DESC NULLS LAST, ea.elo_to DESC NULLS LAST
            ) = 1
        )
        SELECT
            m.* EXCLUDE (_row_id),
            h.home_club_elo,
            h.home_elo,
            h.home_elo_from,
            h.home_elo_to,
            a.away_club_elo,
            a.away_elo,
            a.away_elo_from,
            a.away_elo_to,
            'club_elo_api' AS elo_source
        FROM matches m
        LEFT JOIN home_pit h ON m._row_id = h._row_id
        LEFT JOIN away_pit a ON m._row_id = a._row_id
        ORDER BY m._row_id ASC
    """
    return query_duckdb_polars(
        {"matches": indexed, "elo_history": elo_history_df, "entity_map": entity_map_df},
        query,
    )
