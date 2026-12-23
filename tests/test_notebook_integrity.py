"""Integrity and standalone-parity tests for notebooks/phase0_kill_test.ipynb."""

from __future__ import annotations

import ast
import json
import math
import re
from pathlib import Path

import pytest

from t60_lab import quant as pkg_quant

REPO_ROOT = Path(__file__).resolve().parent.parent
NOTEBOOK_PATH = REPO_ROOT / "notebooks" / "phase0_kill_test.ipynb"
COLAB_BADGE_URL = (
    "https://colab.research.google.com/github/"
    "opatesttest100976-lang/t60-lab/blob/main/notebooks/phase0_kill_test.ipynb"
)


def _load_notebook() -> dict[str, object]:
    assert NOTEBOOK_PATH.is_file(), f"Missing notebook at {NOTEBOOK_PATH}"
    return json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))


def _cell_source(cell: dict[str, object]) -> str:
    src = cell.get("source", [])
    if isinstance(src, list):
        return "".join(str(part) for part in src)
    return str(src)


def _strip_notebook_magics(source: str) -> str:
    """Replace leading IPython `!pip ...` shell magics with `pass` for AST parsing."""
    cleaned: list[str] = []
    for line in source.splitlines():
        match = re.match(r"^(\s*)!pip\b.*$", line)
        if match:
            cleaned.append(f"{match.group(1)}pass  # stripped Colab pip magic")
        else:
            cleaned.append(line)
    return "\n".join(cleaned)


def test_notebook_schema_and_metadata() -> None:
    nb = _load_notebook()
    assert nb["nbformat"] == 4
    assert nb["nbformat_minor"] == 5
    assert isinstance(nb["metadata"], dict)
    cells = nb["cells"]
    assert isinstance(cells, list) and len(cells) >= 10

    seen_ids: set[str] = set()
    for cell in cells:
        assert isinstance(cell, dict)
        cell_id = cell.get("id")
        assert isinstance(cell_id, str) and cell_id
        assert cell_id not in seen_ids, f"Duplicate cell id: {cell_id}"
        seen_ids.add(cell_id)
        assert cell.get("cell_type") in {"markdown", "code"}
        assert isinstance(cell.get("metadata"), dict)
        assert isinstance(cell.get("source"), list)
        if cell["cell_type"] == "code":
            assert "execution_count" in cell
            assert isinstance(cell.get("outputs"), list)


def test_notebook_colab_badge_and_bootstrap_controls() -> None:
    nb = _load_notebook()
    cells = nb["cells"]
    assert isinstance(cells, list)

    header = _cell_source(cells[0])
    assert COLAB_BADGE_URL in header
    assert "Open In Colab" in header

    bootstrap = _cell_source(cells[1])
    assert "!pip install -q polars duckdb httpx matplotlib" in bootstrap
    assert "USE_GOOGLE_DRIVE = True" in bootstrap
    assert "USE_EXTERNAL_CLUB_ELO = False" in bootstrap
    assert "/content/drive/MyDrive/t60-lab/data" in bootstrap
    assert "HAS_LOCAL_PACKAGE" in bootstrap
    assert bootstrap.count("compute_pit_elo") >= 2
    assert bootstrap.count("compute_pit_dc_shots_probs") >= 2
    assert bootstrap.count("run_strategy_lab") >= 2
    assert bootstrap.count("c2_draw_league_diagnostic") >= 2
    assert bootstrap.count("shot_stats_coverage_audit") >= 2
    assert bootstrap.count("format_report_table") >= 2
    assert bootstrap.count("settle_asian_handicap_profit") >= 2


def test_all_code_cells_parse_cleanly() -> None:
    nb = _load_notebook()
    cells = nb["cells"]
    assert isinstance(cells, list)

    code_cells = [c for c in cells if c.get("cell_type") == "code"]
    assert len(code_cells) >= 8
    for cell in code_cells:
        sanitized = _strip_notebook_magics(_cell_source(cell))
        try:
            ast.parse(sanitized, filename=f"{NOTEBOOK_PATH.name}:{cell.get('id')}")
        except SyntaxError as exc:
            pytest.fail(f"SyntaxError in cell {cell.get('id')}: {exc}")


def test_standalone_quant_fallback_parity() -> None:
    nb = _load_notebook()
    cells = {c["id"]: c for c in nb["cells"]}
    quant_src = _cell_source(cells["fallback-quant"])

    ns: dict[str, object] = {"HAS_LOCAL_PACKAGE": False}
    exec(compile(quant_src, "fallback-quant", "exec"), ns)

    sample_markets = [
        [1.85, 3.60, 4.50],
        [1.12, 9.50, 23.00],
        [1.91, 1.91],
        [2.00, 2.00],  # fair market (S == 1.0)
        [2.10, 2.10],  # arbitrage/underround (S < 1.0)
        [1.04, 15.0, 50.0],  # extreme longshot
    ]

    for odds in sample_markets:
        assert math.isclose(
            ns["overround"](odds), pkg_quant.overround(odds), rel_tol=1e-12, abs_tol=1e-12
        )
        for a, b in zip(
            ns["devig_multiplicative"](odds),
            pkg_quant.devig_multiplicative(odds),
            strict=True,
        ):
            assert math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-12)

        p_nb, k_nb = ns["devig_power"](odds)
        p_pkg, k_pkg = pkg_quant.devig_power(odds)
        assert math.isclose(k_nb, k_pkg, rel_tol=1e-12, abs_tol=1e-12)
        for a, b in zip(p_nb, p_pkg, strict=True):
            assert math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-12)

        ps_nb, z_nb = ns["devig_shin"](odds)
        ps_pkg, z_pkg = pkg_quant.devig_shin(odds)
        assert math.isclose(z_nb, z_pkg, rel_tol=1e-12, abs_tol=1e-12)
        for a, b in zip(ps_nb, ps_pkg, strict=True):
            assert math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-12)

        for a, b in zip(
            ns["devig_consensus_worst_case"](odds),
            pkg_quant.devig_consensus_worst_case(odds),
            strict=True,
        ):
            assert math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-12)

    assert math.isclose(
        ns["closing_line_value"](2.20, 0.48),
        pkg_quant.closing_line_value(2.20, 0.48),
        rel_tol=1e-12,
        abs_tol=1e-12,
    )
    assert math.isclose(
        ns["fractional_kelly_stake"](0.55, 2.10, fraction=0.20, max_nav_cap=0.02),
        pkg_quant.fractional_kelly_stake(0.55, 2.10, fraction=0.20, max_nav_cap=0.02),
        rel_tol=1e-12,
        abs_tol=1e-12,
    )
    probs_matrix = [[0.6, 0.25, 0.15], [0.2, 0.3, 0.5]]
    actuals = [0, 2]
    assert math.isclose(
        ns["multiclass_brier_score"](probs_matrix, actuals),
        pkg_quant.multiclass_brier_score(probs_matrix, actuals),
        rel_tol=1e-12,
        abs_tol=1e-12,
    )
    assert math.isclose(
        ns["multiclass_log_loss"](probs_matrix, actuals),
        pkg_quant.multiclass_log_loss(probs_matrix, actuals),
        rel_tol=1e-12,
        abs_tol=1e-12,
    )
    for a, b in zip(
        ns["elo_1x2_probs"](1820.0, 1690.0),
        pkg_quant.elo_1x2_probs(1820.0, 1690.0),
        strict=True,
    ):
        assert math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-12)

    assert math.isclose(
        ns["settle_asian_handicap_profit"]("H", -0.25, 1, 1, 1.90),
        pkg_quant.settle_asian_handicap_profit("H", -0.25, 1, 1, 1.90),
        rel_tol=1e-12,
        abs_tol=1e-12,
    )
    assert math.isclose(
        ns["kelly_quarter_line_exact"](0.44, 0.26, 0.30, 2.10, "half_loss"),
        pkg_quant.kelly_quarter_line_exact(0.44, 0.26, 0.30, 2.10, "half_loss"),
        rel_tol=1e-12,
        abs_tol=1e-12,
    )
    assert math.isclose(
        ns["baker_mchale_kelly_stake"](0.55, 2.00, 0.05, max_nav_cap=0.10),
        pkg_quant.baker_mchale_kelly_stake(0.55, 2.00, 0.05, max_nav_cap=0.10),
        rel_tol=1e-12,
        abs_tol=1e-12,
    )


def test_standalone_fallback_executes_without_t60_lab_package() -> None:
    nb = _load_notebook()
    cells = {c["id"]: c for c in nb["cells"]}

    ns: dict[str, object] = {"HAS_LOCAL_PACKAGE": False}
    for cell_id in (
        "fallback-quant",
        "fallback-datasets",
        "fallback-models",
        "fallback-kill-test",
        "fallback-strategies",
    ):
        exec(compile(_cell_source(cells[cell_id]), cell_id, "exec"), ns)

    assert len(ns["DEFAULT_SEASONS"]) == 5
    assert len(ns["LEAGUE_COHORTS"]) == 10
    for expected in (
        "load_football_data_cohort",
        "load_club_elo_for_matches",
        "compute_pit_elo",
        "compute_pit_dc_shots_probs",
        "join_club_elo_pit",
        "enrich_with_devigged_probs",
        "league_vig_summary",
        "line_movement_summary",
        "phantom_longshot_audit",
        "naive_favorite_kill_test",
        "calibration_benchmark",
        "rank_target_leagues",
        "format_report_table",
        "REPORT_COLUMN_LABELS",
        "run_strategy_lab",
        "odds_band_diagnostic",
        "c2_draw_league_diagnostic",
        "shot_stats_coverage_audit",
        "dixon_coles_score_matrix",
        "score_matrix_1x2_probs",
        "score_matrix_ah_ev",
        "score_matrix_ou_ev",
        "score_matrix_ou_probs",
        "settle_asian_handicap_profit",
        "settle_totals_profit",
        "kelly_whole_line_push",
        "kelly_quarter_line_exact",
        "baker_mchale_kelly_stake",
        "elo_expected_and_update",
        "elo_mean_revert",
    ):
        assert callable(ns[expected]) or isinstance(ns[expected], dict), (
            f"Missing {expected} in standalone fallback"
        )


def test_standalone_notebook_end_to_end_blocked_import(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Execute notebook code cells in a temp dir with t60_lab blocked and offline synthetic data."""
    import datetime as dt
    import json as _json
    import sys

    import matplotlib
    import matplotlib.pyplot as plt
    import polars as pl

    matplotlib.use("Agg")
    monkeypatch.setattr(plt, "show", lambda *args, **kwargs: None)
    monkeypatch.chdir(tmp_path)
    # Hard-block importing t60_lab to truly simulate standalone Google Colab execution
    monkeypatch.setitem(sys.modules, "t60_lab", None)

    nb = _load_notebook()
    cells = {c["id"]: c for c in nb["cells"]}

    ns: dict[str, object] = {
        "HAS_LOCAL_PACKAGE": False,
        "IN_COLAB": False,
        "USE_GOOGLE_DRIVE": True,
        "USE_EXTERNAL_CLUB_ELO": False,
        "USE_SYNTHETIC_IF_OFFLINE": True,
        "REFRESH_DOWNLOADS": False,
        "SEASONS": ("2223", "2324", "2425"),
        "DIVISIONS": ("E0", "E1"),
        "DATA_DIR": tmp_path / "data",
        "RAW_DIR": tmp_path / "data" / "raw",
        "PROCESSED_DIR": tmp_path / "data" / "processed",
        "dt": dt,
        "json": _json,
        "plt": plt,
        "pl": pl,
        "Path": Path,
    }
    (tmp_path / "data" / "raw").mkdir(parents=True, exist_ok=True)
    (tmp_path / "data" / "processed").mkdir(parents=True, exist_ok=True)

    for cell_id in (
        "fallback-quant",
        "fallback-datasets",
        "fallback-models",
        "fallback-kill-test",
        "fallback-strategies",
    ):
        exec(compile(_cell_source(cells[cell_id]), cell_id, "exec"), ns)

    # Stub network download so test runs fast & deterministically offline
    ns["load_football_data_cohort"] = lambda **kwargs: (
        pl.DataFrame(),
        pl.DataFrame({"season": [], "div": []}),
    )

    for cell_id in (
        "sec1-ingest",
        "sec2-elo-pit",
        "sec3-vig-move",
        "sec4-longshot-fav",
        "sec5-tables",
        "sec5-dashboard",
        "sec5b-strategy-lab",
        "sec6-export-json",
    ):
        exec(compile(_cell_source(cells[cell_id]), cell_id, "exec"), ns)

    assert ns["ELO_SOURCE"] == "built_in_pit_elo"
    assert ns["overall_match_rate"] == pytest.approx(100.0)
    assert (tmp_path / "data" / "processed" / "strategy_scorecard.parquet").is_file()
    assert (tmp_path / "data" / "processed" / "odds_band_diagnostic.parquet").is_file()
    assert (tmp_path / "data" / "processed" / "shot_stats_coverage.parquet").is_file()
    assert (tmp_path / "data" / "processed" / "c2_draw_by_league.parquet").is_file()
    report_path = tmp_path / "data" / "processed" / "phase0_run_report.json"
    assert report_path.is_file()
    report = _json.loads(report_path.read_text(encoding="utf-8"))
    assert report["elo_source"] == "built_in_pit_elo"
    assert report["use_google_drive"] is True
    assert report["entity_resolution_overall_pct"] == pytest.approx(100.0)
    assert "report_column_labels" in report
    assert "strategy_scorecard" in report["tables"]
    assert "shot_stats_coverage" in report["tables"]
    assert "c2_draw_by_league" in report["tables"]
    assert "canonical_rows" in report["tables"]["strategy_scorecard"]
    assert "descriptive_rows" in report["tables"]["strategy_scorecard"]
    strat_ids = {
        r["strategy_id"] for r in report["tables"]["strategy_scorecard"]["canonical_rows"]
    }
    assert {
        "B1a_outlier_fav_lt_2_0",
        "B1b_outlier_mid_lt_3_0",
        "B1c_outlier_ah_max",
        "B1d_outlier_ou25_max",
        "B2a_soft_lag_b365_lt_3_0",
        "D2_dc_shots_1x2",
        "D3_dc_shots_ah",
        "D4_dc_shots_ou25",
        "E5_hybrid_dc_price_shop",
    } <= strat_ids
    ah_rows = [
        r
        for r in report["tables"]["strategy_scorecard"]["canonical_rows"]
        if r["strategy_id"] == "A3_ah_favorite" and r["split"] == "ALL"
    ]
    assert len(ah_rows) == 1 and ah_rows[0]["n_bets"] > 0


def test_no_hardcoded_posix_temp_paths_in_notebook() -> None:
    raw = NOTEBOOK_PATH.read_text(encoding="utf-8")
    assert '"/tmp' not in raw
    assert "'/tmp" not in raw


def test_inline_fallback_exact_verbatim_parity_with_src() -> None:
    nb = _load_notebook()
    cells = {c["id"]: c for c in nb["cells"]}
    pairs = (
        ("fallback-quant", REPO_ROOT / "src" / "t60_lab" / "quant.py"),
        ("fallback-datasets", REPO_ROOT / "src" / "t60_lab" / "datasets.py"),
        ("fallback-models", REPO_ROOT / "src" / "t60_lab" / "models.py"),
        ("fallback-kill-test", REPO_ROOT / "src" / "t60_lab" / "kill_test.py"),
        ("fallback-strategies", REPO_ROOT / "src" / "t60_lab" / "strategies.py"),
    )
    for cell_id, src_path in pairs:
        src = src_path.read_text(encoding="utf-8")
        tree = ast.parse(src)
        drop_indices: set[int] = set()
        for node in tree.body:
            if isinstance(node, ast.ImportFrom) and (
                node.module == "__future__"
                or (node.module is not None and node.module.startswith("t60_lab"))
            ):
                assert node.end_lineno is not None
                drop_indices.update(range(node.lineno - 1, node.end_lineno))
        expected_body = [
            line for idx, line in enumerate(src.splitlines()) if idx not in drop_indices
        ]
        nb_lines = _cell_source(cells[cell_id]).splitlines()
        assert nb_lines[1] == "if not HAS_LOCAL_PACKAGE:"
        nb_body = [line[4:] if line.startswith("    ") else line for line in nb_lines[2:-1]]
        assert nb_body == expected_body, f"{cell_id} drifted from {src_path.name}"


def test_sec2_guards_and_sec6_strict_json_allow_nan_false(tmp_path: Path) -> None:
    import datetime as dt

    import polars as pl

    nb = _load_notebook()
    cells = {c["id"]: c for c in nb["cells"]}

    sec2_src = _cell_source(cells["sec2-elo-pit"])
    assert 'pl.col("home_elo_from").is_null()' in sec2_src
    assert 'pl.col("home_elo_to").is_null()' in sec2_src
    assert 'pl.col("away_elo_from").is_null()' in sec2_src
    assert 'pl.col("away_elo_to").is_null()' in sec2_src
    assert "if pit_matches_df.height > 0:" in sec2_src

    sec3_src = _cell_source(cells["sec3-vig-move"])
    assert "equal-weight" in sec3_src
    assert "move_to_vig_ratio" in sec3_src

    sec5_src = _cell_source(cells["sec5-dashboard"])
    assert "heuristic" in sec5_src
    assert "(pp)" in sec5_src

    # Execute sec2-elo-pit Check #1 against non-empty frames missing each bound column
    check1_block = sec2_src[
        sec2_src.index("interval_violations = ") : sec2_src.index("if pit_matches_df.height > 0:")
    ]
    for bad_col in ("home_elo_from", "home_elo_to", "away_elo_from", "away_elo_to"):
        bad_df = pl.DataFrame(
            {
                "match_date": [dt.date(2024, 8, 17)],
                "home_elo": [1500.0],
                "home_elo_from": [dt.date(2024, 8, 16)],
                "home_elo_to": [dt.date(2024, 8, 17)],
                "away_elo": [1500.0],
                "away_elo_from": [dt.date(2024, 8, 16)],
                "away_elo_to": [dt.date(2024, 8, 17)],
            }
        ).with_columns(pl.lit(None, dtype=pl.Date).alias(bad_col))
        with pytest.raises(AssertionError, match="Look-ahead violation"):
            exec(compile(check1_block, "sec2-check1", "exec"), {"pit_matches_df": bad_df, "pl": pl})

    # Execute full sec2-elo-pit cell on a 0-row DataFrame (verifies Check #2 empty-frame guard)
    from t60_lab.datasets import (
        FOOTBALL_DATA_SCHEMA,
        compute_pit_elo,
        entity_resolution_audit,
        join_club_elo_pit,
        load_club_elo_for_matches,
        save_parquet,
    )
    from t60_lab.kill_test import format_report_table

    empty_sec2_ns: dict[str, object] = {
        "USE_EXTERNAL_CLUB_ELO": False,
        "USING_SYNTHETIC_DEMO": False,
        "matches_df": pl.DataFrame(schema=FOOTBALL_DATA_SCHEMA),
        "RAW_DIR": tmp_path / "raw",
        "PROCESSED_DIR": tmp_path / "processed",
        "SEASONS": ("2425",),
        "REFRESH_DOWNLOADS": False,
        "compute_pit_elo": compute_pit_elo,
        "entity_resolution_audit": entity_resolution_audit,
        "format_report_table": format_report_table,
        "save_parquet": save_parquet,
        "join_club_elo_pit": join_club_elo_pit,
        "load_club_elo_for_matches": load_club_elo_for_matches,
        "pl": pl,
        "dt": dt,
    }
    exec(compile(sec2_src, "sec2-elo-pit-empty", "exec"), empty_sec2_ns)
    assert empty_sec2_ns["overall_match_rate"] == 0.0

    sec6_src = _cell_source(cells["sec6-export-json"])
    assert "allow_nan=False" in sec6_src

    # Execute sec6-export-json with NaN, Inf, and -Inf values injected into a table and scalar
    df_with_nonfinite = pl.DataFrame(
        {"metric": ["nan_row", "inf_row", "ok_row"], "val": [float("nan"), float("inf"), 1.25]}
    )
    empty_df = pl.DataFrame({"a": []})
    ns: dict[str, object] = {
        "pl": pl,
        "dt": dt,
        "json": json,
        "PROCESSED_DIR": tmp_path,
        "ELO_SOURCE": "built_in_pit_elo",
        "USE_GOOGLE_DRIVE": False,
        "USE_EXTERNAL_CLUB_ELO": False,
        "USING_SYNTHETIC_DEMO": True,
        "SEASONS": ("2425",),
        "DIVISIONS": ("E0",),
        "matches_df": df_with_nonfinite,
        "overall_match_rate": float("nan"),
        "REPORT_COLUMN_LABELS": {"metric": "Metric", "val": "Value"},
        "format_report_table": lambda d: d,
        "completeness_by_league": df_with_nonfinite,
        "er_audit_df": empty_df,
        "vig_df": empty_df,
        "movement_df": empty_df,
        "cohort_compare_df": empty_df,
        "longshot_df": empty_df,
        "fav_kill_df": empty_df,
        "calibration_df": empty_df,
        "ranking_df": empty_df,
        "strategy_scorecard_df": empty_df,
        "odds_bands_df": empty_df,
        "shot_coverage_df": empty_df,
        "c2_draw_by_league_df": empty_df,
    }
    exec(compile(sec6_src, "sec6-export-json", "exec"), ns)
    raw_json = (tmp_path / "phase0_run_report.json").read_text(encoding="utf-8")
    parsed = json.loads(raw_json, parse_constant=lambda c: pytest.fail(f"Found {c} in JSON"))
    assert parsed["entity_resolution_overall_pct"] is None
    rows = parsed["tables"]["completeness_by_league"]["canonical_rows"]
    assert rows[0]["val"] is None
    assert rows[1]["val"] is None
    assert rows[2]["val"] == 1.25
    assert ns["_sanitize_json_value"]((float("-inf"), {"x": float("nan")})) == [None, {"x": None}]
