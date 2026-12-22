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
    assert "USE_GOOGLE_DRIVE = False" in bootstrap
    assert "/content/drive/MyDrive/t60-lab/data" in bootstrap
    assert "HAS_LOCAL_PACKAGE" in bootstrap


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


def test_standalone_fallback_executes_without_t60_lab_package() -> None:
    nb = _load_notebook()
    cells = {c["id"]: c for c in nb["cells"]}

    ns: dict[str, object] = {"HAS_LOCAL_PACKAGE": False}
    for cell_id in ("fallback-quant", "fallback-datasets", "fallback-kill-test"):
        exec(compile(_cell_source(cells[cell_id]), cell_id, "exec"), ns)

    assert len(ns["DEFAULT_SEASONS"]) == 5
    assert len(ns["LEAGUE_COHORTS"]) == 10
    for expected in (
        "load_football_data_cohort",
        "load_club_elo_for_matches",
        "join_club_elo_pit",
        "enrich_with_devigged_probs",
        "league_vig_summary",
        "line_movement_summary",
        "phantom_longshot_audit",
        "naive_favorite_kill_test",
        "calibration_benchmark",
        "rank_target_leagues",
    ):
        assert callable(ns[expected]), f"Missing callable {expected} in standalone fallback"


def test_no_hardcoded_posix_temp_paths_in_notebook() -> None:
    raw = NOTEBOOK_PATH.read_text(encoding="utf-8")
    assert '"/tmp' not in raw
    assert "'/tmp" not in raw
