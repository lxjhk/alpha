"""Smoke tests for the Dash multi-page dashboard.

Verifies:
- create_app builds without error against a tmp ResultStore
- dash.page_registry has all 4 pages registered
- Each page's layout callable returns a Dash component tree without raising

No browser/HTTP server required.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

import dash


def _seed_fake_experiment(results_dir: Path, eid: str, sweep_id: str | None = None) -> None:
    """Write minimal artifacts for one experiment into results_dir/eid/."""
    d = results_dir / eid
    d.mkdir(parents=True, exist_ok=True)
    meta = {
        "id": eid,
        "name": f"test-{eid}",
        "status": "completed",
        "created_at": "2024-01-01T00:00:00",
        "started_at": "2024-01-01T00:00:01",
        "completed_at": "2024-01-01T00:00:02",
        "sweep_id": sweep_id,
        "search_id": None,
        "seed": 42,
        "code_version": "abc123",
        "data_hash": "deadbeef",
        "n_trials": 3,
        "error": None,
    }
    (d / "meta.json").write_text(json.dumps(meta))
    metrics = {
        "ic_mean_oos": 0.05,
        "ic_mean_is": 0.07,
        "ic_std_oos": 0.1,
        "ic_ir_oos": 0.5,
        "ic_ir_is": 0.7,
        "sharpe_oos": 1.2,
        "cagr_oos": 0.15,
        "max_drawdown_oos": -0.12,
        "deflated_sharpe": 0.9,
        "ic_mode_used": "cross_sectional",
    }
    (d / "metrics.json").write_text(json.dumps(metrics))
    # equity.parquet
    pd.DataFrame({
        "ts": pd.to_datetime(["2024-01-02T14:30:00Z", "2024-01-02T14:31:00Z"]),
        "nav": [1.0, 1.01],
    }).to_parquet(d / "equity.parquet", index=False)
    # ic_series.parquet
    pd.DataFrame({
        "ts": pd.to_datetime(["2024-01-02T14:30:00Z", "2024-01-02T14:31:00Z"]),
        "ic": [0.05, 0.06],
    }).to_parquet(d / "ic_series.parquet", index=False)
    # trades.parquet
    pd.DataFrame({
        "symbol": ["AAPL"],
        "entry_ts": pd.to_datetime(["2024-01-02T14:30:00Z"]),
        "exit_ts": pd.to_datetime(["2024-01-02T14:31:00Z"]),
        "pnl": [50.0],
        "side": ["long"],
    }).to_parquet(d / "trades.parquet", index=False)


@pytest.fixture(scope="module")
def tmp_results(tmp_path_factory):
    """Seed a tmp ResultStore with 2 fake experiments (one with a sweep_id)."""
    rdir = tmp_path_factory.mktemp("results")
    _seed_fake_experiment(rdir, "exp-aaa111", sweep_id="sweep-xyz")
    _seed_fake_experiment(rdir, "exp-bbb222", sweep_id="sweep-xyz")
    return rdir


@pytest.fixture(scope="module")
def app(tmp_results):
    """Build the Dash app once for the whole module."""
    # Clear any previously registered pages from prior test runs in same process
    dash.page_registry.clear()
    from alpha.dashboard.app import create_app
    return create_app(tmp_results)


def test_app_creates_without_error(app):
    """create_app returns a Dash instance."""
    assert isinstance(app, dash.Dash)


def test_four_pages_registered(app):
    """dash.page_registry must contain exactly the 4 expected pages.

    Dash stores path_template (for parameterised pages) and path separately.
    Collect both to check all 4 expected routes are registered.
    """
    registry = dash.page_registry
    all_paths = set()
    all_templates = set()
    for page in registry.values():
        if page.get("path_template"):
            all_templates.add(page["path_template"])
        if page.get("path"):
            all_paths.add(page["path"])

    assert "/" in all_paths, f"Browser page '/' missing; paths={all_paths}"
    assert "/signal/<eid>" in all_templates, f"Signal page template missing; templates={all_templates}"
    assert "/experiment/<eid>" in all_templates, f"Drilldown page template missing; templates={all_templates}"
    assert "/sweep/<sweep_id>" in all_templates, f"Sweep page template missing; templates={all_templates}"


def test_browser_layout_returns_component(app):
    """Browser page layout() returns a Dash component tree."""
    from alpha.dashboard.pages.browser import layout
    from dash.development.base_component import Component
    result = layout()
    assert isinstance(result, Component)


def test_signal_layout_returns_component_with_eid(app, tmp_results):
    """Signal page layout(eid=...) returns a Dash component tree for a known experiment."""
    from alpha.dashboard.pages.signal import layout
    from dash.development.base_component import Component
    result = layout(eid="exp-aaa111")
    assert isinstance(result, Component)


def test_signal_layout_no_eid(app):
    """Signal page layout() with no eid returns a fallback component."""
    from alpha.dashboard.pages.signal import layout
    from dash.development.base_component import Component
    result = layout()
    assert isinstance(result, Component)


def test_drilldown_layout_returns_component(app, tmp_results):
    """Drilldown page layout(eid=...) returns a Dash component tree."""
    from alpha.dashboard.pages.drilldown import layout
    from dash.development.base_component import Component
    result = layout(eid="exp-aaa111")
    assert isinstance(result, Component)


def test_drilldown_layout_no_eid(app):
    """Drilldown page layout() with no eid returns a fallback component."""
    from alpha.dashboard.pages.drilldown import layout
    from dash.development.base_component import Component
    result = layout()
    assert isinstance(result, Component)


def test_sweep_layout_returns_component(app, tmp_results):
    """Sweep page layout(sweep_id=...) returns a Dash component tree for a known sweep."""
    from alpha.dashboard.pages.sweep import layout
    from dash.development.base_component import Component
    result = layout(sweep_id="sweep-xyz")
    assert isinstance(result, Component)


def test_sweep_layout_no_sweep_id(app):
    """Sweep page layout() with no sweep_id returns a fallback component."""
    from alpha.dashboard.pages.sweep import layout
    from dash.development.base_component import Component
    result = layout()
    assert isinstance(result, Component)
