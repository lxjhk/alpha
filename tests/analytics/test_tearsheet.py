import pandas as pd
import pytest

from alpha.analytics.tearsheet import build_tearsheet


def _equity() -> pd.Series:
    idx = pd.date_range("2024-01-02 09:30", periods=10, freq="1min", tz="UTC")
    return pd.Series([1.0 + 0.001 * i for i in range(10)], index=idx, name="nav")


def test_build_tearsheet_returns_list_of_components():
    comps = build_tearsheet(_equity(), {"sharpe_full": 1.3, "max_drawdown_full": -0.02})
    assert isinstance(comps, list)
    assert len(comps) >= 2  # at least metrics table + equity graph
    # components must expose the Dash `.to_plotly_json()` contract
    for c in comps:
        assert hasattr(c, "to_plotly_json")


def test_build_tearsheet_handles_no_trades():
    comps = build_tearsheet(_equity(), {"sharpe_full": 0.0}, trades_df=None)
    assert isinstance(comps, list) and len(comps) >= 2


def test_build_tearsheet_equity_and_drawdown_graphs_present():
    comps = build_tearsheet(_equity(), {"sharpe_full": 1.3, "max_drawdown_full": -0.02})
    # Find Graph components by id
    ids = [getattr(c, "id", None) for c in comps]
    assert "tearsheet-equity" in ids
    assert "tearsheet-underwater" in ids


def test_build_tearsheet_empty_equity_no_crash():
    empty = pd.Series([], dtype=float, name="nav")
    comps = build_tearsheet(empty, {})
    assert isinstance(comps, list)
    assert len(comps) >= 1  # returns sensible list, no exception


def test_build_tearsheet_trades_df_none_omits_trades_table():
    comps = build_tearsheet(_equity(), {}, trades_df=None)
    ids = [getattr(c, "id", None) for c in comps]
    assert "tearsheet-trades" not in ids


def test_build_tearsheet_trades_df_provided_includes_table():
    trades = pd.DataFrame({"symbol": ["AAPL", "GOOG"], "pnl": [100.0, -50.0]})
    comps = build_tearsheet(_equity(), {}, trades_df=trades)
    ids = [getattr(c, "id", None) for c in comps]
    assert "tearsheet-trades" in ids


def test_build_tearsheet_missing_metric_keys_no_crash():
    # metrics dict with no recognized keys — should not raise
    comps = build_tearsheet(_equity(), {"unknown_key": 42})
    assert isinstance(comps, list) and len(comps) >= 2
