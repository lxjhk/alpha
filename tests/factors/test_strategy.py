import numpy as np
import pandas as pd
import pytest

from alpha.factors.strategy import FactorStrategy, evaluate_expr


def _panels(bars: dict):
    fields = ["open", "high", "low", "close", "volume"]
    return {f: pd.DataFrame({s: df[f] for s, df in bars.items()}) for f in fields}


def _sid(index):
    et = index.tz_convert("US/Eastern")
    return pd.Series(et.normalize().strftime("%Y-%m-%d"), index=index)


def test_evaluate_expr_simple_returns(small_universe):
    panels = _panels(small_universe)
    sid = _sid(small_universe["X"].index)
    out = evaluate_expr("returns(close, 1)", panels, sid)
    assert set(out.columns) == set(small_universe.keys())
    assert out.iloc[0].isna().all()  # first bar of session has no prior


def test_factor_strategy_clips_to_unit_interval(sample_universe):
    strat = FactorStrategy({"expr": "returns(close, 1) * 1000"})
    sig = strat.generate_signals(sample_universe)
    assert sig.max().max() <= 1.0
    assert sig.min().min() >= -1.0


def test_evaluate_expr_rejects_arbitrary_code(small_universe):
    panels = _panels(small_universe)
    sid = pd.Series("d", index=small_universe["X"].index)
    with pytest.raises(ValueError):
        evaluate_expr("__import__('os').system('echo hi')", panels, sid)


def test_evaluate_expr_rejects_unknown_name(small_universe):
    panels = _panels(small_universe)
    sid = pd.Series("d", index=small_universe["X"].index)
    with pytest.raises(ValueError):
        evaluate_expr("frobnicate(close, 5)", panels, sid)


def test_evaluate_expr_composed_ops(sample_universe):
    panels = _panels(sample_universe)
    sid = _sid(sample_universe["S00"].index)
    out = evaluate_expr("ts_zscore(-returns(close, 5), 60)", panels, sid)
    assert out.shape[1] == len(sample_universe)
    assert isinstance(out, pd.DataFrame)


def test_evaluate_expr_rejects_attribute_access(small_universe):
    """Attribute access (e.g. os.system) must be rejected."""
    panels = _panels(small_universe)
    sid = pd.Series("d", index=small_universe["X"].index)
    with pytest.raises(ValueError):
        evaluate_expr("close.mean()", panels, sid)


def test_evaluate_expr_rejects_import(small_universe):
    """__import__ name must be rejected."""
    panels = _panels(small_universe)
    sid = pd.Series("d", index=small_universe["X"].index)
    with pytest.raises(ValueError):
        evaluate_expr("__import__('os')", panels, sid)


def test_evaluate_expr_rejects_subscript(small_universe):
    """Subscript access must be rejected."""
    panels = _panels(small_universe)
    sid = pd.Series("d", index=small_universe["X"].index)
    with pytest.raises(ValueError):
        evaluate_expr("close[0]", panels, sid)
