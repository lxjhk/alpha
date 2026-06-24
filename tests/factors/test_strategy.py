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


def test_evaluate_expr_rejects_neutralize(small_universe):
    """neutralize needs a `groups` Series an expr can't supply: it must be
    rejected as an unknown name (ValueError), not raise TypeError at call time."""
    panels = _panels(small_universe)
    sid = pd.Series("d", index=small_universe["X"].index)
    with pytest.raises(ValueError):
        evaluate_expr("neutralize(close)", panels, sid)


def test_evaluate_expr_rejects_bool_literal(small_universe):
    """bool subclasses int; a bool literal must raise rather than act as 1/0."""
    panels = _panels(small_universe)
    sid = pd.Series("d", index=small_universe["X"].index)
    with pytest.raises(ValueError):
        evaluate_expr("ts_mean(close, True)", panels, sid)


def _vwap_panel(bars: dict):
    """Build a session-anchored vwap panel (per-symbol session_id), as
    FactorStrategy does internally."""
    from alpha.factors import ops

    cols = {}
    for s, df in bars.items():
        et = df.index.tz_convert("US/Eastern")
        sid_s = pd.Series(et.normalize().strftime("%Y-%m-%d"), index=df.index)
        cols[s] = ops.vwap(df, session_id=sid_s)
    return pd.DataFrame(cols)


def test_factor_strategy_vwap_panel(sample_universe):
    """An expression using `vwap` resolves and produces a clipped panel; the
    vwap panel is session-anchored (resets cumulation at each session start)."""
    strat = FactorStrategy({"expr": "close / vwap - 1"})
    sig = strat.generate_signals(sample_universe)
    assert sig.shape[1] == len(sample_universe)
    assert sig.max().max() <= 1.0
    assert sig.min().min() >= -1.0

    # vwap is session-anchored: at the first bar of each session the cumulative
    # vwap equals that bar's own typical price (H+L+C)/3.
    sym = "S00"
    df = sample_universe[sym]
    et = df.index.tz_convert("US/Eastern")
    sid = pd.Series(et.normalize().strftime("%Y-%m-%d"), index=df.index)
    vw = _vwap_panel(sample_universe)[sym]
    typical = (df["high"] + df["low"] + df["close"]) / 3.0
    first_idx = sid.groupby(sid.values, sort=False).head(1).index
    for ts in first_idx:
        assert vw.loc[ts] == pytest.approx(typical.loc[ts])
