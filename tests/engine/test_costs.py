"""Tests for alpha.engine.costs — turnover_cost function."""
import numpy as np
import pandas as pd

from alpha.engine.costs import turnover_cost


def test_turnover_cost_zero_when_no_change():
    idx = pd.date_range("2024-01-02 14:30", periods=3, freq="1min", tz="UTC")
    w = pd.DataFrame({"A": [0.5, 0.5, 0.5], "B": [0.5, 0.5, 0.5]}, index=idx)
    c = turnover_cost(w, commission_bps=1.0, slippage_bps=1.0)
    assert c.iloc[1] == 0.0 and c.iloc[2] == 0.0  # unchanged bars cost ~0


def test_turnover_cost_scales_with_bps():
    idx = pd.date_range("2024-01-02 14:30", periods=2, freq="1min", tz="UTC")
    w = pd.DataFrame({"A": [0.0, 1.0]}, index=idx)
    low = turnover_cost(w, 1.0, 0.0)
    high = turnover_cost(w, 2.0, 0.0)
    assert high.iloc[1] > low.iloc[1]


def test_turnover_cost_first_bar_is_full_position():
    """First bar goes from 0 (no prior position) to the initial weight — full cost."""
    idx = pd.date_range("2024-01-02 14:30", periods=2, freq="1min", tz="UTC")
    w = pd.DataFrame({"A": [0.5, 0.5]}, index=idx)
    c = turnover_cost(w, commission_bps=1.0, slippage_bps=1.0)
    # turnover at t=0 is |0.5 - 0| = 0.5; rate = 2/1e4 = 0.0002 → 0.0001
    np.testing.assert_allclose(c.iloc[0], 0.5 * 2.0 / 1e4, rtol=1e-9)


def test_turnover_cost_correct_value():
    """Explicit numerical check: 100% rotation costs commission+slippage."""
    idx = pd.date_range("2024-01-02 14:30", periods=2, freq="1min", tz="UTC")
    # Full flip A: 0 → 1 ; turn = 1.0 ; rate = 5/1e4
    w = pd.DataFrame({"A": [0.0, 1.0]}, index=idx)
    c = turnover_cost(w, commission_bps=3.0, slippage_bps=2.0)
    np.testing.assert_allclose(c.iloc[1], 1.0 * 5.0 / 1e4, rtol=1e-9)
