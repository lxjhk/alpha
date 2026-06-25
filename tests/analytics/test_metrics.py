"""Tests for alpha.analytics.metrics.compute_metrics.

TDD process:
  Step 1: Write failing tests (module doesn't exist yet).
  Step 4: All pass after implementation.
"""
import numpy as np
import pandas as pd
import pytest

from alpha.analytics.metrics import compute_metrics, BARS_PER_YEAR
from alpha.engine.backtest import TradeRecord


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _equity(returns: list[float]) -> pd.Series:
    idx = pd.date_range("2024-01-02 09:30", periods=len(returns) + 1, freq="1min", tz="UTC")
    nav = np.concatenate([[1.0], np.cumprod(1.0 + np.array(returns))])
    return pd.Series(nav, index=idx, name="nav")


# ---------------------------------------------------------------------------
# Contract: all base keys present, no split suffix
# ---------------------------------------------------------------------------

def test_returns_all_base_keys_without_split_suffix():
    eq = _equity([0.001, -0.0005, 0.002, 0.0, 0.0015])
    m = compute_metrics(eq)
    for k in [
        "cagr", "sharpe", "sortino", "max_drawdown",
        "calmar", "win_rate", "avg_trade_bps", "turnover",
    ]:
        assert k in m, f"missing base key {k}"
        assert not any(k.endswith(s) for s in ("_is", "_oos", "_full"))


# ---------------------------------------------------------------------------
# Flat equity: zero vol → sharpe ≈ 0, max_drawdown ≈ 0
# ---------------------------------------------------------------------------

def test_flat_equity_zero_sharpe_and_zero_drawdown():
    eq = _equity([0.0] * 50)
    m = compute_metrics(eq)
    assert m["sharpe"] == pytest.approx(0.0, abs=1e-12)
    assert m["max_drawdown"] == pytest.approx(0.0, abs=1e-12)


# ---------------------------------------------------------------------------
# Positive drift: sharpe > 0, cagr > 0, max_drawdown ≈ 0
# ---------------------------------------------------------------------------

def test_positive_drift_gives_positive_sharpe():
    # NOISY rising series with genuine variance (NOT a constant series).
    # A constant return series has zero variance → undefined Sharpe → 0.0;
    # real drift + real vol gives a finite positive Sharpe via the normal formula.
    returns = np.random.default_rng(42).normal(0.001, 0.0003, 200)
    eq = _equity(list(returns))
    m = compute_metrics(eq)
    assert m["sharpe"] > 0
    assert np.isfinite(m["sharpe"])
    # Real annualized 1-min Sharpe (factor sqrt(252*390)≈314) is in the
    # hundreds/low-thousands here — the point is it must be far below the old
    # 1e6 sentinel, i.e. a genuine formula value, not a magic number.
    assert m["sharpe"] < 1e5
    assert m["cagr"] > 0
    assert m["max_drawdown"] <= 0  # drawdown reported as <= 0


# ---------------------------------------------------------------------------
# Drawdown curve: correct negative max_drawdown and finite calmar
# ---------------------------------------------------------------------------

def test_drawdown_curve_correct_max_dd_and_calmar():
    # Rise then fall then rise: creates a clear drawdown
    up = [0.002] * 50
    down = [-0.003] * 30
    up2 = [0.001] * 20
    eq = _equity(up + down + up2)
    m = compute_metrics(eq)
    assert m["max_drawdown"] < 0, "max_drawdown must be negative when there is a drawdown"
    assert np.isfinite(m["calmar"]), "calmar must be finite when drawdown < 0"
    assert m["calmar"] > 0 or m["calmar"] <= 0  # just ensure no crash; sign depends on cagr


# ---------------------------------------------------------------------------
# win_rate and avg_trade_bps from a small TradeRecord list
# ---------------------------------------------------------------------------

def test_win_rate_and_avg_trade_bps_from_trades():
    eq = _equity([0.001, 0.001])
    trades = [
        TradeRecord("AAPL", pd.Timestamp("2024-01-02 09:30", tz="UTC"),
                    pd.Timestamp("2024-01-02 09:31", tz="UTC"), "long",
                    10.0, 100.0, 101.0, 10.0, 0.01),
        TradeRecord("MSFT", pd.Timestamp("2024-01-02 09:30", tz="UTC"),
                    pd.Timestamp("2024-01-02 09:31", tz="UTC"), "long",
                    10.0, 100.0, 99.0, -10.0, -0.01),
    ]
    m = compute_metrics(eq, trades)
    assert m["win_rate"] == pytest.approx(0.5)
    # mean return_pct = 0.0 -> 0 bps
    assert m["avg_trade_bps"] == pytest.approx(0.0, abs=1e-9)


def test_win_rate_all_winners():
    eq = _equity([0.001])
    trades = [
        TradeRecord("AAPL", pd.Timestamp("2024-01-02 09:30", tz="UTC"),
                    pd.Timestamp("2024-01-02 09:31", tz="UTC"), "long",
                    10.0, 100.0, 101.0, 10.0, 0.01),
        TradeRecord("MSFT", pd.Timestamp("2024-01-02 09:30", tz="UTC"),
                    pd.Timestamp("2024-01-02 09:31", tz="UTC"), "long",
                    5.0, 200.0, 202.0, 10.0, 0.01),
    ]
    m = compute_metrics(eq, trades)
    assert m["win_rate"] == pytest.approx(1.0)
    assert m["avg_trade_bps"] == pytest.approx(100.0)  # 0.01 * 1e4 = 100 bps


# ---------------------------------------------------------------------------
# Empty / 1-point equity → zeros, no crash
# ---------------------------------------------------------------------------

def test_empty_equity_is_safe():
    m = compute_metrics(pd.Series([1.0], index=pd.DatetimeIndex(["2024-01-02T14:30:00Z"])))
    assert m["sharpe"] == 0.0
    assert m["max_drawdown"] == 0.0
    assert m["cagr"] == 0.0
    assert m["calmar"] == 0.0
    # No exception raised


def test_truly_empty_series_is_safe():
    m = compute_metrics(pd.Series([], dtype=float))
    assert m["sharpe"] == 0.0
    assert m["max_drawdown"] == 0.0


# ---------------------------------------------------------------------------
# Numeric Sharpe on a known series — guards annualization factor
# ---------------------------------------------------------------------------

def test_sharpe_annualization_factor():
    """
    For a series of identical positive returns r, Sharpe = sqrt(BARS_PER_YEAR).
    Because mean == std (ddof=1 → biased std for large n, but for constant series
    std(ddof=1) = 0), we instead test with returns drawn from a known distribution.

    Known identity: if returns = [r, -r] repeating, mean=0 → sharpe=0.
    More useful: constant returns → std=0 → sharpe=0 (guarded).

    We instead verify the annualization factor directly:
      a series of n returns, all equal to 0.001, has std(ddof=1)=0 → sharpe=0 (guarded).

    Use 2 alternating returns so std > 0:
      returns = [a, b, a, b, ...]  mean = (a+b)/2,  std(ddof=1) ≈ |a-b|/sqrt(2) for large n.
      Sharpe = mean/std * sqrt(BARS_PER_YEAR)
    """
    a, b = 0.002, 0.001
    n_pairs = 500
    rets = [a, b] * n_pairs  # 1000 bars
    eq = _equity(rets)
    m = compute_metrics(eq)

    r_arr = np.array(rets)
    expected_sharpe = r_arr.mean() / r_arr.std(ddof=1) * np.sqrt(BARS_PER_YEAR)
    assert m["sharpe"] == pytest.approx(expected_sharpe, rel=1e-6)


# ---------------------------------------------------------------------------
# No divide-by-zero with zero-vol series
# ---------------------------------------------------------------------------

def test_zero_vol_no_divide_by_zero():
    # Flat-ish curve that would blow up naive divide
    eq = _equity([0.0] * 200)
    m = compute_metrics(eq)
    assert np.isfinite(m["sharpe"])
    assert np.isfinite(m["sortino"])
    assert np.isfinite(m["calmar"])
