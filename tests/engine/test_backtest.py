"""Tests for alpha.engine.backtest — BacktestEngine, reference_run, semantics."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from alpha.engine.backtest import BacktestEngine, reference_run, BacktestResult
from tests.conftest import make_bars


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _two_symbol_setup(n_bars: int = 30):
    bars = {s: make_bars(s, n_bars=n_bars, seed=i) for i, s in enumerate(["A", "B"])}
    idx = bars["A"].index
    sig = pd.DataFrame(
        {"A": np.linspace(-1, 1, len(idx)), "B": np.linspace(1, -1, len(idx))},
        index=idx,
    )
    return sig, bars


def _three_symbol_setup(n_bars: int = 50):
    syms = ["A", "B", "C"]
    bars = {s: make_bars(s, n_bars=n_bars, seed=i) for i, s in enumerate(syms)}
    idx = bars["A"].index
    rng = np.random.default_rng(42)
    sig = pd.DataFrame(
        rng.uniform(-1, 1, size=(len(idx), len(syms))),
        index=idx,
        columns=syms,
    )
    return sig, bars


# ---------------------------------------------------------------------------
# Basic structural tests
# ---------------------------------------------------------------------------

def test_run_returns_backtest_result():
    sig, bars = _two_symbol_setup()
    res = BacktestEngine(initial_capital=1_000_000).run(sig, bars)
    assert isinstance(res, BacktestResult)


def test_equity_curve_starts_at_initial_capital():
    """First equity value must equal initial_capital (no return on bar 0 due to lag)."""
    sig, bars = _two_symbol_setup()
    res = BacktestEngine(initial_capital=1_000_000).run(sig, bars)
    assert res.equity_curve.iloc[0] == 1_000_000


def test_turnover_nonnegative():
    sig, bars = _two_symbol_setup()
    res = BacktestEngine().run(sig, bars)
    assert (res.turnover >= 0).all()


def test_weights_shape():
    sig, bars = _two_symbol_setup()
    res = BacktestEngine().run(sig, bars)
    assert res.weights.shape == sig.shape


# ---------------------------------------------------------------------------
# Position sizing tests
# ---------------------------------------------------------------------------

def test_equal_weight_gross_about_one():
    sig, bars = _two_symbol_setup(n_bars=50)
    res = BacktestEngine(position_sizing="equal_weight").run(sig, bars)
    gross = res.weights.abs().sum(axis=1)
    active = gross[gross > 0]
    np.testing.assert_allclose(active.values, 1.0, atol=1e-9)


def test_signal_proportional_gross_about_one():
    """signal_proportional gross weight ≈ 1 when any signal is non-zero."""
    sig, bars = _three_symbol_setup()
    res = BacktestEngine(position_sizing="signal_proportional").run(sig, bars)
    gross = res.weights.abs().sum(axis=1)
    active = gross[gross > 0]
    np.testing.assert_allclose(active.values, 1.0, atol=1e-9)


# ---------------------------------------------------------------------------
# Execution lag (no look-ahead) tests
# ---------------------------------------------------------------------------

def test_execution_lag_first_bar_pct_change_is_nan_or_zero():
    """First equity bar must have no return (lag means first realized return is bar 1)."""
    sig, bars = _two_symbol_setup()
    res = BacktestEngine().run(sig, bars)
    rets = res.equity_curve.pct_change()
    assert rets.iloc[0] == 0.0 or np.isnan(rets.iloc[0])


def test_no_look_ahead_perturbing_future_bar_does_not_change_past_pnl():
    """Perturbing a future bar's close price must NOT change PnL attributed at the
    current bar — this proves the one-bar execution lag (W.shift(1)).
    """
    sig, bars = _two_symbol_setup(n_bars=30)

    # Baseline run
    res_base = BacktestEngine(commission_bps=0.0, slippage_bps=0.0).run(sig, bars)

    # Perturb the LAST bar's close price drastically (10x) for both symbols
    bars_perturbed = {
        s: df.copy() for s, df in bars.items()
    }
    for s in bars_perturbed:
        bars_perturbed[s].iloc[-1, bars_perturbed[s].columns.get_loc("close")] *= 10.0

    res_perturbed = BacktestEngine(commission_bps=0.0, slippage_bps=0.0).run(sig, bars_perturbed)

    # All bars EXCEPT the last should be identical (the last bar's asset return changes
    # but it only affects portfolio return AT bar [-1], which uses W.shift(1) from bar [-2])
    np.testing.assert_allclose(
        res_base.equity_curve.iloc[:-1].values,
        res_perturbed.equity_curve.iloc[:-1].values,
        rtol=1e-9,
        err_msg="Perturbing future bar changed past PnL — look-ahead detected!",
    )


def test_no_look_ahead_perturbing_bar_t_does_not_change_equity_before_t():
    """Changing bar t's price only affects equity FROM bar t onwards, not before."""
    sig, bars = _two_symbol_setup(n_bars=30)
    perturb_at = 15  # perturb bar 15

    bars_perturbed = {s: df.copy() for s, df in bars.items()}
    for s in bars_perturbed:
        bars_perturbed[s].iloc[perturb_at, bars_perturbed[s].columns.get_loc("close")] *= 5.0

    res_base = BacktestEngine(commission_bps=0.0).run(sig, bars)
    res_pert = BacktestEngine(commission_bps=0.0).run(sig, bars_perturbed)

    # Equity before bar perturb_at should be identical
    np.testing.assert_allclose(
        res_base.equity_curve.iloc[:perturb_at].values,
        res_pert.equity_curve.iloc[:perturb_at].values,
        rtol=1e-9,
        err_msg="Perturbing bar 15 changed equity before bar 15 — look-ahead detected!",
    )


# ---------------------------------------------------------------------------
# Cost tests
# ---------------------------------------------------------------------------

def test_costs_reduce_returns():
    sig, bars = _two_symbol_setup()
    free = BacktestEngine(commission_bps=0.0, slippage_bps=0.0).run(sig, bars)
    costly = BacktestEngine(commission_bps=10.0, slippage_bps=10.0).run(sig, bars)
    assert costly.equity_curve.iloc[-1] <= free.equity_curve.iloc[-1]


# ---------------------------------------------------------------------------
# Session-aware returns test (verified through the public run() API)
# ---------------------------------------------------------------------------

def test_session_aware_returns_no_overnight_jump():
    """The session-boundary bar must contribute NO portfolio return.

    With a single symbol held at constant full weight, the portfolio return at
    bar t equals the (session-aware) asset return at t. At the first bar of the
    second session (bar 390) the engine must inject 0 — NOT the raw overnight
    close-to-close return — so the equity must not step there.
    """
    # 400 bars spans 2 sessions (390 + 10) per make_bars.
    bars = {"X": make_bars("X", n_bars=400, seed=7)}
    idx = bars["X"].index
    sig = pd.DataFrame({"X": np.ones(len(idx))}, index=idx)

    res = BacktestEngine(
        position_sizing="signal_proportional", commission_bps=0.0, slippage_bps=0.0
    ).run(sig, bars)

    # Portfolio return realized AT bar 390 = W[389] * asset_ret[390].
    # asset_ret[390] is session-aware → 0, so equity must not change 389→390.
    eq = res.equity_curve
    np.testing.assert_allclose(eq.iloc[390], eq.iloc[389], rtol=1e-12, atol=0.0,
                               err_msg="Overnight gap leaked into PnL at session boundary")

    # And the raw overnight gap (close[390]/close[389]-1) is genuinely nonzero,
    # so the test is meaningful (it would have stepped if the gap were counted).
    raw_gap = bars["X"]["close"].iloc[390] / bars["X"]["close"].iloc[389] - 1.0
    assert abs(raw_gap) > 0.0


# ---------------------------------------------------------------------------
# Calendar usage test (point 2)
# ---------------------------------------------------------------------------

def test_engine_uses_calendar_for_sessions():
    """Passing an explicit TradingCalendar matches the default, and both produce
    session-aware behavior (no overnight jump at the session boundary)."""
    from alpha.data.calendar import TradingCalendar

    bars = {"X": make_bars("X", n_bars=400, seed=11)}
    idx = bars["X"].index
    sig = pd.DataFrame({"X": np.ones(len(idx))}, index=idx)

    res_default = BacktestEngine(commission_bps=0.0).run(sig, bars)
    res_explicit = BacktestEngine(commission_bps=0.0, calendar=TradingCalendar()).run(
        sig, bars
    )

    np.testing.assert_allclose(
        res_default.equity_curve.values,
        res_explicit.equity_curve.values,
        rtol=1e-12,
        err_msg="Explicit calendar produced different result than the default",
    )
    # Session-aware: no step at the session boundary (bar 390).
    eq = res_explicit.equity_curve
    np.testing.assert_allclose(eq.iloc[390], eq.iloc[389], rtol=1e-12)


def test_engine_raises_on_tz_naive_index():
    """A tz-naive index must raise a clear error naming the requirement."""
    bars = {"X": make_bars("X", n_bars=30, seed=3)}
    idx = bars["X"].index.tz_localize(None)  # strip tz
    sig = pd.DataFrame({"X": np.ones(len(idx))}, index=idx)
    bars_naive = {"X": bars["X"].set_axis(idx)}

    with pytest.raises(ValueError, match="timezone-aware"):
        BacktestEngine().run(sig, bars_naive)


# ---------------------------------------------------------------------------
# Nonzero-cost at bar 0 (point 3)
# ---------------------------------------------------------------------------

def test_nonzero_cost_charges_initial_entry_at_bar_0():
    """The initial entry turnover IS charged at t0 — equity dips below capital."""
    sig, bars = _two_symbol_setup()
    res = BacktestEngine(
        initial_capital=1_000_000, commission_bps=10.0, slippage_bps=10.0
    ).run(sig, bars)
    assert res.equity_curve.iloc[0] < 1_000_000


# ---------------------------------------------------------------------------
# Equivalence: BacktestEngine.run == reference_run to 1e-9
# ---------------------------------------------------------------------------

def _equivalence_params():
    return [
        {"position_sizing": "signal_proportional", "commission_bps": 0.0, "slippage_bps": 0.0},
        {"position_sizing": "equal_weight", "commission_bps": 0.0, "slippage_bps": 0.0},
        {"position_sizing": "signal_proportional", "commission_bps": 5.0, "slippage_bps": 3.0},
        {"position_sizing": "equal_weight", "commission_bps": 5.0, "slippage_bps": 3.0},
        # daily rebalance exercises the independent rebalance-hold logic
        {"position_sizing": "signal_proportional", "rebalance_freq": "daily", "commission_bps": 2.0, "slippage_bps": 1.0},
        {"position_sizing": "equal_weight", "rebalance_freq": "daily", "commission_bps": 0.0, "slippage_bps": 0.0},
        # max_positions exercises the independent top-|signal| masking/ranking
        {"position_sizing": "signal_proportional", "max_positions": 2, "commission_bps": 1.0, "slippage_bps": 1.0},
        {"position_sizing": "equal_weight", "max_positions": 1, "commission_bps": 0.0, "slippage_bps": 0.0},
    ]


@pytest.mark.parametrize("kwargs", _equivalence_params())
def test_engine_equals_reference_run(kwargs):
    """BacktestEngine.run must match reference_run equity_curve to 1e-9 (no look-ahead,
    same cost model, same lag). This is the core correctness guarantee.

    reference_run is INDEPENDENT (shares no session/weight/rebalance helper with
    run), so this validates session-aware returns, weight normalization, the
    daily-rebalance hold, and max_positions ranking — not merely the NAV
    accumulation arithmetic.
    """
    # Multi-session data (450 bars > 390) exercises the session-boundary logic.
    sig, bars = _three_symbol_setup(n_bars=450)
    engine = BacktestEngine(**kwargs)
    res_vec = engine.run(sig, bars)
    res_ref = reference_run(sig, bars, **kwargs)

    np.testing.assert_allclose(
        res_vec.equity_curve.values,
        res_ref.equity_curve.values,
        rtol=1e-9,
        atol=1e-9,
        err_msg=f"BacktestEngine != reference_run for kwargs={kwargs}",
    )
    np.testing.assert_allclose(
        res_vec.turnover.values,
        res_ref.turnover.values,
        rtol=1e-9,
        atol=1e-9,
        err_msg=f"turnover mismatch for kwargs={kwargs}",
    )
    np.testing.assert_allclose(
        res_vec.weights.values,
        res_ref.weights.values,
        rtol=1e-9,
        atol=1e-9,
        err_msg=f"weights mismatch for kwargs={kwargs}",
    )
