"""Vectorized engine == slow reference loop to 1e-9 (contract §9).

Canonical correctness-suite home for the engine equivalence invariant.
Complements tests/engine/test_backtest.py (3 symbols, 8 combos) by using:
  - 5 symbols (larger universe per bar)
  - multi-session fixtures (800 bars ≈ 2+ full sessions)
  - additional param combos: daily rebalance + costs, zero-cost, max_positions

These are PROPERTY tests: if a test fails you found a REAL BUG in either
run() or reference_run(). Do not weaken the bounds — fix the module.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from alpha.engine.backtest import BacktestEngine, reference_run
from tests.conftest import make_bars

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

SYMS_5 = ["A", "B", "C", "D", "E"]


def _multi_session_setup_5sym(seed: int = 0, n_bars: int = 800):
    """5 symbols, multi-session (800 bars ≈ 2 full sessions + a partial third).

    Exercises session-boundary logic more thoroughly than the 3-symbol fixture
    in tests/engine/test_backtest.py.
    """
    bars = {s: make_bars(s, n_bars=n_bars, seed=seed + i) for i, s in enumerate(SYMS_5)}
    idx = bars["A"].index
    rng = np.random.default_rng(seed)
    sig = pd.DataFrame(
        rng.uniform(-1, 1, size=(len(idx), len(SYMS_5))),
        index=idx,
        columns=SYMS_5,
    )
    return sig, bars


def _small_setup_3sym(seed: int = 0):
    """3 symbols, 25 bars (same fixture shape as the brief spec).

    Used for the brief-specified test functions (plain, non-parametrized).
    """
    bars = {s: make_bars(s, n_bars=25, seed=seed + i) for i, s in enumerate(["A", "B", "C"])}
    idx = bars["A"].index
    rng = np.random.default_rng(seed)
    sig = pd.DataFrame(
        rng.uniform(-1, 1, size=(len(idx), 3)), index=idx, columns=["A", "B", "C"]
    )
    return sig, bars


# ---------------------------------------------------------------------------
# Brief-specified plain tests (contract §9 baseline)
# ---------------------------------------------------------------------------

def test_run_equals_reference_signal_proportional():
    """signal_proportional + costs: equity_curve and turnover match to 1e-9."""
    sig, bars = _small_setup_3sym(0)
    kwargs = dict(position_sizing="signal_proportional", max_positions=50,
                  commission_bps=2.0, slippage_bps=1.0)
    fast = BacktestEngine(**kwargs).run(sig, bars)
    slow = reference_run(sig, bars, **kwargs)
    np.testing.assert_allclose(fast.equity_curve.values, slow.equity_curve.values,
                               rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(fast.turnover.values, slow.turnover.values,
                               rtol=1e-9, atol=1e-9)


def test_run_equals_reference_equal_weight():
    """equal_weight + max_positions: equity_curve matches to 1e-9."""
    sig, bars = _small_setup_3sym(1)
    kwargs = dict(position_sizing="equal_weight", max_positions=2)
    fast = BacktestEngine(**kwargs).run(sig, bars)
    slow = reference_run(sig, bars, **kwargs)
    np.testing.assert_allclose(fast.equity_curve.values, slow.equity_curve.values,
                               rtol=1e-9, atol=1e-9)


# ---------------------------------------------------------------------------
# Parametrized multi-session 5-symbol equivalence (adds value over task-10 suite)
# ---------------------------------------------------------------------------

_MULTI_SESSION_PARAMS = [
    # zero-cost baselines
    dict(position_sizing="signal_proportional", commission_bps=0.0, slippage_bps=0.0),
    dict(position_sizing="equal_weight", commission_bps=0.0, slippage_bps=0.0),
    # nonzero costs (signal_proportional)
    dict(position_sizing="signal_proportional", commission_bps=3.0, slippage_bps=2.0),
    # nonzero costs (equal_weight)
    dict(position_sizing="equal_weight", commission_bps=5.0, slippage_bps=5.0),
    # daily rebalance + costs — exercises independent session-hold logic
    dict(position_sizing="signal_proportional", rebalance_freq="daily",
         commission_bps=2.0, slippage_bps=1.0),
    dict(position_sizing="equal_weight", rebalance_freq="daily",
         commission_bps=0.0, slippage_bps=0.0),
    # max_positions masking across larger universe
    dict(position_sizing="signal_proportional", max_positions=3,
         commission_bps=1.0, slippage_bps=1.0),
    dict(position_sizing="equal_weight", max_positions=2,
         commission_bps=0.0, slippage_bps=0.0),
]


@pytest.mark.parametrize("kwargs", _MULTI_SESSION_PARAMS)
def test_engine_equals_reference_multi_session_5sym(kwargs):
    """BacktestEngine.run must match reference_run on 5-symbol multi-session data.

    Uses 800 bars (≈ 2 full + 1 partial US regular sessions) so session-boundary
    logic is exercised at least twice.  reference_run is INDEPENDENT of run()
    (its own session labels, sizing, rebalance) — divergence means a real bug.
    """
    sig, bars = _multi_session_setup_5sym(seed=7)
    fast = BacktestEngine(**kwargs).run(sig, bars)
    slow = reference_run(sig, bars, **kwargs)

    np.testing.assert_allclose(
        fast.equity_curve.values,
        slow.equity_curve.values,
        rtol=1e-9,
        atol=1e-9,
        err_msg=f"equity_curve mismatch for kwargs={kwargs}",
    )
    np.testing.assert_allclose(
        fast.turnover.values,
        slow.turnover.values,
        rtol=1e-9,
        atol=1e-9,
        err_msg=f"turnover mismatch for kwargs={kwargs}",
    )
    np.testing.assert_allclose(
        fast.weights.values,
        slow.weights.values,
        rtol=1e-9,
        atol=1e-9,
        err_msg=f"weights mismatch for kwargs={kwargs}",
    )
