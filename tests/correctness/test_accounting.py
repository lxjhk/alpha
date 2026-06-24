"""Hypothesis: accounting identities (contract §9).

Identity 1: turnover is non-negative at every bar.
Identity 2 (INDEPENDENT cross-check): with zero cost, the engine's realized
  per-bar return must equal a portfolio return reconstructed from the engine's
  OWN reported weights and the raw bar prices, via the one-bar execution lag.
  This is NOT a pct_change/cumprod tautology — it derives port_ret two
  independent ways (engine equity curve vs. weights·session_returns) so a PnL
  sign error or wrong accumulation would fail.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from hypothesis import given, settings
from hypothesis import strategies as st

from alpha.data.calendar import TradingCalendar
from alpha.engine.backtest import BacktestEngine
from tests.conftest import make_bars

_BARS = {s: make_bars(s, n_bars=20, seed=i) for i, s in enumerate(["A", "B", "C"])}
_IDX = _BARS["A"].index
_COLS = ["A", "B", "C"]


def _session_aware_returns(idx: pd.DatetimeIndex) -> pd.DataFrame:
    """Independently compute session-aware close-to-close returns from raw bars.

    ret[t] = close[t]/close[t-1] - 1 per symbol, ZEROED at the first bar of
    each session (grouped by TradingCalendar.session_id) so overnight gaps are
    excluded — mirroring the engine's semantics but derived from raw bars.
    """
    close = pd.DataFrame({s: _BARS[s]["close"] for s in _COLS}).reindex(idx)
    session_id = TradingCalendar().session_id(idx)
    rets = close.groupby(session_id.values, group_keys=False).apply(
        lambda g: g.pct_change()
    )
    return rets.fillna(0.0)


@settings(max_examples=40, deadline=None)
@given(seed=st.integers(min_value=0, max_value=10_000))
def test_turnover_nonnegative_and_nav_identity(seed):
    rng = np.random.default_rng(seed)
    sig = pd.DataFrame(
        rng.uniform(-1, 1, size=(len(_IDX), 3)), index=_IDX, columns=_COLS
    )
    # Zero cost so the realized return is purely weights·asset_returns.
    res = BacktestEngine(
        initial_capital=1_000_000, commission_bps=0.0, slippage_bps=0.0
    ).run(sig, _BARS)

    # Identity 1: turnover non-negative every bar.
    assert (res.turnover >= -1e-12).all()

    # Identity 2: INDEPENDENT cross-check from the engine's OWN weights + raw
    # bars. recon_ret[t] = (W[t-1] · ret[t]).sum  (one-bar execution lag).
    asset_ret = _session_aware_returns(_IDX)
    recon_ret = (res.weights.shift(1) * asset_ret).sum(axis=1).fillna(0.0)

    engine_ret = res.equity_curve.pct_change().fillna(0.0)

    # Compare from bar 1 onward (bar 0 has no prior weight / prior close).
    np.testing.assert_allclose(
        engine_ret.iloc[1:].values,
        recon_ret.iloc[1:].values,
        rtol=1e-9,
        atol=1e-12,
    )
