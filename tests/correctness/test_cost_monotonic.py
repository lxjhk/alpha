"""Hypothesis: raising commission/slippage bps never increases net return
(contract §9)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from hypothesis import given, settings
from hypothesis import strategies as st

from alpha.engine.backtest import BacktestEngine
from tests.conftest import make_bars

_BARS = {s: make_bars(s, n_bars=30, seed=i) for i, s in enumerate(["A", "B", "C"])}
_IDX = _BARS["A"].index
_SIG = pd.DataFrame(
    np.random.RandomState(0).uniform(-1, 1, size=(len(_IDX), 3)),
    index=_IDX, columns=["A", "B", "C"],
)


# Sanity: the fixed signal/bars must produce real turnover so cost actually
# bites — otherwise the monotonicity property would be vacuously true.
def test_signal_produces_real_turnover():
    res = BacktestEngine(commission_bps=0.0, slippage_bps=0.0).run(_SIG, _BARS)
    assert res.turnover.sum() > 0.0


@settings(max_examples=40, deadline=None)
@given(
    comm_low=st.floats(min_value=0.0, max_value=5.0),
    comm_delta=st.floats(min_value=0.0, max_value=20.0),
    slip_low=st.floats(min_value=0.0, max_value=5.0),
    slip_delta=st.floats(min_value=0.0, max_value=20.0),
)
def test_higher_bps_never_increases_net_return(comm_low, comm_delta, slip_low, slip_delta):
    # Raise BOTH commission and slippage from c1 to c2 >= c1 (contract §9:
    # "raising commission/slippage never increases net return").
    cheap = BacktestEngine(
        commission_bps=comm_low, slippage_bps=slip_low
    ).run(_SIG, _BARS)
    pricey = BacktestEngine(
        commission_bps=comm_low + comm_delta, slippage_bps=slip_low + slip_delta
    ).run(_SIG, _BARS)
    assert pricey.equity_curve.iloc[-1] <= cheap.equity_curve.iloc[-1] + 1e-6
