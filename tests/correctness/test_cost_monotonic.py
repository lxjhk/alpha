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


@settings(max_examples=40, deadline=None)
@given(
    low=st.floats(min_value=0.0, max_value=5.0),
    delta=st.floats(min_value=0.0, max_value=20.0),
)
def test_higher_bps_never_increases_net_return(low, delta):
    cheap = BacktestEngine(commission_bps=low, slippage_bps=0.0).run(_SIG, _BARS)
    pricey = BacktestEngine(commission_bps=low + delta, slippage_bps=0.0).run(_SIG, _BARS)
    assert pricey.equity_curve.iloc[-1] <= cheap.equity_curve.iloc[-1] + 1e-6
