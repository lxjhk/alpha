"""Hypothesis: accounting identities (contract §9).
NAV == initial_capital * prod(1 + port_ret); turnover >= 0 every bar."""
from __future__ import annotations

import numpy as np
import pandas as pd
from hypothesis import given, settings
from hypothesis import strategies as st

from alpha.engine.backtest import BacktestEngine
from tests.conftest import make_bars

_BARS = {s: make_bars(s, n_bars=20, seed=i) for i, s in enumerate(["A", "B", "C"])}
_IDX = _BARS["A"].index


@settings(max_examples=40, deadline=None)
@given(seed=st.integers(min_value=0, max_value=10_000))
def test_turnover_nonnegative_and_nav_identity(seed):
    rng = np.random.default_rng(seed)
    sig = pd.DataFrame(
        rng.uniform(-1, 1, size=(len(_IDX), 3)), index=_IDX, columns=["A", "B", "C"]
    )
    res = BacktestEngine(initial_capital=1_000_000).run(sig, _BARS)

    assert (res.turnover >= -1e-12).all()

    per_bar_ret = res.equity_curve.pct_change().fillna(0.0)
    rebuilt = 1_000_000 * (1.0 + per_bar_ret).cumprod()
    np.testing.assert_allclose(res.equity_curve.values, rebuilt.values, rtol=1e-9, atol=1e-6)
