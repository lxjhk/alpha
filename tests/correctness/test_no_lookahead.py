"""Look-ahead invariants (contract §9).

1. Truncation invariance: a signal at t computed on bars[:t+1] equals the
   signal at t computed on bars[:t+k]. A strategy that 'sees' the future fails.
2. Engine execution lag: spiking close[t] must NOT change PnL attributed at t
   (a position decided at t-1 earns from t-1 -> t; nothing about t leaks back).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from alpha.engine.backtest import BacktestEngine
from alpha.factors.strategy import FactorStrategy
from tests.conftest import make_bars


def test_signal_truncation_invariance():
    bars_full = {s: make_bars(s, n_bars=120, seed=i) for i, s in enumerate(["A", "B", "C"])}
    strat = FactorStrategy({"expr": "ts_zscore(-returns(close, 5), 30)"})
    sig_full = strat.generate_signals(bars_full)

    t = 80  # an index well inside the first session
    truncated = {s: df.iloc[: t + 1] for s, df in bars_full.items()}
    sig_trunc = strat.generate_signals(truncated)

    ts = bars_full["A"].index[t]
    np.testing.assert_allclose(
        sig_full.loc[ts].values.astype(float),
        sig_trunc.loc[ts].values.astype(float),
        rtol=1e-9, equal_nan=True,
    )


def test_engine_shift_by_one_ignores_current_bar_spike():
    bars = {s: make_bars(s, n_bars=30, seed=i) for i, s in enumerate(["A", "B"])}
    idx = bars["A"].index
    sig = pd.DataFrame(
        {"A": np.linspace(-1, 1, len(idx)), "B": np.linspace(1, -1, len(idx))},
        index=idx,
    )
    eng = BacktestEngine()
    base = eng.run(sig, bars)

    t = len(idx) - 1  # spike the LAST bar's close
    spiked = {s: df.copy() for s, df in bars.items()}
    spiked["A"].iloc[t, spiked["A"].columns.get_loc("close")] *= 1.5
    res2 = eng.run(sig, spiked)

    # Equity up to t-1 is identical: the spike at the final bar cannot leak back.
    np.testing.assert_allclose(
        base.equity_curve.iloc[:t].values,
        res2.equity_curve.iloc[:t].values,
        rtol=1e-9,
    )
