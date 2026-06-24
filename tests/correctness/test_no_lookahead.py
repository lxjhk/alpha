"""Look-ahead invariants (contract §9).

1. Truncation invariance: a signal at t computed on bars[:t+1] equals the
   signal at t computed on bars[:t+k]. A strategy that 'sees' the future fails.
2. Engine execution lag: changing signal[t] must NOT change PnL attributed at
   bar t (the weight acting during bar t is W[t-1], so a fresh signal at t
   cannot earn until t+1). A no-lag engine (using W[t] instead of W.shift(1))
   would make equity[t] differ and so fail this test.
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

    # Compare a RANGE of overlapping bars (post-warmup), not just t, so that a
    # sub-window look-ahead bug (e.g. a value at an interior bar that depends on
    # a future bar within the 30-bar window) is caught, not just the boundary.
    overlap = bars_full["A"].index[60 : t + 1]
    np.testing.assert_allclose(
        sig_full.loc[overlap].values.astype(float),
        sig_trunc.loc[overlap].values.astype(float),
        rtol=1e-9, equal_nan=True,
    )


def test_engine_signal_at_t_does_not_affect_pnl_until_next_bar():
    """One-bar execution lag (W.shift(1)) must hold.

    Two signal panels that are IDENTICAL everywhere except at one interior bar
    t must yield IDENTICAL equity at bar t (the weight acting during bar t is
    W[t-1], unaffected by signal[t]) and DIFFERENT equity at bar t+1 (signal[t]
    takes effect exactly one bar later). A no-lag engine (W[t] · ret[t]) would
    make equity[t] differ, failing the first assertion.
    """
    bars = {s: make_bars(s, n_bars=30, seed=i) for i, s in enumerate(["A", "B"])}
    idx = bars["A"].index
    base_sig = pd.DataFrame(
        {"A": np.linspace(-1, 1, len(idx)), "B": np.linspace(1, -1, len(idx))},
        index=idx,
    )

    t = 15  # interior bar, post-warmup, not the last bar
    sig1 = base_sig.copy()
    sig2 = base_sig.copy()
    # Flip A's sign at t so the two panels genuinely differ ONLY at bar t and
    # produce different target weights there.
    a_col = sig2.columns.get_loc("A")
    sig2.iloc[t, a_col] = -sig2.iloc[t, a_col]

    eng = BacktestEngine()
    r1 = eng.run(sig1, bars)
    r2 = eng.run(sig2, bars)

    # Sanity: the panels differ only at bar t, and the weight there differs.
    assert not np.array_equal(sig1.iloc[t].values, sig2.iloc[t].values)
    assert (sig1.drop(index=idx[t]).values == sig2.drop(index=idx[t]).values).all()
    assert not np.allclose(r1.weights.iloc[t].values, r2.weights.iloc[t].values)

    # With one-bar lag, signal[t] cannot affect PnL at bar t (W[t-1] acts there).
    np.testing.assert_allclose(
        r1.equity_curve.iloc[: t + 1].values,
        r2.equity_curve.iloc[: t + 1].values,
        rtol=1e-12,
    )
    # ...but it DOES take effect exactly one bar later (t+1).
    assert not np.isclose(
        r1.equity_curve.iloc[t + 1], r2.equity_curve.iloc[t + 1], rtol=1e-9
    )
