import numpy as np
import pandas as pd

from alpha.signal.quantile import compute_quantile_returns, QuantileResult


def test_quantile_spread_positive_when_signal_predicts():
    rng = np.random.default_rng(0)
    idx = pd.date_range("2024-01-02 14:30", periods=50, freq="1min", tz="UTC")
    cols = [f"S{i}" for i in range(25)]
    sig = pd.DataFrame(rng.normal(size=(50, 25)), index=idx, columns=cols)
    fwd = sig + rng.normal(scale=0.01, size=(50, 25))  # fwd tracks signal
    res = compute_quantile_returns(sig, fwd, n_quantiles=5)
    assert isinstance(res, QuantileResult)
    assert len(res.mean_returns) == 5
    # Quantiles are 1-based (Q1..Qn), contract §3.5.
    assert list(res.mean_returns.index) == [1, 2, 3, 4, 5]
    # A strongly predictive signal => monotonically rising bucket returns.
    # This also catches any label scrambling (e.g. 0-based mislabeling).
    assert res.mean_returns.is_monotonic_increasing
    assert res.spread.mean() > 0  # top minus bottom positive


def test_quantile_result_fields_present():
    idx = pd.date_range("2024-01-02 14:30", periods=10, freq="1min", tz="UTC")
    cols = [f"S{i}" for i in range(25)]
    sig = pd.DataFrame(np.random.RandomState(1).normal(size=(10, 25)), index=idx, columns=cols)
    fwd = pd.DataFrame(np.random.RandomState(2).normal(size=(10, 25)), index=idx, columns=cols)
    res = compute_quantile_returns(sig, fwd, n_quantiles=5)
    assert res.cumulative_returns.shape[1] == 5
