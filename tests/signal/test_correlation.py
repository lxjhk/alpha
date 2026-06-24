import numpy as np
import pandas as pd

from alpha.signal.correlation import compute_signal_correlation


def test_correlation_identical_signals_is_one():
    idx = pd.date_range("2024-01-02 14:30", periods=20, freq="1min", tz="UTC")
    cols = [f"S{i}" for i in range(5)]
    a = pd.DataFrame(np.random.RandomState(0).normal(size=(20, 5)), index=idx, columns=cols)
    cm = compute_signal_correlation({"a": a, "b": a.copy()})
    np.testing.assert_allclose(cm.loc["a", "b"], 1.0, atol=1e-9)
    np.testing.assert_allclose(np.diag(cm.values), 1.0, atol=1e-9)


def test_correlation_negated_signal_is_minus_one():
    idx = pd.date_range("2024-01-02 14:30", periods=20, freq="1min", tz="UTC")
    cols = [f"S{i}" for i in range(5)]
    a = pd.DataFrame(np.random.RandomState(0).normal(size=(20, 5)), index=idx, columns=cols)
    cm = compute_signal_correlation({"a": a, "neg": -a})
    np.testing.assert_allclose(cm.loc["a", "neg"], -1.0, atol=1e-9)


def test_correlation_single_entry_diagonal_is_one():
    idx = pd.date_range("2024-01-02 14:30", periods=20, freq="1min", tz="UTC")
    cols = [f"S{i}" for i in range(5)]
    a = pd.DataFrame(np.random.RandomState(0).normal(size=(20, 5)), index=idx, columns=cols)
    cm = compute_signal_correlation({"a": a})
    assert cm.shape == (1, 1)
    np.testing.assert_allclose(cm.loc["a", "a"], 1.0, atol=1e-9)
