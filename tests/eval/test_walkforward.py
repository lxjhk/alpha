import numpy as np
import pandas as pd
import pytest

from alpha.eval.walkforward import walk_forward
from alpha.strategy.ml_strategy import MLStrategy
from tests.conftest import make_bars


class _RecordingML(MLStrategy):
    def __init__(self, params=None):
        super().__init__(params or {})
        self.seen_train_len = None
        self._mean = {}
        # Track which bar indices were seen during fit
        self._train_indices = None

    def fit(self, train_bars):
        first = next(iter(train_bars.values()))
        self.seen_train_len = len(first)
        self._train_indices = set(first.index)
        self._mean = {s: df["close"].mean() for s, df in train_bars.items()}

    def predict(self, bars):
        cols = list(bars.keys())
        idx = next(iter(bars.values())).index
        data = {s: np.full(len(idx), np.sign(self._mean[s] - 100.0)) for s in cols}
        return pd.DataFrame(data, index=idx)


class _SpyML(MLStrategy):
    """Records train and test timestamps to verify no leakage."""

    def __init__(self, params=None):
        super().__init__(params or {})
        self._train_timestamps = None
        self._mean = {}

    def fit(self, train_bars):
        first = next(iter(train_bars.values()))
        self._train_timestamps = set(first.index)
        self._mean = {s: df["close"].mean() for s, df in train_bars.items()}

    def predict(self, bars):
        # Verify no test bar appeared in training
        first = next(iter(bars.values()))
        test_timestamps = set(first.index)
        assert self._train_timestamps is not None, "fit() must be called before predict()"
        overlap = self._train_timestamps & test_timestamps
        assert len(overlap) == 0, (
            f"LEAKAGE DETECTED: {len(overlap)} timestamps appear in both train and test windows"
        )
        cols = list(bars.keys())
        idx = first.index
        data = {s: np.full(len(idx), np.sign(self._mean[s] - 100.0)) for s in cols}
        return pd.DataFrame(data, index=idx)


def test_walk_forward_covers_only_oos_regions():
    bars = {s: make_bars(s, n_bars=120, seed=i) for i, s in enumerate(["A", "B"])}
    out = walk_forward(lambda: _RecordingML(), bars, train_bars=40, test_bars=20, step=20)
    assert isinstance(out, pd.DataFrame)
    assert set(out.columns) == {"A", "B"}
    first_ts = bars["A"].index[0]
    assert first_ts not in out.index  # the first train_bars rows are never predicted


def test_walk_forward_no_leakage():
    """Critical: verify that test-window timestamps never appear in train-window data."""
    bars = {s: make_bars(s, n_bars=120, seed=i) for i, s in enumerate(["A", "B"])}
    # _SpyML raises AssertionError inside predict() if it detects leakage
    out = walk_forward(lambda: _SpyML(), bars, train_bars=40, test_bars=20, step=20)
    assert len(out) > 0, "Expected non-empty OOS predictions"


def test_walk_forward_oos_only_no_train_bars_in_output():
    """Stitched output must contain only test-window bars (not training bars)."""
    bars = {s: make_bars(s, n_bars=120, seed=i) for i, s in enumerate(["A", "B"])}
    train_bars = 40
    out = walk_forward(lambda: _RecordingML(), bars, train_bars=train_bars, test_bars=20, step=20)
    # First 40 bars are exclusively training bars — none should appear in output
    first_sym_bars = bars["A"]
    train_only_index = first_sym_bars.index[:train_bars]
    for ts in train_only_index:
        assert ts not in out.index, (
            f"Train-only bar {ts} leaked into stitched OOS output"
        )


def test_walk_forward_fresh_strategy_per_window():
    """Each window must use a fresh strategy from factory (no state bleed)."""
    call_count = [0]

    class _CountingML(MLStrategy):
        def __init__(self, params=None):
            super().__init__(params or {})
            self._mean = {}

        def fit(self, train_bars):
            call_count[0] += 1
            self._mean = {s: df["close"].mean() for s, df in train_bars.items()}

        def predict(self, bars):
            cols = list(bars.keys())
            idx = next(iter(bars.values())).index
            data = {s: np.zeros(len(idx)) for s in cols}
            return pd.DataFrame(data, index=idx)

    bars = {s: make_bars(s, n_bars=120, seed=i) for i, s in enumerate(["A", "B"])}
    walk_forward(lambda: _CountingML(), bars, train_bars=40, test_bars=20, step=20)
    # With 120 bars, train=40, test=20, step=20: windows start at 0,20,40,60 (4 windows)
    assert call_count[0] == 4, f"Expected 4 fit() calls, got {call_count[0]}"


def test_walk_forward_empty_when_insufficient_bars():
    """When bars < train_bars + test_bars, return empty DataFrame."""
    bars = {"A": make_bars("A", n_bars=30, seed=0)}
    out = walk_forward(lambda: _RecordingML(), bars, train_bars=40, test_bars=20, step=20)
    assert isinstance(out, pd.DataFrame)
    assert len(out) == 0
