"""Altering TEST-window data must NOT change params fitted on the TRAIN window
(contract §9)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from alpha.eval.walkforward import walk_forward
from alpha.strategy.ml_strategy import MLStrategy
from tests.conftest import make_bars


class _MeanML(MLStrategy):
    fitted_means: dict = {}

    def __init__(self, params=None):
        super().__init__(params or {})
        self.means = None

    def fit(self, train_bars):
        self.means = {s: float(df["close"].mean()) for s, df in train_bars.items()}
        end_ts = next(iter(train_bars.values())).index[-1]
        _MeanML.fitted_means[end_ts] = dict(self.means)

    def predict(self, bars):
        idx = next(iter(bars.values())).index
        return pd.DataFrame(
            {s: np.full(len(idx), np.sign(self.means[s] - 100.0)) for s in bars},
            index=idx,
        )


def test_train_params_unchanged_when_test_data_altered():
    bars = {s: make_bars(s, n_bars=120, seed=i) for i, s in enumerate(["A", "B"])}

    _MeanML.fitted_means = {}
    walk_forward(lambda: _MeanML(), bars, train_bars=40, test_bars=20, step=20)
    baseline = {k: dict(v) for k, v in _MeanML.fitted_means.items()}

    # Corrupt the LAST 20 bars (a test region) with huge values.
    altered = {s: df.copy() for s, df in bars.items()}
    for s in altered:
        altered[s].iloc[-20:, altered[s].columns.get_loc("close")] = 1e6

    _MeanML.fitted_means = {}
    walk_forward(lambda: _MeanML(), altered, train_bars=40, test_bars=20, step=20)
    after = {k: dict(v) for k, v in _MeanML.fitted_means.items()}

    # common_keys = the train-window keys (each window's last train timestamp)
    # present in BOTH runs. Train windows are identical across runs, so all
    # keys should match; the test-window mutation must not perturb ANY of them.
    common_keys = set(baseline) & set(after)
    assert common_keys
    unchanged = [k for k in common_keys if baseline[k] == after[k]]
    assert len(unchanged) == len(common_keys), (
        "test-window data leaked into a train-window fit: "
        f"{len(common_keys) - len(unchanged)} of {len(common_keys)} windows changed"
    )
