"""Cointegrated-pairs stat-arb. Pairs are selected ONLY on the training window
(first `train_bars` rows); the test window is never used for selection. This
avoids selection look-ahead: a pair chosen using the future would manufacture
spurious alpha. The spread z-score (session-aware) drives the signal over the
WHOLE period, but the *choice* of which symbols to trade is frozen from train.
"""
from __future__ import annotations

import itertools

import pandas as pd

from alpha.factors import ops
from alpha.strategy.base import BaseStrategy
from alpha.strategy.momentum import _close_panel, _session_id


class StatArbStrategy(BaseStrategy):
    def __init__(self, params: dict):
        super().__init__(params)
        self.train_bars = int(self.params.get("train_bars", 390))
        self.lookback = int(self.params.get("lookback", 20))
        self.selected_pairs: list[tuple[str, str]] = []

    def _select_pairs(self, close_train: pd.DataFrame) -> list[tuple[str, str]]:
        # Cheap proxy for cointegration on the TRAIN window only: pick the
        # highest price-level-correlated pairs. (statsmodels.coint can swap in
        # here; the look-ahead-avoidance is the train-only scope, not the test.)
        syms = list(close_train.columns)
        corr = close_train.corr()
        scored = [
            ((a, b), abs(corr.loc[a, b])) for a, b in itertools.combinations(syms, 2)
        ]
        scored.sort(key=lambda kv: kv[1], reverse=True)
        top_n = max(1, len(syms) // 2)
        return [pair for pair, _ in scored[:top_n]]

    def generate_signals(self, bars: dict[str, pd.DataFrame]) -> pd.DataFrame:
        close = _close_panel(bars)
        sid = _session_id(close.index)
        # LOOK-AHEAD GUARD: pair selection uses ONLY the first train_bars rows.
        # The test window (rows train_bars onward) is never seen during selection.
        close_train = close.iloc[: self.train_bars]
        self.selected_pairs = self._select_pairs(close_train)

        signal = pd.DataFrame(0.0, index=close.index, columns=close.columns)
        for a, b in self.selected_pairs:
            spread = (close[a] - close[b]).to_frame("s")
            z = ops.ts_zscore(spread, self.lookback, session_id=sid)["s"]
            # Fade the spread: short the rich leg, long the cheap leg.
            signal[a] = signal[a] + (-z).clip(-1.0, 1.0).fillna(0.0)
            signal[b] = signal[b] + (z).clip(-1.0, 1.0).fillna(0.0)
        return signal.clip(-1.0, 1.0)
