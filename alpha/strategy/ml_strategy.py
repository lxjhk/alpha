"""ML strategy ABC. Evaluated ONLY via the walk-forward harness (alpha.eval),
never in-sample. fit(train_bars) then predict(bars)."""
from __future__ import annotations

from abc import ABC, abstractmethod

import pandas as pd

from alpha.strategy.base import BaseStrategy


class MLStrategy(BaseStrategy, ABC):
    @abstractmethod
    def fit(self, train_bars: dict[str, pd.DataFrame]) -> None:
        raise NotImplementedError

    @abstractmethod
    def predict(self, bars: dict[str, pd.DataFrame]) -> pd.DataFrame:
        raise NotImplementedError

    def generate_signals(self, bars: dict[str, pd.DataFrame]) -> pd.DataFrame:
        raise NotImplementedError(
            "MLStrategy is evaluated via alpha.eval.walk_forward, not generate_signals"
        )
