"""BaseStrategy ABC. Subclasses produce a ts x symbol signal panel in [-1, 1]."""
from __future__ import annotations

from abc import ABC, abstractmethod

import pandas as pd


class BaseStrategy(ABC):
    def __init__(self, params: dict):
        self.params = params or {}

    @abstractmethod
    def generate_signals(self, bars: dict[str, pd.DataFrame]) -> pd.DataFrame:
        """Return DataFrame[ts x symbol] of signals in [-1, 1]; 0 = flat."""
        raise NotImplementedError
