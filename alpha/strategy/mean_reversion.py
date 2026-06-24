"""Z-score vs rolling mean (session-aware); fade extremes (negative sign)."""
from __future__ import annotations

import pandas as pd

from alpha.factors import ops
from alpha.strategy.base import BaseStrategy
from alpha.strategy.momentum import _close_panel, _session_id


class MeanReversionStrategy(BaseStrategy):
    def generate_signals(self, bars: dict[str, pd.DataFrame]) -> pd.DataFrame:
        lookback = int(self.params.get("lookback", 20))
        close = _close_panel(bars)
        sid = _session_id(close.index)
        z = ops.ts_zscore(close, lookback, session_id=sid)
        return (-z).clip(-1.0, 1.0).fillna(0.0)
