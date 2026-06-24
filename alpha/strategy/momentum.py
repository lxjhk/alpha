"""Cross-sectional momentum: z-score the lookback return; long top / short bottom.
Also exposes shared helpers _close_panel and _session_id reused by other strats."""
from __future__ import annotations

import pandas as pd

from alpha.factors import ops
from alpha.strategy.base import BaseStrategy


def _close_panel(bars: dict[str, pd.DataFrame]) -> pd.DataFrame:
    return pd.DataFrame({s: df["close"] for s, df in bars.items()})


def _session_id(index: pd.DatetimeIndex) -> pd.Series:
    et = index.tz_convert("US/Eastern")
    return pd.Series(et.normalize().strftime("%Y-%m-%d"), index=index)


class MomentumStrategy(BaseStrategy):
    def generate_signals(self, bars: dict[str, pd.DataFrame]) -> pd.DataFrame:
        lookback = int(self.params.get("lookback", 20))
        close = _close_panel(bars)
        sid = _session_id(close.index)
        mom = ops.returns(close, lookback, session_id=sid)
        z = ops.zscore(mom)
        return z.clip(-1.0, 1.0).fillna(0.0)
