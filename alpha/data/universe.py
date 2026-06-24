"""Liquidity filter + named-universe-file loader."""
from __future__ import annotations

from pathlib import Path

import pandas as pd


class LiquidityFilter:
    def filter(
        self,
        symbols: list[str],
        bars: dict[str, pd.DataFrame],
        min_adv_usd: float = 10_000_000,
        lookback_days: int = 20,
    ) -> list[str]:
        keep: list[str] = []
        for sym in symbols:
            df = bars.get(sym)
            if df is None or df.empty:
                continue
            # Trailing window: keep only rows from the LAST `lookback_days`
            # unique calendar days, then average dollar volume across them.
            days = df.index.normalize()
            recent_days = pd.Index(days.unique()).sort_values()[-lookback_days:]
            window = df[days.isin(recent_days)]
            dollar_vol = (window["close"] * window["volume"]).sum()
            n_days = max(1, len(recent_days))
            adv = dollar_vol / n_days
            if adv >= min_adv_usd:
                keep.append(sym)
        return keep


def load_universe_file(path: Path) -> list[str]:
    out: list[str] = []
    for line in Path(path).read_text().splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        out.append(s)
    return out
