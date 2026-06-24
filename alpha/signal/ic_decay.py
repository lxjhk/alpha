"""Mean IC at each forward horizon -> signal half-life / holding guidance."""
from __future__ import annotations

from datetime import date

import pandas as pd

from alpha.signal.ic import compute_ic, compute_ic_stats


def compute_ic_decay(
    signals: pd.DataFrame,
    fwd_store,
    symbols: list[str],
    start: date,
    end: date,
    mode: str = "auto",
    horizons: list[int] | None = None,
) -> pd.Series:
    if horizons is None:
        horizons = [1, 5, 10, 20, 60]
    out = {}
    for h in horizons:
        fwd = fwd_store.get_panel(symbols, start, end, horizon=h)
        fwd = fwd.reindex(index=signals.index)
        ic_series, _ = compute_ic(signals, fwd, mode=mode)
        out[h] = compute_ic_stats(ic_series).mean_ic
    return pd.Series(out, name="ic_decay")
