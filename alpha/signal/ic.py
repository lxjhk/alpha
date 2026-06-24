"""Information Coefficient: cross-sectional & time-series rank IC + stats."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats as _sp

BARS_PER_YEAR = 252 * 390


@dataclass
class ICStats:
    mean_ic: float
    std_ic: float
    ir: float
    t_stat: float
    pct_positive: float
    n_obs: int


def _spearman(a: pd.Series, b: pd.Series) -> float:
    mask = a.notna() & b.notna()
    if mask.sum() < 2:
        return np.nan
    av, bv = a[mask], b[mask]
    if av.nunique() < 2 or bv.nunique() < 2:
        return np.nan
    rho, _ = _sp.spearmanr(av.values, bv.values)
    return float(rho)


def compute_cs_ic(
    signals: pd.DataFrame, fwd: pd.DataFrame, min_xs: int = 20
) -> pd.Series:
    """Cross-sectional Spearman rank IC across symbols, per bar. NaN if a bar
    has fewer than min_xs symbols with both signal and fwd present."""
    common = signals.columns.intersection(fwd.columns)
    s = signals[common]
    f = fwd.reindex(index=s.index)[common]
    out = {}
    for ts in s.index:
        row_s, row_f = s.loc[ts], f.loc[ts]
        valid = row_s.notna() & row_f.notna()
        if valid.sum() < min_xs:
            out[ts] = np.nan
        else:
            out[ts] = _spearman(row_s, row_f)
    return pd.Series(out, name="ic")


def compute_ts_ic(signals: pd.DataFrame, fwd: pd.DataFrame) -> pd.Series:
    """Time-series rank IC per symbol over time. One IC per symbol (the
    small-universe path); pooled stats are taken over this series."""
    common = signals.columns.intersection(fwd.columns)
    out = {}
    for sym in common:
        out[sym] = _spearman(signals[sym], fwd[sym])
    return pd.Series(out, name="ic")


def compute_ic(
    signals: pd.DataFrame, fwd: pd.DataFrame, mode: str = "auto", min_xs: int = 20
) -> tuple[pd.Series, str]:
    """Auto-select by universe size: cross-sectional if n_symbols >= min_xs,
    else time-series. Returns (ic_series, mode_used)."""
    n_sym = signals.shape[1]
    if mode == "auto":
        chosen = "cross_sectional" if n_sym >= min_xs else "time_series"
    else:
        chosen = mode
    if chosen == "cross_sectional":
        return compute_cs_ic(signals, fwd, min_xs=min_xs), "cross_sectional"
    return compute_ts_ic(signals, fwd), "time_series"


def compute_ic_stats(ic_series: pd.Series) -> ICStats:
    ic = ic_series.dropna()
    n = int(len(ic))
    mean_ic = float(ic.mean()) if n else float("nan")
    std_ic = float(ic.std(ddof=1)) if n > 1 else float("nan")
    has_std = (not np.isnan(std_ic)) and std_ic > 0  # not NaN and positive
    ir = (mean_ic / std_ic * np.sqrt(BARS_PER_YEAR)) if has_std else float("nan")
    t_stat = (mean_ic / std_ic * np.sqrt(n)) if (has_std and n) else float("nan")
    pct_positive = float((ic > 0).mean()) if n else float("nan")
    return ICStats(mean_ic, std_ic, ir, t_stat, pct_positive, n)
