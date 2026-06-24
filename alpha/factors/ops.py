"""Composable factor operators. Panel in / panel out (index=ts, cols=symbol).

Cross-sectional ops act across columns per row. Time-series ops are
SESSION-AWARE: pass session_id (a per-row label Series) and rolling windows
reset at each session boundary (no overnight-gap contamination).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# ---------- cross-sectional (across symbols, per bar) ----------


def rank(x: pd.DataFrame) -> pd.DataFrame:
    return x.rank(axis=1, pct=True)


def demean(x: pd.DataFrame) -> pd.DataFrame:
    return x.sub(x.mean(axis=1), axis=0)


def zscore(x: pd.DataFrame) -> pd.DataFrame:
    mu = x.mean(axis=1)
    sd = x.std(axis=1, ddof=0).replace(0.0, np.nan)
    return x.sub(mu, axis=0).div(sd, axis=0)


def scale(x: pd.DataFrame, target_gross: float = 1.0) -> pd.DataFrame:
    gross = x.abs().sum(axis=1).replace(0.0, np.nan)
    return x.div(gross, axis=0) * target_gross


def winsorize(x: pd.DataFrame, p: float = 0.01) -> pd.DataFrame:
    lo = x.quantile(p, axis=1)
    hi = x.quantile(1 - p, axis=1)
    return x.clip(lower=lo, upper=hi, axis=0)


def neutralize(x: pd.DataFrame, groups: pd.Series) -> pd.DataFrame:
    unmapped = [c for c in x.columns if c not in groups.index or pd.isna(groups.get(c))]
    if unmapped:
        raise ValueError(
            f"neutralize: symbols not present in groups: {unmapped}. "
            "Every column must be mapped to a group (no silent passthrough)."
        )
    out = x.copy()
    for g in groups.loc[list(x.columns)].unique():
        cols = [c for c in x.columns if groups.get(c) == g]
        out[cols] = x[cols].sub(x[cols].mean(axis=1), axis=0)
    return out


# ---------- time-series (per symbol, session-aware) ----------


def _apply_ts(x: pd.DataFrame, session_id: pd.Series | None, fn):
    if session_id is None:
        return fn(x)
    sid = session_id.reindex(x.index)
    return x.groupby(sid.values, group_keys=False).apply(fn)


def delay(x: pd.DataFrame, w: int, session_id: pd.Series | None = None) -> pd.DataFrame:
    return _apply_ts(x, session_id, lambda g: g.shift(w))


def ts_delta(x: pd.DataFrame, w: int, session_id: pd.Series | None = None) -> pd.DataFrame:
    return _apply_ts(x, session_id, lambda g: g - g.shift(w))


def ts_mean(x: pd.DataFrame, w: int, session_id: pd.Series | None = None) -> pd.DataFrame:
    return _apply_ts(x, session_id, lambda g: g.rolling(w, min_periods=1).mean())


def ts_std(x: pd.DataFrame, w: int, session_id: pd.Series | None = None) -> pd.DataFrame:
    return _apply_ts(x, session_id, lambda g: g.rolling(w, min_periods=2).std(ddof=0))


def ts_zscore(x: pd.DataFrame, w: int, session_id: pd.Series | None = None) -> pd.DataFrame:
    def fn(g):
        m = g.rolling(w, min_periods=2).mean()
        s = g.rolling(w, min_periods=2).std(ddof=0).replace(0.0, np.nan)
        return (g - m) / s

    return _apply_ts(x, session_id, fn)


def ts_rank(x: pd.DataFrame, w: int, session_id: pd.Series | None = None) -> pd.DataFrame:
    def fn(g):
        return g.rolling(w, min_periods=1).apply(
            lambda arr: pd.Series(arr).rank(pct=True).iloc[-1], raw=False
        )

    return _apply_ts(x, session_id, fn)


def ts_min(x: pd.DataFrame, w: int, session_id: pd.Series | None = None) -> pd.DataFrame:
    return _apply_ts(x, session_id, lambda g: g.rolling(w, min_periods=1).min())


def ts_max(x: pd.DataFrame, w: int, session_id: pd.Series | None = None) -> pd.DataFrame:
    return _apply_ts(x, session_id, lambda g: g.rolling(w, min_periods=1).max())


def decay_linear(x: pd.DataFrame, w: int, session_id: pd.Series | None = None) -> pd.DataFrame:
    weights = np.arange(1, w + 1, dtype=float)

    def fn(g):
        return g.rolling(w, min_periods=1).apply(
            lambda arr: float(
                np.dot(arr, weights[-len(arr):]) / weights[-len(arr):].sum()
            ),
            raw=True,
        )

    return _apply_ts(x, session_id, fn)


def ts_corr(
    x: pd.DataFrame, y: pd.DataFrame, w: int, session_id: pd.Series | None = None
) -> pd.DataFrame:
    if session_id is None:
        return x.rolling(w, min_periods=2).corr(y)
    sid = session_id.reindex(x.index)
    out = pd.DataFrame(index=x.index, columns=x.columns, dtype=float)
    for _, group_idx in pd.Series(sid.values, index=x.index).groupby(sid.values).groups.items():
        xa, ya = x.loc[group_idx], y.loc[group_idx]
        out.loc[group_idx] = xa.rolling(w, min_periods=2).corr(ya)
    return out


# ---------- price/volume helpers ----------


def returns(close: pd.DataFrame, w: int = 1, session_id: pd.Series | None = None) -> pd.DataFrame:
    return _apply_ts(close, session_id, lambda g: g / g.shift(w) - 1.0)


def vwap(bars: pd.DataFrame, session_id: pd.Series | None = None) -> pd.Series:
    typical = (bars["high"] + bars["low"] + bars["close"]) / 3.0
    pv = typical * bars["volume"]
    vol = bars["volume"]
    if session_id is None:
        return pv.cumsum() / vol.cumsum()
    sid = session_id.reindex(bars.index)
    num = pv.groupby(sid.values, group_keys=False).cumsum()
    den = vol.groupby(sid.values, group_keys=False).cumsum()
    return num / den


def dollar_volume(bars: pd.DataFrame) -> pd.Series:
    return bars["close"] * bars["volume"]
