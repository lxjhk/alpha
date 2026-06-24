"""Turnover-based transaction cost model.

cost[t] = |W[t] - W[t-1]|.sum() * (commission_bps + slippage_bps) / 1e4

The first bar treats the prior position as zero (entering from flat).
"""
from __future__ import annotations

import pandas as pd


def turnover_cost(
    weights: pd.DataFrame,
    commission_bps: float,
    slippage_bps: float,
) -> pd.Series:
    """Return a Series of per-bar transaction cost as a fraction of NAV.

    Parameters
    ----------
    weights:
        ts × symbol target weights DataFrame.
    commission_bps:
        One-way commission in basis points.
    slippage_bps:
        One-way slippage in basis points.

    Returns
    -------
    pd.Series indexed like ``weights`` where each value is the turnover cost
    fraction (not in monetary units).
    """
    prev = weights.shift(1).fillna(0.0)
    turnover = (weights - prev).abs().sum(axis=1)
    rate = (commission_bps + slippage_bps) / 1e4
    return turnover * rate
