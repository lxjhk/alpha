"""Quantile forward returns: rank into N buckets per bar, mean fwd return per
bucket, and cumulative top-minus-bottom spread (the long-short alpha)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class QuantileResult:
    mean_returns: pd.Series          # index=quantile (1..n), mean fwd return
    cumulative_returns: pd.DataFrame # ts x quantile cumulative mean return
    spread: pd.Series                # ts -> top-minus-bottom per bar


def compute_quantile_returns(
    signals: pd.DataFrame, fwd: pd.DataFrame, n_quantiles: int = 5
) -> QuantileResult:
    fwd = fwd.reindex(index=signals.index, columns=signals.columns)
    # Quantiles are 1-based (contract §3.5): Q1 = lowest-signal bucket,
    # Qn = highest-signal bucket. The dashboard renders these as Q1..Qn.
    per_bar = {q: [] for q in range(1, n_quantiles + 1)}
    spread_rows = {}
    cum_rows = {}
    for ts in signals.index:
        s = signals.loc[ts]
        f = fwd.loc[ts]
        valid = s.notna() & f.notna()
        if valid.sum() < n_quantiles:
            continue
        sv, fv = s[valid], f[valid]
        # labels=False yields 0..n-1; +1 makes them 1..n (Q1 = lowest signal).
        labels = pd.qcut(sv.rank(method="first"), n_quantiles, labels=False) + 1
        bar_means = {}
        for q in range(1, n_quantiles + 1):
            r = fv[labels == q].mean()
            per_bar[q].append(r)
            bar_means[q] = r
        cum_rows[ts] = bar_means
        spread_rows[ts] = bar_means[n_quantiles] - bar_means[1]
    mean_returns = pd.Series(
        {q: float(np.nanmean(v)) if v else np.nan for q, v in per_bar.items()},
        name="mean_returns",
    )
    cum_df = pd.DataFrame.from_dict(cum_rows, orient="index").sort_index()
    cum_df = cum_df.reindex(columns=range(1, n_quantiles + 1)).cumsum()
    spread = pd.Series(spread_rows, name="spread").sort_index()
    return QuantileResult(
        mean_returns=mean_returns, cumulative_returns=cum_df, spread=spread
    )
