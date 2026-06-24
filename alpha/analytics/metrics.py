"""Portfolio performance metrics.

Computes base metrics WITHOUT split suffix. The runner (backtest executor)
calls this separately on IS, OOS, and full equity slices, then appends
_is / _oos / _full to each key before assembling the final results dict.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

BARS_PER_YEAR = 252 * 390  # 1-minute US-equity bars


def compute_metrics(equity_curve: pd.Series, trades=None) -> dict:
    """Compute base portfolio metrics WITHOUT split suffix.

    Parameters
    ----------
    equity_curve:
        NAV series (tz-aware DatetimeIndex, 1-min bars).  May be empty or a
        single point — both are handled gracefully.
    trades:
        Optional list of TradeRecord dataclass instances.  Used to compute
        win_rate and avg_trade_bps.  When None or empty, those keys are 0.0.

    Returns
    -------
    dict with keys (NO suffix):
        cagr, sharpe, sortino, max_drawdown, calmar,
        win_rate, avg_trade_bps, turnover
    """
    eq = equity_curve.dropna()
    rets = eq.pct_change().dropna()
    n = len(rets)

    if n == 0:
        cagr = sharpe = sortino = max_dd = calmar = turnover = 0.0
    else:
        # CAGR
        total_return = float(eq.iloc[-1] / eq.iloc[0])
        years = max(n / BARS_PER_YEAR, 1e-9)
        cagr = total_return ** (1.0 / years) - 1.0

        # Sharpe (zero risk-free)
        mean_ret = float(rets.mean())
        std = float(rets.std(ddof=1))
        if std > 0:
            sharpe = float(mean_ret / std * np.sqrt(BARS_PER_YEAR))
        elif mean_ret == 0.0:
            # Flat equity: zero mean, zero vol → Sharpe undefined, report 0
            sharpe = 0.0
        else:
            # Non-zero mean, zero vol: theoretically infinite; cap at large finite value
            sharpe = float(np.sign(mean_ret) * 1e6)

        # Sortino
        downside = rets[rets < 0]
        dstd = float(downside.std(ddof=1)) if len(downside) > 1 else 0.0
        if dstd > 0:
            sortino = float(mean_ret / dstd * np.sqrt(BARS_PER_YEAR))
        elif mean_ret == 0.0:
            sortino = 0.0
        else:
            sortino = float(np.sign(mean_ret) * 1e6)

        # Max drawdown (≤ 0)
        running_max = eq.cummax()
        drawdown = eq / running_max - 1.0
        max_dd = float(drawdown.min())  # always <= 0

        # Calmar
        calmar = float(cagr / abs(max_dd)) if max_dd < 0 else 0.0

        # Turnover is not derivable from equity curve alone; default 0.0.
        # The runner may overwrite this key from BacktestResult.turnover.
        turnover = 0.0

    if trades:
        rps = np.array([t.return_pct for t in trades], dtype=float)
        win_rate = float((rps > 0).mean())
        avg_trade_bps = float(rps.mean() * 1e4)
    else:
        win_rate = 0.0
        avg_trade_bps = 0.0

    return {
        "cagr": cagr,
        "sharpe": sharpe,
        "sortino": sortino,
        "max_drawdown": max_dd,
        "calmar": calmar,
        "win_rate": win_rate,
        "avg_trade_bps": avg_trade_bps,
        "turnover": turnover,
    }
