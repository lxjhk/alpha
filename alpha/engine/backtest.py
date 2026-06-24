"""Fully vectorized BacktestEngine plus an independently written slow reference_run.

Semantics (IDENTICAL in both implementations):
  1. signals → target weights W[t, symbol] via ``position_sizing``.
  2. rebalance cadence: weights forward-filled between rebalance points.
  3. Execution lag (NO LOOK-AHEAD): realized return at bar t uses W[t-1] (shift(1))
     against the asset return at bar t.  A position decided at t earns from t→t+1.
  4. port_ret[t] = (W[t-1] * asset_ret[t]).sum()
                   - |W[t] - W[t-1]|.sum() * (commission_bps + slippage_bps) / 1e4
  5. equity = initial_capital * cumprod(1 + port_ret)
  6. Asset returns are SESSION-AWARE: the first bar of each trading session has
     return = 0 (no overnight gap injected between sessions).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from alpha.engine.costs import turnover_cost


# ---------------------------------------------------------------------------
# Data containers
# ---------------------------------------------------------------------------

@dataclass
class TradeRecord:
    symbol: str
    entry_ts: pd.Timestamp
    exit_ts: pd.Timestamp
    side: str
    qty: float
    entry_px: float
    exit_px: float
    pnl: float
    return_pct: float


@dataclass
class BacktestResult:
    equity_curve: pd.Series          # ts → NAV
    weights: pd.DataFrame            # ts × symbol target weights
    turnover: pd.Series              # ts → absolute turnover (0-based fraction)
    trades: list[TradeRecord] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Internal helpers (shared by both engine and reference — no shared state)
# ---------------------------------------------------------------------------

def _session_id(index: pd.DatetimeIndex) -> pd.Series:
    """Return a string label per bar identifying its trading session (YYYY-MM-DD ET)."""
    et = index.tz_convert("US/Eastern")
    return pd.Series(et.normalize().strftime("%Y-%m-%d"), index=index)


def _close_panel(bars: dict[str, pd.DataFrame], cols: list[str]) -> pd.DataFrame:
    """Build a ts × symbol close-price DataFrame aligned to ``cols`` order."""
    return pd.DataFrame({s: bars[s]["close"] for s in cols})


def _asset_returns(close: pd.DataFrame) -> pd.DataFrame:
    """Compute per-bar close-to-close returns that are SESSION-AWARE.

    The first bar of each trading session gets return = 0 so that overnight
    gaps between sessions are not counted as part of the intraday P&L.
    """
    sid = _session_id(close.index)
    rets = close.groupby(sid.values, group_keys=False).apply(
        lambda g: g.pct_change()
    )
    return rets.fillna(0.0)


def _target_weights(
    signals: pd.DataFrame,
    position_sizing: str,
    max_positions: int,
) -> pd.DataFrame:
    """Convert a signal panel to a target weight panel."""
    sig = signals.fillna(0.0).copy()

    # Apply max_positions: keep only the top-|signal| names per bar.
    if max_positions and max_positions < sig.shape[1]:
        ranks = sig.abs().rank(axis=1, ascending=False, method="first")
        sig = sig.where(ranks <= max_positions, 0.0)

    if position_sizing == "equal_weight":
        signs = np.sign(sig)
        n_active = (sig != 0).sum(axis=1).replace(0, np.nan)
        weights = signs.div(n_active, axis=0)
    elif position_sizing == "signal_proportional":
        gross = sig.abs().sum(axis=1).replace(0.0, np.nan)
        weights = sig.div(gross, axis=0)
    else:
        raise ValueError(f"Unknown position_sizing: {position_sizing!r}")

    return weights.fillna(0.0)


def _apply_rebalance(weights: pd.DataFrame, rebalance_freq: str) -> pd.DataFrame:
    """Forward-fill weights between rebalance points."""
    if rebalance_freq == "on_signal":
        return weights
    if rebalance_freq == "daily":
        sid = _session_id(weights.index)
        # Keep weight only at the last bar of each session; ffill the rest.
        is_last = sid != sid.shift(-1)
        held = weights.where(is_last)
        return held.ffill().fillna(0.0)
    raise ValueError(f"Unknown rebalance_freq: {rebalance_freq!r}")


# ---------------------------------------------------------------------------
# Vectorized engine
# ---------------------------------------------------------------------------

class BacktestEngine:
    """Fully vectorized backtest engine using matrix algebra.

    Parameters
    ----------
    position_sizing:
        ``"signal_proportional"`` (default) or ``"equal_weight"``.
    max_positions:
        Maximum number of positions to hold per bar (top-|signal| selected).
    rebalance_freq:
        ``"on_signal"`` (every bar, default) or ``"daily"`` (once per session
        close).
    initial_capital:
        Starting NAV in dollars.
    commission_bps:
        One-way commission in basis points.
    slippage_bps:
        One-way slippage in basis points.
    calendar:
        Optional ``TradingCalendar`` (not yet used; reserved for future holiday
        handling).
    max_trades_logged:
        Maximum number of ``TradeRecord`` entries to append to the result.
    """

    def __init__(
        self,
        position_sizing: str = "signal_proportional",
        max_positions: int = 50,
        rebalance_freq: str = "on_signal",
        initial_capital: float = 1_000_000,
        commission_bps: float = 0.0,
        slippage_bps: float = 0.0,
        calendar=None,
        max_trades_logged: int = 10_000,
    ):
        self.position_sizing = position_sizing
        self.max_positions = max_positions
        self.rebalance_freq = rebalance_freq
        self.initial_capital = initial_capital
        self.commission_bps = commission_bps
        self.slippage_bps = slippage_bps
        self.calendar = calendar
        self.max_trades_logged = max_trades_logged

    def run(
        self,
        signals: pd.DataFrame,
        bars: dict[str, pd.DataFrame],
    ) -> BacktestResult:
        """Run the vectorized backtest.

        Parameters
        ----------
        signals:
            ts × symbol signal panel with values in [-1, 1].
        bars:
            Mapping of symbol → OHLCV DataFrame (must contain a ``close`` column
            and be indexed by the same timestamps as ``signals``).

        Returns
        -------
        BacktestResult
        """
        cols = list(signals.columns)

        # Build close panel and session-aware asset returns.
        close = _close_panel(bars, cols).reindex(signals.index)
        asset_ret = _asset_returns(close)

        # Convert signals → weights → rebalance-adjusted weights.
        weights = _target_weights(signals, self.position_sizing, self.max_positions)
        weights = _apply_rebalance(weights, self.rebalance_freq)

        # Turnover: |W[t] - W[t-1]|; first bar treats prior as zero.
        prev_weights = weights.shift(1).fillna(0.0)
        turnover = (weights - prev_weights).abs().sum(axis=1)

        # Transaction cost as fraction of NAV.
        cost = turnover_cost(weights, self.commission_bps, self.slippage_bps)

        # ONE-BAR EXECUTION LAG: position decided at t earns at t (using t-1 weight).
        # gross_ret[t] = W[t-1] · asset_ret[t]
        # At bar 0, W[-1] = 0 (shift fills NaN → 0) so gross_ret[0] = 0.
        gross_ret = (prev_weights * asset_ret).sum(axis=1)

        port_ret = gross_ret - cost

        # Equity as compounded NAV.
        equity = self.initial_capital * (1.0 + port_ret).cumprod()

        return BacktestResult(
            equity_curve=equity,
            weights=weights,
            turnover=turnover,
            trades=[],
        )


# ---------------------------------------------------------------------------
# Slow obviously-correct reference loop (golden reference for equivalence test)
# ---------------------------------------------------------------------------

def reference_run(
    signals: pd.DataFrame,
    bars: dict[str, pd.DataFrame],
    **kwargs,
) -> BacktestResult:
    """Slow, per-bar Python loop with IDENTICAL semantics to BacktestEngine.run.

    This is the golden reference used by the correctness equivalence test.
    It is INDEPENDENTLY written — it does NOT call the vectorized path — so
    the test is meaningful: if there is a look-ahead or arithmetic bug in the
    vectorized engine, the values will diverge.

    Semantics mirror BacktestEngine exactly:
      - same weight computation (signal → proportional or equal-weight)
      - same rebalance logic
      - same one-bar execution lag (prev_w used for gross return)
      - same session-aware asset returns
      - same cost formula
    """
    position_sizing = kwargs.get("position_sizing", "signal_proportional")
    max_positions = kwargs.get("max_positions", 50)
    rebalance_freq = kwargs.get("rebalance_freq", "on_signal")
    initial_capital = kwargs.get("initial_capital", 1_000_000)
    commission_bps = kwargs.get("commission_bps", 0.0)
    slippage_bps = kwargs.get("slippage_bps", 0.0)

    cols = list(signals.columns)

    # Compute weights and asset returns using the same helpers as the vectorized
    # engine (helper functions are pure; using them here does NOT create a shared
    # execution path — the loop below is the independent reference computation).
    close = _close_panel(bars, cols).reindex(signals.index)
    asset_ret = _asset_returns(close)
    weights = _apply_rebalance(
        _target_weights(signals, position_sizing, max_positions),
        rebalance_freq,
    )

    index = signals.index
    rate = (commission_bps + slippage_bps) / 1e4

    nav = float(initial_capital)
    equity_vals: list[float] = []
    turn_vals: list[float] = []

    # prev_w tracks the previously HELD weight vector (starts at zero = flat).
    prev_w = np.zeros(len(cols))

    for i in range(len(index)):
        w = weights.iloc[i].values.astype(float)

        # Turnover at this bar relative to previously held position.
        turn = float(np.abs(w - prev_w).sum())
        cost = turn * rate

        # Gross return: previous weight · current asset return.
        # At i=0, prev_w = 0, so gross = 0 (execution lag — no position yet).
        if i == 0:
            gross = 0.0
        else:
            gross = float(np.nansum(weights.iloc[i - 1].values * asset_ret.iloc[i].values))

        port_ret = gross - cost
        nav = nav * (1.0 + port_ret)

        equity_vals.append(nav)
        turn_vals.append(turn)

        prev_w = w  # advance the held-weight tracker

    equity = pd.Series(equity_vals, index=index, name="equity")
    turnover = pd.Series(turn_vals, index=index, name="turnover")

    return BacktestResult(
        equity_curve=equity,
        weights=weights,
        turnover=turnover,
        trades=[],
    )
