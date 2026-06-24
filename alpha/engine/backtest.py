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

from alpha.data.calendar import TradingCalendar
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
# Internal helpers used by the VECTORIZED engine only.
#
# NOTE: ``reference_run`` deliberately does NOT call any of these — it
# recomputes session boundaries, asset returns, weights and rebalancing inline
# bar-by-bar so it is an independent correctness oracle for ``run``.
# ---------------------------------------------------------------------------

def _require_tz_aware(index: pd.DatetimeIndex) -> None:
    """Raise a clear error if the index is tz-naive (contract requires tz-aware UTC)."""
    if index.tz is None:
        raise ValueError(
            "BacktestEngine requires a timezone-aware (UTC) DatetimeIndex; got a "
            "tz-naive index. Per the data contract, bar/signal indexes must be "
            "tz-aware UTC timestamps so session boundaries can be resolved."
        )


def _close_panel(bars: dict[str, pd.DataFrame], cols: list[str]) -> pd.DataFrame:
    """Build a ts × symbol close-price DataFrame aligned to ``cols`` order."""
    return pd.DataFrame({s: bars[s]["close"] for s in cols})


def _asset_returns(close: pd.DataFrame, session_id: pd.Series) -> pd.DataFrame:
    """Compute per-bar close-to-close returns that are SESSION-AWARE.

    The first bar of each trading session gets return = 0 so that overnight
    gaps between sessions are not counted as part of the intraday P&L.

    ``session_id`` is the per-bar session label (from ``TradingCalendar``).
    """
    rets = close.groupby(session_id.values, group_keys=False).apply(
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


def _apply_rebalance(
    weights: pd.DataFrame, rebalance_freq: str, session_id: pd.Series
) -> pd.DataFrame:
    """Forward-fill weights between rebalance points.

    ``session_id`` is the per-bar session label (from ``TradingCalendar``).
    """
    if rebalance_freq == "on_signal":
        return weights
    if rebalance_freq == "daily":
        sid = session_id
        # Keep weight only at the last bar of each session; ffill the rest.
        is_last = sid.values != np.concatenate([sid.values[1:], [None]])
        is_last = pd.Series(is_last, index=weights.index)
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
        Optional ``TradingCalendar`` used as the session authority for
        session-aware returns and daily rebalancing. Defaults to
        ``TradingCalendar()`` when ``None``.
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
        self.calendar = calendar if calendar is not None else TradingCalendar()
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

        # The calendar is the session authority. Require tz-aware UTC index.
        _require_tz_aware(signals.index)
        session_id = self.calendar.session_id(signals.index)

        # Build close panel and session-aware asset returns.
        close = _close_panel(bars, cols).reindex(signals.index)
        asset_ret = _asset_returns(close, session_id)

        # Convert signals → weights → rebalance-adjusted weights.
        weights = _target_weights(signals, self.position_sizing, self.max_positions)
        weights = _apply_rebalance(weights, self.rebalance_freq, session_id)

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

def _sizing_inline(
    sig_row: np.ndarray, position_sizing: str, max_positions: int
) -> np.ndarray:
    """Independent, per-bar implementation of the signal→weight sizing logic.

    Mirrors the SEMANTICS of ``_target_weights`` but is written from scratch
    operating on a single 1-D signal row (NaNs already treated as 0). It does
    NOT call ``_target_weights`` — this is the reference oracle's own code.
    """
    s = np.where(np.isnan(sig_row), 0.0, sig_row).astype(float)

    # max_positions: keep only the top-|signal| names this bar (others → 0).
    n = s.shape[0]
    if max_positions and max_positions < n:
        absvals = np.abs(s)
        # Rank by descending |signal|; ties broken by first occurrence (stable
        # argsort matches pandas rank(method="first") on the descending order).
        order = np.argsort(-absvals, kind="stable")
        keep = np.zeros(n, dtype=bool)
        keep[order[:max_positions]] = True
        s = np.where(keep, s, 0.0)

    if position_sizing == "equal_weight":
        signs = np.sign(s)
        n_active = int((s != 0).sum())
        if n_active == 0:
            return np.zeros(n)
        return signs / n_active
    elif position_sizing == "signal_proportional":
        gross = np.abs(s).sum()
        if gross == 0.0:
            return np.zeros(n)
        return s / gross
    else:
        raise ValueError(f"Unknown position_sizing: {position_sizing!r}")


def reference_run(
    signals: pd.DataFrame,
    bars: dict[str, pd.DataFrame],
    **kwargs,
) -> BacktestResult:
    """Slow, per-bar Python loop — an INDEPENDENT golden reference for run().

    This implementation deliberately shares NO preprocessing helper with the
    vectorized engine. Inside the loop it recomputes, from raw inputs:
      * session boundaries (directly from the bar timestamps, ET wall-clock),
      * session-aware asset returns (close[i]/close[i-1] - 1, ZEROED on the
        first bar of each session so the overnight gap is excluded),
      * target weights (equal_weight = sign/n_active; signal_proportional =
        signal/Σ|signal|; with max_positions top-|signal| masking),
      * the daily-rebalance hold (carry the last session-close weight forward),
      * the one-bar execution lag (weights[i-1] · return[i]),
      * turnover Σ|w[i]-w[i-1]| and its cost, then accumulates NAV.

    Because none of run()'s session/weight/rebalance helpers are reused, the
    1e-9 equivalence test is a meaningful oracle: a bug in run()'s session
    logic, normalization, or rebalancing would surface as a divergence here.
    """
    position_sizing = kwargs.get("position_sizing", "signal_proportional")
    max_positions = kwargs.get("max_positions", 50)
    rebalance_freq = kwargs.get("rebalance_freq", "on_signal")
    initial_capital = kwargs.get("initial_capital", 1_000_000)
    commission_bps = kwargs.get("commission_bps", 0.0)
    slippage_bps = kwargs.get("slippage_bps", 0.0)

    cols = list(signals.columns)
    index = signals.index
    n_bars = len(index)
    n_sym = len(cols)
    rate = (commission_bps + slippage_bps) / 1e4

    if index.tz is None:
        raise ValueError(
            "reference_run requires a timezone-aware (UTC) DatetimeIndex; got a "
            "tz-naive index."
        )

    # --- Independent session labels: ET wall-clock trading date per bar. -----
    et = index.tz_convert("US/Eastern")
    session_label = [et[i].strftime("%Y-%m-%d") for i in range(n_bars)]

    # --- Raw close matrix aligned to signal index (no helper). ---------------
    close_mat = np.empty((n_bars, n_sym), dtype=float)
    for j, sym in enumerate(cols):
        c = bars[sym]["close"].reindex(index)
        close_mat[:, j] = c.values

    # --- Independent target-weight matrix, bar by bar. -----------------------
    target_w = np.zeros((n_bars, n_sym), dtype=float)
    sig_vals = signals.values
    for i in range(n_bars):
        target_w[i, :] = _sizing_inline(sig_vals[i, :], position_sizing, max_positions)

    # --- Independent rebalance hold (daily): carry session-close weight. -----
    if rebalance_freq == "daily":
        held_w = np.zeros((n_bars, n_sym), dtype=float)
        last_close_w = np.zeros(n_sym)  # weight as of last seen session-close
        for i in range(n_bars):
            # Is bar i the last bar of its session? (next bar is a new session
            # or there is no next bar.)
            is_last_of_session = (
                i == n_bars - 1 or session_label[i + 1] != session_label[i]
            )
            if is_last_of_session:
                last_close_w = target_w[i, :].copy()
            held_w[i, :] = last_close_w
        eff_w = held_w
    elif rebalance_freq == "on_signal":
        eff_w = target_w
    else:
        raise ValueError(f"Unknown rebalance_freq: {rebalance_freq!r}")

    # --- Main loop: returns, lag, turnover, cost, NAV. -----------------------
    nav = float(initial_capital)
    equity_vals: list[float] = []
    turn_vals: list[float] = []
    prev_w = np.zeros(n_sym)  # previously HELD weights (start flat)

    for i in range(n_bars):
        w = eff_w[i, :]

        # Turnover relative to previously held position.
        turn = float(np.abs(w - prev_w).sum())
        cost = turn * rate

        # Session-aware asset return for THIS bar, computed inline.
        # First bar of a session (or first bar overall) → 0 (no overnight gap).
        if i == 0 or session_label[i] != session_label[i - 1]:
            asset_ret_i = np.zeros(n_sym)
        else:
            prev_c = close_mat[i - 1, :]
            cur_c = close_mat[i, :]
            with np.errstate(invalid="ignore", divide="ignore"):
                asset_ret_i = cur_c / prev_c - 1.0
            asset_ret_i = np.where(np.isnan(asset_ret_i), 0.0, asset_ret_i)

        # One-bar execution LAG: previous weight earns this bar's return.
        if i == 0:
            gross = 0.0
        else:
            gross = float(np.nansum(eff_w[i - 1, :] * asset_ret_i))

        port_ret = gross - cost
        nav = nav * (1.0 + port_ret)

        equity_vals.append(nav)
        turn_vals.append(turn)
        prev_w = w

    equity = pd.Series(equity_vals, index=index, name="equity")
    turnover = pd.Series(turn_vals, index=index, name="turnover")
    weights = pd.DataFrame(eff_w, index=index, columns=cols)

    return BacktestResult(
        equity_curve=equity,
        weights=weights,
        turnover=turnover,
        trades=[],
    )
